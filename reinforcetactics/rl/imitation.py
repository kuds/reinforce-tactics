"""
Imitation learning warm-start for MaskablePPO.

PPO has to discover good behaviour purely from environment reward — for
ability-heavy units (Sorcerer buffs, Mage paralyze, Cleric heals) the credit
assignment is sparse and the random-exploration phase rarely stumbles onto
the relevant combos. AlphaStar's solution was behaviour cloning from human
replays before RL. This module is the same idea using the project's scripted
``MediumBot`` / ``AdvancedBot`` as the expert source.

Pipeline
========

1. ``collect_demonstrations`` plays bot-vs-bot games while wrapping
   ``GameState`` mutator methods. Each time the demonstrator player takes a
   game-state action the wrapper records ``(observation, action_vec,
   per_dim_mask)`` — exactly the shapes that ``MaskableMultiInputPolicy``
   consumes.
2. ``behavior_clone`` runs masked cross-entropy over those demonstrations on
   a freshly constructed ``MaskablePPO`` policy. The value head is left
   untouched (PPO will learn it during fine-tuning).
3. ``make_warm_started_model`` is the convenience entry point that does both
   and returns a model ready to call ``model.learn(...)``.

Supports both ``"flat_discrete"`` (the recording functions' default, as
``StrategyGameEnv``'s) and ``"multi_discrete"`` action spaces, including
:class:`~reinforcetactics.rl.pointer_policy.SpatialPointerPolicy`
and :class:`~reinforcetactics.rl.ppo_extensions.TurnDiscountedMaskablePPO`.

A demonstration is only a valid label for the env the policy is then trained
in: the same grid, unit roster, fog setting and seats.
``make_warm_started_model`` checks the scenarios against its env before any
episode is played, and ``build_bc_warmstart_for_config`` gives a scenario
that sets no roster or seat the curriculum's.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import logging
import math
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from reinforcetactics.core.game_state import GameState, derive_seed
from reinforcetactics.core.setup import GameSetup, new_game, resolve_map_path
from reinforcetactics.experiments.run_state import BC_PENDING_MARKER
from reinforcetactics.game.bot_registry import (
    STOCHASTIC_BOTS,
    accepted_names,
    build_scripted,
    canonical_name,
    is_scripted_name,
)
from reinforcetactics.rl.gym_env import (
    FLAT_ACTION_VERSION_LATEST,
    build_per_dim_masks,
    encode_action_vector,
    execute_game_action,
    flat_action_table,
    pack_action_descriptors,
)
from reinforcetactics.rl.observation import (
    GOLD_SCALE,
    TURN_SCALE,
    UNIT_COUNT_SCALE,
    build_observation,
)
from reinforcetactics.rules import ALL_UNIT_TYPES, UNIT_TYPE_TO_IDX

logger = logging.getLogger(__name__)


NUM_ACTION_TYPES = 10
NUM_UNIT_TYPES = 8

# Action-type index for end_turn (matches _wrap_end_turn's snapshot and
# gym_env.ACTION_KEY_MAP). Scripted bots emit exactly one end_turn
# per game-turn vs. many move / build / attack actions per turn, so the raw
# demonstration mix is ~10:1 against end_turn. The cross-entropy loss then
# suppresses the end_turn logit in ~90% of gradient updates, producing the
# never-end-turn attractor observed when the BC checkpoint is loaded into
# the curriculum. The class-balancing path in ``behavior_clone`` upweights
# this single class to neutralise the imbalance.
END_TURN_ACTION_IDX = 5

# Why a demonstrator action did not become a demonstration.
DROP_ENGINE_REFUSED = "engine_refused"  # the engine refused it: nothing happened, so there is nothing to imitate
DROP_MASK_ILLEGAL = "mask_illegal"  # multi_discrete: a per-dimension mask rules the recorded value out
DROP_FLAT_ABSENT = "flat_absent"  # flat_discrete: the action is not in the (complete) action table
DROP_FLAT_TRUNCATED = "flat_absent_truncated"  # flat_discrete: the table was cut at max_flat_actions
DROP_NOT_IN_ENV = "not_in_env"  # the bot's turn went where the training env's rules cannot follow (see _ActionRecorder)


# Bot factory registry. Each entry returns a constructed bot bound to the
# given (game_state, player). Demonstrators (recorded) and opponents
# (not recorded) both flow through this registry.
BotFactory = Callable[[GameState, int], Any]


def _make_bot(
    name: str,
    rng: random.Random | None = None,
    stochastic_tiebreak: bool = False,
    tiebreak_rng: random.Random | None = None,
) -> BotFactory:
    """Return a factory that builds the named bot for a (gs, player) pair.

    Args:
        name: Bot type (simple / medium / advanced / mixed / random / etc.).
        rng: Optional ``random.Random`` consumed by stochastic bots
            (random, balanced_random, mixed). Existing behaviour --
            stochastic bots draw actions from this stream.
        stochastic_tiebreak: If True, the deterministic bots
            (simple/medium/advanced/master) also receive a per-episode
            rng for shuffle-before-sort tiebreaking. Without this,
            repeated episodes against deterministic bots produce
            byte-identical games. Scoring logic is unchanged.
        tiebreak_rng: Optional dedicated rng for deterministic-bot
            tiebreaking. When provided AND ``stochastic_tiebreak`` is
            True, this is used instead of ``rng`` so tiebreak shuffles
            do not consume the same rng state that stochastic bots
            draw from. Decouples the two rng streams: toggling
            ``stochastic_tiebreak`` on the same seed leaves
            random-bot action traces byte-identical (only the
            tiebreak choices of the deterministic bot change).
            Falls back to ``rng`` for backwards compatibility when
            unset.
    """
    name = name.lower()

    # Pick the rng deterministic bots will use for tiebreaks. Prefer
    # the dedicated tiebreak_rng (decoupled streams) and fall back to
    # the shared rng (legacy path) when not provided. ``None`` when
    # stochastic_tiebreak is False -- bots stay fully deterministic.
    det_rng = (tiebreak_rng if tiebreak_rng is not None else rng) if stochastic_tiebreak else None

    def factory(game_state: GameState, player: int) -> Any:
        try:
            canonical = canonical_name(name)
        except KeyError:
            raise ValueError(f"Unknown bot type for imitation: {name!r}") from None
        # Stochastic bots draw actions from the shared rng stream; the
        # deterministic ladder gets the tiebreak rng (see docstring above).
        bot_rng = rng if canonical in STOCHASTIC_BOTS else det_rng
        return build_scripted(canonical, game_state, player=player, rng=bot_rng)

    return factory


@dataclass
class Demonstration:
    """A single (obs, action, mask) triple captured from a demonstrator turn."""

    obs: dict[str, np.ndarray]
    action: np.ndarray  # shape (6,), int64
    # Per-dimension boolean masks (multi_discrete mode); None in flat_discrete mode.
    at_mask: np.ndarray | None = None  # (10,)
    ut_mask: np.ndarray | None = None  # (8,)
    fx_mask: np.ndarray | None = None  # (W,)
    fy_mask: np.ndarray | None = None  # (H,)
    tx_mask: np.ndarray | None = None  # (W,)
    ty_mask: np.ndarray | None = None  # (H,)
    # Flat-discrete target index and boolean mask (flat_discrete mode).
    flat_action_index: int | None = None
    flat_mask: np.ndarray | None = None  # (max_flat_actions,)
    # Action type of every entry of the flat table (-1 past its end), so the
    # type of a predicted index can be read back. (max_flat_actions,) int8.
    flat_action_types: np.ndarray | None = None


@dataclass
class EpisodeOutcome:
    """Outcome of one demonstration episode.

    Captured so callers can assess *demonstrator quality* per scenario --
    a scenario where the demonstrator loses most games yields BC labels
    biased toward losing trajectories, which downgrades the BC ceiling.
    """

    demonstrator_player: int
    winner: int | None  # 1, 2, or None for draw / unresolved
    end_reason: str | None
    n_turns: int
    n_demos: int
    # Identifies the game (every recorded action of both players) and the
    # seat it was recorded from: two episodes with the same digest give the
    # same demonstrations.
    game_digest: str = ""
    # Demonstrator actions the engine carried out, and the ones that did not
    # become a demonstration, by reason (see ``_ActionRecorder.dropped``).
    accepted: int = 0
    dropped: dict[str, int] = field(default_factory=dict)

    @property
    def demonstrator_won(self) -> bool:
        return self.winner == self.demonstrator_player

    @property
    def demonstrator_lost(self) -> bool:
        return self.winner is not None and self.winner != self.demonstrator_player


@dataclass
class ScenarioStats:
    """Aggregated demonstrator outcomes for one scenario.

    Surfaces the BC ceiling per (demonstrator, opponent, map) triple: if
    AdvancedBot only beats RandomBot in 40% of games on this map, BC
    labels from that scenario teach the policy losing patterns at a 60%
    rate. Surfacing this *before* PPO fine-tuning lets the user adjust
    scenario weights / demonstrator choice rather than discover the
    ceiling after a long training run.
    """

    name: str
    demonstrator: str
    opponent: str
    map_file: str | None = None
    n_episodes: int = 0
    demo_wins: int = 0
    demo_losses: int = 0
    draws: int = 0
    # Action-loop timeouts: the episode driver exited via step_budget
    # without GameState.end_game ever running. Tracked separately from
    # ``draws`` so users can distinguish 'map_turns_draw' (the game
    # legitimately ended with no winner) from 'bot stuck in an
    # intra-turn loop' (a failure mode that would otherwise inflate the
    # draws column and look like the scenario is producing draws).
    step_budget_exhausted: int = 0
    total_demos: int = 0
    total_turns: int = 0
    end_reasons: dict[str, int] = field(default_factory=dict)
    # Games recorded from each seat, e.g. ``{1: 30, 2: 30}``.
    seat_games: dict[int, int] = field(default_factory=dict)
    # Digests of the games played. Fewer than ``total_games`` means some
    # episodes replayed another one move for move (deterministic bots
    # without ``stochastic_tiebreak``) and added only duplicate rows.
    game_digests: set[str] = field(default_factory=set, repr=False)
    # Demonstrator actions the engine carried out, and the actions that did
    # not become a demonstration, by reason. ``engine_refused`` is by design
    # (the bot tried something illegal); every other reason is an action
    # the engine carried out and the recorder could not label.
    accepted_actions: int = 0
    dropped: dict[str, int] = field(default_factory=dict)

    @property
    def total_games(self) -> int:
        return self.demo_wins + self.demo_losses + self.draws + self.step_budget_exhausted

    @property
    def unique_games(self) -> int:
        return len(self.game_digests)

    @property
    def dropped_accepted(self) -> int:
        """Actions the engine carried out that are not in the dataset."""
        return sum(n for reason, n in self.dropped.items() if reason != DROP_ENGINE_REFUSED)

    @property
    def demo_win_rate(self) -> float:
        return self.demo_wins / self.total_games if self.total_games else 0.0

    @property
    def draw_rate(self) -> float:
        return self.draws / self.total_games if self.total_games else 0.0

    @property
    def avg_turns(self) -> float:
        return self.total_turns / self.total_games if self.total_games else 0.0

    @property
    def avg_demos_per_game(self) -> float:
        return self.total_demos / self.total_games if self.total_games else 0.0

    def record(self, outcome: EpisodeOutcome) -> None:
        if outcome.demonstrator_won:
            self.demo_wins += 1
        elif outcome.demonstrator_lost:
            self.demo_losses += 1
        elif outcome.end_reason == "step_budget_exhausted":
            # Distinguishable from a genuine draw: this is a bot-stall
            # signature, not an outcome of play.
            self.step_budget_exhausted += 1
        else:
            self.draws += 1
        self.total_demos += outcome.n_demos
        self.total_turns += outcome.n_turns
        reason = outcome.end_reason or "unknown"
        self.end_reasons[reason] = self.end_reasons.get(reason, 0) + 1
        seat = outcome.demonstrator_player
        self.seat_games[seat] = self.seat_games.get(seat, 0) + 1
        if outcome.game_digest:
            self.game_digests.add(outcome.game_digest)
        self.accepted_actions += outcome.accepted
        for why, count in outcome.dropped.items():
            self.dropped[why] = self.dropped.get(why, 0) + count


@dataclass
class DemonstrationDataset:
    """Stacked demonstrations as numpy arrays ready for batched BC training."""

    obs: dict[str, np.ndarray]
    actions: np.ndarray  # (N, 6) int64 for multi_discrete, or (N,) int64 for flat_discrete
    masks_concat: np.ndarray  # (N, 10+8+W+H+W+H) or (N, max_flat_actions), bool
    # Dimension sizes used to split ``masks_concat`` back per-dim if needed.
    dim_sizes: tuple[int, ...] = field(default_factory=tuple)
    # Per-scenario outcomes. Empty when the dataset is built by
    # ``from_list`` alone; populated by ``collect_demonstrations`` /
    # ``collect_demonstrations_multi`` so callers can plot demonstrator
    # win-rates alongside BC training curves.
    scenario_stats: list[ScenarioStats] = field(default_factory=list)
    # Action-space contract ("multi_discrete" or "flat_discrete") and per-row
    # action_type (shape (N,) int64) so class balancing and histograms work
    # identically for both spaces. ``from_list`` sets it from the
    # demonstrations; the default describes a dataset built from (N, 6)
    # actions, not the env's default space.
    action_space_type: str = "multi_discrete"
    action_types: np.ndarray | None = None
    # Where each row came from, shape (N,): the episode (unique across the
    # dataset), the seat the demonstrator played and the scenario's index.
    # ``None`` for a dataset built by ``from_list`` alone.
    episode_ids: np.ndarray | None = None
    seats: np.ndarray | None = None
    scenario_ids: np.ndarray | None = None
    # flat_discrete: the action type of every table entry of every row,
    # (N, max_flat_actions) int8, -1 past the end of the table.
    flat_action_types: np.ndarray | None = None
    # Whole episodes kept out of this dataset for validation
    # (:func:`split_by_episode`); ``None`` when no split was made.
    heldout: DemonstrationDataset | None = None

    def __len__(self) -> int:
        return int(self.actions.shape[0])

    @classmethod
    def from_list(cls, demos: list[Demonstration]) -> DemonstrationDataset:
        if not demos:
            raise ValueError("Cannot build dataset from empty demonstration list")

        # Stack observation dict (assumes consistent key set).
        keys = list(demos[0].obs.keys())
        obs_stacked: dict[str, np.ndarray] = {k: np.stack([d.obs[k] for d in demos], axis=0) for k in keys}
        action_types = np.array([int(d.action[0]) for d in demos], dtype=np.int64)

        if demos[0].flat_action_index is not None:
            flat_actions = np.array([int(d.flat_action_index) for d in demos], dtype=np.int64)  # type: ignore[arg-type]
            flat_masks = np.stack([np.asarray(d.flat_mask, dtype=np.bool_) for d in demos], axis=0)
            flat_types = (
                np.stack([np.asarray(d.flat_action_types, dtype=np.int8) for d in demos], axis=0)
                if all(d.flat_action_types is not None for d in demos)
                else None
            )
            return cls(
                obs=obs_stacked,
                actions=flat_actions,
                masks_concat=flat_masks,
                dim_sizes=(int(flat_masks.shape[1]),),
                action_space_type="flat_discrete",
                action_types=action_types,
                flat_action_types=flat_types,
            )

        actions = np.stack([d.action for d in demos], axis=0).astype(np.int64)

        # Concatenate per-dim masks in the order MaskablePPO splits them.
        mask_blocks = []
        for d in demos:
            assert d.at_mask is not None and d.ut_mask is not None
            assert d.fx_mask is not None and d.fy_mask is not None
            assert d.tx_mask is not None and d.ty_mask is not None
            mask_blocks.append(
                np.concatenate(
                    [d.at_mask, d.ut_mask, d.fx_mask, d.fy_mask, d.tx_mask, d.ty_mask],
                    axis=0,
                ).astype(np.bool_)
            )
        masks_concat = np.stack(mask_blocks, axis=0)

        assert demos[0].at_mask is not None and demos[0].ut_mask is not None
        assert demos[0].fx_mask is not None and demos[0].fy_mask is not None
        assert demos[0].tx_mask is not None and demos[0].ty_mask is not None
        dim_sizes = (
            demos[0].at_mask.shape[0],
            demos[0].ut_mask.shape[0],
            demos[0].fx_mask.shape[0],
            demos[0].fy_mask.shape[0],
            demos[0].tx_mask.shape[0],
            demos[0].ty_mask.shape[0],
        )

        return cls(
            obs=obs_stacked,
            actions=actions,
            masks_concat=masks_concat,
            dim_sizes=dim_sizes,
            action_space_type="multi_discrete",
            action_types=action_types,
        )


# ---------------------------------------------------------------------------
# GameState method interception
# ---------------------------------------------------------------------------


class _ActionRecorder:
    """Captures (obs, action_vec, mask) triples from intercepted GameState calls.

    Wraps the action-mutating methods of a single ``GameState`` instance.

    Only actions whose ``current_player`` matches ``demonstrator_player`` are
    recorded; the opposing bot's actions on the same game state are passed
    through untouched.

    The rows are not read off the bots' game. A scripted bot tells the engine
    when it is done with a unit (``GameState.end_unit_turn``), which marks the
    unit as spent although it may only have moved, or done nothing. The
    training env never makes that call: a unit the agent leaves alone stays
    ready until the turn ends. So each turn of the demonstrator is stepped a
    second time, in a copy of the game taken when the turn began
    (:meth:`begin_turn`), with the recorded actions alone and through the
    env's own :func:`execute_game_action`. The observation and the masks come
    from that copy, before the action runs there, and are what the env shows
    a policy that plays the same actions.

    A turn can go where the env cannot follow: a hasted unit that ends its
    action without acting gets a second move from ``end_unit_turn`` only.
    From the first action that does not do the same in both games, the rest
    of that turn is dropped (``DROP_NOT_IN_ENV``). The next turn starts from
    a new copy.
    """

    # Methods we intercept. Each entry maps to (action_type, extractor) where
    # extractor returns ``(unit_type_letter_or_None, (from_x, from_y), (to_x, to_y))``
    # given the call args.
    _INTERCEPT_METHODS = (
        "create_unit",
        "move_unit",
        "attack",
        "seize",
        "heal",
        "cure",
        "paralyze",
        "haste",
        "defence_buff",
        "attack_buff",
        "end_turn",
    )

    def __init__(
        self,
        game_state: GameState,
        demonstrator_player: int,
        width: int,
        height: int,
        enabled_units: list[str],
        fog_of_war: bool,
        *,
        action_space_type: str = "flat_discrete",
        max_flat_actions: int = 512,
        flat_action_version: int = FLAT_ACTION_VERSION_LATEST,
        pad_to_size: tuple[int, int] | None = None,
        include_action_descriptors: bool = False,
        gold_scale: float = GOLD_SCALE,
        turn_scale: float = TURN_SCALE,
        unit_count_scale: float = UNIT_COUNT_SCALE,
    ) -> None:
        self.game_state = game_state
        self.demonstrator_player = demonstrator_player
        self.width = width
        self.height = height
        self.enabled_units = enabled_units
        self.fog_of_war = fog_of_war
        self.action_space_type = action_space_type
        self.max_flat_actions = int(max_flat_actions)
        self.flat_action_version = int(flat_action_version)
        self.pad_to_size: tuple[int, int] | None = (
            (int(pad_to_size[0]), int(pad_to_size[1])) if pad_to_size is not None else None
        )
        self.include_action_descriptors = bool(include_action_descriptors)
        self.gold_scale = float(gold_scale)
        self.turn_scale = float(turn_scale)
        self.unit_count_scale = float(unit_count_scale)
        self.demos: list[Demonstration] = []
        # Demonstrator actions the engine carried out, and the actions that
        # are not in ``demos``, by reason (the DROP_* constants).
        self.accepted = 0
        self.dropped: Counter[str] = Counter()
        # The demonstrator's current turn as the training env plays it, and
        # whether it still agrees with the bots' game (class docstring).
        self._env_game: GameState | None = None
        self._env_follows = True
        self._originals: dict[str, Callable[..., Any]] = {}
        self._installed = False

    # -- snapshot helpers --------------------------------------------------

    def begin_turn(self) -> None:
        """Copy the game as a turn of the demonstrator begins, before its bot does anything."""
        self._env_game = self.game_state.clone_for_search()
        for name in self._originals:
            # The clone carries the live game's wrappers: uncover its own methods.
            vars(self._env_game).pop(name, None)
        self._env_follows = True

    def _snapshot(self, action: np.ndarray) -> str | None:
        """Record ``action`` at the env copy's state. Returns why it could not be recorded (a DROP_* reason), else None."""
        game = self._env_game
        assert game is not None, "begin_turn() has not run"
        if self.action_space_type == "flat_discrete":
            table = flat_action_table(
                game,
                self.demonstrator_player,
                self.max_flat_actions,
                version=self.flat_action_version,
            )
            a_type = int(action[0])
            if a_type == END_TURN_ACTION_IDX:
                target_key = (END_TURN_ACTION_IDX, 0, 0, 0, 0, 0)
            else:
                target_key = (
                    a_type,
                    int(action[1]) if a_type == 0 else 0,
                    int(action[2]),
                    int(action[3]),
                    int(action[4]),
                    int(action[5]),
                )
            flat_idx: int | None = None
            for idx, entry in enumerate(table.actions):
                if (
                    int(entry[0]) == target_key[0]
                    and int(entry[1]) == target_key[1]
                    and int(entry[2]) == target_key[2]
                    and int(entry[3]) == target_key[3]
                    and int(entry[4]) == target_key[4]
                    and int(entry[5]) == target_key[5]
                ):
                    flat_idx = idx
                    break
            if flat_idx is None:
                logger.debug(
                    "Skipping flat_discrete demonstration %s absent from flat action table (len=%d, truncated=%s)",
                    target_key,
                    len(table.actions),
                    table.truncated,
                )
                return DROP_FLAT_TRUNCATED if table.truncated else DROP_FLAT_ABSENT

            obs = build_observation(
                game,
                perspective_player=self.demonstrator_player,
                flat_policy_version=self.flat_action_version,
                action_mask=None,
                fog_of_war=self.fog_of_war,
                pad_to=self.pad_to_size,
                gold_scale=self.gold_scale,
                turn_scale=self.turn_scale,
                unit_count_scale=self.unit_count_scale,
            )
            if self.include_action_descriptors:
                obs["action_descriptors"] = pack_action_descriptors(table.actions, self.max_flat_actions)
            flat_mask = np.zeros(self.max_flat_actions, dtype=bool)
            flat_mask[: len(table.actions)] = True
            flat_types = np.full(self.max_flat_actions, -1, dtype=np.int8)
            flat_types[: len(table.actions)] = [int(entry[0]) for entry in table.actions]
            self.demos.append(
                Demonstration(
                    obs=obs,
                    action=action.astype(np.int64),
                    flat_action_index=flat_idx,
                    flat_mask=flat_mask,
                    flat_action_types=flat_types,
                )
            )
            return None

        # Shared mask builder (same layout as StrategyGameEnv._build_masks),
        # callable without instantiating an env. Masks the current player,
        # which during recording is always the demonstrator.
        flat, at, ut, fx, fy, tx, ty = build_per_dim_masks(game, self.width, self.height, self.enabled_units)

        # Action mask is recorded on the Demonstration separately (per-dim
        # masks for MaskablePPO); we deliberately do NOT include it in the
        # obs dict — the policy's observation space no longer carries it.
        obs = build_observation(
            game,
            perspective_player=self.demonstrator_player,
            action_mask=None,
            fog_of_war=self.fog_of_war,
            pad_to=self.pad_to_size,
            gold_scale=self.gold_scale,
            turn_scale=self.turn_scale,
            unit_count_scale=self.unit_count_scale,
        )

        a_type = int(action[0])
        if a_type != 0:
            # Only create_unit chooses a unit type. For every other action
            # the dimension is a placeholder: record the first unit index the
            # mask allows, so the label is one the training env's own mask
            # permits. (A fixed index is masked out whenever something is
            # purchasable and that unit is not, e.g. the first enabled unit
            # costs more than another one; the demonstration, an action the
            # engine carried out, was then dropped.) The narrowing below
            # keeps the dimension out of the loss either way.
            action = action.copy()
            action[1] = int(np.argmax(ut))

        # Sanity: ensure each component of the recorded action is permitted
        # by its per-dim mask; otherwise the masked-categorical log_prob
        # would be -inf during BC. Drop the demonstration rather than train
        # on a corrupt label. This is rare in practice (scripted bots only
        # play legal moves), but skipping is cheaper than diagnosing later.
        a_unit = int(action[1])
        a_fx, a_fy, a_tx, a_ty = (int(action[2]), int(action[3]), int(action[4]), int(action[5]))
        if not (at[a_type] and ut[a_unit] and fx[a_fx] and fy[a_fy] and tx[a_tx] and ty[a_ty]):
            logger.debug(
                "Skipping demonstration with mask-illegal action %s (likely sanitization edge)",
                action.tolist(),
            )
            return DROP_MASK_ILLEGAL

        # Narrow "don't-care" per-dim masks to one-hot at the recorded
        # value. evaluate_actions returns a joint log_prob summed across
        # all 6 head dims; without this narrowing the BC loss bleeds
        # gradient into heads whose recorded value is a placeholder, not
        # a real demonstrator choice. Two failure modes the leak drives:
        #
        #   * end_turn (atype=5) records (unit=0, fx=0, fy=0, tx=0, ty=0).
        #     The full mask keeps every legal create/move/attack/seize
        #     bit set across the unit / position dims; log P(0 | union)
        #     is then >> log(1), so each end_turn demo pushes the unit
        #     head toward Warrior AND the position heads toward (0, 0).
        #     With ``end_turn_weight`` auto-balancing at ~10x, that
        #     pressure is amplified and bleeds into non-end_turn states
        #     because the position / unit heads are shared across atypes.
        #   * Non-create, non-end_turn (move / attack / seize / heal /
        #     ability) records the unit dim as the first legal unit index
        #     (see above); the position dims hold the real source /
        #     target. Only the unit dim is a placeholder, and it leaks the
        #     same way -- every such demo pushes the unit head toward
        #     that index, biasing create_unit toward it across the board.
        #
        # Narrowing a placeholder dim's mask to ``{recorded_value}`` makes
        # log P(value | {value}) = log 1 = 0, so the loss contributes no
        # gradient to that head -- the only gradient that flows on a
        # placeholder dim is from real demos where that dim is a real
        # choice. The action_type mask (``at``) is left alone: every
        # demo's atype is a real choice and the BC head should learn it
        # against the full legal-atype distribution.
        if a_type == END_TURN_ACTION_IDX:
            ut = np.zeros(NUM_UNIT_TYPES, dtype=bool)
            ut[a_unit] = True
            fx = np.zeros(self.width, dtype=bool)
            fx[a_fx] = True
            fy = np.zeros(self.height, dtype=bool)
            fy[a_fy] = True
            tx = np.zeros(self.width, dtype=bool)
            tx[a_tx] = True
            ty = np.zeros(self.height, dtype=bool)
            ty[a_ty] = True
        elif a_type != 0:  # non-create_unit, non-end_turn: only unit dim is a placeholder
            ut = np.zeros(NUM_UNIT_TYPES, dtype=bool)
            ut[a_unit] = True

        self.demos.append(
            Demonstration(
                obs=obs,
                action=action.astype(np.int64),
                at_mask=at,
                ut_mask=ut,
                fx_mask=fx,
                fy_mask=fy,
                tx_mask=tx,
                ty_mask=ty,
            )
        )
        return None

    def _record_if_accepted(self, action: np.ndarray, call: Callable[[], Any]) -> Any:
        """Run ``call`` and record ``action`` if the engine carried it out.

        The engine refuses illegal actions (unreachable moves, spent units,
        ...) without changing anything. Scripted bots do attempt such moves,
        and 18-53% of recorded demonstrations were refused ones: the same
        observation then got labelled again with the bot's next attempt, i.e.
        contradictory supervision (review critic-integration-1). Every action
        the engine carries out appends to ``action_history``; a refusal
        appends nothing.

        Every action that does not become a demonstration is counted in
        ``dropped``: a refusal as ``engine_refused``, an action the engine
        carried out but the recorder could not label under its own reason.
        """
        if self._env_game is None:
            self.begin_turn()
        history_before = len(self.game_state.action_history)
        result = call()
        if len(self.game_state.action_history) == history_before:
            self.dropped[DROP_ENGINE_REFUSED] += 1
            return result
        self.accepted += 1
        demos_before = len(self.demos)
        not_recorded = self._snapshot(action) if self._env_follows else None
        if not self._step_env_game(action, history_before):
            del self.demos[demos_before:]
            not_recorded = DROP_NOT_IN_ENV
        if not_recorded is not None:
            self.dropped[not_recorded] += 1
        return result

    def _step_env_game(self, action: np.ndarray, live_history_before: int) -> bool:
        """Play ``action`` in the env copy too. Whether it did there what it did in the bots' game."""
        if int(action[0]) == END_TURN_ACTION_IDX:
            self._env_game = None  # the turn is over; nothing of the copy is needed
            return self._env_follows
        if self._env_follows:
            assert self._env_game is not None
            before = len(self._env_game.action_history)
            execute_game_action(self._env_game, encode_action_vector(action), self.demonstrator_player)
            self._env_follows = _records_since(self._env_game, before) == _records_since(self.game_state, live_history_before)
        return self._env_follows

    def _is_demonstrator_turn(self) -> bool:
        return self.game_state.current_player == self.demonstrator_player

    # -- wrappers (one per intercepted method) -----------------------------
    # The unit dimension of a non-create action is a placeholder (0 here);
    # ``_snapshot`` rewrites it to a unit index the mask allows.

    def _wrap_create_unit(self) -> Callable[..., Any]:
        original = self._originals["create_unit"]

        def wrapped(unit_type, x, y, player=None):
            target_player = player if player is not None else self.game_state.current_player
            if target_player == self.demonstrator_player:
                ut_idx = UNIT_TYPE_TO_IDX.get(unit_type, 0)
                return self._record_if_accepted(
                    np.array([0, ut_idx, x, y, x, y], dtype=np.int64), lambda: original(unit_type, x, y, player=player)
                )
            return original(unit_type, x, y, player=player)

        return wrapped

    def _wrap_move_unit(self) -> Callable[..., Any]:
        original = self._originals["move_unit"]

        def wrapped(unit, to_x, to_y):
            if self._is_demonstrator_turn() and unit.player == self.demonstrator_player:
                return self._record_if_accepted(
                    np.array(
                        [1, 0, unit.x, unit.y, to_x, to_y],
                        dtype=np.int64,
                    ),
                    lambda: original(unit, to_x, to_y),
                )
            return original(unit, to_x, to_y)

        return wrapped

    def _wrap_attack(self) -> Callable[..., Any]:
        original = self._originals["attack"]

        def wrapped(attacker, target):
            if self._is_demonstrator_turn() and attacker.player == self.demonstrator_player:
                return self._record_if_accepted(
                    np.array(
                        [2, 0, attacker.x, attacker.y, target.x, target.y],
                        dtype=np.int64,
                    ),
                    lambda: original(attacker, target),
                )
            return original(attacker, target)

        return wrapped

    def _wrap_seize(self) -> Callable[..., Any]:
        original = self._originals["seize"]

        def wrapped(unit):
            if self._is_demonstrator_turn() and unit.player == self.demonstrator_player:
                return self._record_if_accepted(
                    np.array(
                        [3, 0, unit.x, unit.y, unit.x, unit.y],
                        dtype=np.int64,
                    ),
                    lambda: original(unit),
                )
            return original(unit)

        return wrapped

    def _wrap_heal_like(self, name: str, src_attr: str, action_type: int) -> Callable[..., Any]:
        original = self._originals[name]

        def wrapped(src, target):
            if self._is_demonstrator_turn() and getattr(src, "player", None) == self.demonstrator_player:
                return self._record_if_accepted(
                    np.array(
                        [action_type, 0, src.x, src.y, target.x, target.y],
                        dtype=np.int64,
                    ),
                    lambda: original(src, target),
                )
            return original(src, target)

        # ``src_attr`` accepted for API symmetry / documentation; not used
        # because both heal-like signatures are positional ``(src, target)``.
        del src_attr
        return wrapped

    def _wrap_end_turn(self) -> Callable[..., Any]:
        original = self._originals["end_turn"]

        def wrapped():
            if self._is_demonstrator_turn():
                return self._record_if_accepted(np.array([5, 0, 0, 0, 0, 0], dtype=np.int64), original)
            return original()

        return wrapped

    # -- install / uninstall ------------------------------------------------

    def install(self) -> None:
        if self._installed:
            return
        gs = self.game_state
        for name in self._INTERCEPT_METHODS:
            self._originals[name] = getattr(gs, name)

        # ``setattr`` instead of ``gs.foo = wrapped`` because the latter trips
        # mypy's ``method-assign`` rule. The runtime behaviour is identical:
        # both bind the wrapped closure on the instance, shadowing the class
        # method until ``uninstall`` restores the original.
        setattr(gs, "create_unit", self._wrap_create_unit())
        setattr(gs, "move_unit", self._wrap_move_unit())
        setattr(gs, "attack", self._wrap_attack())
        setattr(gs, "seize", self._wrap_seize())
        setattr(gs, "heal", self._wrap_heal_like("heal", "healer", action_type=4))
        setattr(gs, "cure", self._wrap_heal_like("cure", "curer", action_type=4))
        setattr(gs, "paralyze", self._wrap_heal_like("paralyze", "paralyzer", action_type=6))
        setattr(gs, "haste", self._wrap_heal_like("haste", "sorcerer", action_type=7))
        setattr(gs, "defence_buff", self._wrap_heal_like("defence_buff", "sorcerer", action_type=8))
        setattr(gs, "attack_buff", self._wrap_heal_like("attack_buff", "sorcerer", action_type=9))
        setattr(gs, "end_turn", self._wrap_end_turn())
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        for name, fn in self._originals.items():
            setattr(self.game_state, name, fn)
        self._originals.clear()
        self._installed = False


# ---------------------------------------------------------------------------
# Episode driver
# ---------------------------------------------------------------------------


def _records_since(game_state: GameState, start: int) -> list[list[tuple[str, Any]]]:
    """The actions the game recorded from index ``start`` on, without their wall-clock timestamps."""
    return [sorted((k, v) for k, v in record.items() if k != "timestamp") for record in game_state.action_history[start:]]


def _game_digest(game_state: GameState, demonstrator_player: int) -> str:
    """A digest of every action the game recorded, and of the seat it was recorded from."""
    digest = hashlib.sha1(f"seat={demonstrator_player}".encode(), usedforsecurity=False)
    for record in _records_since(game_state, 0):
        digest.update(repr(record).encode())
    return digest.hexdigest()


def _play_episode(
    demonstrator: str,
    opponent: str,
    map_file: str | None,
    enabled_units: list[str] | None,
    max_turns: int,
    fog_of_war: bool,
    seed: int | None,
    demonstrator_player: int,
    stochastic_tiebreak: bool = False,
    *,
    action_space_type: str = "flat_discrete",
    max_flat_actions: int = 512,
    flat_action_version: int = FLAT_ACTION_VERSION_LATEST,
    pad_to_size: tuple[int, int] | None = None,
    include_action_descriptors: bool = False,
    engine_overrides: dict[str, Any] | None = None,
    gold_scale: float = GOLD_SCALE,
    turn_scale: float = TURN_SCALE,
    unit_count_scale: float = UNIT_COUNT_SCALE,
    map_seed: int | None = None,
) -> tuple[list[Demonstration], EpisodeOutcome]:
    """Internal driver. Plays one game, returns demos plus end-state outcome.

    ``record_episode`` is the public façade that returns only the demos
    (kept stable for callers); ``collect_demonstrations`` uses this
    function directly so it can aggregate scenario-level outcome stats.
    """
    if demonstrator_player not in (1, 2):
        raise ValueError(f"demonstrator_player must be 1 or 2, got {demonstrator_player}")

    rng = random.Random(seed) if seed is not None else None
    # Dedicated rng for deterministic-bot tiebreaks. Derived from the
    # same seed via a fixed XOR offset so the run is reproducible, but
    # the stream is INDEPENDENT of ``rng`` -- toggling
    # ``stochastic_tiebreak`` on a given seed leaves the stochastic
    # bots' (random / balanced_random / mixed) action traces
    # byte-identical. Without this split, a deterministic-bot shuffle
    # consumes the shared rng and silently shifts RandomBot's next
    # .choice() draw, making the two modes incomparable on the same
    # seed. The 0xC0FFEEBAD constant is arbitrary; just needs to be
    # stable across runs.
    tiebreak_rng = random.Random(seed ^ 0xC0FFEEBAD) if (seed is not None and stochastic_tiebreak) else None
    units = enabled_units if enabled_units is not None else ALL_UNIT_TYPES.copy()
    game_state = new_game(
        GameSetup(
            # The map file, or the 20x20 map StrategyGameEnv generates for
            # map_seed without one.
            map_file=map_file or None,
            map_seed=map_seed,
            num_players=2,
            max_turns=max_turns,
            enabled_units=units,
            fog_of_war=fog_of_war,
            engine_overrides=engine_overrides,
            # The combat RNG (Rogue evade) gets its own stream from the episode
            # seed, like tiebreak_rng above, so a seeded dataset is reproducible
            # without shifting either bot stream (review core-10). None draws a
            # fresh seed per episode.
            seed=derive_seed(seed, "engine") if seed is not None else None,
        )
    )

    width = game_state.grid.width
    height = game_state.grid.height

    recorder = _ActionRecorder(
        game_state=game_state,
        demonstrator_player=demonstrator_player,
        width=width,
        height=height,
        enabled_units=units,
        fog_of_war=fog_of_war,
        action_space_type=action_space_type,
        max_flat_actions=max_flat_actions,
        flat_action_version=flat_action_version,
        pad_to_size=pad_to_size,
        include_action_descriptors=include_action_descriptors,
        gold_scale=gold_scale,
        turn_scale=turn_scale,
        unit_count_scale=unit_count_scale,
    )
    recorder.install()

    try:
        # Both factories share the per-episode rng for stochastic-bot
        # action draws (random / balanced_random / mixed). When
        # ``stochastic_tiebreak`` is True, _make_bot threads
        # ``tiebreak_rng`` into the deterministic bots so equal-scoring
        # decisions resolve randomly per episode -- the only way to get
        # distinct trajectories from a fully-deterministic matchup
        # (e.g. AdvancedBot vs AdvancedBot) on the same map. ``rng``
        # and ``tiebreak_rng`` are independent streams so toggling
        # ``stochastic_tiebreak`` on the same seed only affects the
        # deterministic-bot tiebreaks.
        demo_factory = _make_bot(
            demonstrator,
            rng=rng,
            stochastic_tiebreak=stochastic_tiebreak,
            tiebreak_rng=tiebreak_rng,
        )
        opp_factory = _make_bot(
            opponent,
            rng=rng,
            stochastic_tiebreak=stochastic_tiebreak,
            tiebreak_rng=tiebreak_rng,
        )

        opponent_player = 3 - demonstrator_player
        bots = {
            demonstrator_player: demo_factory(game_state, demonstrator_player),
            opponent_player: opp_factory(game_state, opponent_player),
        }

        # Hard cap on turns to prevent pathological infinite games when both
        # bots end every turn with no productive moves. ``max_turns`` already
        # ends the game inside GameState; the +50 buffer absorbs intra-turn
        # action loops.
        step_budget = max_turns * 4 + 50
        steps = 0
        while not game_state.game_over and steps < step_budget:
            if game_state.current_player == demonstrator_player:
                recorder.begin_turn()
            current_bot = bots[game_state.current_player]
            current_bot.take_turn()
            steps += 1
    finally:
        recorder.uninstall()

    # Distinguish action-loop timeouts (loop exited via step_budget,
    # game_state.game_over still False) from legitimate map-cap draws
    # (GameState.end_game ran with winner=None, end_reason='max_turns_draw'
    # or similar). Without this both look identical -- winner=None,
    # end_reason=None vs end_reason='max_turns_draw' -- and the scenario
    # stats' draws column lumps both together, hiding bot-stall
    # failures behind apparent map draws.
    end_reason = game_state.end_reason
    if not game_state.game_over and end_reason is None:
        end_reason = "step_budget_exhausted"

    outcome = EpisodeOutcome(
        demonstrator_player=demonstrator_player,
        winner=game_state.winner,
        end_reason=end_reason,
        n_turns=game_state.turn_number,
        n_demos=len(recorder.demos),
        game_digest=_game_digest(game_state, demonstrator_player),
        accepted=recorder.accepted,
        dropped=dict(recorder.dropped),
    )
    return recorder.demos, outcome


def record_episode(
    demonstrator: str = "medium",
    opponent: str = "medium",
    map_file: str | None = None,
    enabled_units: list[str] | None = None,
    max_turns: int = 200,
    fog_of_war: bool = False,
    seed: int | None = None,
    demonstrator_player: int = 1,
    stochastic_tiebreak: bool = False,
    *,
    action_space_type: str = "flat_discrete",
    max_flat_actions: int = 512,
    flat_action_version: int = FLAT_ACTION_VERSION_LATEST,
    pad_to_size: tuple[int, int] | None = None,
    include_action_descriptors: bool = False,
    engine_overrides: dict[str, Any] | None = None,
    gold_scale: float = GOLD_SCALE,
    turn_scale: float = TURN_SCALE,
    unit_count_scale: float = UNIT_COUNT_SCALE,
    map_seed: int | None = None,
) -> list[Demonstration]:
    """Play one bot-vs-bot game and return demos from ``demonstrator_player``.

    The demonstrator and opponent share the same ``GameState``. The
    demonstrator's mutator calls are intercepted and recorded; the
    opponent's calls flow through untouched.

    ``stochastic_tiebreak=True`` resolves equal-scoring bot decisions
    randomly per episode -- required to get distinct trajectories from
    N runs of a fully-deterministic matchup like
    ``demonstrator='advanced', opponent='advanced'`` (which otherwise
    produces N byte-identical games).

    Without a ``map_file`` the game is played on the random 20x20 map of
    ``map_seed`` (an unseeded one when that is ``None`` too).
    """
    demos, _ = _play_episode(
        demonstrator=demonstrator,
        opponent=opponent,
        map_file=map_file,
        enabled_units=enabled_units,
        max_turns=max_turns,
        fog_of_war=fog_of_war,
        seed=seed,
        demonstrator_player=demonstrator_player,
        stochastic_tiebreak=stochastic_tiebreak,
        action_space_type=action_space_type,
        max_flat_actions=max_flat_actions,
        flat_action_version=flat_action_version,
        pad_to_size=pad_to_size,
        include_action_descriptors=include_action_descriptors,
        engine_overrides=engine_overrides,
        gold_scale=gold_scale,
        turn_scale=turn_scale,
        unit_count_scale=unit_count_scale,
        map_seed=map_seed,
    )
    return demos


def _resolve_demonstrator_seat(demonstrator_player: int | str, ep: int) -> int:
    """Resolve ``demonstrator_player`` (``1``, ``2``, or ``'both'``) for episode ``ep``."""
    if isinstance(demonstrator_player, str):
        if demonstrator_player.strip().lower() == "both":
            return 1 if ep % 2 == 0 else 2
        raise ValueError(f"demonstrator_player must be 1, 2, or 'both', got {demonstrator_player!r}")
    if isinstance(demonstrator_player, bool) or demonstrator_player not in (1, 2):
        raise ValueError(f"demonstrator_player must be 1, 2, or 'both', got {demonstrator_player!r}")
    return int(demonstrator_player)


def collect_demonstrations(
    n_episodes: int = 50,
    demonstrator: str = "medium",
    opponent: str = "medium",
    map_file: str | None = None,
    enabled_units: list[str] | None = None,
    max_turns: int = 200,
    fog_of_war: bool = False,
    seed: int | None = None,
    demonstrator_player: int | str = 1,
    progress: bool = False,
    scenario_name: str | None = None,
    stochastic_tiebreak: bool = False,
    *,
    action_space_type: str = "flat_discrete",
    max_flat_actions: int = 512,
    flat_action_version: int = FLAT_ACTION_VERSION_LATEST,
    pad_to_size: tuple[int, int] | None = None,
    include_action_descriptors: bool = False,
    engine_overrides: dict[str, Any] | None = None,
    gold_scale: float = GOLD_SCALE,
    turn_scale: float = TURN_SCALE,
    unit_count_scale: float = UNIT_COUNT_SCALE,
    map_seed: int | None = None,
) -> DemonstrationDataset:
    """Collect demonstrations from ``n_episodes`` bot-vs-bot games.

    The returned dataset's ``scenario_stats`` is populated with a single
    :class:`ScenarioStats` summarising demonstrator W/L/D, average turn
    count, and end-reason histogram across the ``n_episodes`` games --
    surfaces demonstrator quality so callers can sanity-check BC label
    quality before training. It also counts the unique games (a WARNING is
    logged when episodes repeat one another) and the demonstrator actions
    that could not be recorded (a WARNING when the engine carried them out).
    Every row keeps its episode and seat (``episode_ids`` / ``seats``).

    Without a ``map_file`` all episodes are played on one random 20x20 map,
    as ``StrategyGameEnv`` plays all its episodes on the one map it
    generates: the map of ``map_seed``, which defaults to ``seed``. Give the
    env the same ``map_seed`` to train on that map.

    Pass ``demonstrator_player="both"`` to alternate seat 1 and seat 2 across
    episodes so BC covers both first-mover and second-mover perspectives.

    When ``stochastic_tiebreak=True``, deterministic bots receive the
    per-episode rng so equal-scoring decisions resolve randomly. Each
    episode gets a different ``seed + ep`` rng, so N episodes produce
    N distinct trajectories instead of N copies of the same game.
    """
    # Validate demonstrator_player eagerly before simulating anything.
    _resolve_demonstrator_seat(demonstrator_player, 0)

    if map_file is None and map_seed is None:
        # One map for the whole collection, also when nothing is seeded.
        map_seed = seed if seed is not None else random.SystemRandom().randrange(2**31)

    all_demos: list[Demonstration] = []
    row_episodes: list[int] = []
    row_seats: list[int] = []
    stats = ScenarioStats(
        name=scenario_name or f"{demonstrator}_vs_{opponent}",
        demonstrator=demonstrator,
        opponent=opponent,
        map_file=map_file,
        n_episodes=n_episodes,
    )

    for ep in range(n_episodes):
        ep_seed = None if seed is None else seed + ep
        seat = _resolve_demonstrator_seat(demonstrator_player, ep)
        ep_demos, outcome = _play_episode(
            demonstrator=demonstrator,
            opponent=opponent,
            map_file=map_file,
            enabled_units=enabled_units,
            max_turns=max_turns,
            fog_of_war=fog_of_war,
            seed=ep_seed,
            demonstrator_player=seat,
            stochastic_tiebreak=stochastic_tiebreak,
            action_space_type=action_space_type,
            max_flat_actions=max_flat_actions,
            flat_action_version=flat_action_version,
            pad_to_size=pad_to_size,
            include_action_descriptors=include_action_descriptors,
            engine_overrides=engine_overrides,
            gold_scale=gold_scale,
            turn_scale=turn_scale,
            unit_count_scale=unit_count_scale,
            map_seed=map_seed,
        )
        all_demos.extend(ep_demos)
        row_episodes.extend([ep] * len(ep_demos))
        row_seats.extend([seat] * len(ep_demos))
        stats.record(outcome)
        if progress:
            logger.info(
                "imitation episode %d/%d collected %d demos (total %d) winner=%s turns=%d",
                ep + 1,
                n_episodes,
                len(ep_demos),
                len(all_demos),
                outcome.winner if outcome.winner is not None else "draw",
                outcome.n_turns,
            )

    if not all_demos:
        raise RuntimeError(
            "No demonstrations collected. The demonstrator bot did not produce "
            "any recordable actions — check bot/opponent compatibility with the map."
        )

    if n_episodes > 1 and stats.unique_games < stats.total_games:
        logger.warning(
            "scenario %s: %d episodes gave %d unique game(s); the others repeat one move for move and add only "
            "duplicate rows%s",
            stats.name,
            stats.total_games,
            stats.unique_games,
            "" if stochastic_tiebreak else " (deterministic bots need stochastic_tiebreak to play different games)",
        )
    lost = stats.dropped_accepted
    if lost:
        # More than 1% is a recorder problem worth a look; less is the odd
        # action a truncated flat table has no room for.
        logger.log(
            logging.WARNING if lost > 0.01 * stats.accepted_actions else logging.INFO,
            "scenario %s: %d of %d actions the engine carried out are not in the dataset: %s",
            stats.name,
            lost,
            stats.accepted_actions,
            {reason: n for reason, n in sorted(stats.dropped.items()) if reason != DROP_ENGINE_REFUSED},
        )

    dataset = DemonstrationDataset.from_list(all_demos)
    dataset.scenario_stats = [stats]
    dataset.episode_ids = np.asarray(row_episodes, dtype=np.int32)
    dataset.seats = np.asarray(row_seats, dtype=np.int8)
    dataset.scenario_ids = np.zeros(len(all_demos), dtype=np.int32)
    return dataset


# ---------------------------------------------------------------------------
# Multi-scenario collection
# ---------------------------------------------------------------------------


@dataclass
class DemonstrationScenario:
    """One scenario in a curated mix of demonstration sources.

    A scenario bundles a (map, unit roster, demonstrator, opponent) so that
    each entry produces demonstrations targeted at a specific behaviour. For
    example, a scenario that enables only ``["W", "S"]`` (Warrior + Sorcerer)
    forces the demonstrator down decision branches that exercise the
    Sorcerer's buff abilities — yielding far more attack_buff / haste demos
    per episode than running ``MediumBot`` on a random map with all 8 units.

    Attributes:
        map_file: Path to map CSV (``None`` -> the random 20x20 map of the
            collection's ``map_seed``, as ``StrategyGameEnv`` generates it).
        enabled_units: Subset of unit codes to enable for this scenario. The
            scripted bots only spawn / consider units in this list. It has
            to agree with the env the policy is trained in: the same roster
            for ``flat_discrete`` (the label is an index into the table of
            legal actions, which the purchasable units shift), a subset of it
            for ``multi_discrete``. ``make_warm_started_model`` refuses
            anything else; leave it out of a scenario file to take the
            curriculum's roster (``build_bc_warmstart_for_config``).
        demonstrator: Name of the scripted bot to record, as ``bot_registry``
            lists it (``simple|medium|advanced|master``, or the public
            ``difficulty_*`` ones; ``difficulty_master`` is the strongest).
        opponent: Name of the scripted bot on the other side (any of the
            above, ``random``, ``balanced_random`` or ``noop``).
        n_episodes: Episodes to play for this scenario.
        max_turns: Per-episode turn cap.
        fog_of_war: Whether to enable FOW for this scenario.
        demonstrator_player: ``1``, ``2``, or ``"both"`` (alternates seats:
            even episodes from seat 1, odd ones from seat 2). A scenario file
            that leaves it out takes the seats the curriculum trains
            (``build_bc_warmstart_for_config``); built directly, the default
            is seat 1.
        weight: Optional sampling weight applied at concat time. Values >1
            duplicate demos from this scenario; <1 subsamples. Use sparingly
            — duplication grows memory linearly.
        stochastic_tiebreak: When True, the deterministic bots
            (simple/medium/advanced/master) receive a per-episode rng
            that shuffles equal-scoring decisions before they sort.
            Required for any scenario whose demonstrator AND opponent
            are both deterministic -- without it, every episode plays
            the byte-identical same game and N episodes give 1 unique
            trajectory. Default ``False`` preserves backward
            compatibility (existing tests / tournaments unchanged).
    """

    map_file: str | None = None
    enabled_units: list[str] | None = None
    demonstrator: str = "medium"
    opponent: str = "medium"
    n_episodes: int = 10
    max_turns: int = 200
    fog_of_war: bool = False
    demonstrator_player: int | str = 1
    weight: float = 1.0
    name: str | None = None  # Free-form label used in logs only
    stochastic_tiebreak: bool = False


def _grid_dims_from_map(map_file: str | None, map_seed: int | None = None) -> tuple[int, int]:
    """Return (width, height) for a map source matching the env's logic."""
    # GameState wraps map_data into a TileGrid; the env exposes
    # game_state.grid.{width,height} as the source of truth. Build a
    # disposable game_state to match exactly.
    gs = new_game(GameSetup(map_file=map_file or None, map_seed=map_seed, num_players=2))
    return gs.grid.width, gs.grid.height


def _dataset_action_types(dataset: DemonstrationDataset) -> np.ndarray:
    """Return 1D int64 action_type vector for both multi_discrete and flat_discrete datasets."""
    if dataset.action_types is not None:
        return dataset.action_types
    if dataset.actions.ndim == 2:
        return dataset.actions[:, 0]
    raise ValueError("flat_discrete DemonstrationDataset is missing action_types metadata")


# The per-row arrays a dataset may carry beside ``obs``, ``actions`` and
# ``masks_concat``. ``_take`` and ``_concat_datasets`` go through this list,
# so a new one cannot be dropped by one of the places that rebuild a dataset.
_OPTIONAL_ROW_ARRAYS = ("action_types", "episode_ids", "seats", "scenario_ids", "flat_action_types")


def _take(dataset: DemonstrationDataset, idx: np.ndarray) -> DemonstrationDataset:
    """The rows ``idx`` of ``dataset`` as a new dataset, with every per-row array.

    ``scenario_stats`` describes the games the scenarios played, whichever
    rows are kept, and is carried through in a new list.
    """
    changes: dict[str, Any] = {
        "obs": {k: v[idx] for k, v in dataset.obs.items()},
        "actions": dataset.actions[idx],
        "masks_concat": dataset.masks_concat[idx],
        "scenario_stats": list(dataset.scenario_stats),
    }
    for name in _OPTIONAL_ROW_ARRAYS:
        rows = getattr(dataset, name)
        changes[name] = None if rows is None else rows[idx]
    return dataclasses.replace(dataset, **changes)


def _resample_dataset(
    dataset: DemonstrationDataset,
    weight: float,
    rng: np.random.Generator,
) -> DemonstrationDataset:
    """Up- or down-sample a dataset to ``round(weight * len(dataset))`` rows."""
    n = len(dataset)
    target = max(1, int(round(weight * n)))
    if target == n:
        # A fresh DemonstrationDataset rather than an alias of the input, as
        # on the paths below. The numpy arrays are shared (nothing is
        # copied), but ``obs`` and ``scenario_stats`` are new containers, so
        # a caller that changes the result's does not change the original's.
        return dataclasses.replace(dataset, obs=dict(dataset.obs), scenario_stats=list(dataset.scenario_stats))
    if target < n:
        idx = rng.choice(n, size=target, replace=False)
    else:
        # Keep all originals, then upsample the remainder with replacement.
        extra = rng.choice(n, size=target - n, replace=True)
        idx = np.concatenate([np.arange(n), extra])
    return _take(dataset, idx)


def split_by_episode(
    dataset: DemonstrationDataset,
    val_fraction: float = 0.1,
    seed: int = 0,
) -> tuple[DemonstrationDataset, DemonstrationDataset | None]:
    """Hold whole episodes out of ``dataset`` for validation: ``(train, heldout)``.

    A split by row would put neighbouring states of one game on both sides.
    Episodes are drawn per (scenario, seat), so every scenario and both
    seats are measured: ``round(val_fraction * n)`` of a group's ``n``
    episodes, at least one and never all of them; a group with a single
    episode stays in the training set. Split before any resampling
    (``DemonstrationScenario.weight``), which duplicates rows.

    ``heldout`` is ``None`` when nothing is held out (``val_fraction`` 0,
    or no group has two episodes). Its ``scenario_stats`` is empty: the
    statistics describe the games, and stay with the training set.

    Raises:
        ValueError: ``val_fraction`` is outside ``[0, 1)``, or the dataset
            has no ``episode_ids`` (it was built by
            ``DemonstrationDataset.from_list`` alone).
    """
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction!r}")
    if val_fraction == 0.0:
        return dataset, None
    if dataset.episode_ids is None:
        raise ValueError(
            "split_by_episode needs a dataset that records the episode of every row (collect_demonstrations and "
            "collect_demonstrations_multi do; DemonstrationDataset.from_list alone does not)"
        )
    episodes = dataset.episode_ids
    zeros = np.zeros(len(dataset), dtype=np.int32)
    scenario_of = dataset.scenario_ids if dataset.scenario_ids is not None else zeros
    seat_of = dataset.seats if dataset.seats is not None else zeros
    unique_episodes, first_row = np.unique(episodes, return_index=True)
    groups: dict[tuple[int, int], list[int]] = {}
    for episode, row in zip(unique_episodes.tolist(), first_row.tolist()):
        groups.setdefault((int(scenario_of[row]), int(seat_of[row])), []).append(episode)

    rng = np.random.default_rng(seed)
    held: list[int] = []
    for key in sorted(groups):
        members = groups[key]
        if len(members) < 2:
            continue
        n_held = min(len(members) - 1, max(1, int(round(val_fraction * len(members)))))
        held.extend(rng.choice(members, size=n_held, replace=False).tolist())
    if not held:
        return dataset, None
    in_heldout = np.isin(episodes, held)
    heldout = _take(dataset, np.flatnonzero(in_heldout))
    heldout.scenario_stats = []
    heldout.heldout = None
    return _take(dataset, np.flatnonzero(~in_heldout)), heldout


def _concat_datasets(parts: list[DemonstrationDataset]) -> DemonstrationDataset:
    """Concatenate datasets that share the same dim_sizes and obs key set."""
    if not parts:
        raise ValueError("No datasets to concatenate")
    if len(parts) == 1:
        return parts[0]

    ref = parts[0]
    for i, p in enumerate(parts[1:], start=1):
        if p.action_space_type != ref.action_space_type:
            raise ValueError(f"Scenario {i} has action_space_type={p.action_space_type!r} vs {ref.action_space_type!r}.")
        if p.dim_sizes != ref.dim_sizes:
            raise ValueError(
                f"Scenario {i} has incompatible mask dim_sizes {p.dim_sizes} "
                f"vs {ref.dim_sizes}. All scenarios must share grid size and "
                f"action-space layout."
            )
        if set(p.obs.keys()) != set(ref.obs.keys()):
            raise ValueError(
                f"Scenario {i} obs keys {sorted(p.obs.keys())} disagree with "
                f"{sorted(ref.obs.keys())} (likely a fog_of_war mismatch)."
            )
        for k in ref.obs:
            if p.obs[k].shape[1:] != ref.obs[k].shape[1:]:
                raise ValueError(f"Scenario {i} obs[{k!r}] shape {p.obs[k].shape} incompatible with {ref.obs[k].shape}.")

    obs = {k: np.concatenate([p.obs[k] for p in parts], axis=0) for k in ref.obs}
    actions = np.concatenate([p.actions for p in parts], axis=0)
    masks_concat = np.concatenate([p.masks_concat for p in parts], axis=0)
    # A per-row array survives only when every part has it.
    optional: dict[str, Any] = {
        name: (
            np.concatenate([getattr(p, name) for p in parts], axis=0)
            if all(getattr(p, name) is not None for p in parts)
            else None
        )
        for name in _OPTIONAL_ROW_ARRAYS
    }
    if optional["action_types"] is None and any(p.action_types is not None for p in parts):
        optional["action_types"] = np.concatenate([_dataset_action_types(p) for p in parts], axis=0)
    merged_stats: list[ScenarioStats] = []
    for p in parts:
        merged_stats.extend(p.scenario_stats)
    return DemonstrationDataset(
        obs=obs,
        actions=actions,
        masks_concat=masks_concat,
        dim_sizes=ref.dim_sizes,
        scenario_stats=merged_stats,
        action_space_type=ref.action_space_type,
        **optional,
    )


def _scenario_grid(
    scenarios: list[DemonstrationScenario],
    *,
    action_space_type: str,
    pad_to_size: tuple[int, int] | None,
    map_seed: int | None,
) -> tuple[int, int]:
    """``(height, width)`` of the observations ``scenarios`` yield, from their maps alone (no episode is played).

    ``ValueError`` for maps that do not share one grid (``multi_discrete``,
    or flat without padding) or that exceed ``pad_to_size``.
    """
    if action_space_type == "flat_discrete" and pad_to_size is not None:
        pad_h, pad_w = int(pad_to_size[0]), int(pad_to_size[1])
        for i, sc in enumerate(scenarios):
            w, h = _grid_dims_from_map(sc.map_file, map_seed)
            if h > pad_h or w > pad_w:
                raise ValueError(
                    f"Scenario {i} ({sc.name or sc.map_file or '<random>'}) has "
                    f"grid ({h}, {w}) exceeding pad_to_size=({pad_h}, {pad_w})."
                )
        return (pad_h, pad_w)
    ref_dims = _grid_dims_from_map(scenarios[0].map_file, map_seed)
    for i, sc in enumerate(scenarios[1:], start=1):
        dims = _grid_dims_from_map(sc.map_file, map_seed)
        if dims != ref_dims:
            raise ValueError(
                f"Scenario {i} ({sc.name or sc.map_file or '<random>'}) has "
                f"grid {dims} but scenario 0 has {ref_dims}. All scenarios "
                f"must share the same map dimensions."
            )
    return (ref_dims[1], ref_dims[0])


def _check_demo_grid(demo_grid: tuple[int, int], expected_grid: tuple[int, int] | None) -> None:
    """Refuse demonstrations whose ``(height, width)`` grid is not the one the policy is built for."""
    if expected_grid is not None and demo_grid != (int(expected_grid[0]), int(expected_grid[1])):
        raise ValueError(
            f"The scenarios yield {demo_grid[0]}x{demo_grid[1]} observations (height x width), but the policy is built "
            f"for a {expected_grid[0]}x{expected_grid[1]} grid. Use scenarios recorded on maps of the env's size, or a "
            "flat_discrete env whose pad_to_size covers them."
        )


def collect_demonstrations_multi(
    scenarios: list[DemonstrationScenario],
    seed: int = 0,
    progress: bool = False,
    shuffle: bool = True,
    *,
    action_space_type: str = "flat_discrete",
    max_flat_actions: int = 512,
    flat_action_version: int = FLAT_ACTION_VERSION_LATEST,
    pad_to_size: tuple[int, int] | None = None,
    include_action_descriptors: bool = False,
    fog_of_war: bool | None = None,
    engine_overrides: dict[str, Any] | None = None,
    gold_scale: float = GOLD_SCALE,
    turn_scale: float = TURN_SCALE,
    unit_count_scale: float = UNIT_COUNT_SCALE,
    expected_grid: tuple[int, int] | None = None,
    val_fraction: float = 0.0,
    map_seed: int | None = None,
) -> DemonstrationDataset:
    """Round-robin collect demonstrations across multiple scenarios.

    Each scenario contributes ``n_episodes`` games; recorded demos are
    concatenated into a single dataset. In ``multi_discrete`` mode all
    scenarios must share the same grid size; in ``flat_discrete`` mode with
    ``pad_to_size`` set, scenarios may mix map sizes up to ``pad_to_size``.
    Every row keeps its episode, seat and scenario index.

    Args:
        scenarios: Ordered list of scenarios. Order does not affect the
            final dataset when ``shuffle=True``.
        seed: Global RNG seed; per-scenario seeds derive from this.
        progress: If True, log per-scenario yields.
        shuffle: Shuffle the concatenated dataset so mini-batches mix
            scenarios (matters for BC — without shuffling, the optimizer
            sees all of scenario 1, then all of scenario 2, etc.).
        action_space_type: ``"flat_discrete"`` (default, as ``StrategyGameEnv``'s) or ``"multi_discrete"``.
        max_flat_actions: Action table cap for ``flat_discrete``.
        flat_action_version: Flat table encoding version for ``flat_discrete``.
        pad_to_size: Optional ``(pad_h, pad_w)`` spatial padding target.
        include_action_descriptors: Include ``obs["action_descriptors"]`` for
            :class:`~reinforcetactics.rl.pointer_policy.SpatialPointerPolicy`.
        fog_of_war: Optional override applied to every scenario when not ``None``.
        engine_overrides: Optional sparse engine-constant overlay.
        gold_scale / turn_scale / unit_count_scale: Observation tanh divisors.
        expected_grid: ``(height, width)`` of the observations the policy
            being cloned into accepts. When given, scenarios that would
            yield another grid are rejected before any episode is played.
        val_fraction: Fraction of every scenario's episodes to hold out
            (:func:`split_by_episode`, before the scenario's ``weight`` is
            applied). The held-out rows are the result's ``heldout``.
        map_seed: Seed of the random map of scenarios without a
            ``map_file`` (one map for all of them). Defaults to ``seed``.

    Returns:
        A single ``DemonstrationDataset`` ready to pass to ``behavior_clone``.
    """
    if not scenarios:
        raise ValueError("scenarios must contain at least one entry")
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction!r}")
    if map_seed is None:
        map_seed = seed

    # Pre-validate grid dimensions so users see the failure before any
    # episodes are simulated (collecting demos is the slow part).
    _check_demo_grid(
        _scenario_grid(scenarios, action_space_type=action_space_type, pad_to_size=pad_to_size, map_seed=map_seed),
        expected_grid,
    )

    rng = np.random.default_rng(seed)
    parts: list[DemonstrationDataset] = []
    heldout_parts: list[DemonstrationDataset] = []
    episode_offset = 0
    for i, sc in enumerate(scenarios):
        scenario_seed = seed + 10_000 * (i + 1)
        if progress:
            logger.info(
                "scenario %d/%d %s: %s vs %s, %d episodes, units=%s",
                i + 1,
                len(scenarios),
                sc.name or sc.map_file or "<random map>",
                sc.demonstrator,
                sc.opponent,
                sc.n_episodes,
                sc.enabled_units or "all",
            )
        ds = collect_demonstrations(
            n_episodes=sc.n_episodes,
            demonstrator=sc.demonstrator,
            opponent=sc.opponent,
            map_file=sc.map_file,
            enabled_units=sc.enabled_units,
            max_turns=sc.max_turns,
            fog_of_war=sc.fog_of_war if fog_of_war is None else bool(fog_of_war),
            seed=scenario_seed,
            demonstrator_player=sc.demonstrator_player,
            progress=False,
            scenario_name=sc.name or sc.map_file or f"scenario_{i}",
            stochastic_tiebreak=sc.stochastic_tiebreak,
            action_space_type=action_space_type,
            max_flat_actions=max_flat_actions,
            flat_action_version=flat_action_version,
            pad_to_size=pad_to_size,
            include_action_descriptors=include_action_descriptors,
            engine_overrides=engine_overrides,
            gold_scale=gold_scale,
            turn_scale=turn_scale,
            unit_count_scale=unit_count_scale,
            map_seed=map_seed,
        )
        # Episode ids unique across scenarios, and the scenario of each row.
        assert ds.episode_ids is not None and ds.scenario_ids is not None
        ds.episode_ids += episode_offset
        ds.scenario_ids[:] = i
        episode_offset += sc.n_episodes
        # Hold episodes out before the weight duplicates (or thins) rows.
        ds, held = split_by_episode(ds, val_fraction, seed=scenario_seed)
        if held is not None:
            heldout_parts.append(held)
        if sc.weight != 1.0:
            ds = _resample_dataset(ds, sc.weight, rng)
        if progress:
            s = ds.scenario_stats[0] if ds.scenario_stats else None
            at_hist = np.bincount(_dataset_action_types(ds), minlength=NUM_ACTION_TYPES).tolist()
            if s is not None:
                logger.info(
                    "  -> %d demos (+%d held out) | %d unique of %d games, by seat %s | demonstrator W/L/D %d/%d/%d "
                    "(WR=%.1f%%) | avg_turns=%.1f | action_type histogram: %s",
                    len(ds),
                    len(held) if held is not None else 0,
                    s.unique_games,
                    s.total_games,
                    dict(sorted(s.seat_games.items())),
                    s.demo_wins,
                    s.demo_losses,
                    s.draws,
                    100.0 * s.demo_win_rate,
                    s.avg_turns,
                    at_hist,
                )
            else:
                logger.info(
                    "  -> %d demos (action_type histogram: %s)",
                    len(ds),
                    at_hist,
                )
        parts.append(ds)

    combined = _concat_datasets(parts)

    if shuffle:
        combined = _take(combined, rng.permutation(len(combined)))

    combined.heldout = _concat_datasets(heldout_parts) if heldout_parts else None
    return combined


def format_scenario_stats_table(stats: list[ScenarioStats]) -> str:
    """Render a per-scenario W/L/D + avg_turns table as plain text.

    Designed for direct ``print()`` in notebooks. Columns: scenario name,
    demonstrator vs opponent, games, unique games, demonstrator W/L/D,
    action-loop timeouts (T), win-rate %, average game length in turns,
    average demos collected per game, and the actions the engine carried
    out that could not be recorded (lost).

    ``uniq`` below ``games`` means episodes that replayed another one move
    for move (deterministic bots without ``stochastic_tiebreak``): they add
    duplicate rows, not data.

    The T (timeout) column distinguishes action-loop timeouts -- where
    the per-episode step budget was exhausted while both bots remained
    in-turn -- from genuine map-cap draws (counted in D). Without this
    split, bot-stall failures would silently inflate the draw count
    and look like a property of the scenario rather than a bug.
    """
    if not stats:
        return "(no scenario stats collected)"

    header = (
        f"{'scenario':<32s}  {'matchup':<28s}  {'games':>5s} {'uniq':>5s}  "
        f"{'W':>4s} {'L':>4s} {'D':>4s} {'T':>4s}  {'WR':>6s}  {'turns':>6s}  {'demos/g':>8s}  {'lost':>5s}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    tot_w = tot_l = tot_d = tot_t = tot_demos = tot_unique = tot_lost = 0
    tot_turns = 0
    for s in stats:
        matchup = f"{s.demonstrator} vs {s.opponent}"
        lines.append(
            f"{s.name:<32s}  {matchup:<28s}  {s.total_games:>5d} {s.unique_games:>5d}  "
            f"{s.demo_wins:>4d} {s.demo_losses:>4d} {s.draws:>4d} {s.step_budget_exhausted:>4d}  "
            f"{100.0 * s.demo_win_rate:>5.1f}%  {s.avg_turns:>6.1f}  "
            f"{s.avg_demos_per_game:>8.1f}  {s.dropped_accepted:>5d}"
        )
        tot_w += s.demo_wins
        tot_l += s.demo_losses
        tot_d += s.draws
        tot_t += s.step_budget_exhausted
        tot_demos += s.total_demos
        tot_turns += s.total_turns
        tot_unique += s.unique_games
        tot_lost += s.dropped_accepted
    tot_games = tot_w + tot_l + tot_d + tot_t
    tot_wr = (tot_w / tot_games) if tot_games else 0.0
    tot_avg_turns = (tot_turns / tot_games) if tot_games else 0.0
    tot_avg_demos = (tot_demos / tot_games) if tot_games else 0.0
    lines.append(sep)
    lines.append(
        f"{'TOTAL':<32s}  {'':<28s}  {tot_games:>5d} {tot_unique:>5d}  "
        f"{tot_w:>4d} {tot_l:>4d} {tot_d:>4d} {tot_t:>4d}  "
        f"{100.0 * tot_wr:>5.1f}%  {tot_avg_turns:>6.1f}  {tot_avg_demos:>8.1f}  {tot_lost:>5d}"
    )
    return "\n".join(lines)


def load_scenarios_from_yaml(path: str, *, defaults: dict[str, Any] | None = None) -> list[DemonstrationScenario]:
    """Parse a YAML file into a list of ``DemonstrationScenario``.

    Schema:
        scenarios:
          - name: <str>
            map_file: <path|null>
            enabled_units: [<unit codes>]
            demonstrator: <bot name>
            opponent: <bot name>
            n_episodes: <int>
            max_turns: <int>
            fog_of_war: <bool>
            demonstrator_player: <1|2|both>
            weight: <float>
            stochastic_tiebreak: <bool>

    Unknown keys raise ``ValueError`` so typos surface immediately, and so do
    values no episode can be played with (:func:`_check_scenario_values`):
    the file is read before the first episode, which is where they failed.

    Args:
        defaults: Values for the keys an entry leaves out, instead of the
            ``DemonstrationScenario`` defaults; a key the entry sets (also to
            ``null``) wins. ``build_bc_warmstart_for_config`` passes the
            curriculum's ``enabled_units`` and seats here, so a scenario
            file that names neither follows the config it is used with.
    """
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required to load scenario configs") from exc

    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: expected a mapping with a top-level 'scenarios' list, got a {type(cfg).__name__}")

    raw_list = cfg.get("scenarios", [])
    if not isinstance(raw_list, list) or not raw_list:
        raise ValueError(f"{path}: top-level 'scenarios' must be a non-empty list")

    valid_keys = {f for f in DemonstrationScenario.__dataclass_fields__}
    defaults = dict(defaults or {})
    if set(defaults) - valid_keys:
        raise ValueError(f"defaults has keys that are not scenario fields: {sorted(set(defaults) - valid_keys)}")
    scenarios: list[DemonstrationScenario] = []
    for i, entry in enumerate(raw_list):
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: scenarios[{i}] must be a mapping")
        unknown = set(entry) - valid_keys
        if unknown:
            raise ValueError(f"{path}: scenarios[{i}] has unknown keys: {sorted(unknown)}")
        scenario = DemonstrationScenario(**{**copy.deepcopy(defaults), **entry})
        _check_scenario_values(scenario, f"{path}: scenarios[{i}]" + (f" ({scenario.name!r})" if scenario.name else ""))
        scenarios.append(scenario)
    return scenarios


def _check_scenario_values(scenario: DemonstrationScenario, where: str) -> None:
    """Raise ``ValueError`` naming ``where`` and the field for a value no episode can be played with.

    A bot name the registry does not know failed in the scenario's first
    episode, after every earlier scenario had been played, and zero episodes
    only once all of them had (no demonstrations); a count that is not an
    integer failed inside the seat bookkeeping with a ``TypeError``. ``bool``
    is not taken for an integer here.
    """
    for key in ("demonstrator", "opponent"):
        name = getattr(scenario, key)
        # The registry's lookup _make_bot resolves the name with, when the episode starts.
        if not (isinstance(name, str) and is_scripted_name(name)):
            raise ValueError(f"{where}: {key} {name!r} is not a scripted bot (known: {', '.join(accepted_names())})")
    for key in ("n_episodes", "max_turns"):
        value = getattr(scenario, key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{where}: {key} must be a positive integer, got {value!r}")


# ---------------------------------------------------------------------------
# Behavior cloning
# ---------------------------------------------------------------------------


@dataclass
class BCStats:
    """Per-epoch BC training metrics.

    ``loss`` and the two accuracies are measured on the batches the epoch
    trained on (each right after its own gradient step). The ``val_*``
    fields are one pass over held-out episodes after the epoch, and are
    ``None`` / empty when ``behavior_clone`` was given no ``val_dataset``.
    ``accuracy_action_type`` is NaN for a flat_discrete dataset that records
    neither ``action_descriptors`` nor ``flat_action_types``: a flat index
    alone does not say which action type it is.
    """

    epoch: int
    loss: float
    accuracy_action_type: float
    accuracy_full: float
    # Held-out episodes: mean unweighted negative log-likelihood, greedy
    # accuracies, the share of end_turn demonstrations whose greedy
    # prediction is end_turn (recall) and of end_turn predictions whose
    # label is end_turn (precision), and how often end_turn is predicted
    # against how often it is the label. Recall alone is 1.0 for a policy
    # that always ends its turn.
    val_loss: float | None = None
    val_accuracy_action_type: float | None = None
    val_accuracy_full: float | None = None
    val_end_turn_recall: float | None = None
    val_end_turn_precision: float | None = None
    val_end_turn_predicted_share: float | None = None
    val_end_turn_label_share: float | None = None
    # The same metrics (plus ``n``, the row count) per demonstrator seat.
    val_by_seat: dict[int, dict[str, float]] = field(default_factory=dict)


def _predicted_action_types(pred: Any, obs_batch: dict[str, Any], flat_types: Any, is_flat: bool) -> Any:
    """The action type of each greedy prediction; ``None`` when a flat dataset cannot say."""
    if not is_flat:
        return pred[:, 0]
    import torch as th

    rows = th.arange(pred.shape[0], device=pred.device)
    if "action_descriptors" in obs_batch:
        return obs_batch["action_descriptors"][rows, pred, 0].long()
    if flat_types is not None:
        return flat_types[rows, pred].long()
    return None


def _mean(values: np.ndarray) -> float:
    return float(values.mean()) if values.size else float("nan")


def _fmt_metric(value: float | None) -> str:
    """``0.123``, or ``n/a`` for a metric that could not be measured."""
    return "n/a" if value is None or math.isnan(value) else f"{value:.3f}"


def evaluate_bc(policy: Any, dataset: DemonstrationDataset, batch_size: int = 1024) -> dict[str, Any]:
    """Loss and greedy accuracy of ``policy`` on ``dataset``, without training on it.

    Returns ``n``, ``loss`` (mean unweighted negative log-likelihood),
    ``accuracy_action_type``, ``accuracy_full``, ``end_turn_recall`` (of
    the end_turn labels, the share predicted end_turn),
    ``end_turn_precision`` (of the end_turn predictions, the share whose
    label is end_turn), ``end_turn_predicted_share`` and
    ``end_turn_label_share`` (of all rows; a clone that ends its turns
    too early predicts end_turn more often than its labels say), NaN where
    there is nothing to measure, and ``by_seat``: the same per
    demonstrator seat, for a dataset that records seats.
    """
    import torch as th

    n = len(dataset)
    is_flat = dataset.action_space_type == "flat_discrete" or dataset.actions.ndim == 1
    action_types = _dataset_action_types(dataset)
    nll = np.zeros(n, dtype=np.float64)
    full_ok = np.zeros(n, dtype=bool)
    type_ok = np.zeros(n, dtype=bool)
    type_known = True
    predicted_end = np.zeros(n, dtype=bool)

    was_training = bool(policy.training)
    policy.set_training_mode(False)
    try:
        with th.no_grad():
            for start in range(0, n, batch_size):
                rows = slice(start, min(start + batch_size, n))
                obs_batch = {k: th.as_tensor(v[rows], device=policy.device) for k, v in dataset.obs.items()}
                actions = th.as_tensor(dataset.actions[rows], device=policy.device).long()
                masks = th.as_tensor(dataset.masks_concat[rows], device=policy.device)
                dist = policy.get_distribution(obs_batch, action_masks=masks)
                nll[rows] = (-dist.log_prob(actions)).cpu().numpy()
                pred = dist.get_actions(deterministic=True).long()
                if is_flat:
                    pred = pred.reshape(-1)
                    full_ok[rows] = (pred == actions).cpu().numpy()
                else:
                    full_ok[rows] = (pred == actions).all(dim=1).cpu().numpy()
                flat_types = (
                    th.as_tensor(dataset.flat_action_types[rows], device=policy.device)
                    if is_flat and dataset.flat_action_types is not None
                    else None
                )
                pred_types = _predicted_action_types(pred, obs_batch, flat_types, is_flat)
                if pred_types is None:
                    type_known = False
                else:
                    pred_types_np = pred_types.cpu().numpy()
                    type_ok[rows] = pred_types_np == action_types[rows]
                    predicted_end[rows] = pred_types_np == END_TURN_ACTION_IDX
    finally:
        policy.set_training_mode(was_training)

    label_end = action_types == END_TURN_ACTION_IDX

    def summary(keep: np.ndarray) -> dict[str, float]:
        unknown = float("nan")
        return {
            "n": int(keep.sum()),
            "loss": _mean(nll[keep]),
            "accuracy_action_type": _mean(type_ok[keep]) if type_known else unknown,
            "accuracy_full": _mean(full_ok[keep]),
            "end_turn_recall": _mean(predicted_end[keep & label_end]) if type_known else unknown,
            "end_turn_precision": _mean(label_end[keep & predicted_end]) if type_known else unknown,
            "end_turn_predicted_share": _mean(predicted_end[keep]) if type_known else unknown,
            "end_turn_label_share": _mean(label_end[keep]),
        }

    result: dict[str, Any] = summary(np.ones(n, dtype=bool))
    result["by_seat"] = (
        {int(seat): summary(dataset.seats == seat) for seat in np.unique(dataset.seats)} if dataset.seats is not None else {}
    )
    return result


def _iter_minibatches(
    dataset: DemonstrationDataset,
    batch_size: int,
    rng: np.random.Generator,
) -> Any:
    n = len(dataset)
    indices = rng.permutation(n)
    for start in range(0, n, batch_size):
        yield indices[start : start + batch_size]


def behavior_clone(
    model: Any,
    dataset: DemonstrationDataset,
    n_epochs: int = 5,
    batch_size: int = 64,
    learning_rate: float = 3e-4,
    seed: int = 0,
    log_every: int = 1,
    end_turn_weight: float | None = None,
    val_dataset: DemonstrationDataset | None = None,
) -> list[BCStats]:
    """Behavior-clone ``model.policy`` on ``dataset`` via masked cross-entropy.

    Supports both ``MultiDiscrete`` and ``Discrete`` (``flat_discrete``)
    ``MaskableActorCriticPolicy`` models, including
    :class:`~reinforcetactics.rl.pointer_policy.SpatialPointerPolicy`.

    Only the policy (action) head and shared encoder are updated. The value
    head is left alone — PPO's first updates will fit it; pre-training a value
    function from demonstrations is a separate (and noisier) problem.

    Args:
        model: A constructed ``MaskablePPO`` (or ``TurnDiscountedMaskablePPO``)
            instance.
        dataset: Output of :func:`collect_demonstrations` or
            :func:`collect_demonstrations_multi`.
        n_epochs: Number of full passes over the dataset.
        batch_size: Mini-batch size for each gradient step.
        learning_rate: Adam learning rate for the BC phase.
        seed: RNG seed for batch shuffling.
        log_every: Emit a log message every N epochs.
        end_turn_weight: Per-sample loss weight applied to demonstrations
            whose action_type is ``end_turn`` (index 5). ``None`` (default)
            auto-computes ``n_non_end / n_end`` so the aggregate gradient
            contribution from end_turn samples matches that of all other
            classes combined -- corrects the ~10:1 demonstration imbalance
            that otherwise drives the policy into the never-end-turn
            attractor. Pass ``1.0`` to disable weighting. ``0.0`` would
            drop end_turn entirely (don't).
        val_dataset: Held-out demonstrations (``dataset.heldout`` of a
            collection made with ``val_fraction``, or
            :func:`split_by_episode`). Measured after every epoch with
            :func:`evaluate_bc` and never trained on; fills the ``val_*``
            fields of the stats, per seat too.

    Returns:
        Per-epoch ``BCStats`` list. The final entry is also useful as a
        cheap regression sanity check in tests.
    """
    import torch as th  # local import: torch is heavy and only needed here

    policy = model.policy
    device = policy.device

    # Filter parameters belonging to the policy / feature extractor only.
    # Critic modules are excluded from the BC optimizer to avoid biasing value
    # predictions toward demonstration states.
    bc_params = [
        p
        for n, p in policy.named_parameters()
        if not (
            n.startswith("value_net")
            or n.startswith("value_mlp")
            or n.startswith("mlp_extractor.value_net")
            or n.startswith("vf_features_extractor")
        )
    ]
    optimizer = th.optim.Adam(bc_params, lr=learning_rate)

    rng = np.random.default_rng(seed)
    n = len(dataset)
    if n == 0:
        raise ValueError("Empty demonstration dataset")

    is_flat = dataset.action_space_type == "flat_discrete" or dataset.actions.ndim == 1
    # Whether the action type of a predicted flat index can be read back.
    type_known = not is_flat or "action_descriptors" in dataset.obs or dataset.flat_action_types is not None

    # Auto-balance the end_turn class when no explicit weight was passed.
    # The ratio is computed once over the whole dataset (not per-batch) so
    # mini-batches that happen to contain zero end_turn samples don't
    # destabilise the gradient scale.
    action_types_np = _dataset_action_types(dataset)
    n_end = int((action_types_np == END_TURN_ACTION_IDX).sum())
    n_non_end = int(action_types_np.shape[0] - n_end)
    if end_turn_weight is None:
        resolved_end_turn_weight = float(n_non_end) / max(n_end, 1) if n_end > 0 else 1.0
    else:
        resolved_end_turn_weight = float(end_turn_weight)
    logger.info(
        "BC class balance: %d end_turn / %d non_end demos -> end_turn_weight=%.3f",
        n_end,
        n_non_end,
        resolved_end_turn_weight,
    )

    # Pre-convert obs to torch tensors per epoch's batches lazily.
    def _to_tensor(arr: np.ndarray) -> th.Tensor:
        return th.as_tensor(arr, device=device)

    policy.set_training_mode(True)
    stats: list[BCStats] = []
    for epoch in range(n_epochs):
        epoch_loss = 0.0
        epoch_correct_atype = 0
        epoch_correct_full = 0
        epoch_count = 0

        for batch_idx in _iter_minibatches(dataset, batch_size, rng):
            obs_batch = {k: _to_tensor(v[batch_idx]) for k, v in dataset.obs.items()}
            actions = _to_tensor(dataset.actions[batch_idx]).long()
            batch_atypes = _to_tensor(action_types_np[batch_idx]).long()
            masks = _to_tensor(dataset.masks_concat[batch_idx])

            dist = policy.get_distribution(obs_batch, action_masks=masks)
            log_prob = dist.log_prob(actions)
            # Weighted NLL: end_turn samples get ``resolved_end_turn_weight``,
            # everything else stays at 1.0. Normalised by batch size N (not
            # ``sum_w``) so each end_turn sample contributes exactly ``w``x
            # the gradient of a non-end_turn sample regardless of batch
            # composition.
            sample_w = th.ones_like(log_prob)
            sample_w = th.where(
                batch_atypes == END_TURN_ACTION_IDX,
                th.full_like(log_prob, resolved_end_turn_weight),
                sample_w,
            )
            loss = -(log_prob * sample_w).mean()

            optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(bc_params, max_norm=0.5)
            optimizer.step()

            with th.no_grad():
                # Greedy decode under masking for accuracy diagnostics.
                policy.set_training_mode(False)
                eval_dist = policy.get_distribution(obs_batch, action_masks=masks)
                pred_t = eval_dist.get_actions(deterministic=True).long()
                policy.set_training_mode(True)

                if is_flat:
                    pred_t = pred_t.reshape(-1)
                    epoch_correct_full += int((pred_t == actions).sum().item())
                else:
                    epoch_correct_full += int((pred_t == actions).all(dim=1).sum().item())
                # The type of the predicted action: column 0 of a
                # multi_discrete action, the table entry's type for a flat
                # index. (An index that merely differs from the label can
                # still be the right type, so exact match is not this.)
                flat_types = (
                    _to_tensor(dataset.flat_action_types[batch_idx])
                    if is_flat and dataset.flat_action_types is not None
                    else None
                )
                pred_atypes = _predicted_action_types(pred_t, obs_batch, flat_types, is_flat)
                if pred_atypes is not None:
                    epoch_correct_atype += int((pred_atypes == batch_atypes).sum().item())
                epoch_count += int(actions.shape[0])
                epoch_loss += float(loss.item()) * int(actions.shape[0])

        stat = BCStats(
            epoch=epoch + 1,
            loss=epoch_loss / max(epoch_count, 1),
            accuracy_action_type=epoch_correct_atype / max(epoch_count, 1) if type_known else float("nan"),
            accuracy_full=epoch_correct_full / max(epoch_count, 1),
        )
        val_note = ""
        if val_dataset is not None and len(val_dataset):
            val = evaluate_bc(policy, val_dataset)
            stat.val_loss = val["loss"]
            stat.val_accuracy_action_type = val["accuracy_action_type"]
            stat.val_accuracy_full = val["accuracy_full"]
            stat.val_end_turn_recall = val["end_turn_recall"]
            stat.val_end_turn_precision = val["end_turn_precision"]
            stat.val_end_turn_predicted_share = val["end_turn_predicted_share"]
            stat.val_end_turn_label_share = val["end_turn_label_share"]
            stat.val_by_seat = val["by_seat"]
            val_note = (
                f"  | held out (n={val['n']}): loss={val['loss']:.4f}  "
                f"action_type_acc={_fmt_metric(val['accuracy_action_type'])}  full_acc={val['accuracy_full']:.3f}  "
                f"end_turn_recall={_fmt_metric(val['end_turn_recall'])}  "
                f"end_turn_precision={_fmt_metric(val['end_turn_precision'])}  "
                f"end_turn_share={_fmt_metric(val['end_turn_predicted_share'])} "
                f"(labels {_fmt_metric(val['end_turn_label_share'])})"
            )
            for seat, by_seat in sorted(val["by_seat"].items()):
                # That seat's rows: action_type_acc/full_acc, end_turn recall/precision, predicted/label end_turn share
                val_note += (
                    f"  seat {seat}: acc={_fmt_metric(by_seat['accuracy_action_type'])}/{by_seat['accuracy_full']:.3f} "
                    f"end_turn R/P={_fmt_metric(by_seat['end_turn_recall'])}/"
                    f"{_fmt_metric(by_seat['end_turn_precision'])} "
                    f"share={_fmt_metric(by_seat['end_turn_predicted_share'])}/"
                    f"{_fmt_metric(by_seat['end_turn_label_share'])}"
                )
        stats.append(stat)
        if (epoch + 1) % log_every == 0:
            logger.info(
                "BC epoch %d/%d  loss=%.4f  action_type_acc=%s  full_acc=%.3f  (n=%d)%s",
                stat.epoch,
                n_epochs,
                stat.loss,
                _fmt_metric(stat.accuracy_action_type),
                stat.accuracy_full,
                epoch_count,
                val_note,
            )

    policy.set_training_mode(False)
    return stats


# ---------------------------------------------------------------------------
# One-shot convenience entry
# ---------------------------------------------------------------------------


def _observation_grid(env: Any) -> tuple[int, int] | None:
    """``(height, width)`` of ``env``'s ``grid`` observation, or ``None`` for an env without one."""
    spaces = getattr(getattr(env, "observation_space", None), "spaces", None)
    grid = spaces.get("grid") if spaces else None
    if grid is None:
        return None
    return int(grid.shape[0]), int(grid.shape[1])


def _demonstrator_seats(demonstrator_player: int | str) -> set[int]:
    """The seats a ``demonstrator_player`` setting records from."""
    if isinstance(demonstrator_player, str):
        _resolve_demonstrator_seat(demonstrator_player, 0)
        return {1, 2}
    return {_resolve_demonstrator_seat(demonstrator_player, 0)}


def _demonstrator_player_for(agent_seat: int | str) -> int | str:
    """The ``demonstrator_player`` that covers what ``agent_seat`` trains: ``"both"`` for ``"random"``."""
    return "both" if agent_seat == "random" else int(agent_seat)


def _reconcile_roster(
    label: str,
    enabled_units: list[str] | None,
    env_units: list[str],
    action_space_type: str,
) -> list[str]:
    """The roster to record ``label`` with, or a ``ValueError`` when its labels would not be the training env's.

    flat_discrete: the label is an index into the table of legal actions.
    The table lists the purchases first, so with a different roster the same
    index is a different action in the training env (measured: 18% of the
    labels, 71% of the end_turn ones, for a 5-unit scenario under an 8-unit
    curriculum). The observation does not show the roster, so nothing
    downstream can notice. The rosters must be equal.

    multi_discrete: the label names the action itself. A scenario may use a
    subset of the env's units (to make the demonstrator use particular
    abilities); a unit the env does not have would be a label its mask
    forbids.
    """
    units = list(enabled_units) if enabled_units is not None else ALL_UNIT_TYPES.copy()
    if set(units) == set(env_units):
        return list(env_units)
    if action_space_type == "flat_discrete":
        raise ValueError(
            f"Scenario {label} enables units {units}, but the env the policy is trained in enables {list(env_units)}. "
            "A flat_discrete label is an index into the table of legal actions, which depends on the purchasable "
            "units: the recorded indices would name other actions in training. Remove enabled_units from the scenario "
            "(build_bc_warmstart_for_config then uses the curriculum's roster) or make the two equal."
        )
    extra = [u for u in units if u not in set(env_units)]
    if extra:
        raise ValueError(
            f"Scenario {label} enables units {extra} that the env the policy is trained in ({list(env_units)}) does "
            "not: purchases of them would be labels the env's action mask forbids. Remove them from the scenario."
        )
    logger.info("Scenario %s uses the roster %s, a subset of the env's %s", label, units, list(env_units))
    return units


def _reconcile_scenarios_with_env(
    scenarios: list[DemonstrationScenario],
    *,
    env_units: list[str],
    env_seat: int | str,
    env_fog: bool,
    action_space_type: str,
) -> list[DemonstrationScenario]:
    """Check ``scenarios`` against the env the policy is trained in; returns the scenarios to collect.

    Raises ``ValueError`` (before any episode is played) for a roster whose
    labels would not be the env's (:func:`_reconcile_roster`) and for a
    fog-of-war scenario under an env without fog. Seats are reported, not
    refused: a WARNING for a seat the env trains that no scenario
    demonstrates, and for a scenario recorded from a seat the env never
    plays.
    """
    trained = {1, 2} if env_seat == "random" else {int(env_seat)}
    episodes_by_seat = {1: 0, 2: 0}
    reconciled: list[DemonstrationScenario] = []
    for i, sc in enumerate(scenarios):
        label = repr(sc.name or sc.map_file or f"scenario_{i}")
        units = _reconcile_roster(label, sc.enabled_units, env_units, action_space_type)
        if sc.fog_of_war and not env_fog:
            raise ValueError(
                f"Scenario {label} sets fog_of_war, but the env the policy is trained in has none: its observations "
                "would hide what the policy will see. Remove fog_of_war from the scenario."
            )
        seats = _demonstrator_seats(sc.demonstrator_player)
        if not seats <= trained:
            logger.warning(
                "Scenario %s records seat(s) %s, but the env trains seat(s) %s only",
                label,
                sorted(seats - trained),
                sorted(trained),
            )
        for seat in seats:
            # "both" alternates, starting with seat 1.
            episodes_by_seat[seat] += sc.n_episodes if len(seats) == 1 else (sc.n_episodes + (2 - seat)) // 2
        reconciled.append(dataclasses.replace(sc, enabled_units=units))
    missing = sorted(seat for seat in trained if episodes_by_seat[seat] == 0)
    if missing:
        logger.warning(
            "No scenario demonstrates seat(s) %s, which the env trains (agent_seat=%s): the policy starts those games "
            "from states it was never shown. Set demonstrator_player: both (or drop the key from a scenario file "
            "built with build_bc_warmstart_for_config).",
            missing,
            env_seat,
        )
    logger.info(
        "Demonstration seats: %d episode(s) from seat 1, %d from seat 2 (the env trains agent_seat=%s)",
        episodes_by_seat[1],
        episodes_by_seat[2],
        env_seat,
    )
    return reconciled


def _check_dataset_matches_env(dataset: DemonstrationDataset, env: Any) -> None:
    """Raise ``ValueError`` unless ``dataset`` has the observation and action shapes of ``env``.

    Otherwise the mismatch surfaces as a tensor-shape error inside the
    first BC batch (or not at all, for a mask that happens to broadcast).
    """
    spaces = getattr(getattr(env, "observation_space", None), "spaces", None)
    if spaces is not None:
        if set(spaces) != set(dataset.obs):
            raise ValueError(
                f"The demonstrations have observation keys {sorted(dataset.obs)}, the env {sorted(spaces)} "
                "(fog_of_war or include_action_descriptors differ)."
            )
        for key, space in spaces.items():
            if tuple(dataset.obs[key].shape[1:]) != tuple(space.shape):
                raise ValueError(
                    f"The demonstrations' obs[{key!r}] has shape {tuple(dataset.obs[key].shape[1:])}, the env's "
                    f"{tuple(space.shape)}: they were not recorded for this env (map size, pad_to_size or "
                    "max_flat_actions differ)."
                )
    action_space: Any = getattr(env, "action_space", None)
    if hasattr(action_space, "nvec"):
        expected: tuple[int, ...] = tuple(int(n) for n in action_space.nvec)
    elif hasattr(action_space, "n"):
        expected = (int(action_space.n),)
    else:
        return
    if tuple(dataset.dim_sizes) != expected:
        raise ValueError(
            f"The demonstrations' actions have dimensions {tuple(dataset.dim_sizes)} ({dataset.action_space_type}), "
            f"the env's action space {expected}: they were not recorded for this env."
        )


def _settings_env(env: Any) -> Any:
    """The env whose attributes the demonstrations take: ``env.unwrapped``, or a ``DummyVecEnv``'s first env's.

    SB3's ``VecEnv.unwrapped`` is the VecEnv itself, which has none of the
    settings: a DummyVecEnv used to be read as an env without any (the
    then-default multi_discrete demonstrations for a flat env, no roster check),
    found out only once the episodes were played (review bc-5). A VecEnv
    whose envs live in other processes (``SubprocVecEnv``) is refused.
    """
    from stable_baselines3.common.vec_env import VecEnv

    if not isinstance(env, VecEnv):
        return getattr(env, "unwrapped", None)
    envs = getattr(env, "envs", None)  # a VecEnvWrapper forwards it from the VecEnv it wraps
    if not envs:
        raise ValueError(
            f"The demonstrations take their settings from the env, and a {type(env).__name__} does not hold its envs "
            "in this process: pass a single env or a DummyVecEnv."
        )
    return getattr(envs[0], "unwrapped", envs[0])


@dataclass(frozen=True)
class _DemoSettings:
    """How demonstrations for an env are recorded: the arguments given, else what the env itself uses."""

    action_space_type: str
    max_flat_actions: int
    flat_action_version: int
    include_action_descriptors: bool
    pad_to_size: tuple[int, int] | None
    engine_overrides: dict[str, Any] | None
    gold_scale: float
    turn_scale: float
    unit_count_scale: float
    # The env's own (None / seat 1 without an env to read).
    fog_of_war: bool | None
    enabled_units: list[str] | None
    agent_seat: int | str
    # The seed of the map generated for a scenario without a map_file: the
    # one given, else the env's, else the collection seed ...
    map_seed: int
    # ... in which case the demonstrations are not recorded on the env's map.
    map_unknown: bool


def _demo_settings(
    env: Any,
    *,
    policy: Any,
    seed: int,
    action_space_type: str | None = None,
    max_flat_actions: int | None = None,
    flat_action_version: int | None = None,
    include_action_descriptors: bool | None = None,
    pad_to_size: tuple[int, int] | None = None,
    engine_overrides: dict[str, Any] | None = None,
    gold_scale: float | None = None,
    turn_scale: float | None = None,
    unit_count_scale: float | None = None,
    map_seed: int | None = None,
) -> _DemoSettings:
    """The env contract the demonstrations for ``env`` follow (``make_warm_started_model``'s inference)."""
    from reinforcetactics.rl.pointer_policy import policy_requires_action_descriptors

    base = _settings_env(env)
    resolved_action_space = str(action_space_type or getattr(base, "action_space_type", "flat_discrete"))
    resolved_pad: tuple[int, int] | None = None
    if pad_to_size is not None:
        resolved_pad = (int(pad_to_size[0]), int(pad_to_size[1]))
    elif (
        resolved_action_space == "flat_discrete"
        and base is not None
        and hasattr(base, "pad_height")
        and hasattr(base, "pad_width")
    ):
        resolved_pad = (int(base.pad_height), int(base.pad_width))
    known_map_seed = map_seed if map_seed is not None else getattr(base, "map_seed", None)
    return _DemoSettings(
        action_space_type=resolved_action_space,
        max_flat_actions=int(max_flat_actions if max_flat_actions is not None else getattr(base, "max_flat_actions", 512)),
        flat_action_version=int(
            flat_action_version
            if flat_action_version is not None
            else getattr(base, "flat_action_version", FLAT_ACTION_VERSION_LATEST)
        ),
        include_action_descriptors=(
            bool(include_action_descriptors)
            if include_action_descriptors is not None
            else bool(getattr(base, "include_action_descriptors", False) or policy_requires_action_descriptors(policy))
        ),
        pad_to_size=resolved_pad,
        engine_overrides=engine_overrides if engine_overrides is not None else getattr(base, "engine_overrides", None),
        gold_scale=float(gold_scale if gold_scale is not None else getattr(base, "gold_scale", GOLD_SCALE)),
        turn_scale=float(turn_scale if turn_scale is not None else getattr(base, "turn_scale", TURN_SCALE)),
        unit_count_scale=float(
            unit_count_scale if unit_count_scale is not None else getattr(base, "unit_count_scale", UNIT_COUNT_SCALE)
        ),
        fog_of_war=getattr(base, "fog_of_war", None),
        enabled_units=getattr(base, "enabled_units", None),
        agent_seat=getattr(base, "agent_seat", 1),
        map_seed=known_map_seed if known_map_seed is not None else seed,
        map_unknown=known_map_seed is None and base is not None,
    )


def _scenarios_for_env(
    scenarios: list[DemonstrationScenario],
    env: Any,
    settings: _DemoSettings,
    *,
    fog_of_war: bool | None,
) -> list[DemonstrationScenario]:
    """``scenarios`` checked against ``env`` before any episode is played; the scenarios to collect.

    The roster, fog setting and seats (:func:`_reconcile_scenarios_with_env`)
    and the observation grid of their maps (``ValueError`` on a mismatch).
    """
    if settings.enabled_units is not None:
        scenarios = _reconcile_scenarios_with_env(
            scenarios,
            env_units=settings.enabled_units,
            env_seat=settings.agent_seat,
            # An explicit fog_of_war (or an env with fog) is applied to every scenario.
            env_fog=bool(settings.fog_of_war) or fog_of_war is not None,
            action_space_type=settings.action_space_type,
        )
    grid = _scenario_grid(
        scenarios,
        action_space_type=settings.action_space_type,
        pad_to_size=settings.pad_to_size,
        map_seed=settings.map_seed,
    )
    _check_demo_grid(grid, _observation_grid(env))
    return scenarios


def make_warm_started_model(
    env: Any,
    n_episodes: int = 50,
    n_epochs: int = 5,
    demonstrator: str = "medium",
    opponent: str = "medium",
    map_file: str | None = None,
    enabled_units: list[str] | None = None,
    max_turns: int = 200,
    fog_of_war: bool | None = None,
    batch_size: int = 64,
    learning_rate: float = 3e-4,
    seed: int = 0,
    ppo_kwargs: dict[str, Any] | None = None,
    scenarios: list[DemonstrationScenario] | None = None,
    end_turn_weight: float | None = None,
    stochastic_tiebreak: bool = False,
    *,
    policy: Any = "MultiInputPolicy",
    turn_discounting: bool = False,
    demonstrator_player: int | str | None = None,
    action_space_type: str | None = None,
    max_flat_actions: int | None = None,
    flat_action_version: int | None = None,
    pad_to_size: tuple[int, int] | None = None,
    include_action_descriptors: bool | None = None,
    engine_overrides: dict[str, Any] | None = None,
    gold_scale: float | None = None,
    turn_scale: float | None = None,
    unit_count_scale: float | None = None,
    val_fraction: float = 0.0,
    map_seed: int | None = None,
    ppo_config: Any | None = None,
) -> tuple[Any, DemonstrationDataset, list[BCStats]]:
    """Build a MaskablePPO model and warm-start it via behavior cloning.

    The ``env`` argument is the environment MaskablePPO will be trained on
    after this call: a single env, or a ``DummyVecEnv`` (whose first env is
    read; a ``SubprocVecEnv`` is refused with a ``ValueError``). Environment
    contract parameters (``action_space_type``, ``max_flat_actions``, ``flat_action_version``,
    ``pad_to_size``, ``include_action_descriptors``, ``fog_of_war``,
    ``engine_overrides``, observation scales, and for the single-source
    arguments ``enabled_units``, ``demonstrator_player`` and the ``map_seed``
    of a generated map) are inferred from ``env.unwrapped`` when omitted so
    BC observations and action spaces match PPO fine-tuning.

    The demonstrations are checked against ``env`` before any episode is
    played (grid, unit roster, fog of war; ``ValueError`` on a mismatch, see
    :func:`_reconcile_scenarios_with_env`) and again once collected
    (observation and action shapes). Without a ``map_file`` and with an env
    whose map is not a seeded generated one, the demonstrations are recorded
    on another random map than the env's; a WARNING says so.

    When ``scenarios`` is provided, the single-source ``demonstrator`` /
    ``opponent`` / ``map_file`` / ``enabled_units`` / ``max_turns`` /
    ``demonstrator_player`` / ``stochastic_tiebreak`` arguments are ignored
    and demonstrations are collected via :func:`collect_demonstrations_multi`
    instead.

    Args:
        val_fraction: Fraction of the episodes to hold out of training
            (:func:`split_by_episode`). They are measured after every epoch
            (the ``val_*`` fields of the stats) and returned as
            ``dataset.heldout``.
        ppo_config: A ``PPOConfig`` to build the model from
            (:func:`reinforcetactics.rl.runtime.build_ppo`: its policy,
            ``policy_kwargs``, ``turn_discounting``, device and
            hyperparameters), instead of ``policy`` / ``turn_discounting`` /
            ``ppo_kwargs``.

    Returns:
        Tuple of (model, dataset, bc_stats). Call ``model.learn(...)`` next.
    """
    from reinforcetactics.rl.pointer_policy import resolve_policy_spec

    if ppo_config is not None:
        if ppo_kwargs:
            raise ValueError("pass ppo_config or ppo_kwargs, not both")
        policy = ppo_config.policy

    settings = _demo_settings(
        env,
        policy=policy,
        seed=seed,
        action_space_type=action_space_type,
        max_flat_actions=max_flat_actions,
        flat_action_version=flat_action_version,
        include_action_descriptors=include_action_descriptors,
        pad_to_size=pad_to_size,
        engine_overrides=engine_overrides,
        gold_scale=gold_scale,
        turn_scale=turn_scale,
        unit_count_scale=unit_count_scale,
        map_seed=map_seed,
    )
    resolved_pad = settings.pad_to_size
    env_units = settings.enabled_units
    if settings.map_unknown and (map_file is None if not scenarios else any(sc.map_file is None for sc in scenarios)):
        logger.warning(
            "No map_file for the demonstrations and the env's map is not a seeded generated one: they are recorded "
            "on the random map of seed %d, not on the env's map. Pass map_file, or build the env with map_seed.",
            seed,
        )

    if scenarios:
        scenarios = _scenarios_for_env(scenarios, env, settings, fog_of_war=fog_of_war)
        # Honor explicit fog_of_war override or an env with fog_of_war=True;
        # otherwise let each scenario specify its own fog_of_war.
        multi_fow = fog_of_war if fog_of_war is not None else (True if settings.fog_of_war else None)
        dataset = collect_demonstrations_multi(
            scenarios,
            seed=seed,
            progress=True,
            action_space_type=settings.action_space_type,
            max_flat_actions=settings.max_flat_actions,
            flat_action_version=settings.flat_action_version,
            pad_to_size=resolved_pad,
            include_action_descriptors=settings.include_action_descriptors,
            fog_of_war=multi_fow,
            engine_overrides=settings.engine_overrides,
            gold_scale=settings.gold_scale,
            turn_scale=settings.turn_scale,
            unit_count_scale=settings.unit_count_scale,
            expected_grid=_observation_grid(env),
            val_fraction=val_fraction,
            map_seed=settings.map_seed,
        )
        logger.info("Collected %d demonstrations across %d scenarios", len(dataset), len(scenarios))
    else:
        resolved_fow = bool(fog_of_war) if fog_of_war is not None else bool(settings.fog_of_war)
        if env_units is not None:
            # No roster given: the env's. One that is given must be recordable for it.
            enabled_units = (
                list(env_units)
                if enabled_units is None
                else _reconcile_roster("(single source)", enabled_units, env_units, settings.action_space_type)
            )
        if demonstrator_player is None:
            demonstrator_player = _demonstrator_player_for(settings.agent_seat)
        # Before any episode, as collect_demonstrations_multi does: this used to
        # surface as a tensor shape error in the first BC batch.
        width, height = _grid_dims_from_map(map_file, settings.map_seed)
        if resolved_pad is not None and (height > resolved_pad[0] or width > resolved_pad[1]):
            raise ValueError(
                f"The demonstration map has grid ({height}, {width}) exceeding pad_to_size="
                f"({resolved_pad[0]}, {resolved_pad[1]}): it does not fit the env's observation."
            )
        _check_demo_grid(resolved_pad if resolved_pad is not None else (height, width), _observation_grid(env))
        dataset = collect_demonstrations(
            n_episodes=n_episodes,
            demonstrator=demonstrator,
            opponent=opponent,
            map_file=map_file,
            enabled_units=enabled_units,
            max_turns=max_turns,
            fog_of_war=resolved_fow,
            seed=seed,
            demonstrator_player=demonstrator_player,
            progress=True,
            stochastic_tiebreak=stochastic_tiebreak,
            action_space_type=settings.action_space_type,
            max_flat_actions=settings.max_flat_actions,
            flat_action_version=settings.flat_action_version,
            pad_to_size=resolved_pad,
            include_action_descriptors=settings.include_action_descriptors,
            engine_overrides=settings.engine_overrides,
            gold_scale=settings.gold_scale,
            turn_scale=settings.turn_scale,
            unit_count_scale=settings.unit_count_scale,
            map_seed=settings.map_seed,
        )
        dataset, heldout = split_by_episode(dataset, val_fraction, seed=seed)
        dataset.heldout = heldout
        logger.info("Collected %d demonstrations across %d episodes", len(dataset), n_episodes)
    _check_dataset_matches_env(dataset, env)

    if ppo_config is not None:
        from reinforcetactics.rl.runtime import build_ppo

        model = build_ppo(ppo_config, env, seed=seed)
    else:
        algo_cls: Any
        try:
            if turn_discounting:
                from reinforcetactics.rl.ppo_extensions import TurnDiscountedMaskablePPO

                algo_cls = TurnDiscountedMaskablePPO
            else:
                from sb3_contrib import MaskablePPO

                algo_cls = MaskablePPO
        except ImportError as exc:
            raise ImportError(
                "sb3-contrib is required for imitation warm-start. Install with: pip install sb3-contrib"
            ) from exc
        default_ppo: dict[str, Any] = {
            "learning_rate": 3e-4,
            "n_steps": 2048,
            "batch_size": 64,
            "seed": seed,
            "verbose": 0,
        }
        if ppo_kwargs:
            default_ppo.update(ppo_kwargs)
        model = algo_cls(resolve_policy_spec(policy), env, **default_ppo)

    bc_stats = behavior_clone(
        model=model,
        dataset=dataset,
        n_epochs=n_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
        end_turn_weight=end_turn_weight,
        val_dataset=dataset.heldout,
    )

    return model, dataset, bc_stats


# ---------------------------------------------------------------------------
# Post-training BC evaluation
#
# Quick standalone eval of a BC checkpoint against the bot ladder
# (simple / medium / advanced) using the curriculum's first-stage env
# template. Run this immediately after the BC build to decouple
# "BC quality" from "PPO can't recover from a bad BC start" -- without
# it, the only signal on BC quality is the supervised training metrics
# (loss / action_type_acc / full_action_acc) which proxy poorly for
# actual gameplay performance.
#
# Critically uses :func:`reinforcetactics.rl.bootstrap.make_stage_env`
# so the eval env matches the production curriculum env down to
# ``reward_config`` and ``max_actions_per_turn``. Lifted from the
# notebook (section 3e) precisely because the manual env construction
# there hit a debugging trap when those kwargs were silently omitted
# (run 20260524_225835: WR=0% / reward=-30,169 was a measurement
# artifact, not BC failure). Centralising the env construction kills
# the bug class permanently.
# ---------------------------------------------------------------------------


def evaluate_bc_against_bot_ladder(
    model: Any,
    cfg: Any,
    *,
    n_episodes: int = 30,
    opponents: tuple[str, ...] = ("simple", "medium", "advanced"),
    seed: int | None = None,
    deterministic: bool = True,
) -> dict[str, dict[str, Any]]:
    """Evaluate a BC checkpoint against scripted bots on the first stage's env.

    Designed to be called right after BC training to surface the BC
    policy's actual gameplay WR before committing to a multi-hour PPO
    run. Uses :func:`bootstrap.make_stage_env` so the eval env matches
    the production curriculum env exactly -- omitting kwargs like
    ``reward_config`` and ``max_actions_per_turn`` (the bug we hit in
    run 20260524_225835) is structurally impossible through this path.

    Args:
        model: Trained BC ``MaskablePPO`` instance.
        cfg: The :class:`TrainingConfig` whose ``curriculum.stages[0]``
            and ``env`` define the eval env template.
        n_episodes: Episodes per opponent. 30 is a reasonable default
            (~1-2 min per opponent on skirmish; short games against
            random/balanced_random, longer against medium/advanced).
        opponents: Bot ladder to evaluate against. Default
            ``(simple, medium, advanced)`` covers the canonical "is BC
            broken? where's the ceiling? where's the gap?" questions.
            Adding ``random`` / ``balanced_random`` is sometimes useful
            for diagnosing exploration vs strategy issues.
        seed: Seed for env construction. ``None`` defaults to
            ``cfg.seed + 7777`` (matches the notebook's convention --
            a fresh offset distinct from the training loop's eval
            seed so the BC sanity eval isn't a deterministic copy of
            an in-training eval episode).
        deterministic: Pass-through to :func:`evaluate_model`. Default
            ``True`` matches eval-time PPO behaviour.

    The policy plays ``n_episodes`` from every seat the curriculum's evals
    measure (``cfg.eval.resolve_eval_seats``: ``eval.eval_seats``, else what
    ``env.agent_seat`` trains), so a warm start that only works from seat 1
    shows in ``by_seat`` under a curriculum that also plays seat 2.

    Returns:
        Dict mapping opponent name to the full metrics dict from
        :func:`evaluate_model` (``win_rate``, ``avg_reward``,
        ``avg_length``, ``avg_turns``, ``wins`` / ``losses`` /
        ``draws``, ``end_reasons``, ``by_seat``, etc.). Suitable for direct
        serialisation alongside other BC artifacts.

    Example:
        >>> results = evaluate_bc_against_bot_ladder(bc_model, cfg)
        >>> results["simple"]["win_rate"]  # > 0.4 means BC is at least
        ...                                #   competent vs trivial opponent
    """
    from reinforcetactics.rl.bootstrap import make_stage_env
    from reinforcetactics.rl.evaluation import evaluate_model

    if not cfg.curriculum.stages:
        raise ValueError("cfg.curriculum.stages is empty; no stage to template the eval env on")
    first_stage = cfg.curriculum.stages[0]

    eval_seed = seed if seed is not None else cfg.seed + 7777
    seats = cfg.eval.resolve_eval_seats(cfg.env)

    results: dict[str, dict[str, Any]] = {}
    for opp in opponents:
        env = make_stage_env(first_stage, cfg.env, opponent=opp, seed=eval_seed, gamma=cfg.ppo.gamma)
        try:
            metrics = evaluate_model(
                model,
                env,
                n_episodes=n_episodes,
                deterministic=deterministic,
                seed=eval_seed,
                seats=seats,
            )
        finally:
            env.close()
        results[opp] = metrics
    return results


# The share of every scenario's episodes a BC build holds out (the builder's default).
BC_VAL_FRACTION = 0.1


def _bc_resolved(cfg: Any) -> Any:
    """``cfg`` as a BC build for it reads it: resolved, without its warm start; ``ValueError`` without stages."""
    from reinforcetactics.rl.bootstrap import resolve_config

    # Resolved without the configured warm start: a flat_discrete config
    # with flat_action_version unset reads the table version out of the
    # warm-start checkpoint, and the one named here is the one being built.
    resolved = resolve_config(dataclasses.replace(cfg, warm_start_path=None))
    if not resolved.curriculum.stages:
        raise ValueError("cfg.curriculum.stages is empty; cannot build BC template env")
    return resolved


def _bc_template_env(resolved: Any, seed: int) -> Any:
    """The env the curriculum trains its first stage in (the opponent is never stepped: only spaces and settings are read)."""
    from reinforcetactics.rl.bootstrap import make_stage_env

    return make_stage_env(resolved.curriculum.stages[0], resolved.env, seed=seed, opponent="medium", gamma=resolved.ppo.gamma)


def _load_bc_scenarios(env_cfg: Any, scenarios_path: str | Any) -> list[DemonstrationScenario]:
    return load_scenarios_from_yaml(
        str(scenarios_path),
        defaults={
            "enabled_units": env_cfg.enabled_units,
            "demonstrator_player": _demonstrator_player_for(env_cfg.agent_seat),
        },
    )


def load_bc_scenarios_for_config(cfg: Any, scenarios_path: str | Any) -> list[DemonstrationScenario]:
    """The scenarios of ``scenarios_path`` as :func:`build_bc_warmstart_for_config` reads them for ``cfg``.

    A scenario that sets no ``enabled_units`` takes ``cfg.env.enabled_units``,
    one that sets no ``demonstrator_player`` the seats ``cfg.env.agent_seat``
    trains. Raises what :func:`load_scenarios_from_yaml` raises (a missing
    or unreadable file, an unknown key), and a ``FileNotFoundError`` naming
    the scenario whose map file does not exist: ``train_bootstrap.py
    --build-bc`` and ``build_bc_warmstart.py`` both load through here, so
    both refuse it before any episode.
    """
    scenarios = _load_bc_scenarios(_bc_resolved(cfg).env, scenarios_path)
    for i, scenario in enumerate(scenarios):
        if scenario.map_file:
            try:
                resolve_map_path(scenario.map_file)
            except FileNotFoundError as exc:
                # Worded as the loader words a scenario's other errors (scenarios[i] ('name')).
                where = f"{scenarios_path}: scenarios[{i}]" + (f" ({scenario.name!r})" if scenario.name else "")
                raise FileNotFoundError(f"{where}: {exc}") from None
    return scenarios


def check_bc_scenarios_for_config(cfg: Any, scenarios: list[DemonstrationScenario], *, seed: int = 42) -> None:
    """Make the checks a BC build for ``cfg`` makes before it plays an episode, without playing one.

    ``scenarios`` (from :func:`load_bc_scenarios_for_config`) against the env
    the curriculum trains its first stage in: the roster, fog setting and
    seats (:func:`_reconcile_scenarios_with_env`) and the observation grid
    of their maps. Raises the ``ValueError`` the build would, naming the
    scenario; ``train_bootstrap.py --build-bc`` runs this before it writes
    anything, under ``--check-only`` too. ``seed`` is the build's.
    """
    resolved = _bc_resolved(cfg)
    env = _bc_template_env(resolved, seed)
    try:
        _scenarios_for_env(scenarios, env, _demo_settings(env, policy=resolved.ppo.policy, seed=seed), fog_of_war=None)
    finally:
        env.close()


def build_bc_warmstart_for_config(
    cfg: Any,
    output_dir: str | Any,
    *,
    scenarios_path: str | Any = "configs/imitation/bc_beginner_warmstart.yaml",
    n_epochs: int = 60,
    batch_size: int = 128,
    learning_rate: float = 3e-4,
    seed: int = 42,
    end_turn_weight: float | None = 30.0,
    write_pending_marker: bool = False,
    checkpoint_name: str = "bc_warmstart.zip",
    val_fraction: float = BC_VAL_FRACTION,
) -> tuple[Any, DemonstrationDataset, list[BCStats], Any]:
    """Build a BC warm-start checkpoint matching ``cfg`` and set ``cfg.warm_start_path``.

    Shared by :mod:`scripts.train.train_bootstrap`, ``scripts/build_bc_warmstart.py``
    and ``notebooks/ppo_bootstrap.ipynb``.
    Supports both ``multi_discrete`` and ``flat_discrete`` (including
    ``SpatialPointerPolicy`` and ``TurnDiscountedMaskablePPO``). The template
    env is the curriculum's own first-stage env (``bootstrap.make_stage_env``
    on the resolved config) and the model is built from ``cfg.ppo``
    (``runtime.build_ppo``), so the checkpoint has the spaces and the network
    the run loads it into. Saves ``output_dir / checkpoint_name`` atomically.

    The demonstrations are made for that env:

    - A scenario that sets no ``enabled_units`` uses ``cfg.env.enabled_units``,
      and one that sets no ``demonstrator_player`` records the seats
      ``cfg.env.agent_seat`` trains (both, alternating, for ``random``).
    - A scenario whose roster, fog setting or map grid would give labels or
      observations that are not the env's is refused with a ``ValueError``
      before any episode is played (:func:`_reconcile_scenarios_with_env`).
    - ``val_fraction`` of every scenario's episodes is held out
      (:func:`split_by_episode`) and measured after each epoch, per seat;
      the checkpoint is trained on the rest.

    A flat_discrete config whose policy does not read the action descriptors
    is built with a warning: such a policy cannot tell which action a label
    names.

    ``cfg.warm_start_path`` is what this build replaces, so it is not read:
    a placeholder path there is fine.

    When ``write_pending_marker=True``, writes ``output_dir / BC_PENDING_MARKER``
    before building (the caller unlinks it once ``resolved_config.yaml`` records
    ``cfg.warm_start_path``).
    """
    from pathlib import Path

    from reinforcetactics.rl.callbacks import save_model_atomically
    from reinforcetactics.rl.pointer_policy import policy_requires_action_descriptors

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if write_pending_marker:
        (out_dir / BC_PENDING_MARKER).write_text(
            "BC warm-start started; removed once resolved_config.yaml names the warm start\n",
            encoding="utf-8",
        )

    resolved = _bc_resolved(cfg)
    env_cfg = resolved.env
    first_stage = resolved.curriculum.stages[0]
    if env_cfg.action_space_type == "flat_discrete" and not policy_requires_action_descriptors(resolved.ppo.policy):
        logger.warning(
            "BC into ppo.policy %s, which does not read the action descriptors: a flat_discrete label is an index into "
            "the table of legal actions, which is rebuilt every step, so the same index names another action in another "
            "state. Expect a clone that cannot play. From the same demonstrations (configs/imitation/"
            "bc_master_warmstart.yaml) the flat head of configs/ppo/bootstrap.yaml won 5 of 200 sampled games and "
            "SpatialPointerPolicy 199 of 200. Use a policy that reads the actions, as configs/ppo/bootstrap_pointer.yaml "
            "does.",
            resolved.ppo.policy,
        )

    scenarios = _load_bc_scenarios(env_cfg, scenarios_path)
    print(f"BC: {len(scenarios)} scenarios from {scenarios_path}; training {n_epochs} epochs")
    stage_max_turns = first_stage.resolve_max_turns(env_cfg)
    other_max_turns = sorted({sc.max_turns for sc in scenarios} - {stage_max_turns})
    if other_max_turns:
        # Not in the observation, so not a label problem; the demonstrated
        # games just run to another length than the stage's.
        logger.info(
            "BC scenarios play to max_turns %s; the first stage (%s) to %s", other_max_turns, first_stage.name, stage_max_turns
        )

    template_env = _bc_template_env(resolved, seed)
    try:
        bc_model, bc_dataset, bc_stats = make_warm_started_model(
            env=template_env,
            n_epochs=n_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            seed=seed,
            scenarios=scenarios,
            end_turn_weight=end_turn_weight,
            ppo_config=resolved.ppo,
            val_fraction=val_fraction,
        )
    finally:
        template_env.close()

    checkpoint = out_dir / checkpoint_name
    save_model_atomically(bc_model, checkpoint)
    if cfg.warm_start_path and str(cfg.warm_start_path) != str(checkpoint):
        print(f"BC: NOTE -- overriding configured warm_start_path {cfg.warm_start_path!r} with fresh BC build")
    cfg.warm_start_path = str(checkpoint)
    if bc_stats:
        final = bc_stats[-1]
        heldout = ""
        if final.val_loss is not None:
            by_seat = "  ".join(
                f"seat {seat}: {_fmt_metric(m['accuracy_action_type'])}/{m['accuracy_full']:.3f} "
                f"end_turn P={_fmt_metric(m['end_turn_precision'])} (n={m['n']:,})"
                for seat, m in sorted(final.val_by_seat.items())
            )
            heldout = (
                f"\nBC: held out {len(bc_dataset.heldout or ()):,} demos -- loss={final.val_loss:.4f}  "
                f"action_type_acc={_fmt_metric(final.val_accuracy_action_type)}  "
                f"full_action_acc={_fmt_metric(final.val_accuracy_full)}  "
                f"end_turn_recall={_fmt_metric(final.val_end_turn_recall)}  "
                f"end_turn_precision={_fmt_metric(final.val_end_turn_precision)}  "
                f"end_turn_share={_fmt_metric(final.val_end_turn_predicted_share)} "
                f"(labels {_fmt_metric(final.val_end_turn_label_share)})  [{by_seat}]"
            )
        print(
            f"BC: done -- demos={len(bc_dataset):,}  "
            f"final_loss={final.loss:.4f}  "
            f"action_type_acc={_fmt_metric(final.accuracy_action_type)}  "
            f"full_action_acc={final.accuracy_full:.3f}; warm_start_path -> {checkpoint}{heldout}"
        )
    return bc_model, bc_dataset, bc_stats, checkpoint


def bc_config_record(
    *,
    curriculum_config: str | Any,
    scenarios: str | Any,
    n_epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    end_turn_weight: float | str,
    val_fraction: float,
) -> dict[str, Any]:
    """The ``bc_config`` block of the BC statistics files: a build's arguments, named alike by every entry point."""
    return {
        "curriculum_config": str(curriculum_config),
        "scenarios": str(scenarios),
        "n_epochs": n_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
        "end_turn_weight": end_turn_weight,
        "val_fraction": val_fraction,
    }


def _json_metric(value: float | None) -> float | None:
    """``value`` for JSON: ``None`` for a metric that was not measured (JSON has no NaN)."""
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else value


def _dataset_summary(dataset: DemonstrationDataset) -> dict[str, Any]:
    """Row counts of a dataset: in all, held out, per demonstrator seat and per action type."""

    def by_seat(ds: DemonstrationDataset | None) -> dict[str, int]:
        if ds is None or ds.seats is None:
            return {}
        seats, counts = np.unique(ds.seats, return_counts=True)
        return {str(int(seat)): int(n) for seat, n in zip(seats, counts)}

    return {
        "action_space_type": dataset.action_space_type,
        "rows": len(dataset),
        "rows_by_seat": by_seat(dataset),
        "rows_by_action_type": np.bincount(_dataset_action_types(dataset), minlength=NUM_ACTION_TYPES).tolist(),
        "heldout_rows": len(dataset.heldout) if dataset.heldout is not None else 0,
        "heldout_rows_by_seat": by_seat(dataset.heldout),
    }


def save_bc_diagnostics(
    bc_dataset: DemonstrationDataset,
    bc_stats: list[BCStats],
    charts_dir: str | Any,
    *,
    bc_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist BC scenario stats and per-epoch training stats under ``charts_dir / 'bc'``.

    ``scenario_stats.json`` also describes the dataset (rows per seat and per
    action type, held-out rows) and, per scenario, the unique games and the
    actions that could not be recorded. ``bc_training_stats.json`` carries
    the held-out metrics of every epoch, per seat. A metric that could not be
    measured is ``null``.
    """
    import json
    from pathlib import Path

    bc_charts_dir = Path(charts_dir) / "bc"
    bc_charts_dir.mkdir(parents=True, exist_ok=True)
    cfg_block = dict(bc_config or {})
    written: dict[str, Any] = {"charts_dir": bc_charts_dir, "table": None}

    if getattr(bc_dataset, "scenario_stats", None):
        table = format_scenario_stats_table(bc_dataset.scenario_stats)
        written["table"] = table
        stats_txt = bc_charts_dir / "scenario_stats.txt"
        stats_txt.write_text(table + "\n", encoding="utf-8")
        written["scenario_stats_txt"] = stats_txt

        records = [
            {
                "name": s.name,
                "demonstrator": s.demonstrator,
                "opponent": s.opponent,
                "map_file": s.map_file,
                "n_episodes": s.n_episodes,
                "demo_wins": s.demo_wins,
                "demo_losses": s.demo_losses,
                "draws": s.draws,
                "step_budget_exhausted": s.step_budget_exhausted,
                "total_games": s.total_games,
                "demo_win_rate": s.demo_win_rate,
                "draw_rate": s.draw_rate,
                "avg_turns": s.avg_turns,
                "avg_demos_per_game": s.avg_demos_per_game,
                "total_demos": s.total_demos,
                "total_turns": s.total_turns,
                "end_reasons": dict(s.end_reasons),
                "unique_games": s.unique_games,
                "seat_games": {str(seat): n for seat, n in sorted(s.seat_games.items())},
                "accepted_actions": s.accepted_actions,
                "dropped": dict(sorted(s.dropped.items())),
                "dropped_accepted": s.dropped_accepted,
            }
            for s in bc_dataset.scenario_stats
        ]
        stats_json = bc_charts_dir / "scenario_stats.json"
        stats_json.write_text(
            json.dumps({"bc_config": cfg_block, "dataset": _dataset_summary(bc_dataset), "scenarios": records}, indent=2),
            encoding="utf-8",
        )
        written["scenario_stats_json"] = stats_json

    if bc_stats:
        bc_stats_json = bc_charts_dir / "bc_training_stats.json"
        bc_stats_json.write_text(
            json.dumps(
                {
                    "bc_config": cfg_block,
                    "epochs": [
                        {
                            "epoch": s.epoch,
                            "loss": s.loss,
                            "accuracy_action_type": _json_metric(s.accuracy_action_type),
                            "accuracy_full": s.accuracy_full,
                            "val_loss": _json_metric(s.val_loss),
                            "val_accuracy_action_type": _json_metric(s.val_accuracy_action_type),
                            "val_accuracy_full": _json_metric(s.val_accuracy_full),
                            "val_end_turn_recall": _json_metric(s.val_end_turn_recall),
                            "val_end_turn_precision": _json_metric(s.val_end_turn_precision),
                            "val_end_turn_predicted_share": _json_metric(s.val_end_turn_predicted_share),
                            "val_end_turn_label_share": _json_metric(s.val_end_turn_label_share),
                            "val_by_seat": {
                                str(seat): {name: _json_metric(value) for name, value in metrics.items()}
                                for seat, metrics in sorted(s.val_by_seat.items())
                            },
                        }
                        for s in bc_stats
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        written["bc_training_stats_json"] = bc_stats_json

    return written


def run_bc_sanity_eval(
    bc_model: Any,
    cfg: Any,
    *,
    n_episodes: int = 30,
    opponents: tuple[str, ...] = ("simple", "medium", "advanced"),
    charts_dir: str | Any | None = None,
    bc_config: dict[str, Any] | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Run greedy + sampling BC sanity evaluation vs the bot ladder and optionally save JSONs.

    Under flat_discrete, :class:`~reinforcetactics.rl.evaluation.FirstActionPolicy`
    plays the same games: its win rate is printed with each of the clone's,
    returned under ``"first_action"`` and written to both files as
    ``first_action_baseline``. A greedy win rate that is no better than this
    rule's does not show that the clone learned anything.
    """
    import json
    from pathlib import Path

    from reinforcetactics.rl.evaluation import FirstActionPolicy

    first_stage = cfg.curriculum.stages[0]
    print(
        f"BC sanity eval: map={first_stage.map_file}, max_turns={first_stage.resolve_max_turns(cfg.env)}, "
        f"max_actions_per_turn={cfg.env.max_actions_per_turn}, n_episodes={n_episodes} per opponent and seat "
        f"(seats {cfg.eval.resolve_eval_seats(cfg.env)})"
    )

    def _distil(metrics: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        return {
            opp: {
                "win_rate": m["win_rate"],
                "avg_reward": m["avg_reward"],
                "avg_length": m["avg_length"],
                "avg_turns": m["avg_turns"],
                "wins": m["wins"],
                "losses": m["losses"],
                "draws": m["draws"],
                "end_reasons": dict(m.get("end_reasons", {})),
                "by_seat": {
                    seat: {k: s[k] for k in ("wins", "losses", "draws", "episodes", "win_rate")}
                    for seat, s in m.get("by_seat", {}).items()
                },
            }
            for opp, m in metrics.items()
        }

    def _print_block(metrics: dict[str, dict[str, Any]]) -> None:
        for opp, m in metrics.items():
            end_reason_summary = ", ".join(f"{k}={v}" for k, v in m.get("end_reasons", {}).items() if v > 0) or "(none)"
            by_seat = m.get("by_seat", {})
            seat_summary = (
                "  " + " ".join(f"seat{seat}={s['win_rate']:.1%}" for seat, s in sorted(by_seat.items()))
                if len(by_seat) > 1
                else ""
            )
            first_action = f" (first-legal-action baseline {baseline[opp]['win_rate']:.1%})" if baseline else ""
            print(
                f"    BC vs {opp:10s}  WR={m['win_rate']:5.1%}{first_action}{seat_summary}  reward={m['avg_reward']:+8.1f}  "
                f"len={m['avg_length']:5.0f}  turns={m['avg_turns']:5.1f}  "
                f"W/L/D={m['wins']}/{m['losses']}/{m['draws']}  end={end_reason_summary}"
            )

    baseline: dict[str, dict[str, Any]] = {}
    if cfg.env.action_space_type == "flat_discrete":
        baseline = evaluate_bc_against_bot_ladder(
            FirstActionPolicy(), cfg, n_episodes=n_episodes, opponents=opponents, deterministic=True
        )

    print("  --- greedy (deterministic=True) ---")
    greedy_metrics = evaluate_bc_against_bot_ladder(
        bc_model, cfg, n_episodes=n_episodes, opponents=opponents, deterministic=True
    )
    _print_block(greedy_metrics)

    print("  --- sampling (deterministic=False) ---")
    sampling_metrics = evaluate_bc_against_bot_ladder(
        bc_model, cfg, n_episodes=n_episodes, opponents=opponents, deterministic=False
    )
    _print_block(sampling_metrics)

    print("  --- delta (sampling - greedy) ---")
    for opp in greedy_metrics:
        g = greedy_metrics[opp]
        s = sampling_metrics[opp]
        print(
            f"    BC vs {opp:10s}  dWR={s['win_rate'] - g['win_rate']:+5.1%}  "
            f"dturns={s['avg_turns'] - g['avg_turns']:+5.1f}  "
            f"(greedy WR={g['win_rate']:5.1%}, sampling WR={s['win_rate']:5.1%})"
        )

    if charts_dir is not None:
        bc_charts_dir = Path(charts_dir) / "bc"
        bc_charts_dir.mkdir(parents=True, exist_ok=True)
        common = {
            "bc_config": dict(bc_config or {}),
            "map_file": first_stage.map_file,
            "max_turns": first_stage.resolve_max_turns(cfg.env),
            "max_steps": first_stage.resolve_max_steps(cfg.env),
            "max_actions_per_turn": cfg.env.max_actions_per_turn,
            "n_episodes_per_opponent": n_episodes,
            "seats": cfg.eval.resolve_eval_seats(cfg.env),
        }
        if baseline:
            common["first_action_baseline"] = _distil(baseline)
        (bc_charts_dir / "bc_sanity_eval.json").write_text(
            json.dumps({**common, "deterministic": True, "results": _distil(greedy_metrics)}, indent=2),
            encoding="utf-8",
        )
        (bc_charts_dir / "bc_sanity_eval_sampling.json").write_text(
            json.dumps({**common, "deterministic": False, "results": _distil(sampling_metrics)}, indent=2),
            encoding="utf-8",
        )

    results = {"greedy": greedy_metrics, "sampling": sampling_metrics}
    if baseline:
        results["first_action"] = baseline
    return results
