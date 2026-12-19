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

Supports both ``"multi_discrete"`` and ``"flat_discrete"`` action spaces,
including :class:`~reinforcetactics.rl.pointer_policy.SpatialPointerPolicy`
and :class:`~reinforcetactics.rl.ppo_extensions.TurnDiscountedMaskablePPO`.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from reinforcetactics.core.game_state import GameState, derive_seed
from reinforcetactics.game.bot_registry import STOCHASTIC_BOTS, build_scripted, canonical_name
from reinforcetactics.rl.gym_env import (
    FLAT_ACTION_VERSION_LATEST,
    build_per_dim_masks,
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
from reinforcetactics.utils.file_io import FileIO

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

    @property
    def total_games(self) -> int:
        return self.demo_wins + self.demo_losses + self.draws + self.step_budget_exhausted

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
    # identically for both spaces.
    action_space_type: str = "multi_discrete"
    action_types: np.ndarray | None = None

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
            return cls(
                obs=obs_stacked,
                actions=flat_actions,
                masks_concat=flat_masks,
                dim_sizes=(int(flat_masks.shape[1]),),
                action_space_type="flat_discrete",
                action_types=action_types,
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
    Each wrapped method snapshots obs/mask BEFORE delegating to the real
    method, so the recorded observation reflects the pre-action state — which
    is what the policy needs to learn from.

    Only actions whose ``current_player`` matches ``demonstrator_player`` are
    recorded; the opposing bot's actions on the same game state are passed
    through untouched.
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
        action_space_type: str = "multi_discrete",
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
        self._originals: dict[str, Callable[..., Any]] = {}
        self._installed = False

    # -- snapshot helpers --------------------------------------------------

    def _snapshot(self, action: np.ndarray) -> None:
        if self.action_space_type == "flat_discrete":
            table = flat_action_table(
                self.game_state,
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
                return

            obs = build_observation(
                self.game_state,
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
            self.demos.append(
                Demonstration(
                    obs=obs,
                    action=action.astype(np.int64),
                    flat_action_index=flat_idx,
                    flat_mask=flat_mask,
                )
            )
            return

        # Shared mask builder (same layout as StrategyGameEnv._build_masks),
        # callable without instantiating an env. Masks the current player,
        # which during recording is always the demonstrator.
        flat, at, ut, fx, fy, tx, ty = build_per_dim_masks(self.game_state, self.width, self.height, self.enabled_units)

        # Action mask is recorded on the Demonstration separately (per-dim
        # masks for MaskablePPO); we deliberately do NOT include it in the
        # obs dict — the policy's observation space no longer carries it.
        obs = build_observation(
            self.game_state,
            perspective_player=self.demonstrator_player,
            action_mask=None,
            fog_of_war=self.fog_of_war,
            pad_to=self.pad_to_size,
            gold_scale=self.gold_scale,
            turn_scale=self.turn_scale,
            unit_count_scale=self.unit_count_scale,
        )

        # Sanity: ensure each component of the recorded action is permitted
        # by its per-dim mask; otherwise the masked-categorical log_prob
        # would be -inf during BC. Drop the demonstration rather than train
        # on a corrupt label. This is rare in practice (scripted bots only
        # play legal moves), but skipping is cheaper than diagnosing later.
        a_type = int(action[0])
        a_unit = int(action[1])
        a_fx, a_fy, a_tx, a_ty = (int(action[2]), int(action[3]), int(action[4]), int(action[5]))
        if not (at[a_type] and ut[a_unit] and fx[a_fx] and fy[a_fy] and tx[a_tx] and ty[a_ty]):
            logger.debug(
                "Skipping demonstration with mask-illegal action %s (likely sanitization edge)",
                action.tolist(),
            )
            return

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
        #     ability) records the unit dim as ``_default_unit_idx()``
        #     (always 0 = enabled_units[0]); the position dims hold the
        #     real source / target. Only the unit dim is a placeholder,
        #     and it leaks the same way -- every such demo pushes the
        #     unit head toward 0 (Warrior), biasing create_unit toward
        #     Warrior across the board.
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

    def _record_if_accepted(self, action: np.ndarray, call: Callable[[], Any]) -> Any:
        """Snapshot ``action`` before ``call`` and keep it only if the engine carried it out.

        The observation must be taken before the action runs, but the engine
        refuses illegal actions (unreachable moves, spent units, ...) without
        changing anything. Scripted bots do attempt such moves, and 18-53% of
        recorded demonstrations were refused ones: the same observation then
        got labelled again with the bot's next attempt, i.e. contradictory
        supervision (review critic-integration-1). Every action the engine
        carries out appends to ``action_history``; a refusal appends nothing.
        """
        demos_before = len(self.demos)
        history_before = len(self.game_state.action_history)
        self._snapshot(action)
        result = call()
        if len(self.game_state.action_history) == history_before:
            del self.demos[demos_before:]
        return result

    def _is_demonstrator_turn(self) -> bool:
        return self.game_state.current_player == self.demonstrator_player

    # ut_mask is guaranteed to have at least one bit set; pick the first set
    # bit for non-create actions where unit_type is a "don't care" slot.
    def _default_unit_idx(self) -> int:
        for letter in self.enabled_units:
            return UNIT_TYPE_TO_IDX.get(letter, 0)
        return 0

    # -- wrappers (one per intercepted method) -----------------------------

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
                        [1, self._default_unit_idx(), unit.x, unit.y, to_x, to_y],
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
                        [2, self._default_unit_idx(), attacker.x, attacker.y, target.x, target.y],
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
                        [3, self._default_unit_idx(), unit.x, unit.y, unit.x, unit.y],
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
                        [action_type, self._default_unit_idx(), src.x, src.y, target.x, target.y],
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
                return self._record_if_accepted(np.array([5, self._default_unit_idx(), 0, 0, 0, 0], dtype=np.int64), original)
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
    action_space_type: str = "multi_discrete",
    max_flat_actions: int = 512,
    flat_action_version: int = FLAT_ACTION_VERSION_LATEST,
    pad_to_size: tuple[int, int] | None = None,
    include_action_descriptors: bool = False,
    engine_overrides: dict[str, Any] | None = None,
    gold_scale: float = GOLD_SCALE,
    turn_scale: float = TURN_SCALE,
    unit_count_scale: float = UNIT_COUNT_SCALE,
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
    if map_file:
        map_data = FileIO.load_map(map_file)
    else:
        # Match StrategyGameEnv default (20x20, 2 players).
        map_data = FileIO.generate_random_map(20, 20, num_players=2)

    units = enabled_units if enabled_units is not None else ALL_UNIT_TYPES.copy()
    game_state = GameState(
        map_data,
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
    action_space_type: str = "multi_discrete",
    max_flat_actions: int = 512,
    flat_action_version: int = FLAT_ACTION_VERSION_LATEST,
    pad_to_size: tuple[int, int] | None = None,
    include_action_descriptors: bool = False,
    engine_overrides: dict[str, Any] | None = None,
    gold_scale: float = GOLD_SCALE,
    turn_scale: float = TURN_SCALE,
    unit_count_scale: float = UNIT_COUNT_SCALE,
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
    action_space_type: str = "multi_discrete",
    max_flat_actions: int = 512,
    flat_action_version: int = FLAT_ACTION_VERSION_LATEST,
    pad_to_size: tuple[int, int] | None = None,
    include_action_descriptors: bool = False,
    engine_overrides: dict[str, Any] | None = None,
    gold_scale: float = GOLD_SCALE,
    turn_scale: float = TURN_SCALE,
    unit_count_scale: float = UNIT_COUNT_SCALE,
) -> DemonstrationDataset:
    """Collect demonstrations from ``n_episodes`` bot-vs-bot games.

    The returned dataset's ``scenario_stats`` is populated with a single
    :class:`ScenarioStats` summarising demonstrator W/L/D, average turn
    count, and end-reason histogram across the ``n_episodes`` games --
    surfaces demonstrator quality so callers can sanity-check BC label
    quality before training.

    Pass ``demonstrator_player="both"`` to alternate seat 1 and seat 2 across
    episodes so BC covers both first-mover and second-mover perspectives.

    When ``stochastic_tiebreak=True``, deterministic bots receive the
    per-episode rng so equal-scoring decisions resolve randomly. Each
    episode gets a different ``seed + ep`` rng, so N episodes produce
    N distinct trajectories instead of N copies of the same game.
    """
    # Validate demonstrator_player eagerly before simulating anything.
    _resolve_demonstrator_seat(demonstrator_player, 0)

    all_demos: list[Demonstration] = []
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
        )
        all_demos.extend(ep_demos)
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

    dataset = DemonstrationDataset.from_list(all_demos)
    dataset.scenario_stats = [stats]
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
        map_file: Path to map CSV (``None`` -> generated random map matching
            ``StrategyGameEnv``'s default).
        enabled_units: Subset of unit codes to enable for this scenario. The
            scripted bots only spawn / consider units in this list.
        demonstrator: Bot name to record (``simple|medium|advanced``).
        opponent: Bot name on the other side (``simple|medium|advanced|random|
            balanced_random|noop``).
        n_episodes: Episodes to play for this scenario.
        max_turns: Per-episode turn cap.
        fog_of_war: Whether to enable FOW for this scenario.
        demonstrator_player: ``1``, ``2``, or ``"both"`` (alternates seats).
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


def _grid_dims_from_map(map_file: str | None) -> tuple[int, int]:
    """Return (width, height) for a map source matching the env's logic."""
    if map_file:
        map_data = FileIO.load_map(map_file)
    else:
        map_data = FileIO.generate_random_map(20, 20, num_players=2)
    # GameState wraps map_data into a TileGrid; the env exposes
    # game_state.grid.{width,height} as the source of truth. Build a
    # disposable game_state to match exactly.
    gs = GameState(map_data, num_players=2)
    return gs.grid.width, gs.grid.height


def _dataset_action_types(dataset: DemonstrationDataset) -> np.ndarray:
    """Return 1D int64 action_type vector for both multi_discrete and flat_discrete datasets."""
    if dataset.action_types is not None:
        return dataset.action_types
    if dataset.actions.ndim == 2:
        return dataset.actions[:, 0]
    raise ValueError("flat_discrete DemonstrationDataset is missing action_types metadata")


def _resample_dataset(
    dataset: DemonstrationDataset,
    weight: float,
    rng: np.random.Generator,
) -> DemonstrationDataset:
    """Up- or down-sample a dataset to ``round(weight * len(dataset))`` rows."""
    n = len(dataset)
    target = max(1, int(round(weight * n)))
    if target == n:
        # Build a fresh DemonstrationDataset rather than aliasing the
        # input. The numpy arrays are still shared (no-op resampling
        # never copies data), but ``scenario_stats`` gets a new list
        # so a caller that later mutates ``returned.scenario_stats``
        # does not also mutate the original's stats. Matches the
        # contract of the non-trivial paths below (which always return
        # a fresh dataset object).
        return DemonstrationDataset(
            obs=dict(dataset.obs),
            actions=dataset.actions,
            masks_concat=dataset.masks_concat,
            dim_sizes=dataset.dim_sizes,
            scenario_stats=list(dataset.scenario_stats),
            action_space_type=dataset.action_space_type,
            action_types=dataset.action_types,
        )
    if target < n:
        idx = rng.choice(n, size=target, replace=False)
    else:
        # Keep all originals, then upsample the remainder with replacement.
        extra = rng.choice(n, size=target - n, replace=True)
        idx = np.concatenate([np.arange(n), extra])
    obs = {k: v[idx] for k, v in dataset.obs.items()}
    # ``scenario_stats`` describes the ORIGINAL demonstrator outcomes for
    # this scenario, independent of any down/up-sampling applied to the
    # demo rows -- carry it through unchanged so the user sees the real
    # game-level WR / turn counts even after resampling.
    return DemonstrationDataset(
        obs=obs,
        actions=dataset.actions[idx],
        masks_concat=dataset.masks_concat[idx],
        dim_sizes=dataset.dim_sizes,
        scenario_stats=list(dataset.scenario_stats),
        action_space_type=dataset.action_space_type,
        action_types=dataset.action_types[idx] if dataset.action_types is not None else None,
    )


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
    action_types = (
        np.concatenate([_dataset_action_types(p) for p in parts], axis=0)
        if any(p.action_types is not None for p in parts)
        else None
    )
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
        action_types=action_types,
    )


def collect_demonstrations_multi(
    scenarios: list[DemonstrationScenario],
    seed: int = 0,
    progress: bool = False,
    shuffle: bool = True,
    *,
    action_space_type: str = "multi_discrete",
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
) -> DemonstrationDataset:
    """Round-robin collect demonstrations across multiple scenarios.

    Each scenario contributes ``n_episodes`` games; recorded demos are
    concatenated into a single dataset. In ``multi_discrete`` mode all
    scenarios must share the same grid size; in ``flat_discrete`` mode with
    ``pad_to_size`` set, scenarios may mix map sizes up to ``pad_to_size``.

    Args:
        scenarios: Ordered list of scenarios. Order does not affect the
            final dataset when ``shuffle=True``.
        seed: Global RNG seed; per-scenario seeds derive from this.
        progress: If True, log per-scenario yields.
        shuffle: Shuffle the concatenated dataset so mini-batches mix
            scenarios (matters for BC — without shuffling, the optimizer
            sees all of scenario 1, then all of scenario 2, etc.).
        action_space_type: ``"multi_discrete"`` (default) or ``"flat_discrete"``.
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

    Returns:
        A single ``DemonstrationDataset`` ready to pass to ``behavior_clone``.
    """
    if not scenarios:
        raise ValueError("scenarios must contain at least one entry")

    # Pre-validate grid dimensions so users see the failure before any
    # episodes are simulated (collecting demos is the slow part).
    if action_space_type == "flat_discrete" and pad_to_size is not None:
        pad_h, pad_w = int(pad_to_size[0]), int(pad_to_size[1])
        for i, sc in enumerate(scenarios):
            w, h = _grid_dims_from_map(sc.map_file)
            if h > pad_h or w > pad_w:
                raise ValueError(
                    f"Scenario {i} ({sc.name or sc.map_file or '<random>'}) has "
                    f"grid ({h}, {w}) exceeding pad_to_size=({pad_h}, {pad_w})."
                )
        demo_grid = (pad_h, pad_w)
    else:
        ref_dims = _grid_dims_from_map(scenarios[0].map_file)
        for i, sc in enumerate(scenarios[1:], start=1):
            dims = _grid_dims_from_map(sc.map_file)
            if dims != ref_dims:
                raise ValueError(
                    f"Scenario {i} ({sc.name or sc.map_file or '<random>'}) has "
                    f"grid {dims} but scenario 0 has {ref_dims}. All scenarios "
                    f"must share the same map dimensions."
                )
        demo_grid = (ref_dims[1], ref_dims[0])
    if expected_grid is not None and demo_grid != (int(expected_grid[0]), int(expected_grid[1])):
        raise ValueError(
            f"The scenarios yield {demo_grid[0]}x{demo_grid[1]} observations (height x width), but the policy is built "
            f"for a {expected_grid[0]}x{expected_grid[1]} grid. Use scenarios recorded on maps of the env's size, or a "
            "flat_discrete env whose pad_to_size covers them."
        )

    rng = np.random.default_rng(seed)
    parts: list[DemonstrationDataset] = []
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
        )
        if sc.weight != 1.0:
            ds = _resample_dataset(ds, sc.weight, rng)
        if progress:
            s = ds.scenario_stats[0] if ds.scenario_stats else None
            at_hist = np.bincount(_dataset_action_types(ds), minlength=NUM_ACTION_TYPES).tolist()
            if s is not None:
                logger.info(
                    "  -> %d demos | demonstrator W/L/D %d/%d/%d (WR=%.1f%%) | avg_turns=%.1f | action_type histogram: %s",
                    len(ds),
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
        order = rng.permutation(len(combined))
        combined = DemonstrationDataset(
            obs={k: v[order] for k, v in combined.obs.items()},
            actions=combined.actions[order],
            masks_concat=combined.masks_concat[order],
            dim_sizes=combined.dim_sizes,
            scenario_stats=combined.scenario_stats,
            action_space_type=combined.action_space_type,
            action_types=combined.action_types[order] if combined.action_types is not None else None,
        )

    return combined


def format_scenario_stats_table(stats: list[ScenarioStats]) -> str:
    """Render a per-scenario W/L/D + avg_turns table as plain text.

    Designed for direct ``print()`` in notebooks. Columns: scenario name,
    demonstrator vs opponent, games, demonstrator W/L/D, action-loop
    timeouts (T), win-rate %, average game length in turns, average
    demos collected per game.

    The T (timeout) column distinguishes action-loop timeouts -- where
    the per-episode step budget was exhausted while both bots remained
    in-turn -- from genuine map-cap draws (counted in D). Without this
    split, bot-stall failures would silently inflate the draw count
    and look like a property of the scenario rather than a bug.
    """
    if not stats:
        return "(no scenario stats collected)"

    header = (
        f"{'scenario':<32s}  {'matchup':<28s}  {'games':>5s}  "
        f"{'W':>4s} {'L':>4s} {'D':>4s} {'T':>4s}  {'WR':>6s}  {'turns':>6s}  {'demos/g':>8s}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    tot_w = tot_l = tot_d = tot_t = tot_demos = 0
    tot_turns = 0
    for s in stats:
        matchup = f"{s.demonstrator} vs {s.opponent}"
        lines.append(
            f"{s.name:<32s}  {matchup:<28s}  {s.total_games:>5d}  "
            f"{s.demo_wins:>4d} {s.demo_losses:>4d} {s.draws:>4d} {s.step_budget_exhausted:>4d}  "
            f"{100.0 * s.demo_win_rate:>5.1f}%  {s.avg_turns:>6.1f}  "
            f"{s.avg_demos_per_game:>8.1f}"
        )
        tot_w += s.demo_wins
        tot_l += s.demo_losses
        tot_d += s.draws
        tot_t += s.step_budget_exhausted
        tot_demos += s.total_demos
        tot_turns += s.total_turns
    tot_games = tot_w + tot_l + tot_d + tot_t
    tot_wr = (tot_w / tot_games) if tot_games else 0.0
    tot_avg_turns = (tot_turns / tot_games) if tot_games else 0.0
    tot_avg_demos = (tot_demos / tot_games) if tot_games else 0.0
    lines.append(sep)
    lines.append(
        f"{'TOTAL':<32s}  {'':<28s}  {tot_games:>5d}  "
        f"{tot_w:>4d} {tot_l:>4d} {tot_d:>4d} {tot_t:>4d}  "
        f"{100.0 * tot_wr:>5.1f}%  {tot_avg_turns:>6.1f}  {tot_avg_demos:>8.1f}"
    )
    return "\n".join(lines)


def load_scenarios_from_yaml(path: str) -> list[DemonstrationScenario]:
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
            demonstrator_player: <1|2>
            weight: <float>

    Unknown keys raise ``ValueError`` so typos surface immediately.
    """
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required to load scenario configs") from exc

    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    raw_list = cfg.get("scenarios", [])
    if not isinstance(raw_list, list) or not raw_list:
        raise ValueError(f"{path}: top-level 'scenarios' must be a non-empty list")

    valid_keys = {f for f in DemonstrationScenario.__dataclass_fields__}
    scenarios: list[DemonstrationScenario] = []
    for i, entry in enumerate(raw_list):
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: scenarios[{i}] must be a mapping")
        unknown = set(entry) - valid_keys
        if unknown:
            raise ValueError(f"{path}: scenarios[{i}] has unknown keys: {sorted(unknown)}")
        scenarios.append(DemonstrationScenario(**entry))
    return scenarios


# ---------------------------------------------------------------------------
# Behavior cloning
# ---------------------------------------------------------------------------


@dataclass
class BCStats:
    """Per-epoch BC training metrics."""

    epoch: int
    loss: float
    accuracy_action_type: float
    accuracy_full: float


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
                    pred_flat = pred_t.reshape(-1)
                    epoch_correct_full += int((pred_flat == actions).sum().item())
                    if "action_descriptors" in obs_batch:
                        row_idx = th.arange(actions.shape[0], device=device)
                        pred_atypes = obs_batch["action_descriptors"][row_idx, pred_flat, 0].long()
                        epoch_correct_atype += int((pred_atypes == batch_atypes).sum().item())
                    else:
                        epoch_correct_atype += int((pred_flat == actions).sum().item())
                else:
                    # action_type matches column 0
                    epoch_correct_atype += int((pred_t[:, 0] == actions[:, 0]).sum().item())
                    epoch_correct_full += int((pred_t == actions).all(dim=1).sum().item())
                epoch_count += int(actions.shape[0])
                epoch_loss += float(loss.item()) * int(actions.shape[0])

        stat = BCStats(
            epoch=epoch + 1,
            loss=epoch_loss / max(epoch_count, 1),
            accuracy_action_type=epoch_correct_atype / max(epoch_count, 1),
            accuracy_full=epoch_correct_full / max(epoch_count, 1),
        )
        stats.append(stat)
        if (epoch + 1) % log_every == 0:
            logger.info(
                "BC epoch %d/%d  loss=%.4f  action_type_acc=%.3f  full_acc=%.3f  (n=%d)",
                stat.epoch,
                n_epochs,
                stat.loss,
                stat.accuracy_action_type,
                stat.accuracy_full,
                epoch_count,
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
    demonstrator_player: int | str = 1,
    action_space_type: str | None = None,
    max_flat_actions: int | None = None,
    flat_action_version: int | None = None,
    pad_to_size: tuple[int, int] | None = None,
    include_action_descriptors: bool | None = None,
    engine_overrides: dict[str, Any] | None = None,
    gold_scale: float | None = None,
    turn_scale: float | None = None,
    unit_count_scale: float | None = None,
) -> tuple[Any, DemonstrationDataset, list[BCStats]]:
    """Build a MaskablePPO model and warm-start it via behavior cloning.

    The ``env`` argument is the environment MaskablePPO will be trained on
    after this call (single env or vec env). Environment contract parameters
    (``action_space_type``, ``max_flat_actions``, ``flat_action_version``,
    ``pad_to_size``, ``include_action_descriptors``, ``fog_of_war``,
    ``engine_overrides``, and observation scales) are automatically inferred
    from ``env.unwrapped`` when omitted so BC observations and action spaces
    match PPO fine-tuning.

    When ``scenarios`` is provided, the single-source ``demonstrator`` /
    ``opponent`` / ``map_file`` / ``enabled_units`` / ``max_turns`` /
    ``stochastic_tiebreak`` arguments are ignored and demonstrations are
    collected via :func:`collect_demonstrations_multi` instead.

    Returns:
        Tuple of (model, dataset, bc_stats). Call ``model.learn(...)`` next.
    """
    algo_cls: Any
    try:
        if turn_discounting:
            from reinforcetactics.rl.ppo_extensions import TurnDiscountedMaskablePPO

            algo_cls = TurnDiscountedMaskablePPO
        else:
            from sb3_contrib import MaskablePPO

            algo_cls = MaskablePPO
    except ImportError as exc:
        raise ImportError("sb3-contrib is required for imitation warm-start. Install with: pip install sb3-contrib") from exc

    from reinforcetactics.rl.pointer_policy import policy_requires_action_descriptors, resolve_policy_spec

    base = getattr(env, "unwrapped", None)
    if base is None and hasattr(env, "envs") and env.envs:
        base = getattr(env.envs[0], "unwrapped", None)

    resolved_action_space: str = str(action_space_type or getattr(base, "action_space_type", "multi_discrete"))
    resolved_max_flat = int(max_flat_actions if max_flat_actions is not None else getattr(base, "max_flat_actions", 512))
    resolved_flat_ver = int(
        flat_action_version
        if flat_action_version is not None
        else getattr(base, "flat_action_version", FLAT_ACTION_VERSION_LATEST)
    )
    resolved_descriptors = (
        bool(include_action_descriptors)
        if include_action_descriptors is not None
        else bool(getattr(base, "include_action_descriptors", False) or policy_requires_action_descriptors(policy))
    )
    if pad_to_size is not None:
        resolved_pad: tuple[int, int] | None = (int(pad_to_size[0]), int(pad_to_size[1]))
    elif (
        resolved_action_space == "flat_discrete"
        and base is not None
        and hasattr(base, "pad_height")
        and hasattr(base, "pad_width")
    ):
        resolved_pad = (int(base.pad_height), int(base.pad_width))
    else:
        resolved_pad = None
    resolved_engine_overrides = engine_overrides if engine_overrides is not None else getattr(base, "engine_overrides", None)
    resolved_gold_scale = float(gold_scale if gold_scale is not None else getattr(base, "gold_scale", GOLD_SCALE))
    resolved_turn_scale = float(turn_scale if turn_scale is not None else getattr(base, "turn_scale", TURN_SCALE))
    resolved_unit_scale = float(
        unit_count_scale if unit_count_scale is not None else getattr(base, "unit_count_scale", UNIT_COUNT_SCALE)
    )
    env_fow = getattr(base, "fog_of_war", None)

    if scenarios:
        # Honor explicit fog_of_war override or an env with fog_of_war=True;
        # otherwise let each scenario specify its own fog_of_war.
        multi_fow = fog_of_war if fog_of_war is not None else (True if env_fow else None)
        dataset = collect_demonstrations_multi(
            scenarios,
            seed=seed,
            progress=True,
            action_space_type=resolved_action_space,
            max_flat_actions=resolved_max_flat,
            flat_action_version=resolved_flat_ver,
            pad_to_size=resolved_pad,
            include_action_descriptors=resolved_descriptors,
            fog_of_war=multi_fow,
            engine_overrides=resolved_engine_overrides,
            gold_scale=resolved_gold_scale,
            turn_scale=resolved_turn_scale,
            unit_count_scale=resolved_unit_scale,
            expected_grid=_observation_grid(env),
        )
        logger.info("Collected %d demonstrations across %d scenarios", len(dataset), len(scenarios))
    else:
        resolved_fow = bool(fog_of_war) if fog_of_war is not None else bool(env_fow)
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
            action_space_type=resolved_action_space,
            max_flat_actions=resolved_max_flat,
            flat_action_version=resolved_flat_ver,
            pad_to_size=resolved_pad,
            include_action_descriptors=resolved_descriptors,
            engine_overrides=resolved_engine_overrides,
            gold_scale=resolved_gold_scale,
            turn_scale=resolved_turn_scale,
            unit_count_scale=resolved_unit_scale,
        )
        logger.info("Collected %d demonstrations across %d episodes", len(dataset), n_episodes)

    default_ppo: dict[str, Any] = {
        "learning_rate": 3e-4,
        "n_steps": 2048,
        "batch_size": 64,
        "seed": seed,
        "verbose": 0,
    }
    if ppo_kwargs:
        default_ppo.update(ppo_kwargs)

    policy_spec = resolve_policy_spec(policy)
    model = algo_cls(policy_spec, env, **default_ppo)

    bc_stats = behavior_clone(
        model=model,
        dataset=dataset,
        n_epochs=n_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
        end_turn_weight=end_turn_weight,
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

    Returns:
        Dict mapping opponent name to the full metrics dict from
        :func:`evaluate_model` (``win_rate``, ``avg_reward``,
        ``avg_length``, ``avg_turns``, ``wins`` / ``losses`` /
        ``draws``, ``end_reasons``, etc.). Suitable for direct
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
            )
        finally:
            env.close()
        results[opp] = metrics
    return results


# Present in a run directory while its BC warm-start is being built: a run
# stopped then has no warm_start_path in its resolved_config.yaml yet.
BC_PENDING_MARKER = "bc_warmstart.pending"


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
) -> tuple[Any, DemonstrationDataset, list[BCStats], Any]:
    """Build a BC warm-start checkpoint matching ``cfg`` and set ``cfg.warm_start_path``.

    Shared by :mod:`scripts.train.train_bootstrap`, ``scripts/build_bc_warmstart.py``
    and ``notebooks/ppo_bootstrap.ipynb``.
    Supports both ``multi_discrete`` and ``flat_discrete`` (including
    ``SpatialPointerPolicy`` and ``TurnDiscountedMaskablePPO``), resolves
    ``pad_to_size`` / ``flat_action_version`` / ``include_action_descriptors`` /
    observation scales from ``cfg``, closes the temporary template env cleanly,
    and saves ``output_dir / checkpoint_name`` atomically. Scenarios whose maps
    do not give the template env's grid are rejected before any episode is played.

    When ``write_pending_marker=True``, writes ``output_dir / BC_PENDING_MARKER``
    before building (the caller unlinks it once ``resolved_config.yaml`` records
    ``cfg.warm_start_path``).
    """
    from pathlib import Path

    from reinforcetactics.rl.bootstrap import resolve_config, resolve_policy_kwargs
    from reinforcetactics.rl.callbacks import save_model_atomically
    from reinforcetactics.rl.masking import make_maskable_env

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if write_pending_marker:
        (out_dir / BC_PENDING_MARKER).write_text(
            "BC warm-start started; removed once resolved_config.yaml names the warm start\n",
            encoding="utf-8",
        )

    resolved = resolve_config(cfg)
    env_cfg = resolved.env
    if not resolved.curriculum.stages:
        raise ValueError("cfg.curriculum.stages is empty; cannot build BC template env")

    scenarios = load_scenarios_from_yaml(str(scenarios_path))
    print(f"BC: {len(scenarios)} scenarios from {scenarios_path}; training {n_epochs} epochs")

    first_stage = resolved.curriculum.stages[0]
    template_env = make_maskable_env(
        map_file=first_stage.map_file,
        opponent="medium",  # arbitrary; only used for obs/action shape resolution
        action_space_type=env_cfg.action_space_type,
        max_flat_actions=env_cfg.max_flat_actions,
        flat_action_version=env_cfg.flat_action_version,
        pad_to_size=env_cfg.pad_to_size,
        enabled_units=env_cfg.enabled_units,
        max_turns=first_stage.resolve_max_turns(env_cfg),
        fog_of_war=env_cfg.fog_of_war,
        engine_overrides=env_cfg.engine_overrides,
        gold_scale=env_cfg.gold_scale,
        turn_scale=env_cfg.turn_scale,
        unit_count_scale=env_cfg.unit_count_scale,
        include_action_descriptors=env_cfg.include_action_descriptors,
    )

    bc_policy_kwargs = resolve_policy_kwargs(resolved.ppo.policy_kwargs)
    ppo_kwargs: dict[str, Any] = {
        "verbose": 0,
        "device": resolved.ppo.device,
        **({"policy_kwargs": bc_policy_kwargs} if bc_policy_kwargs else {}),
    }

    try:
        bc_model, bc_dataset, bc_stats = make_warm_started_model(
            env=template_env,
            n_epochs=n_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            seed=seed,
            ppo_kwargs=ppo_kwargs,
            scenarios=scenarios,
            end_turn_weight=end_turn_weight,
            policy=resolved.ppo.policy,
            turn_discounting=resolved.ppo.turn_discounting,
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
        print(
            f"BC: done -- demos={len(bc_dataset):,}  "
            f"final_loss={final.loss:.4f}  "
            f"action_type_acc={final.accuracy_action_type:.3f}  "
            f"full_action_acc={final.accuracy_full:.3f}; warm_start_path -> {checkpoint}"
        )
    return bc_model, bc_dataset, bc_stats, checkpoint


def save_bc_diagnostics(
    bc_dataset: DemonstrationDataset,
    bc_stats: list[BCStats],
    charts_dir: str | Any,
    *,
    bc_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist BC scenario stats and per-epoch training stats under ``charts_dir / 'bc'``."""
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
            }
            for s in bc_dataset.scenario_stats
        ]
        stats_json = bc_charts_dir / "scenario_stats.json"
        stats_json.write_text(json.dumps({"bc_config": cfg_block, "scenarios": records}, indent=2), encoding="utf-8")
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
                            "accuracy_action_type": s.accuracy_action_type,
                            "accuracy_full": s.accuracy_full,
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
    """Run greedy + sampling BC sanity evaluation vs the bot ladder and optionally save JSONs."""
    import json
    from pathlib import Path

    first_stage = cfg.curriculum.stages[0]
    print(
        f"BC sanity eval: map={first_stage.map_file}, max_turns={first_stage.resolve_max_turns(cfg.env)}, "
        f"max_actions_per_turn={cfg.env.max_actions_per_turn}, n_episodes={n_episodes} per opponent"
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
            }
            for opp, m in metrics.items()
        }

    def _print_block(metrics: dict[str, dict[str, Any]]) -> None:
        for opp, m in metrics.items():
            end_reason_summary = ", ".join(f"{k}={v}" for k, v in m.get("end_reasons", {}).items() if v > 0) or "(none)"
            print(
                f"    BC vs {opp:10s}  WR={m['win_rate']:5.1%}  reward={m['avg_reward']:+8.1f}  "
                f"len={m['avg_length']:5.0f}  turns={m['avg_turns']:5.1f}  "
                f"W/L/D={m['wins']}/{m['losses']}/{m['draws']}  end={end_reason_summary}"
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
        }
        (bc_charts_dir / "bc_sanity_eval.json").write_text(
            json.dumps({**common, "deterministic": True, "results": _distil(greedy_metrics)}, indent=2),
            encoding="utf-8",
        )
        (bc_charts_dir / "bc_sanity_eval_sampling.json").write_text(
            json.dumps({**common, "deterministic": False, "results": _distil(sampling_metrics)}, indent=2),
            encoding="utf-8",
        )

    return {"greedy": greedy_metrics, "sampling": sampling_metrics}
