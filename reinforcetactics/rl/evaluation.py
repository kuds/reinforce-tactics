"""
Evaluation utilities for trained RL agents.

Provides a reusable evaluation function that works with both MaskablePPO
and standard PPO models across all environment configurations, a
vectorized variant that steps several envs per batched ``predict`` call
(:func:`evaluate_model_vec`), and the Wilson score bound the curriculum's
promotion gate can use (:func:`wilson_lower_bound`).

Usage:
    from reinforcetactics.rl.evaluation import evaluate_model

    results = evaluate_model(model, env, n_episodes=50)
    print(f"Win rate: {results['win_rate']:.1%}")

Both evaluators play the same episodes for the same arguments. By default
each seat plays episode seeds starting at ``seed``. With ``pair_seat_seeds=False``
each seat uses the next disjoint block of seeds. Results are aggregated in
episode order, so the
serial and the vectorized path return identical results whenever the
policy's actions are a deterministic function of the observation
(``deterministic=True``).

With sampled actions (``deterministic=False``) and a ``seed``, evaluation
isolates the policy's torch random stream. For DQN it also isolates NumPy's
epsilon-greedy decisions and the action space's exploratory samples. It
restores these streams afterward so training can continue from its previous
RNG state. The serial path reseeds at every episode (:func:`policy_sampling_seed` of
the episode's seed and seat), so episode ``i`` draws the same numbers
whatever ``n_episodes`` is; the vectorized path seeds it once per call,
because one batched ``predict`` samples every env's action together, so its
stochastic results are reproducible but not equal to the serial path's.
Without a ``seed`` a stochastic evaluation samples from the global generator
as before.

A deterministic evaluation plays the policy's argmax, except right after
the env rejected an action: the state is unchanged, so the argmax would be
the same rejected action until ``max_steps``. A multi_discrete policy's
per-dimension argmax can combine legal dimensions into such an action. That
step is sampled from the masked distribution instead, from the episode's own
stream when there is a ``seed``, and is counted per episode in the result's
``resampled_actions``.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import logging
import math
import multiprocessing as mp
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from reinforcetactics import logsetup
from reinforcetactics.experiments.artifacts import CAPTURE_TYPES, END_REASONS, REWARD_COMPONENTS
from reinforcetactics.experiments.stats import wilson_bounds, z_one_sided

logger = logging.getLogger(__name__)


def _model_accepts_action_masks(model: Any) -> bool:
    """Return True iff ``model.predict`` accepts an ``action_masks`` kwarg.

    ``MaskablePPO.predict`` declares ``action_masks`` explicitly; plain
    ``stable_baselines3.PPO.predict`` does not and raises ``TypeError`` if
    one is passed. This signature probe distinguishes the two without
    importing sb3-contrib (which is an optional dep) and also handles
    duck-typed test stubs whose ``predict`` accepts ``**kwargs``.
    """
    try:
        sig = inspect.signature(model.predict)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    if "action_masks" in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


class FirstActionPolicy:
    """The baseline that always plays the first legal action of a flat_discrete env, whatever the state.

    It has no network and no parameters, and :func:`evaluate_model` plays it
    like a model. Entry 0 of the legal-action table is always legal, and
    playing it won 315 of 320 games on the first 16 stages of
    ``configs/ppo/bootstrap.yaml`` (table version 4). A greedy policy whose
    logits barely depend on the state can settle on the same entry, so its win
    rate says something about learning only next to this one's.
    """

    def predict(
        self,
        observation: Any,
        state: Any = None,
        episode_start: Any = None,
        deterministic: bool = True,
        action_masks: np.ndarray | None = None,
    ) -> tuple[Any, None]:
        """The lowest legal index of ``action_masks`` (one per row of a batch); every other argument is ignored."""
        if action_masks is None:
            raise ValueError("FirstActionPolicy needs the env's action masks")
        return np.argmax(np.asarray(action_masks, dtype=np.bool_), axis=-1), None


# Action types are emitted as integers in info["action_type"]; this list maps
# them to human-readable names. Matches the encoding in
# StrategyGameEnv._encode_action (gym_env.py).
ACTION_TYPE_NAMES = (
    "create_unit",
    "move",
    "attack",
    "seize",
    "heal",
    "end_turn",
    "paralyze",
    "haste",
    "defence_buff",
    "attack_buff",
)

# REWARD_COMPONENTS (info["reward_breakdown"]) and END_REASONS
# (info["end_reason"]; see gym_env.py for the classification rules) are the
# eval-row schema names in ``experiments.artifacts``, shared with the report.

# Unit types tracked by ``info["episode_stats"]["units_built"]``. Mirrors
# ``reinforcetactics.rules.ALL_UNIT_TYPES`` so this module stays
# importable without pulling the rules module.
UNIT_TYPE_LETTERS = ("W", "M", "C", "A", "K", "R", "S", "B")

# Combat / progression scalars surfaced via ``info["episode_stats"]``.
# Aggregated by summing across eval episodes so per-stage diagnostics
# can plot e.g. "captures per game" or "damage delta" curves.
COMBAT_STAT_KEYS = ("captures", "kills", "attacks", "seize_attempts", "damage_dealt", "damage_taken")

# Additional combat attrition and counter-attack stats already computed by
# StrategyGameEnv; kept separate from COMBAT_STAT_KEYS so viz.py's existing
# combat panels keep their layout while combat_stats carries the full picture.
COUNTER_COMBAT_STAT_KEYS = ("units_lost", "counter_kills", "counter_damage_dealt", "counter_damage_taken")

# Structure auto-heal economics surfaced via ``info["episode_stats"]``.
# Summed across eval episodes into the same ``combat_stats`` dict, but
# kept out of COMBAT_STAT_KEYS so viz.py's combat plot (which iterates
# that tuple) is unchanged. ``own_heal_gold`` = gold the agent silently
# spent auto-healing wounded units parked on its structures;
# ``opp_heal_hp`` = free durability the opponent's rebuild economy
# received -- the meat-wall / draw-machine probe.
HEALING_STAT_KEYS = ("own_heal_hp", "own_heal_gold", "opp_heal_hp", "opp_heal_gold")

ALL_COMBAT_STAT_KEYS = (*COMBAT_STAT_KEYS, *COUNTER_COMBAT_STAT_KEYS, *HEALING_STAT_KEYS)

# Support / ability action counters surfaced via ``info["episode_stats"]``.
ABILITY_STAT_KEYS = ("moves", "heals", "cures", "paralyzes", "hastes", "defence_buffs", "attack_buffs")


# ---------------------------------------------------------------------------
# Wilson score bound (review rltrain-12 / prior-5). The formula and the
# quantile live in experiments/stats.py; these are the gate's names for them.
# ---------------------------------------------------------------------------


def z_for_confidence(confidence: float) -> float:
    """The one-sided standard-normal quantile for ``confidence`` (0.95 -> 1.645)."""
    return z_one_sided(confidence)


def wilson_lower_bound(successes: float, n: int, z: float) -> float:
    """Lower end of the Wilson score interval for ``successes`` out of ``n`` trials.

    ``successes`` may be fractional (a draw scored as half a win). ``z`` is
    the normal quantile: 1.96 gives the lower end of the usual two-sided
    95% interval, :func:`z_for_confidence` a one-sided bound. ``n == 0``
    returns 0.0 (nothing measured, nothing proven).
    """
    return wilson_bounds(successes, n, z)[0]


def wilson_upper_bound(successes: float, n: int, z: float) -> float:
    """Upper end of the Wilson score interval for ``successes`` out of ``n`` trials.

    Used by progressive screening (:class:`PeriodicEvalCallback`) to test
    whether a fast screen block could plausibly clear the promotion gate
    without running the remaining episodes. ``n == 0`` returns 1.0.
    """
    return wilson_bounds(successes, n, z)[1]


# ---------------------------------------------------------------------------
# The policy's own random stream for a seeded stochastic evaluation
# ---------------------------------------------------------------------------

# Mixed into every policy-sampling seed so it never equals the episode's env
# seed (the two streams stay unrelated).
_POLICY_SEED_TAG = 0x5A3D_91C7


def policy_sampling_seed(seed: int, seat: int | None = None) -> int:
    """The policy seed a stochastic evaluation samples episode ``seed`` (of ``seat``) with."""
    entropy = [int(seed) % (1 << 63), int(seat or 0), _POLICY_SEED_TAG]
    return int(np.random.SeedSequence(entropy).generate_state(1, dtype=np.uint32)[0])


@contextlib.contextmanager
def _isolated_policy_rng(model: Any, enabled: bool) -> Iterator[Callable[[int], Any] | None]:
    """Isolate the random streams used by seeded stochastic predictions.

    ``model.predict(deterministic=False)`` samples from torch's global
    generator, the stream SB3 also samples training actions from. Without
    this, an eval consumed training's random numbers (so ``n_eval_episodes``,
    ``eval_both_modes``, ``eval_seats`` or ``n_eval_envs`` changed the policy
    that was trained) and its own samples depended on whatever training had
    drawn before (so a row could not be reproduced from its checkpoint and
    eval seed). Inside the context the generator of the model's device is
    forked -- restored on exit -- and the yielded ``reseed(seed)`` sets it.
    DQN additionally uses NumPy for its epsilon decision and the saved
    Discrete space for exploratory actions. Both streams are restored too.
    Yields ``None`` (and changes nothing) when ``enabled`` is False.
    """
    if not enabled:
        yield None
        return
    import torch
    from stable_baselines3 import DQN

    device = getattr(model, "device", None)
    device_type = getattr(device, "type", "cpu")
    if device_type == "cpu":
        # torch.manual_seed would also queue a seed for a future CUDA runtime.
        fork = torch.random.fork_rng(devices=[])
        seed_torch = torch.default_generator.manual_seed
    else:
        count = torch.cuda.device_count() if device_type == "cuda" else 1
        fork = torch.random.fork_rng(devices=list(range(max(1, count))), device_type=device_type)
        seed_torch = torch.manual_seed
    with fork:
        if not isinstance(model, DQN):
            yield seed_torch
            return

        # Reseed in place so callers retaining this generator also see
        # its original state on return, including when predict raises.
        action_rng = model.action_space.np_random.bit_generator
        action_state = action_rng.state
        numpy_state = np.random.get_state(legacy=False)

        def reseed_dqn(seed: int) -> None:
            seed_torch(seed)
            np.random.seed(seed)
            action_rng.state = type(action_rng)(np.random.SeedSequence([seed, 1])).state

        try:
            yield reseed_dqn
        finally:
            action_rng.state = action_state
            np.random.set_state(numpy_state)


# ---------------------------------------------------------------------------
# Per-episode bookkeeping shared by the serial and the vectorized evaluators
# ---------------------------------------------------------------------------


def _flat_mask(masks: Any) -> np.ndarray:
    """MaskablePPO expects one flat mask; a multi_discrete env returns one per dimension."""
    if isinstance(masks, tuple):
        return np.concatenate([m.astype(np.bool_) for m in masks])
    return np.asarray(masks)


def _action_type_name(at: Any) -> str | None:
    if isinstance(at, (int, np.integer)) and 0 <= int(at) < len(ACTION_TYPE_NAMES):
        return ACTION_TYPE_NAMES[int(at)]
    return None


def _policy_of(model: Any) -> Any:
    """The actor-critic policy of ``model``: its ``.policy``, or ``model`` itself when it is a bare policy.

    The promotion confirmation evaluates a copy of the policy network loaded
    with ``best_model.zip``'s weights, not an SB3 algorithm object. It must
    take the same per-episode sampling path as a full model, or its result
    would depend on the pool size and could not be reproduced from the
    checkpoint and the recorded seed.
    """
    policy = getattr(model, "policy", None)
    if policy is None and callable(getattr(model, "get_distribution", None)):
        policy = model
    return policy


def _can_use_policy_dist(model: Any) -> bool:
    """Return True when ``model`` exposes an SB3 actor-critic ``get_distribution`` (see :func:`_policy_of`)."""
    policy = _policy_of(model)
    return (
        policy is not None
        and callable(getattr(policy, "get_distribution", None))
        and callable(getattr(policy, "obs_to_tensor", None))
    )


def _make_episode_generator(ep_seed: int | None, seat: int | None) -> Any:
    """Create a per-episode CPU torch.Generator seeded from ``policy_sampling_seed``."""
    if ep_seed is None:
        return None
    import torch

    gen = torch.Generator(device="cpu")
    gen.manual_seed(policy_sampling_seed(ep_seed, seat))
    return gen


def _policy_accepts_action_masks(policy: Any) -> bool:
    try:
        sig = inspect.signature(policy.get_distribution)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    if "action_masks" in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _categorical_parts(dist: Any) -> Any:
    """The torch distribution(s) inside an SB3 distribution: one ``Categorical``, a list of them, or None.

    SB3's categorical and multi-categorical distributions keep them in
    ``distribution``; sb3-contrib's ``MaskableMultiCategoricalDistribution``
    (a masked multi_discrete policy) keeps its list in ``distributions``.
    """
    inner = getattr(dist, "distribution", None)
    if inner is None:
        inner = getattr(dist, "distributions", None)
    return inner


def _model_predict(
    model: Any,
    obs: Any,
    *,
    action_masks: np.ndarray | None,
    has_action_masks: bool,
    deterministic: bool,
    sample_rows: Sequence[bool],
    batched: bool,
) -> Any:
    """``model.predict``, with ``deterministic=False`` for the rows of ``sample_rows`` of a greedy call."""
    # One observation is predicted once; a batch takes each row from the greedy or the sampled call.
    sample_one = not batched and any(sample_rows)
    predict_kwargs: dict[str, Any] = {"deterministic": deterministic and not sample_one}
    if has_action_masks and action_masks is not None:
        predict_kwargs["action_masks"] = action_masks
    actions, _ = model.predict(obs, **predict_kwargs)
    if batched and deterministic and any(sample_rows):
        predict_kwargs["deterministic"] = False
        sampled, _ = model.predict(obs, **predict_kwargs)
        actions = np.array(actions, copy=True)
        rows = np.asarray(sample_rows, dtype=np.bool_)
        actions[rows] = np.asarray(sampled)[rows]
    return actions


def _predict_step(
    model: Any,
    obs: Any,
    *,
    action_masks: np.ndarray | None,
    has_action_masks: bool,
    deterministic: bool,
    batched: bool,
    generators: Sequence[Any] | None = None,
    track_policy_health: bool = False,
    resample: Sequence[bool] | None = None,
) -> tuple[Any, list[dict[str, Any]] | None]:
    """Predict next action(s) and optionally extract single-pass policy-health diagnostics.

    When ``model`` exposes an SB3 actor-critic ``policy.get_distribution`` and
    either ``track_policy_health`` is enabled or per-episode ``generators`` are
    provided for seeded sampling, samples actions directly from the
    distribution in one forward pass. Per-episode CPU ``torch.Generator`` draws
    make stochastic evaluation identical between serial (:func:`evaluate_model`)
    and vectorized (:func:`evaluate_model_vec`) pools of any size.

    ``resample`` marks rows (in batch order) of a ``deterministic`` call that
    are sampled from the masked distribution instead of taking its argmax: the
    evaluators set it for an episode whose previous action the env rejected,
    since the argmax of the unchanged state would be rejected again.
    """
    n_rows = len(resample) if resample is not None else 1
    sample_rows = [not deterministic or bool(resample is not None and resample[k]) for k in range(n_rows)]
    sampling = any(sample_rows)
    use_policy_dist = _can_use_policy_dist(model) and (
        track_policy_health or (sampling and generators is not None and any(g is not None for g in generators))
    )
    if not use_policy_dist:
        actions = _model_predict(
            model,
            obs,
            action_masks=action_masks,
            has_action_masks=has_action_masks,
            deterministic=deterministic,
            sample_rows=sample_rows,
            batched=batched,
        )
        return actions, None

    import torch

    policy = _policy_of(model)
    was_training = bool(getattr(policy, "training", False))
    policy.set_training_mode(False)
    try:
        with torch.no_grad():
            obs_t, _ = policy.obs_to_tensor(obs)
            dist_kwargs: dict[str, Any] = {}
            mask_2d: np.ndarray | None = None
            if has_action_masks and action_masks is not None and _policy_accepts_action_masks(policy):
                mask_arr = np.asarray(action_masks, dtype=np.bool_)
                mask_2d = mask_arr if batched else mask_arr[None, :]
                dist_kwargs["action_masks"] = mask_2d
            dist = policy.get_distribution(obs_t, **dist_kwargs)
            inner = _categorical_parts(dist)
            is_multi = isinstance(inner, (list, tuple)) and bool(inner) and all(hasattr(d, "probs") for d in inner)
            is_single = not is_multi and inner is not None and hasattr(inner, "probs")
            if not (is_single or is_multi):
                # Non-categorical distribution: fall back to model.predict().
                actions = _model_predict(
                    model,
                    obs,
                    action_masks=action_masks,
                    has_action_masks=has_action_masks,
                    deterministic=deterministic,
                    sample_rows=sample_rows,
                    batched=batched,
                )
                return actions, None

            values_np: np.ndarray | None = None
            if track_policy_health and callable(getattr(policy, "predict_values", None)):
                values_np = policy.predict_values(obs_t).detach().cpu().reshape(-1).numpy()

            def generator_of(k: int) -> Any:
                return generators[k] if generators is not None and k < len(generators) else None

            def sampled_row(k: int) -> bool:
                return not deterministic or (k < len(sample_rows) and sample_rows[k])

            if is_single:
                assert inner is not None
                probs_cpu = inner.probs.detach().cpu().to(dtype=torch.float32).clamp(min=0.0)
                batch_size, n_choices = probs_cpu.shape
                greedy_idx = torch.argmax(probs_cpu, dim=-1)
                if not sampling:
                    chosen_idx = greedy_idx
                elif not deterministic and generators is None:
                    chosen_idx = dist.get_actions(deterministic=False).detach().cpu().reshape(-1).to(dtype=torch.int64)
                else:
                    rows = []
                    for k in range(batch_size):
                        row_p = probs_cpu[k]
                        if not sampled_row(k) or float(row_p.sum().item()) <= 0.0:
                            rows.append(int(greedy_idx[k].item()))
                        else:
                            # generator None: torch's global stream.
                            rows.append(int(torch.multinomial(row_p, 1, generator=generator_of(k)).item()))
                    chosen_idx = torch.tensor(rows, dtype=torch.int64)

                diags: list[dict[str, Any]] | None = None
                if track_policy_health:
                    ent_cpu = dist.entropy().detach().cpu().reshape(-1).numpy()
                    diags = []
                    for k in range(batch_size):
                        row_p = probs_cpu[k]
                        n_legal = int(mask_2d[k].sum()) if mask_2d is not None else int((row_p > 1e-12).sum().item())
                        if n_legal >= 2:
                            h_val = max(0.0, float(ent_cpu[k]))
                            norm_h: float | None = min(1.0, h_val / math.log(n_legal))
                            top2 = torch.topk(row_p, k=min(2, n_choices)).values
                            top1_p: float | None = float(top2[0].item())
                            top1_m: float | None = float((top2[0] - top2[1]).item()) if top2.numel() >= 2 else 1.0
                            # flat_discrete: whether the argmax is the table's first entry (FirstActionPolicy).
                            first_action: bool | None = int(greedy_idx[k].item()) == 0
                        else:
                            norm_h = None
                            top1_p = None
                            top1_m = None
                            first_action = None
                        diags.append(
                            {
                                "norm_entropy": norm_h,
                                "top1_prob": top1_p,
                                "top1_margin": top1_m,
                                "greedy_disagreed": bool(int(chosen_idx[k].item()) != int(greedy_idx[k].item())),
                                "greedy_first_action": first_action,
                                "value_pred": float(values_np[k]) if values_np is not None else None,
                            }
                        )
                actions_np = chosen_idx.numpy()
                return (actions_np if batched else np.int64(actions_np[0])), diags

            # MultiCategorical (multi_discrete action space)
            assert isinstance(inner, (list, tuple))
            sub_probs = [d.probs.detach().cpu().to(dtype=torch.float32).clamp(min=0.0) for d in inner]
            batch_size = sub_probs[0].shape[0]
            n_dims = len(sub_probs)
            greedy_mat = np.stack([torch.argmax(p, dim=-1).numpy() for p in sub_probs], axis=-1)
            if not sampling:
                chosen_mat = greedy_mat.copy()
            elif not deterministic and generators is None:
                chosen_mat = dist.get_actions(deterministic=False).detach().cpu().numpy().reshape(batch_size, n_dims)
            else:
                chosen_mat = greedy_mat.astype(np.int64)
                for k in range(batch_size):
                    if not sampled_row(k):
                        continue
                    for d_i, p_d in enumerate(sub_probs):
                        row_p = p_d[k]
                        if float(row_p.sum().item()) > 0.0:
                            chosen_mat[k, d_i] = int(torch.multinomial(row_p, 1, generator=generator_of(k)).item())

            diags = None
            if track_policy_health:
                sub_ent = [d.entropy().detach().cpu().reshape(-1).numpy() for d in inner]
                diags = []
                for k in range(batch_size):
                    h_sum = 0.0
                    log_legal_sum = 0.0
                    for d_i, p_d in enumerate(sub_probs):
                        n_leg_d = int((p_d[k] > 1e-12).sum().item())
                        if n_leg_d >= 2:
                            h_sum += max(0.0, float(sub_ent[d_i][k]))
                            log_legal_sum += math.log(n_leg_d)
                    norm_h = min(1.0, h_sum / log_legal_sum) if log_legal_sum > 0.0 else None
                    p0 = sub_probs[0][k]
                    n_leg_0 = int((p0 > 1e-12).sum().item())
                    if n_leg_0 >= 2:
                        top2 = torch.topk(p0, k=min(2, p0.numel())).values
                        top1_p = float(top2[0].item())
                        top1_m = float((top2[0] - top2[1]).item()) if top2.numel() >= 2 else 1.0
                    else:
                        top1_p = None
                        top1_m = None
                    diags.append(
                        {
                            "norm_entropy": norm_h,
                            "top1_prob": top1_p,
                            "top1_margin": top1_m,
                            "greedy_disagreed": bool(not np.array_equal(chosen_mat[k], greedy_mat[k])),
                            "greedy_first_action": None,  # no table of actions to be first in
                            "value_pred": float(values_np[k]) if values_np is not None else None,
                        }
                    )
            return (chosen_mat if batched else chosen_mat[0]), diags
    finally:
        policy.set_training_mode(was_training)


def _should_save_replay(
    outcome: str,
    end_reason: str | None,
    replay_triggers: set[str] | None,
    saved_count: int,
    max_replays: int | None,
) -> bool:
    """Decide whether a finished episode should be captured as a JSON replay."""
    if max_replays is not None and saved_count >= max_replays:
        return False
    if replay_triggers is None:
        return True
    if end_reason is not None and end_reason in replay_triggers:
        return True
    singular = {"wins": "win", "losses": "loss", "draws": "draw"}.get(outcome, outcome)
    return outcome in replay_triggers or singular in replay_triggers


class _EpisodeTracker:
    """Accumulates one episode: its return, length, optional breakdown, policy health, and trace."""

    def __init__(
        self,
        index: int,
        *,
        seed: int | None,
        seat: int | None,
        agent_player: Any,
        track_breakdown: bool,
        keep_trace: bool,
        track_policy_health: bool = False,
        gamma: float | None = None,
        turn_discounting: bool = False,
    ) -> None:
        self.index = index
        self.seed = seed
        self.seat = seat
        self.agent_player = agent_player
        self.reward = 0.0
        self.length = 0
        # Steps of a deterministic eval sampled because the env rejected the step before (see _predict_step).
        self.resampled_actions = 0
        # The return the critic is trained to predict at the first state:
        # discounted by ``gamma`` per step, or per turn end under turn
        # discounting. None when the model's gamma is unknown.
        self._gamma = gamma
        self._turn_discounting = bool(turn_discounting)
        self._discount = 1.0
        self.discounted_return: float | None = 0.0 if gamma is not None else None
        self.action_counts = {name: 0 for name in ACTION_TYPE_NAMES} if track_breakdown else None
        self.reward_components = {name: 0.0 for name in REWARD_COMPONENTS} if track_breakdown else None
        self.trace: list[dict] | None = [] if keep_trace else None
        self.track_policy_health = bool(track_policy_health)
        self.norm_entropy_sum = 0.0
        self.top1_prob_sum = 0.0
        self.top1_margin_sum = 0.0
        self.multi_legal_steps = 0
        self.greedy_disagreements = 0
        # Decisions with a choice at which the argmax was entry 0 of the flat
        # action table; None outside flat_discrete.
        self.greedy_first_actions: int | None = None
        self.diag_steps = 0
        self.value_pred_sum = 0.0
        self.value_pred_steps = 0
        self.initial_value_pred: float | None = None

    def on_step(
        self,
        action: Any,
        reward: Any,
        terminated: bool,
        truncated: bool,
        info: Mapping[str, Any],
        *,
        diag: Mapping[str, Any] | None = None,
        resampled: bool = False,
    ) -> None:
        self.reward += float(reward)
        self.length += 1
        self.resampled_actions += int(resampled)
        if self._gamma is not None and self.discounted_return is not None:
            self.discounted_return += self._discount * float(reward)
            # ppo_extensions.TurnDiscountedMaskablePPO treats a step without the flag as a turn end.
            if not self._turn_discounting or info.get("is_turn_end", True):
                self._discount *= self._gamma
        if diag is not None:
            self.diag_steps += 1
            if diag.get("greedy_disagreed"):
                self.greedy_disagreements += 1
            norm_h = diag.get("norm_entropy")
            if norm_h is not None:
                self.multi_legal_steps += 1
                self.norm_entropy_sum += float(norm_h)
                if diag.get("top1_prob") is not None:
                    self.top1_prob_sum += float(diag["top1_prob"])
                if diag.get("top1_margin") is not None:
                    self.top1_margin_sum += float(diag["top1_margin"])
                if diag.get("greedy_first_action") is not None:
                    self.greedy_first_actions = (self.greedy_first_actions or 0) + int(diag["greedy_first_action"])
            val_pred = diag.get("value_pred")
            if val_pred is not None:
                v = float(val_pred)
                if self.initial_value_pred is None:
                    self.initial_value_pred = v
                self.value_pred_sum += v
                self.value_pred_steps += 1
        if self.action_counts is not None and self.reward_components is not None:
            name = _action_type_name(info.get("action_type"))
            if name is not None:
                self.action_counts[name] += 1
            for k, v in info.get("reward_breakdown", {}).items():
                if k in self.reward_components:
                    self.reward_components[k] += float(v)
        if self.trace is not None:
            at_idx = info.get("action_type")
            action_arr = np.asarray(action)
            if action_arr.ndim == 0:
                logged_action: int | list[int] = int(action_arr.item())
            elif action_arr.size == 1:
                logged_action = int(action_arr.reshape(-1)[0])
            else:
                logged_action = [int(v) for v in action_arr.reshape(-1)]
            self.trace.append(
                {
                    "step": self.length,
                    "action_index": logged_action,
                    "action_type": int(at_idx) if isinstance(at_idx, (int, np.integer)) else None,
                    "action_type_name": _action_type_name(at_idx),
                    "unit_type": info.get("unit_type"),
                    "turn": int(info.get("turn", 0)),
                    "valid_action": bool(info.get("valid_action", False)),
                    "resampled": bool(resampled),
                    "n_legal_actions": int(info.get("n_legal_actions", 0)),
                    "reward": float(reward),
                    "reward_breakdown": {k: float(v) for k, v in info.get("reward_breakdown", {}).items()},
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                }
            )

    def finish(
        self,
        info: Mapping[str, Any],
        *,
        trace_dir: Path | None,
        trace_triggers: set,
        seat_tag: bool,
    ) -> dict[str, Any]:
        """The episode's record; dumps its trace when the end reason is a trigger."""
        episode_stats = info.get("episode_stats", {}) or {}
        winner = episode_stats.get("winner", info.get("winner"))
        agent_player = self.agent_player if self.agent_player is not None else 1
        if winner == agent_player:
            outcome = "wins"
        elif winner is not None:
            outcome = "losses"
        else:
            outcome = "draws"
        reason = info.get("end_reason")
        trace_path: str | None = None
        if self.trace is not None and reason in trace_triggers and trace_dir is not None:
            # Created lazily so eval blocks with no trigger-matching episode
            # leave no empty folder behind.
            trace_dir.mkdir(parents=True, exist_ok=True)
            seat_part = f"_seat{self.seat}" if seat_tag and self.seat is not None else ""
            trace_file = trace_dir / f"episode_{self.index:04d}{seat_part}_{reason}.jsonl"
            with trace_file.open("w") as fh:
                header = {
                    "episode_index": self.index,
                    "seed": self.seed,
                    "seat": self.seat,
                    "end_reason": reason,
                    "outcome": outcome,
                    "winner": winner,
                    "agent_player": int(agent_player) if agent_player is not None else None,
                    "ep_length": self.length,
                    "ep_reward": float(self.reward),
                    "final_turn": int(info.get("turn", 0)),
                }
                fh.write(json.dumps({"_header": header}) + "\n")
                for record in self.trace:
                    fh.write(json.dumps(record) + "\n")
            trace_path = str(trace_file)
        policy_health = (
            {
                "norm_entropy_sum": self.norm_entropy_sum,
                "top1_prob_sum": self.top1_prob_sum,
                "top1_margin_sum": self.top1_margin_sum,
                "multi_legal_steps": self.multi_legal_steps,
                "greedy_disagreements": self.greedy_disagreements,
                "greedy_first_actions": self.greedy_first_actions,
                "diag_steps": self.diag_steps,
                "value_pred_sum": self.value_pred_sum,
                "value_pred_steps": self.value_pred_steps,
                "initial_value_pred": self.initial_value_pred,
                "discounted_return": self.discounted_return,
            }
            if self.track_policy_health and self.diag_steps > 0
            else None
        )
        return {
            "index": self.index,
            "seat": int(agent_player) if isinstance(agent_player, (int, np.integer)) else agent_player,
            "reward": self.reward,
            "length": self.length,
            "resampled_actions": self.resampled_actions,
            "turn": int(info.get("turn", 0)),
            "outcome": outcome,
            "end_reason": reason,
            "episode_stats": episode_stats,
            "action_counts": self.action_counts,
            "reward_components": self.reward_components,
            "policy_health": policy_health,
            "trace_path": trace_path,
        }


_SEAT_COMBAT_KEYS = (*COMBAT_STAT_KEYS, *COUNTER_COMBAT_STAT_KEYS)


def _outcome_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Win / loss / draw counts and rates (plus mean reward) of ``records``."""
    n = len(records)
    wins = sum(1 for r in records if r["outcome"] == "wins")
    losses = sum(1 for r in records if r["outcome"] == "losses")
    draws = n - wins - losses
    return {
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "episodes": n,
        "win_rate": wins / n if n else 0.0,
        "loss_rate": losses / n if n else 0.0,
        "draw_rate": draws / n if n else 0.0,
        "avg_reward": float(np.mean([r["reward"] for r in records])) if n else 0.0,
    }


def _seat_tactical_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-seat tactical breakdown (lengths, turns, end reasons, builds, captures, combat)."""
    n = len(records)
    seat_end_reasons = {reason: 0 for reason in END_REASONS}
    seat_units = {ut: 0 for ut in UNIT_TYPE_LETTERS}
    seat_captures = {k: 0 for k in CAPTURE_TYPES}
    seat_combat = {k: 0.0 for k in _SEAT_COMBAT_KEYS}
    for rec in records:
        reason = rec.get("end_reason")
        if reason in seat_end_reasons:
            seat_end_reasons[reason] += 1
        ep_stats = rec.get("episode_stats") or {}
        for ut, count in (ep_stats.get("units_built") or {}).items():
            if ut in seat_units:
                seat_units[ut] += int(count)
        for key in CAPTURE_TYPES:
            val = (ep_stats.get("captures_by_type") or {}).get(key)
            if val is not None:
                seat_captures[key] += int(val)
        for key in _SEAT_COMBAT_KEYS:
            val = ep_stats.get(key)
            if val is not None:
                seat_combat[key] += float(val)
    return {
        "episodes": n,
        "avg_length": float(np.mean([r["length"] for r in records])) if n else 0.0,
        "avg_turns": float(np.mean([r["turn"] for r in records])) if n else 0.0,
        "end_reasons": seat_end_reasons,
        "units_built": seat_units,
        "captures_by_type": seat_captures,
        "combat_stats": seat_combat,
    }


def _value_target_name(n_discounted: int, n_episodes: int) -> str | None:
    """What ``value_mae`` / ``value_bias`` compared V(s0) with, over the episodes that have a value."""
    if n_episodes <= 0:
        return None
    if n_discounted == n_episodes:
        return "discounted"
    return "undiscounted" if n_discounted == 0 else "mixed"


def _aggregate(
    records: Sequence[Mapping[str, Any]],
    *,
    track_breakdown: bool,
    traced: bool,
    track_policy_health: bool = False,
    replays: Sequence[str] | None = None,
) -> dict[str, Any]:
    """The evaluation result for per-episode ``records`` (in episode order)."""
    n_episodes = len(records)
    outcome_reasons = {f"{outcome}_by_{reason}": 0 for outcome in ("wins", "losses", "draws") for reason in END_REASONS}
    end_reasons = {reason: 0 for reason in END_REASONS}
    units_built = {ut: 0 for ut in UNIT_TYPE_LETTERS}
    combat_stats = {k: 0.0 for k in ALL_COMBAT_STAT_KEYS}
    ability_stats = {k: 0 for k in ABILITY_STAT_KEYS}
    captures_by_type = {k: 0 for k in CAPTURE_TYPES}
    seize_available_steps_total = 0
    steps_total = 0
    max_legal_actions = 0
    truncated_steps_total = 0
    peak_own_units = 0
    own_units_sum_total = 0
    peak_gold_banked = 0.0
    gold_banked_sum_total = 0.0
    # Episode-averaged (unweighted across episodes) accumulators so one
    # 4,700-step stall draw cannot drown out twenty 200-step wins.
    ep_own_units_rates: list[float] = []
    ep_gold_banked_rates: list[float] = []
    ep_seize_avail_rates: list[float] = []
    ep_flat_trunc_rates: list[float] = []
    # Tactical tempo and passivity accumulators.
    first_capture_turns: list[int] = []
    first_combat_turns: list[int] = []
    opening_orders: dict[str, int] = {}
    agent_turns_total = 0
    passive_turns_total = 0
    action_counts = {name: 0 for name in ACTION_TYPE_NAMES}
    reward_components = {name: 0.0 for name in REWARD_COMPONENTS}
    # The same components per outcome, and the sum of each episode's
    # magnitude: the eval-level sums alone cannot say whether shaping pays
    # for a draw (net shaping per draw) or how much of the return is shaping
    # when positive and negative episodes cancel (review §2.1).
    components_by_outcome = {
        outcome: {"episodes": 0, **{name: 0.0 for name in REWARD_COMPONENTS}} for outcome in ("wins", "draws", "losses")
    }
    components_abs = {name: 0.0 for name in REWARD_COMPONENTS}
    # Structures the opponent captured: neutral ones (a race lost) and the
    # agent's own (ground lost). episode_stats counts them per episode.
    opponent_captures = {"neutral": 0, "owned": 0}
    # Policy-health & value-calibration accumulators.
    ph_norm_entropy_sum = 0.0
    ph_top1_prob_sum = 0.0
    ph_top1_margin_sum = 0.0
    ph_multi_steps = 0
    ph_disagree = 0
    ph_first_actions: int | None = None
    ph_diag_steps = 0
    ph_val_sum = 0.0
    ph_val_steps = 0
    ph_init_vals: list[float] = []
    ph_init_abs_err: list[float] = []
    ph_init_err: list[float] = []
    ph_discounted_targets = 0

    for rec in records:
        reason = rec["end_reason"]
        if reason in END_REASONS:
            end_reasons[reason] += 1
            outcome_reasons[f"{rec['outcome']}_by_{reason}"] += 1
        episode_stats = rec["episode_stats"]
        # Older envs that don't populate these keys contribute zeros.
        for ut, count in (episode_stats.get("units_built") or {}).items():
            if ut in units_built:
                units_built[ut] += int(count)
        for key in ALL_COMBAT_STAT_KEYS:
            val = episode_stats.get(key)
            if val is not None:
                combat_stats[key] += float(val)
        for key in ABILITY_STAT_KEYS:
            val = episode_stats.get(key)
            if val is not None:
                ability_stats[key] += int(val)
        ep_captures_by_type = episode_stats.get("captures_by_type") or {}
        for key in CAPTURE_TYPES:
            val = ep_captures_by_type.get(key)
            if val is not None:
                captures_by_type[key] += int(val)
        # Action-space diagnostics: ``seize_available_steps`` / total steps is
        # the fraction of decision points where a capture was legal;
        # ``max_legal_actions`` is the peak legal-set size (flat_discrete
        # truncation guardrail); ``truncated_steps`` counts decision points
        # whose flat table was cut to max_flat_actions.
        ep_len = int(rec["length"])
        ep_seize_steps = int(episode_stats.get("seize_available_steps", 0) or 0)
        ep_trunc_steps = int(episode_stats.get("truncated_steps", 0) or 0)
        ep_own_units_sum = int(episode_stats.get("own_units_sum", 0) or 0)
        ep_gold_sum = float(episode_stats.get("gold_banked_sum", 0.0) or 0.0)
        seize_available_steps_total += ep_seize_steps
        steps_total += ep_len
        max_legal_actions = max(max_legal_actions, int(episode_stats.get("max_legal_actions", 0) or 0))
        truncated_steps_total += ep_trunc_steps
        # Army economy: a high peak army with near-zero banked gold is the
        # economy-funds-mass signature.
        peak_own_units = max(peak_own_units, int(episode_stats.get("peak_own_units", 0) or 0))
        own_units_sum_total += ep_own_units_sum
        peak_gold_banked = max(peak_gold_banked, float(episode_stats.get("peak_gold_banked", 0.0) or 0.0))
        gold_banked_sum_total += ep_gold_sum
        if ep_len > 0:
            ep_own_units_rates.append(ep_own_units_sum / ep_len)
            ep_gold_banked_rates.append(ep_gold_sum / ep_len)
            ep_seize_avail_rates.append(ep_seize_steps / ep_len)
            ep_flat_trunc_rates.append(ep_trunc_steps / ep_len)
        else:
            ep_own_units_rates.append(0.0)
            ep_gold_banked_rates.append(0.0)
            ep_seize_avail_rates.append(0.0)
            ep_flat_trunc_rates.append(0.0)
        fc = episode_stats.get("first_capture_turn")
        if fc is not None:
            first_capture_turns.append(int(fc))
        fk = episode_stats.get("first_combat_turn")
        if fk is not None:
            first_combat_turns.append(int(fk))
        obo = episode_stats.get("opening_build_order")
        if obo:
            obo_key = "-".join(str(u) for u in obo)
            opening_orders[obo_key] = opening_orders.get(obo_key, 0) + 1
        agent_turns_total += int(episode_stats.get("agent_turns", 0) or 0)
        passive_turns_total += int(episode_stats.get("passive_turns", 0) or 0)
        opponent_captures["neutral"] += int(episode_stats.get("structures_lost_neutral", 0) or 0)
        opponent_captures["owned"] += int(episode_stats.get("structures_lost_owned", 0) or 0)
        if track_breakdown:
            for name, count in (rec["action_counts"] or {}).items():
                action_counts[name] += count
            by_outcome = components_by_outcome.get(rec["outcome"])
            if by_outcome is not None:
                by_outcome["episodes"] += 1
            for name, value in (rec["reward_components"] or {}).items():
                reward_components[name] += value
                if name in components_abs:
                    components_abs[name] += abs(float(value))
                    if by_outcome is not None:
                        by_outcome[name] += float(value)
        ph = rec.get("policy_health")
        if isinstance(ph, Mapping):
            ph_norm_entropy_sum += float(ph.get("norm_entropy_sum", 0.0))
            ph_top1_prob_sum += float(ph.get("top1_prob_sum", 0.0))
            ph_top1_margin_sum += float(ph.get("top1_margin_sum", 0.0))
            ph_multi_steps += int(ph.get("multi_legal_steps", 0))
            ph_disagree += int(ph.get("greedy_disagreements", 0))
            if ph.get("greedy_first_actions") is not None:
                ph_first_actions = (ph_first_actions or 0) + int(ph["greedy_first_actions"])
            ph_diag_steps += int(ph.get("diag_steps", 0))
            ph_val_sum += float(ph.get("value_pred_sum", 0.0))
            ph_val_steps += int(ph.get("value_pred_steps", 0))
            init_v = ph.get("initial_value_pred")
            if init_v is not None:
                v0 = float(init_v)
                # V(s0) estimates the discounted return; the undiscounted
                # episode reward is only the fallback for a model whose
                # gamma is unknown (``value_target`` says which was used).
                target = ph.get("discounted_return")
                if target is not None:
                    ph_discounted_targets += 1
                else:
                    target = rec["reward"]
                ph_init_vals.append(v0)
                ph_init_abs_err.append(abs(v0 - float(target)))
                ph_init_err.append(v0 - float(target))

    rewards_arr = np.array([r["reward"] for r in records], dtype=float)
    lengths_arr = np.array([r["length"] for r in records], dtype=float)
    turns_arr = np.array([r["turn"] for r in records], dtype=float)
    summary = _outcome_summary(records)

    # Per-seat outcomes (exact lean contract) and tactical breakdowns.
    by_seat: dict[str, dict[str, Any]] = {}
    by_seat_details: dict[str, dict[str, Any]] = {}
    for seat in sorted({r["seat"] for r in records if r["seat"] is not None}, key=str):
        seat_records = [r for r in records if r["seat"] == seat]
        by_seat[str(seat)] = _outcome_summary(seat_records)
        by_seat_details[str(seat)] = _seat_tactical_summary(seat_records)

    sorted_openings = dict(sorted(opening_orders.items(), key=lambda kv: (-kv[1], kv[0])))

    result: dict[str, Any] = {
        "win_rate": summary["win_rate"],
        "avg_reward": float(rewards_arr.mean()) if n_episodes > 0 else 0.0,
        "std_reward": float(rewards_arr.std()) if n_episodes > 0 else 0.0,
        "avg_length": float(lengths_arr.mean()) if n_episodes > 0 else 0.0,
        "std_length": float(lengths_arr.std()) if n_episodes > 0 else 0.0,
        "avg_turns": float(turns_arr.mean()) if n_episodes > 0 else 0.0,
        "std_turns": float(turns_arr.std()) if n_episodes > 0 else 0.0,
        "wins": summary["wins"],
        "losses": summary["losses"],
        "draws": summary["draws"],
        "episodes": n_episodes,
        # Draws reported on their own, not folded into "not a win".
        "loss_rate": summary["loss_rate"],
        "draw_rate": summary["draw_rate"],
        "rewards": [float(r["reward"]) for r in records],
        "lengths": [int(r["length"]) for r in records],
        "invalid_actions": [int(r["episode_stats"].get("invalid_actions", 0)) for r in records],
        # Per episode: greedy-eval steps sampled after a rejected action (_predict_step's ``resample``).
        "resampled_actions": [int(r.get("resampled_actions", 0)) for r in records],
        "turns": [int(r["turn"]) for r in records],
        "outcomes": [str(r["outcome"]) for r in records],
        "seats": [r["seat"] for r in records],
        "by_seat": by_seat,
        "by_seat_details": by_seat_details,
        "end_reasons": end_reasons,
        "outcome_reasons": outcome_reasons,
        "units_built": units_built,
        "combat_stats": combat_stats,
        "ability_stats": ability_stats,
        "captures_by_type": captures_by_type,
        "seize_available_rate": (seize_available_steps_total / steps_total) if steps_total > 0 else 0.0,
        "max_legal_actions": int(max_legal_actions),
        "flat_truncated_rate": (truncated_steps_total / steps_total) if steps_total > 0 else 0.0,
        "peak_own_units": int(peak_own_units),
        "mean_own_units": (own_units_sum_total / steps_total) if steps_total > 0 else 0.0,
        "peak_gold_banked": float(peak_gold_banked),
        "mean_gold_banked": (gold_banked_sum_total / steps_total) if steps_total > 0 else 0.0,
        "ep_seize_available_rate": float(np.mean(ep_seize_avail_rates)) if n_episodes > 0 else 0.0,
        "ep_flat_truncated_rate": float(np.mean(ep_flat_trunc_rates)) if n_episodes > 0 else 0.0,
        "ep_mean_own_units": float(np.mean(ep_own_units_rates)) if n_episodes > 0 else 0.0,
        "ep_mean_gold_banked": float(np.mean(ep_gold_banked_rates)) if n_episodes > 0 else 0.0,
        "agent_turns": int(agent_turns_total),
        "passive_turns": int(passive_turns_total),
        "passive_turn_rate": (passive_turns_total / agent_turns_total) if agent_turns_total > 0 else 0.0,
        "episodes_with_capture": len(first_capture_turns),
        "mean_first_capture_turn": float(np.mean(first_capture_turns)) if first_capture_turns else None,
        "episodes_with_combat": len(first_combat_turns),
        "mean_first_combat_turn": float(np.mean(first_combat_turns)) if first_combat_turns else None,
        "opening_build_orders": sorted_openings,
        "opponent_captures": opponent_captures,
    }
    if track_breakdown:
        result["action_counts"] = action_counts
        result["reward_components"] = reward_components
        result["reward_components_by_outcome"] = components_by_outcome
        result["reward_components_abs"] = components_abs
    if track_policy_health and ph_diag_steps > 0:
        n_val_eps = len(ph_init_vals)
        result["policy_health"] = {
            "mean_norm_entropy": (ph_norm_entropy_sum / ph_multi_steps) if ph_multi_steps > 0 else None,
            "mean_top1_prob": (ph_top1_prob_sum / ph_multi_steps) if ph_multi_steps > 0 else None,
            "mean_top1_margin": (ph_top1_margin_sum / ph_multi_steps) if ph_multi_steps > 0 else None,
            "greedy_disagreement_rate": (ph_disagree / ph_diag_steps) if ph_diag_steps > 0 else 0.0,
            "greedy_first_action_rate": ph_first_actions / ph_multi_steps if ph_first_actions is not None else None,
            "mean_value_pred": (ph_val_sum / ph_val_steps) if ph_val_steps > 0 else None,
            "mean_initial_value_pred": float(np.mean(ph_init_vals)) if n_val_eps > 0 else None,
            "value_mae": float(np.mean(ph_init_abs_err)) if n_val_eps > 0 else None,
            "value_bias": float(np.mean(ph_init_err)) if n_val_eps > 0 else None,
            "value_target": _value_target_name(ph_discounted_targets, n_val_eps),
            "n_decision_steps_multi": int(ph_multi_steps),
            "n_steps": int(ph_diag_steps),
            "n_value_steps": int(ph_val_steps),
            "n_episodes_with_value": int(n_val_eps),
        }
    if traced:
        result["traces"] = [r["trace_path"] for r in records if r["trace_path"] is not None]
    if replays is not None:
        result["replays"] = list(replays)
    return result


def _merged_value_target(p1: Mapping[str, Any], n1: int, p2: Mapping[str, Any], n2: int) -> str | None:
    """``value_target`` of two merged policy-health blocks (``n``: their episodes with a value)."""
    targets = {p.get("value_target") for p, n in ((p1, n1), (p2, n2)) if n > 0}
    if not targets:
        return None
    return targets.pop() if len(targets) == 1 else "mixed"


def merge_eval_results(first: Mapping[str, Any], second: Mapping[str, Any]) -> dict[str, Any]:
    """Combine two disjoint evaluation result dicts into one exact aggregate.

    Used by progressive screening (:class:`PeriodicEvalCallback`): when a fast
    screen passes its upper confidence bound, the remaining episodes run on
    disjoint seeds and are merged here so the combined metrics match a single
    full-size evaluation across all fields.
    """
    n1 = int(first.get("episodes", int(first.get("wins", 0)) + int(first.get("losses", 0)) + int(first.get("draws", 0))))
    n2 = int(second.get("episodes", int(second.get("wins", 0)) + int(second.get("losses", 0)) + int(second.get("draws", 0))))
    if n1 <= 0:
        return dict(second)
    if n2 <= 0:
        return dict(first)

    rewards = [*(first.get("rewards") or []), *(second.get("rewards") or [])]
    lengths = [*(first.get("lengths") or []), *(second.get("lengths") or [])]
    invalid_actions = [*(first.get("invalid_actions") or []), *(second.get("invalid_actions") or [])]
    resampled_actions = [*(first.get("resampled_actions") or []), *(second.get("resampled_actions") or [])]
    turns = [*(first.get("turns") or []), *(second.get("turns") or [])]
    outcomes = [*(first.get("outcomes") or []), *(second.get("outcomes") or [])]
    seats = [*(first.get("seats") or []), *(second.get("seats") or [])]

    wins = int(first.get("wins", 0)) + int(second.get("wins", 0))
    losses = int(first.get("losses", 0)) + int(second.get("losses", 0))
    draws = int(first.get("draws", 0)) + int(second.get("draws", 0))
    total_eps = n1 + n2

    rewards_arr = np.asarray(rewards, dtype=float)
    lengths_arr = np.asarray(lengths, dtype=float)
    turns_arr = np.asarray(turns, dtype=float)

    def _sum_two_maps(d1: Mapping[str, Any] | None, d2: Mapping[str, Any] | None, *, as_float: bool = False) -> dict[str, Any]:
        m1 = d1 or {}
        m2 = d2 or {}
        merged_map: dict[str, Any] = {}
        for k in dict.fromkeys((*m1.keys(), *m2.keys())):
            v = (float(m1.get(k, 0)) if as_float else int(m1.get(k, 0))) + (
                float(m2.get(k, 0)) if as_float else int(m2.get(k, 0))
            )
            merged_map[k] = v
        return merged_map

    def _sum_dicts(key: str, *, as_float: bool = False) -> dict[str, Any]:
        return _sum_two_maps(first.get(key), second.get(key), as_float=as_float)

    by_seat_1 = first.get("by_seat") or {}
    by_seat_2 = second.get("by_seat") or {}
    by_seat: dict[str, dict[str, Any]] = {}
    for seat_key in sorted(set(by_seat_1.keys()) | set(by_seat_2.keys()), key=str):
        s1 = by_seat_1.get(seat_key)
        s2 = by_seat_2.get(seat_key)
        if s1 and s2:
            sw = int(s1.get("wins", 0)) + int(s2.get("wins", 0))
            sl = int(s1.get("losses", 0)) + int(s2.get("losses", 0))
            sd = int(s1.get("draws", 0)) + int(s2.get("draws", 0))
            sn1 = int(s1.get("episodes", 0))
            sn2 = int(s2.get("episodes", 0))
            sn = sn1 + sn2
            avg_r = (float(s1.get("avg_reward", 0.0)) * sn1 + float(s2.get("avg_reward", 0.0)) * sn2) / sn if sn > 0 else 0.0
            by_seat[str(seat_key)] = {
                "wins": sw,
                "losses": sl,
                "draws": sd,
                "episodes": sn,
                "win_rate": sw / sn if sn else 0.0,
                "loss_rate": sl / sn if sn else 0.0,
                "draw_rate": sd / sn if sn else 0.0,
                "avg_reward": avg_r,
            }
        elif s1:
            by_seat[str(seat_key)] = dict(s1)
        elif s2:
            by_seat[str(seat_key)] = dict(s2)

    by_seat_det_1 = first.get("by_seat_details") or {}
    by_seat_det_2 = second.get("by_seat_details") or {}
    by_seat_details: dict[str, dict[str, Any]] = {}
    for seat_key in sorted(set(by_seat_det_1.keys()) | set(by_seat_det_2.keys()), key=str):
        d1 = by_seat_det_1.get(seat_key)
        d2 = by_seat_det_2.get(seat_key)
        if d1 and d2:
            dn1 = int(d1.get("episodes", 0))
            dn2 = int(d2.get("episodes", 0))
            dn = dn1 + dn2
            by_seat_details[str(seat_key)] = {
                "episodes": dn,
                "avg_length": (
                    (float(d1.get("avg_length", 0.0)) * dn1 + float(d2.get("avg_length", 0.0)) * dn2) / dn if dn > 0 else 0.0
                ),
                "avg_turns": (
                    (float(d1.get("avg_turns", 0.0)) * dn1 + float(d2.get("avg_turns", 0.0)) * dn2) / dn if dn > 0 else 0.0
                ),
                "end_reasons": _sum_two_maps(d1.get("end_reasons"), d2.get("end_reasons")),
                "units_built": _sum_two_maps(d1.get("units_built"), d2.get("units_built")),
                "captures_by_type": _sum_two_maps(d1.get("captures_by_type"), d2.get("captures_by_type")),
                "combat_stats": _sum_two_maps(d1.get("combat_stats"), d2.get("combat_stats"), as_float=True),
            }
        elif d1:
            by_seat_details[str(seat_key)] = dict(d1)
        elif d2:
            by_seat_details[str(seat_key)] = dict(d2)

    steps1 = int(sum(first.get("lengths") or ()))
    steps2 = int(sum(second.get("lengths") or ()))
    steps_total = steps1 + steps2

    def _weighted_step_rate(key: str) -> float:
        if steps_total <= 0:
            return 0.0
        return (float(first.get(key, 0.0)) * steps1 + float(second.get(key, 0.0)) * steps2) / steps_total

    def _weighted_ep_rate(key: str) -> float:
        return (float(first.get(key, 0.0)) * n1 + float(second.get(key, 0.0)) * n2) / total_eps

    avg_reward = (
        float(rewards_arr.mean())
        if rewards_arr.size > 0
        else (float(first.get("avg_reward", 0.0)) * n1 + float(second.get("avg_reward", 0.0)) * n2) / total_eps
    )
    avg_length = (
        float(lengths_arr.mean())
        if lengths_arr.size > 0
        else (float(first.get("avg_length", 0.0)) * n1 + float(second.get("avg_length", 0.0)) * n2) / total_eps
    )
    avg_turns = (
        float(turns_arr.mean())
        if turns_arr.size > 0
        else (float(first.get("avg_turns", 0.0)) * n1 + float(second.get("avg_turns", 0.0)) * n2) / total_eps
    )

    agent_turns = int(first.get("agent_turns", 0)) + int(second.get("agent_turns", 0))
    passive_turns = int(first.get("passive_turns", 0)) + int(second.get("passive_turns", 0))

    def _merge_conditional_mean(count_key: str, mean_key: str) -> tuple[int, float | None]:
        c1 = int(first.get(count_key, 0) or 0)
        c2 = int(second.get(count_key, 0) or 0)
        c = c1 + c2
        if c <= 0:
            return 0, None
        m1 = float(first.get(mean_key) or 0.0)
        m2 = float(second.get(mean_key) or 0.0)
        return c, (m1 * c1 + m2 * c2) / c

    ep_cap, mean_fc = _merge_conditional_mean("episodes_with_capture", "mean_first_capture_turn")
    ep_comb, mean_fk = _merge_conditional_mean("episodes_with_combat", "mean_first_combat_turn")
    openings_raw = _sum_dicts("opening_build_orders")
    sorted_openings = dict(sorted(openings_raw.items(), key=lambda kv: (-int(kv[1]), str(kv[0]))))

    merged: dict[str, Any] = {
        "win_rate": wins / total_eps,
        "avg_reward": avg_reward,
        "std_reward": float(rewards_arr.std()) if rewards_arr.size > 0 else 0.0,
        "avg_length": avg_length,
        "std_length": float(lengths_arr.std()) if lengths_arr.size > 0 else 0.0,
        "avg_turns": avg_turns,
        "std_turns": float(turns_arr.std()) if turns_arr.size > 0 else 0.0,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "episodes": total_eps,
        "loss_rate": losses / total_eps,
        "draw_rate": draws / total_eps,
        "rewards": rewards,
        "lengths": lengths,
        "invalid_actions": invalid_actions,
        "resampled_actions": resampled_actions,
        "turns": turns,
        "outcomes": outcomes,
        "seats": seats,
        "by_seat": by_seat,
        "by_seat_details": by_seat_details,
        "end_reasons": _sum_dicts("end_reasons"),
        "outcome_reasons": _sum_dicts("outcome_reasons"),
        "units_built": _sum_dicts("units_built"),
        "combat_stats": _sum_dicts("combat_stats", as_float=True),
        "ability_stats": _sum_dicts("ability_stats"),
        "captures_by_type": _sum_dicts("captures_by_type"),
        "seize_available_rate": _weighted_step_rate("seize_available_rate"),
        "max_legal_actions": max(int(first.get("max_legal_actions", 0)), int(second.get("max_legal_actions", 0))),
        "flat_truncated_rate": _weighted_step_rate("flat_truncated_rate"),
        "peak_own_units": max(int(first.get("peak_own_units", 0)), int(second.get("peak_own_units", 0))),
        "mean_own_units": _weighted_step_rate("mean_own_units"),
        "peak_gold_banked": max(float(first.get("peak_gold_banked", 0.0)), float(second.get("peak_gold_banked", 0.0))),
        "mean_gold_banked": _weighted_step_rate("mean_gold_banked"),
        "ep_seize_available_rate": _weighted_ep_rate("ep_seize_available_rate"),
        "ep_flat_truncated_rate": _weighted_ep_rate("ep_flat_truncated_rate"),
        "ep_mean_own_units": _weighted_ep_rate("ep_mean_own_units"),
        "ep_mean_gold_banked": _weighted_ep_rate("ep_mean_gold_banked"),
        "agent_turns": agent_turns,
        "passive_turns": passive_turns,
        "passive_turn_rate": (passive_turns / agent_turns) if agent_turns > 0 else 0.0,
        "episodes_with_capture": ep_cap,
        "mean_first_capture_turn": mean_fc,
        "episodes_with_combat": ep_comb,
        "mean_first_combat_turn": mean_fk,
        "opening_build_orders": sorted_openings,
        "opponent_captures": _sum_dicts("opponent_captures"),
    }

    if "action_counts" in first or "action_counts" in second:
        merged["action_counts"] = _sum_dicts("action_counts")
    if "reward_components" in first or "reward_components" in second:
        merged["reward_components"] = _sum_dicts("reward_components", as_float=True)
    if "reward_components_abs" in first or "reward_components_abs" in second:
        merged["reward_components_abs"] = _sum_dicts("reward_components_abs", as_float=True)
    if "reward_components_by_outcome" in first or "reward_components_by_outcome" in second:
        cbo1 = first.get("reward_components_by_outcome") or {}
        cbo2 = second.get("reward_components_by_outcome") or {}
        cbo: dict[str, dict[str, Any]] = {}
        for outcome in ("wins", "draws", "losses"):
            o1 = cbo1.get(outcome) or {}
            o2 = cbo2.get(outcome) or {}
            cbo[outcome] = {
                "episodes": int(o1.get("episodes", 0)) + int(o2.get("episodes", 0)),
                **{name: float(o1.get(name, 0.0)) + float(o2.get(name, 0.0)) for name in REWARD_COMPONENTS},
            }
        merged["reward_components_by_outcome"] = cbo
    if "policy_health" in first or "policy_health" in second:
        p1 = first.get("policy_health") or {}
        p2 = second.get("policy_health") or {}
        ms1 = int(p1.get("n_decision_steps_multi", 0) or 0)
        ms2 = int(p2.get("n_decision_steps_multi", 0) or 0)
        ms = ms1 + ms2
        st1 = int(p1.get("n_steps", 0) or 0)
        st2 = int(p2.get("n_steps", 0) or 0)
        st = st1 + st2
        vs1 = int(p1.get("n_value_steps", 0) or 0)
        vs2 = int(p2.get("n_value_steps", 0) or 0)
        vs = vs1 + vs2
        ve1 = int(p1.get("n_episodes_with_value", 0) or 0)
        ve2 = int(p2.get("n_episodes_with_value", 0) or 0)
        ve = ve1 + ve2

        def _wavg(k: str, w1: int, w2: int, wtot: int) -> float | None:
            if wtot <= 0:
                return None
            return (float(p1.get(k) or 0.0) * w1 + float(p2.get(k) or 0.0) * w2) / wtot

        merged["policy_health"] = {
            "mean_norm_entropy": _wavg("mean_norm_entropy", ms1, ms2, ms),
            "mean_top1_prob": _wavg("mean_top1_prob", ms1, ms2, ms),
            "mean_top1_margin": _wavg("mean_top1_margin", ms1, ms2, ms),
            "greedy_disagreement_rate": _wavg("greedy_disagreement_rate", st1, st2, st) or 0.0,
            # None (multi_discrete, or no decision with a choice) unless a block measured it.
            "greedy_first_action_rate": (
                _wavg("greedy_first_action_rate", ms1, ms2, ms)
                if any(p.get("greedy_first_action_rate") is not None for p in (p1, p2))
                else None
            ),
            "mean_value_pred": _wavg("mean_value_pred", vs1, vs2, vs),
            "mean_initial_value_pred": _wavg("mean_initial_value_pred", ve1, ve2, ve),
            "value_mae": _wavg("value_mae", ve1, ve2, ve),
            "value_bias": _wavg("value_bias", ve1, ve2, ve),
            "value_target": _merged_value_target(p1, ve1, p2, ve2),
            "n_decision_steps_multi": ms,
            "n_steps": st,
            "n_value_steps": vs,
            "n_episodes_with_value": ve,
        }
    if "traces" in first or "traces" in second:
        merged["traces"] = [*(first.get("traces") or []), *(second.get("traces") or [])]
    if "replays" in first or "replays" in second:
        merged["replays"] = [*(first.get("replays") or []), *(second.get("replays") or [])]
    return merged


def _episode_plan(n_episodes: int, seats: Sequence[int] | None, pair_seat_seeds: bool = True) -> list[tuple[int | None, int]]:
    """Seat and seed offset for each episode, in seat-major order."""
    if seats is None:
        return [(None, i) for i in range(n_episodes)]
    seats = [int(s) for s in seats]
    if not seats or any(s not in (1, 2) for s in seats) or len(set(seats)) != len(seats):
        raise ValueError(f"seats must be a non-empty list of distinct seats from (1, 2), got {seats!r}")
    return [
        (seat, i if pair_seat_seeds else seat_index * n_episodes + i)
        for seat_index, seat in enumerate(seats)
        for i in range(n_episodes)
    ]


def _trace_settings(trace_dir: str | Path | None, trace_end_reasons: tuple | None) -> tuple[Path | None, set]:
    triggers = set(trace_end_reasons or ())
    if trace_dir is None or not triggers:
        return None, triggers
    return Path(trace_dir), triggers


def _value_discounting(model: Any) -> tuple[float | None, bool]:
    """``(gamma, turn_discounting)`` of the return ``model``'s critic is trained on; gamma None when unknown."""
    gamma = getattr(model, "gamma", None)
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)):
        return None, False
    try:
        from reinforcetactics.rl.ppo_extensions import TurnDiscountedMaskablePPO
    except ImportError:  # sb3-contrib is optional
        return float(gamma), False
    return float(gamma), isinstance(model, TurnDiscountedMaskablePPO)


def _agent_player_of(env: Any) -> Any:
    agent_player = getattr(env, "agent_player", None)
    if agent_player is None:
        agent_player = getattr(getattr(env, "unwrapped", None), "agent_player", 1)
    return agent_player


def evaluate_model(
    model: Any,
    env: Any,
    n_episodes: int = 50,
    deterministic: bool = True,
    seed: Any = None,
    track_breakdown: bool = False,
    trace_dir: str | Path | None = None,
    trace_end_reasons: tuple | None = ("max_steps_truncate",),
    seats: Sequence[int] | None = None,
    render: bool = False,
    replay_dir: str | Path | None = None,
    pair_seat_seeds: bool = True,
    *,
    track_policy_health: bool = False,
    replay_end_reasons: tuple[str, ...] | None = None,
    max_replays: int | None = None,
    index_offset: int = 0,
) -> dict[str, Any]:
    """
    Evaluate a trained model and return summary statistics.

    Works with both MaskablePPO (using action_masks) and standard PPO.
    The environment can be a raw gym env or an ActionMaskedEnv wrapper.

    Args:
        render: Render each step of this serial evaluation.
        replay_dir: Save game replays to this directory when supplied.
        replay_end_reasons: Optional tuple of end reasons or outcomes (e.g.
            ``("loss", "max_turns_draw", "max_steps_truncate")``) filtering
            which episodes save replays. ``None`` saves every episode.
        max_replays: Optional cap on the number of replays written per eval.
        track_policy_health: When True, collect normalized entropy, top-1
            probability/margin, greedy disagreement, and value calibration
            diagnostics under ``result["policy_health"]``. For flat_discrete,
            ``greedy_first_action_rate`` is the share of the decisions with
            more than one legal action at which the policy's most likely
            action was entry 0 of the legal-action table (None for
            multi_discrete): near 1, a greedy win rate is
            :class:`FirstActionPolicy`'s, not evidence of learned play.
            ``value_mae`` /
            ``value_bias`` compare V(s0) with the episode's return discounted
            the way the critic's target is (``model.gamma`` per step, or per
            turn end for a turn-discounted model; a truncated episode's
            bootstrap term is not included); ``value_target`` is
            ``"discounted"`` then, and ``"undiscounted"`` for a model
            without a ``gamma``, where the plain reward sum is used.
        index_offset: Added to every episode index used in trace and replay
            file names (and the records' ``index``). A caller that splits
            one evaluation over several calls sharing a ``trace_dir`` /
            ``replay_dir`` (progressive screening) passes the number of
            episodes already played, so a later block cannot overwrite an
            earlier block's files.
        model: Trained SB3 model (PPO, MaskablePPO, etc.)
        env: Gymnasium environment (single, not vectorized).
        n_episodes: Number of evaluation episodes (per seat when ``seats``
            is given).
        deterministic: Use deterministic actions. The curriculum's gate
            passes ``eval.eval_deterministic`` (False by default: the
            stochastic policy PPO trains). A step after a rejected action
            is sampled all the same (module docstring); ``resampled_actions``
            counts those steps per episode.
        seed: Optional integer seed. When provided, episode ``i`` is reset
            with ``seed + i`` so results are reproducible across runs; with
            ``deterministic=False`` the policy's samples then also come from
            a stream seeded per episode (:func:`policy_sampling_seed`), and
            torch's global generator is left as it was.
        track_breakdown: When True, also accumulate per-step
            ``info["action_type"]`` counts and ``info["reward_breakdown"]``
            sums across the evaluation, returned under ``action_counts``
            and ``reward_components``. Disabled by default to keep the hot
            path lean; the per-step ``info`` dict is read either way.
        seats: Seats to evaluate, e.g. ``[1, 2]``: ``n_episodes`` per seat
            with the env's seat set with
            ``set_agent_seat`` before each reset (and restored after).
            ``None`` plays the env's own seat (the historical behaviour).
        pair_seat_seeds: Reuse episode seeds in each seat. False assigns consecutive
            disjoint blocks to the seats for pooled outcome statistics.

    Returns:
        Dict with keys: win_rate, avg_reward, std_reward, avg_length,
        std_length, wins, losses, draws, episodes, rewards, lengths.

        ``rewards`` and ``lengths`` are the raw per-episode arrays (lists
        of plain floats / ints), exposed so callers can plot full
        distributions rather than only the mean ± std summary;
        ``outcomes`` and ``seats`` are the per-episode outcome
        (wins / losses / draws) and agent seat. ``draw_rate`` /
        ``loss_rate`` report draws apart from losses, and ``by_seat`` maps
        each seat played (as a string) to its wins / losses / draws /
        episodes / rates / avg_reward and tactical breakdown.

        When ``track_breakdown=True`` the dict also includes
        ``action_counts`` (dict keyed by ACTION_TYPE_NAMES, summed over
        every step of every episode) and ``reward_components`` (dict
        keyed by REWARD_COMPONENTS, summed analogously), plus
        ``reward_components_by_outcome`` (``{"wins"|"draws"|"losses":
        {"episodes": n, <component>: sum}}``, whose component sums add up
        to ``reward_components``) and ``reward_components_abs`` (per
        component, the sum over episodes of the episode's absolute value).

        Always includes ``opponent_captures`` (``{"neutral": n, "owned":
        n}``: structures the opponent seized from neutral / from the
        agent, summed over the episodes).

        Always includes ``seize_available_rate`` (fraction of decision
        points across all eval steps where a seize action was legal) and
        ``max_legal_actions`` (peak legal-action-set size over the eval) --
        action-space diagnostics for the capture bottleneck and the
        flat_discrete truncation guardrail respectively.

        When ``trace_dir`` is set, episodes whose ``info["end_reason"]``
        is in ``trace_end_reasons`` are dumped to JSON Lines at
        ``<trace_dir>/episode_<ep_idx>_<end_reason>.jsonl`` (with a
        ``_seat<k>`` tag when several seats are evaluated) -- one line
        per env step with the chosen action, env info, and reward.
        Default trigger captures only ``max_steps_truncate`` episodes
        (the stalling failure mode); pass an empty tuple to disable.
        The returned dict gains a ``traces`` list of dumped file paths.

    Raises:
        FlatActionVersionMismatch: A flat_discrete ``model`` whose decode
            table (``flat_action_version_of(model)``) differs from the
            env's: the evaluation would score actions the policy never
            chose. Build the env with the model's version.
    """
    # Imported here: gym_env pulls in the engine, and this module stays
    # importable on its own (see UNIT_TYPE_LETTERS).
    from reinforcetactics.rl.gym_env import check_flat_action_version

    check_flat_action_version(model, env, what="the evaluation env")
    plan = _episode_plan(n_episodes, seats, pair_seat_seeds)
    trace_dir_path, trace_triggers = _trace_settings(trace_dir, trace_end_reasons)
    replay_dir_path = Path(replay_dir) if replay_dir is not None else None
    replay_triggers = set(replay_end_reasons) if replay_end_reasons is not None else None
    seat_tag = seats is not None and len(seats) > 1
    # Only forward action masks to ``model.predict`` when the model itself
    # accepts them. Plain ``stable_baselines3.PPO.predict`` will raise
    # ``TypeError`` on an unexpected ``action_masks`` kwarg, which would
    # break eval of a vanilla PPO checkpoint behind a mask-exposing env
    # wrapper.
    has_action_masks = hasattr(env, "action_masks") and _model_accepts_action_masks(model)

    set_seat = getattr(env, "set_agent_seat", None) if seats is not None else None
    if seats is not None and set_seat is None and any(s != _agent_player_of(env) for s in seats):
        raise ValueError(f"evaluate_model(seats={list(seats)}): the env has no set_agent_seat() to change seats with")
    previous_seat = getattr(env, "agent_seat", None) if set_seat is not None else None

    records: list[dict[str, Any]] = []
    saved_replays: list[str] = []
    # A seeded eval samples from its own stream (module docstring); a greedy
    # one samples only after a rejected action.
    with _isolated_policy_rng(model, enabled=seed is not None) as reseed:
        _evaluate_serial(
            model,
            env,
            plan,
            records,
            saved_replays,
            deterministic=deterministic,
            seed=seed,
            reseed=reseed,
            set_seat=set_seat,
            previous_seat=previous_seat,
            has_action_masks=has_action_masks,
            track_breakdown=track_breakdown,
            track_policy_health=track_policy_health,
            trace_dir_path=trace_dir_path,
            trace_triggers=trace_triggers,
            seat_tag=seat_tag,
            render=render,
            replay_dir=replay_dir_path,
            replay_triggers=replay_triggers,
            max_replays=max_replays,
            index_offset=int(index_offset),
        )
    return _aggregate(
        records,
        track_breakdown=track_breakdown,
        traced=trace_dir_path is not None,
        track_policy_health=track_policy_health,
        replays=saved_replays if replay_dir_path is not None else None,
    )


def _evaluate_serial(
    model: Any,
    env: Any,
    plan: Sequence[tuple[int | None, int]],
    records: list[dict[str, Any]],
    saved_replays: list[str],
    *,
    deterministic: bool,
    seed: Any,
    reseed: Callable[[int], Any] | None,
    set_seat: Callable[[Any], Any] | None,
    previous_seat: Any,
    has_action_masks: bool,
    track_breakdown: bool,
    track_policy_health: bool,
    trace_dir_path: Path | None,
    trace_triggers: set,
    seat_tag: bool,
    render: bool,
    replay_dir: Path | None,
    replay_triggers: set[str] | None,
    max_replays: int | None,
    index_offset: int = 0,
) -> None:
    """:func:`evaluate_model`'s episode loop: plays ``plan`` and appends one record per episode."""
    gamma, turn_discounting = _value_discounting(model) if track_policy_health else (None, False)
    try:
        for index, (seat, i) in enumerate(plan, start=index_offset):
            if seat is not None and set_seat is not None:
                set_seat(seat)
            ep_seed = int(seed) + i if seed is not None else None
            ep_gen = _make_episode_generator(ep_seed, seat)
            if reseed is not None and ep_seed is not None:
                reseed(policy_sampling_seed(ep_seed, seat))
            obs, _ = env.reset(seed=ep_seed) if ep_seed is not None else env.reset()
            tracker = _EpisodeTracker(
                index,
                seed=ep_seed,
                seat=seat,
                agent_player=_agent_player_of(env),
                track_breakdown=track_breakdown,
                keep_trace=trace_dir_path is not None,
                track_policy_health=track_policy_health,
                gamma=gamma,
                turn_discounting=turn_discounting,
            )
            done = False
            rejected = False
            info: dict[str, Any] = {}
            while not done:
                step_mask = _flat_mask(env.action_masks()) if has_action_masks else None
                # The argmax of a state the env just refused an action in is that action again.
                resample = deterministic and rejected
                action, diags = _predict_step(
                    model,
                    obs,
                    action_masks=step_mask,
                    has_action_masks=has_action_masks,
                    deterministic=deterministic,
                    batched=False,
                    generators=[ep_gen] if ep_gen is not None else None,
                    track_policy_health=track_policy_health,
                    resample=[resample],
                )
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                rejected = not info.get("valid_action", True)
                tracker.on_step(
                    action, reward, terminated, truncated, info, diag=diags[0] if diags else None, resampled=resample
                )
                if render:
                    env.render()
            record = tracker.finish(info, trace_dir=trace_dir_path, trace_triggers=trace_triggers, seat_tag=seat_tag)
            if replay_dir is not None and _should_save_replay(
                record["outcome"], record["end_reason"], replay_triggers, len(saved_replays), max_replays
            ):
                if replay_triggers is None:
                    replay = replay_dir / f"evaluation_{index:04d}_{uuid4().hex}.json"
                else:
                    seat_part = f"_seat{seat}" if seat_tag and seat is not None else ""
                    tag = record["end_reason"] or record["outcome"]
                    replay = replay_dir / f"episode_{index:04d}{seat_part}_{tag}.json"
                _record_replay(saved_replays, replay, _env_save_replay(env, str(replay)))
            records.append(record)
    finally:
        if set_seat is not None and previous_seat is not None:
            set_seat(previous_seat)


# ---------------------------------------------------------------------------
# Vectorized evaluation (review rltrain-11)
# ---------------------------------------------------------------------------


def _env_reset(env: Any, seed: int | None, seat: int | None, want_masks: bool) -> tuple[Any, Any, Any]:
    if seat is not None:
        env.set_agent_seat(seat)
    obs, _ = env.reset(seed=seed) if seed is not None else env.reset()
    mask = _flat_mask(env.action_masks()) if want_masks else None
    return obs, _agent_player_of(env), mask


def _env_step(env: Any, action: Any, want_masks: bool) -> tuple[Any, float, bool, bool, dict, Any]:
    obs, reward, terminated, truncated, info = env.step(action)
    done = bool(terminated or truncated)
    mask = _flat_mask(env.action_masks()) if want_masks and not done else None
    return obs, reward, bool(terminated), bool(truncated), info, mask


def _env_save_replay(env: Any, path: str) -> str | None:
    """Write the replay of ``env``'s game to ``path``: None when written, else why it was not.

    A failed write is returned, not raised, so that a subprocess pool's
    worker survives it (an exception ends the worker).
    """
    base = getattr(env, "unwrapped", env)
    game_state = getattr(base, "game_state", None)
    if game_state is None or not hasattr(game_state, "save_replay_to_file"):
        return f"{type(base).__name__} has no game state to save"
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        game_state.save_replay_to_file(str(path))
    except OSError as exc:
        return str(exc) or type(exc).__name__
    return None


def _record_replay(saved_replays: list[str], path: Path, problem: str | None) -> None:
    """List ``path`` as written; when ``problem`` says it was not, log a warning and evaluate on without it."""
    if problem is None:
        saved_replays.append(str(path))
    else:
        logger.warning("Could not save evaluation replay %s (%s); the evaluation goes on without it", path, problem)


def _env_probe(env: Any) -> dict[str, Any]:
    base = getattr(env, "unwrapped", env)
    return {
        "has_action_masks": hasattr(env, "action_masks"),
        "has_seats": hasattr(env, "set_agent_seat"),
        "agent_seat": getattr(env, "agent_seat", None),
        "action_space_type": getattr(base, "action_space_type", None),
        "flat_action_version": getattr(base, "flat_action_version", None),
    }


class _LocalEvalPool:
    """K eval envs stepped in this process; only the slots with an episode in play step."""

    def __init__(self, envs: Sequence[Any]) -> None:
        if not envs:
            raise ValueError("an eval pool needs at least one env")
        self.envs = list(envs)
        self.num_envs = len(self.envs)
        self.want_masks = False

    def probe(self) -> list[dict[str, Any]]:
        return [_env_probe(env) for env in self.envs]

    def reset(self, requests: Mapping[int, tuple[int | None, int | None]]) -> dict[int, tuple[Any, Any, Any]]:
        return {j: _env_reset(self.envs[j], seed, seat, self.want_masks) for j, (seed, seat) in requests.items()}

    def step(self, actions: Mapping[int, Any]) -> dict[int, tuple[Any, float, bool, bool, dict, Any]]:
        return {j: _env_step(self.envs[j], action, self.want_masks) for j, action in actions.items()}

    def set_seat(self, j: int, seat: Any) -> None:
        self.envs[j].set_agent_seat(seat)

    def save_replay(self, j: int, path: str) -> str | None:
        return _env_save_replay(self.envs[j], path)

    def close(self) -> None:
        for env in self.envs:
            close = getattr(env, "close", None)
            if close is not None:
                close()


_WORKER_ERROR = "__eval_pool_worker_error__"

# How long the parent waits for the workers to answer one command (an env
# reset or step, which includes the opponent's whole turn) before it gives up
# on the pool. Generous on purpose: a healthy step takes seconds, and without
# a limit a stuck worker hangs training forever with no message. ``None``
# waits indefinitely.
DEFAULT_EVAL_WORKER_TIMEOUT_S: float | None = 1800.0
# While waiting, the parent checks that the workers are alive this often, and
# logs which ones it is still waiting for at the longer interval.
_WORKER_POLL_S = 1.0
_WORKER_WAIT_LOG_S = 60.0


class EvalWorkerError(RuntimeError):
    """An eval pool worker raised, died or did not answer in time.

    The message names the worker and carries what is known about the failure
    (the worker's traceback, or its pid and exit code). The pool that raised
    it is out of step with its workers and refuses further commands.
    """


def _pool_worker(remote: Any, parent_remote: Any, env_fn_wrapper: Any) -> None:
    parent_remote.close()
    try:
        env = env_fn_wrapper.var()
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                seed, seat, want_masks = data
                remote.send(_env_reset(env, seed, seat, want_masks))
            elif cmd == "step":
                action, want_masks = data
                remote.send(_env_step(env, action, want_masks))
            elif cmd == "probe":
                remote.send(_env_probe(env))
            elif cmd == "set_seat":
                env.set_agent_seat(data)
                remote.send(None)
            elif cmd == "save_replay":
                remote.send(_env_save_replay(env, str(data)))
            elif cmd == "close":
                close = getattr(env, "close", None)
                if close is not None:
                    close()
                break
            else:  # pragma: no cover - protocol error
                raise NotImplementedError(cmd)
    except (KeyboardInterrupt, EOFError):
        pass
    except Exception:
        try:
            remote.send((_WORKER_ERROR, traceback.format_exc()))
        except (BrokenPipeError, OSError):
            pass
    finally:
        try:
            remote.close()
        except OSError:
            pass


class _ProcessEvalPool:
    """K eval envs, one worker process each; the parent batches ``predict``.

    Unlike SB3's ``SubprocVecEnv`` a worker never auto-resets and only the
    slots with an episode in play step, so an eval plays exactly its
    episodes, with the env's own (float64) rewards.
    """

    def __init__(
        self,
        env_fns: Sequence[Callable[[], Any]],
        start_method: str | None = None,
        *,
        worker_timeout: float | None = DEFAULT_EVAL_WORKER_TIMEOUT_S,
    ) -> None:
        from stable_baselines3.common.vec_env.base_vec_env import CloudpickleWrapper

        if worker_timeout is not None and worker_timeout <= 0:
            raise ValueError(f"worker_timeout must be positive or None, got {worker_timeout}")
        self.worker_timeout = worker_timeout
        # The first failure; once set the workers may hold unread replies, so
        # every later command is refused (see ``_call``).
        self._failure: str | None = None

        if not env_fns:
            raise ValueError("an eval pool needs at least one env")
        if start_method is None:
            start_method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
        ctx: Any = mp.get_context(start_method)
        self.num_envs = len(env_fns)
        self.want_masks = False
        self.remotes, work_remotes = zip(*[ctx.Pipe() for _ in range(self.num_envs)], strict=True)
        self.processes = []
        env_fns = logsetup.wrap_worker_fns(env_fns, kind="eval")
        for work_remote, remote, env_fn in zip(work_remotes, self.remotes, env_fns, strict=True):
            process = ctx.Process(target=_pool_worker, args=(work_remote, remote, CloudpickleWrapper(env_fn)), daemon=True)
            process.start()
            self.processes.append(process)
            work_remote.close()
        self._closed = False

    def _call(self, commands: Mapping[int, tuple[str, Any]]) -> dict[int, Any]:
        if self._failure is not None:
            raise EvalWorkerError(f"The eval pool is unusable after an earlier failure: {self._failure}")
        try:
            # Send to every targeted worker first, then collect: the workers
            # run their env step in parallel.
            for j, command in commands.items():
                try:
                    self.remotes[j].send(command)
                except (BrokenPipeError, OSError) as exc:
                    raise EvalWorkerError(self._gone(j, command[0])) from exc
            deadline = None if self.worker_timeout is None else time.monotonic() + self.worker_timeout
            return {j: self._receive(j, command[0], deadline) for j, command in commands.items()}
        except BaseException as exc:
            # Also an interrupt: replies may be left unread in the pipes.
            self._failure = str(exc) or type(exc).__name__
            raise

    def _gone(self, j: int, command: str) -> str:
        process = self.processes[j]
        process.join(timeout=1)  # let a worker that just closed its pipe report an exit code
        return (
            f"Eval worker {j} failed: its process (pid {process.pid}) is gone "
            f"(exit code {process.exitcode}) and did not answer {command!r}"
        )

    def _receive(self, j: int, command: str, deadline: float | None) -> Any:
        """Worker ``j``'s reply to ``command``; raises if it failed, died, or ``deadline`` passed."""
        remote, process = self.remotes[j], self.processes[j]
        started = time.monotonic()
        next_log = started + _WORKER_WAIT_LOG_S
        while not remote.poll(_WORKER_POLL_S):
            now = time.monotonic()
            # A dead worker normally closes its pipe (poll then returns and
            # recv raises EOFError); another process holding the pipe's other
            # end open would hide that, so check the process too.
            if not process.is_alive() and not remote.poll(0):
                raise EvalWorkerError(self._gone(j, command))
            if deadline is not None and now >= deadline:
                raise EvalWorkerError(
                    f"Eval worker {j} failed: its process (pid {process.pid}) did not answer {command!r} "
                    f"within {self.worker_timeout:g}s (worker_timeout)"
                )
            if now >= next_log:
                next_log = now + _WORKER_WAIT_LOG_S
                logger.warning(
                    "Still waiting for eval worker %d (pid %s) to answer %r after %.0fs",
                    j,
                    process.pid,
                    command,
                    now - started,
                )
        try:
            res = remote.recv()
        except (EOFError, OSError) as exc:
            raise EvalWorkerError(self._gone(j, command)) from exc
        if isinstance(res, tuple) and len(res) == 2 and res[0] == _WORKER_ERROR:
            raise EvalWorkerError(f"Eval worker {j} failed:\n{res[1]}")
        return res

    def probe(self) -> list[dict[str, Any]]:
        out = self._call({j: ("probe", None) for j in range(self.num_envs)})
        return [out[j] for j in range(self.num_envs)]

    def reset(self, requests: Mapping[int, tuple[int | None, int | None]]) -> dict[int, tuple[Any, Any, Any]]:
        return self._call({j: ("reset", (seed, seat, self.want_masks)) for j, (seed, seat) in requests.items()})

    def step(self, actions: Mapping[int, Any]) -> dict[int, tuple[Any, float, bool, bool, dict, Any]]:
        return self._call({j: ("step", (action, self.want_masks)) for j, action in actions.items()})

    def set_seat(self, j: int, seat: Any) -> None:
        self._call({j: ("set_seat", seat)})

    def save_replay(self, j: int, path: str) -> str | None:
        return self._call({j: ("save_replay", path)})[j]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        # After a failure a worker may be stuck in its env and never read the
        # close command: do not wait for it.
        grace = 5.0 if self._failure is None else 0.5
        for process in self.processes:
            process.join(timeout=grace)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
            if process.is_alive():
                # It ignores SIGTERM, or is stuck where the signal is not handled.
                process.kill()
                process.join(timeout=5)
        for remote in self.remotes:
            try:
                remote.close()
            except OSError:
                pass


class EvalEnvPool:
    """K copies of one eval env for :func:`evaluate_model_vec`.

    Build it from env factories (``use_subprocess`` runs each env in its
    own worker process) or wrap existing in-process envs with
    :meth:`from_envs`. Close it when done.

    With ``use_subprocess`` a worker that raises, dies, or takes longer than
    ``worker_timeout`` seconds to answer one command (``None``: no limit)
    ends the evaluation with an :class:`EvalWorkerError`; the pool is then
    unusable and must be closed.

    It exposes enough of an env for the curriculum's checks
    (``action_space_type`` / ``flat_action_version`` of its envs, and
    ``close``).
    """

    def __init__(
        self,
        env_fns: Sequence[Callable[[], Any]],
        *,
        use_subprocess: bool = False,
        worker_timeout: float | None = DEFAULT_EVAL_WORKER_TIMEOUT_S,
    ) -> None:
        if use_subprocess:
            self._pool: Any = _ProcessEvalPool(env_fns, worker_timeout=worker_timeout)
        else:
            self._pool = _LocalEvalPool([fn() for fn in env_fns])
        try:
            self._init_probe()
        except Exception:
            self._pool.close()
            raise

    @classmethod
    def from_envs(cls, envs: Sequence[Any]) -> EvalEnvPool:
        pool = cls.__new__(cls)
        pool._pool = _LocalEvalPool(envs)
        pool._init_probe()
        return pool

    def _init_probe(self) -> None:
        from reinforcetactics.rl.gym_env import FlatActionVersionMismatch

        self._probe = self._pool.probe()
        kinds = {p["action_space_type"] for p in self._probe}
        flat_versions = {p["flat_action_version"] for p in self._probe if p["action_space_type"] == "flat_discrete"}
        if len(flat_versions) > 1:
            raise FlatActionVersionMismatch(
                f"The eval pool's workers decode with different flat_action_versions {sorted(flat_versions)}"
            )
        if "flat_discrete" in kinds and len(kinds) > 1:
            raise FlatActionVersionMismatch(
                f"The eval pool mixes flat_discrete with other action_space_types {sorted(str(k) for k in kinds)}"
            )
        versions = {p["flat_action_version"] for p in self._probe}
        self.action_space_type = kinds.pop() if len(kinds) == 1 else None
        self.flat_action_version = versions.pop() if len(versions) == 1 else None

    @property
    def num_envs(self) -> int:
        return int(self._pool.num_envs)

    @property
    def unwrapped(self) -> EvalEnvPool:
        return self

    def close(self) -> None:
        self._pool.close()


def evaluate_model_vec(
    model: Any,
    pool: EvalEnvPool,
    n_episodes: int = 50,
    deterministic: bool = True,
    seed: Any = None,
    track_breakdown: bool = False,
    trace_dir: str | Path | None = None,
    trace_end_reasons: tuple | None = ("max_steps_truncate",),
    seats: Sequence[int] | None = None,
    pair_seat_seeds: bool = True,
    *,
    replay_dir: str | Path | None = None,
    replay_end_reasons: tuple[str, ...] | None = None,
    max_replays: int | None = None,
    track_policy_health: bool = False,
    index_offset: int = 0,
) -> dict[str, Any]:
    """:func:`evaluate_model` over the K envs of ``pool``, one batched ``predict`` per step.

    Every episode of :func:`evaluate_model`'s plan (``n_episodes`` per seat,
    with the same seed layout as serial evaluation) goes, in order, to whichever env
    is free next; the K in-play observations (and action masks) are stacked
    into one batched forward pass per step. Results are aggregated in
    episode order, so the returned dict -- keys, per-episode lists and all
    -- equals :func:`evaluate_model`'s for the same arguments both for
    deterministic policies and for seeded stochastic actor-critic policies
    (each episode draws from its own CPU generator seeded with
    :func:`policy_sampling_seed`, independent of ``pool.num_envs``).

    The envs' seats are set per episode when ``seats`` is given and
    restored afterwards. ``pool`` stays open (the caller owns it).

    Raises:
        EvalWorkerError: A subprocess worker raised, died or did not answer
            in time. The message names the worker and carries its traceback
            or exit code; a note on the exception lists the episodes that
            were in play. The pool cannot be used again: close it.
    """
    from reinforcetactics.rl.gym_env import check_flat_action_version

    check_flat_action_version(model, pool, what="the evaluation envs")
    plan = _episode_plan(n_episodes, seats, pair_seat_seeds)
    trace_dir_path, trace_triggers = _trace_settings(trace_dir, trace_end_reasons)
    replay_dir_path = Path(replay_dir) if replay_dir is not None else None
    replay_triggers = set(replay_end_reasons) if replay_end_reasons is not None else None
    seat_tag = seats is not None and len(seats) > 1
    probe = pool._probe
    want_masks = all(p["has_action_masks"] for p in probe) and _model_accepts_action_masks(model)
    inner = pool._pool
    inner.want_masks = want_masks
    if seats is not None and not all(p["has_seats"] for p in probe):
        raise ValueError(f"evaluate_model_vec(seats={list(seats)}): the pool's envs have no set_agent_seat()")

    records: list[dict[str, Any] | None] = [None] * len(plan)
    saved_replays: list[str] = []
    gamma, turn_discounting = _value_discounting(model) if track_policy_health else (None, False)
    trackers: list[_EpisodeTracker | None] = [None] * inner.num_envs
    # Where each slot's episode goes in ``records`` (its position in the plan;
    # the tracker's own index also carries ``index_offset``).
    positions: list[int] = [0] * inner.num_envs
    generators: list[Any] = [None] * inner.num_envs
    # Whether the env refused the slot's previous action (see _predict_step's ``resample``).
    rejected: list[bool] = [False] * inner.num_envs
    obs: list[Any] = [None] * inner.num_envs
    masks: list[Any] = [None] * inner.num_envs
    next_item = 0

    def assign(slots: Sequence[int]) -> None:
        nonlocal next_item
        requests: dict[int, tuple[int | None, int | None]] = {}
        planned: dict[int, tuple[int, int | None, int | None]] = {}
        for j in slots:
            if next_item >= len(plan):
                trackers[j] = None
                generators[j] = None
                continue
            seat, i = plan[next_item]
            ep_seed = int(seed) + i if seed is not None else None
            requests[j] = (ep_seed, seat)
            planned[j] = (next_item, ep_seed, seat)
            next_item += 1
        for j, (ob, agent_player, mask) in inner.reset(requests).items():
            position, ep_seed, seat = planned[j]
            obs[j], masks[j] = ob, mask
            generators[j] = _make_episode_generator(ep_seed, seat)
            rejected[j] = False
            positions[j] = position
            trackers[j] = _EpisodeTracker(
                position + int(index_offset),
                seed=ep_seed,
                seat=seat,
                agent_player=agent_player,
                track_breakdown=track_breakdown,
                keep_trace=trace_dir_path is not None,
                track_policy_health=track_policy_health,
                gamma=gamma,
                turn_discounting=turn_discounting,
            )

    def restore_seats(*, best_effort: bool) -> None:
        if seats is None:
            return
        for j in range(inner.num_envs):
            previous = probe[j]["agent_seat"]
            if previous is None:
                continue
            if best_effort:
                with contextlib.suppress(Exception):
                    inner.set_seat(j, previous)
            else:
                inner.set_seat(j, previous)

    with _isolated_policy_rng(model, enabled=seed is not None) as reseed:
        if reseed is not None:
            reseed(policy_sampling_seed(int(seed)))
        try:
            assign(range(inner.num_envs))
            while True:
                active = [j for j in range(inner.num_envs) if trackers[j] is not None]
                if not active:
                    break
                batch_obs = _stack_obs([obs[j] for j in active])
                batch_masks = np.stack([masks[j] for j in active]) if want_masks else None
                active_gens = [generators[j] for j in active] if seed is not None else None
                resample = [deterministic and rejected[j] for j in active]
                actions, diags = _predict_step(
                    model,
                    batch_obs,
                    action_masks=batch_masks,
                    has_action_masks=want_masks,
                    deterministic=deterministic,
                    batched=True,
                    generators=active_gens,
                    track_policy_health=track_policy_health,
                    resample=resample,
                )
                results = inner.step({j: actions[k] for k, j in enumerate(active)})
                finished = []
                for k, j in enumerate(active):
                    ob, reward, terminated, truncated, info, mask = results[j]
                    tracker = trackers[j]
                    assert tracker is not None
                    rejected[j] = not info.get("valid_action", True)
                    tracker.on_step(
                        actions[k],
                        reward,
                        terminated,
                        truncated,
                        info,
                        diag=diags[k] if diags else None,
                        resampled=resample[k],
                    )
                    if terminated or truncated:
                        record = tracker.finish(
                            info, trace_dir=trace_dir_path, trace_triggers=trace_triggers, seat_tag=seat_tag
                        )
                        if replay_dir_path is not None and _should_save_replay(
                            record["outcome"], record["end_reason"], replay_triggers, len(saved_replays), max_replays
                        ):
                            if replay_triggers is None:
                                replay = replay_dir_path / f"evaluation_{tracker.index:04d}_{uuid4().hex}.json"
                            else:
                                seat_part = f"_seat{tracker.seat}" if seat_tag and tracker.seat is not None else ""
                                tag = record["end_reason"] or record["outcome"]
                                replay = replay_dir_path / f"episode_{tracker.index:04d}{seat_part}_{tag}.json"
                            _record_replay(saved_replays, replay, inner.save_replay(j, str(replay)))
                        records[positions[j]] = record
                        finished.append(j)
                    else:
                        obs[j], masks[j] = ob, mask
                if finished:
                    assign(finished)
        except BaseException as exc:
            in_play = [
                f"env {j}: episode {t.index} (seed {t.seed}, seat {t.seat}) at step {t.length}"
                for j, t in enumerate(trackers)
                if t is not None
            ]
            if in_play:
                exc.add_note("Episodes in play when the evaluation failed: " + "; ".join(in_play))
            # Best effort: a failed restore must not replace the error that
            # ended the evaluation (a pool whose worker failed refuses every
            # further command).
            restore_seats(best_effort=True)
            raise
        restore_seats(best_effort=False)
    done = [r for r in records if r is not None]
    assert len(done) == len(plan), "every planned episode must finish"
    return _aggregate(
        done,
        track_breakdown=track_breakdown,
        traced=trace_dir_path is not None,
        track_policy_health=track_policy_health,
        replays=saved_replays if replay_dir_path is not None else None,
    )


def _stack_obs(observations: Sequence[Any]) -> Any:
    """Stack single-env observations (dicts of arrays, or arrays) along a new batch axis."""
    first = observations[0]
    if isinstance(first, Mapping):
        return {key: np.stack([np.asarray(o[key]) for o in observations]) for key in first}
    return np.stack([np.asarray(o) for o in observations])
