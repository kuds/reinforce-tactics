"""What the curriculum runner reads from a training config (stdlib only).

:data:`CONSUMED_CONFIG_FIELDS` is the one definition of the config fields a
``train_bootstrap.py`` run (``rl.bootstrap.run_curriculum``) reads. Everything
that asks "does this field matter to a curriculum run?" uses it:

* ``--strict`` and the ignored-field warning
  (``rl.config.check_ignored_config_fields``);
* the resume guard and the seed group's config digest
  (``rl.bootstrap.consumed_config``, ``config_digest_scheme`` 2);
* the seed report's replicate check (``run_summary.replicate_differences``,
  through :func:`is_consumed`).

:data:`UNREAD_FIELD_HINTS` is the other half: the fields it does not read.

It lives under ``experiments`` (not ``rl``) because the report must stay
importable without torch, and ``rl`` may import ``experiments`` but not the
other way round.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# What the curriculum runner reads from a TrainingConfig (review rltrain-9):
# exact dotted paths, or "<section>.*" for a whole section. Every other field
# a config sets away from its default is reported as ignored (an error with
# --strict), and no comparison of two configs of a curriculum run looks at it.
CONSUMED_CONFIG_FIELDS: frozenset[str] = frozenset(
    {
        "seed",
        "warm_start_path",
        "warm_start_critic_steps",
        # Every EnvConfig field _stage_env_kwargs forwards (map_file, opponent
        # and opponent_kwargs come from each stage instead), plus the
        # vec-env knobs of the default train-env factory.
        "env.max_steps",
        "env.max_turns",
        "env.fog_of_war",
        "env.enabled_units",
        "env.action_space_type",
        "env.max_flat_actions",
        "env.flat_action_version",
        "env.max_actions_per_turn",
        "env.reward_config",
        "env.engine_overrides",
        "env.pad_to_size",
        "env.gold_scale",
        "env.turn_scale",
        "env.unit_count_scale",
        "env.agent_seat",
        "env.per_turn_potential",
        "env.include_action_descriptors",
        "env.n_envs",
        "env.use_subprocess",
        # MaskablePPO's constructor kwargs (PPOConfig.as_sb3_kwargs).
        "ppo.learning_rate",
        "ppo.n_steps",
        "ppo.batch_size",
        "ppo.n_epochs",
        "ppo.gamma",
        "ppo.gae_lambda",
        "ppo.clip_range",
        "ppo.ent_coef",
        "ppo.vf_coef",
        "ppo.max_grad_norm",
        "ppo.target_kl",
        "ppo.clip_range_vf",
        "ppo.normalize_advantage",
        "ppo.device",
        "ppo.policy",
        "ppo.policy_kwargs",
        "ppo.turn_discounting",
        # Annealed per stage by LRScheduleCallback (review rltrain-8).
        "ppo.lr_schedule",
        "curriculum.*",
        "eval.eval_freq",
        "eval.confirmation_episodes",
        "eval.n_eval_episodes",
        "eval.screen_episodes",
        "eval.screen_confidence",
        # The rolling <stage>/latest.zip that --resume continues from.
        "eval.checkpoint_freq",
        "eval.seed_offset",
        "eval.resample_eval_seeds",
        "eval.best_eligible_after",
        "eval.eval_deterministic",
        "eval.eval_both_modes",
        "eval.eval_seats",
        "eval.pair_seat_seeds",
        "eval.seat_aggregate",
        "eval.n_eval_envs",
        "eval.eval_use_subprocess",
    }
)

# The other half of the schema: the fields a curriculum run does not read,
# each with why (what --strict and the ignored-field warning say about it;
# rl.bootstrap.IGNORED_FIELD_HINTS). Every field of TrainingConfig is in
# exactly one of the two (tests/test_cross_version_records.py), so a path in
# neither names no field of this code's config: a record written by newer
# code, or edited by hand. The replicate check notes such a path rather than
# comparing it.
UNREAD_FIELD_HINTS: dict[str, str] = {
    "total_timesteps": "run length is the sum of curriculum.stages[].max_timesteps",
    "algorithm": "the curriculum always trains MaskablePPO",
    "env.map_file": "each curriculum stage sets its own map_file",
    "env.opponent": "each curriculum stage sets its own opponent",
    "env.opponent_kwargs": "set opponent_kwargs on the curriculum stage",
    "logging.*": "outputs go under --output-dir, TensorBoard logs to <output-dir>/tensorboard",
    "feudal.*": "read only by train_feudal_rl.py",
    "self_play.*": "read only by train_self_play.py / train_feudal_rl.py",
    "alphazero.*": "read only by train_alphazero.py",
}

# A name ends at ".", "[" or the " (n -> m entries)" that
# artifacts.diff_paths appends to a list.
_NAME = r"[^.\[ ]+"
_HEAD = re.compile(_NAME)
_FIELD = re.compile(rf"{_NAME}(?:\.{_NAME})?")


def config_field(path: str) -> str:
    """The config field a dotted path of a config tree lies in, if the path's first name is a section.

    ``"env.reward_config.win"`` is in ``"env.reward_config"``,
    ``"curriculum.stages[0].name"`` in ``"curriculum.stages"``; a top-level
    field (``"seed"``) or a bare section (``"env"``) is its own.
    """
    match = _FIELD.match(path)
    return match.group(0) if match else path


def is_consumed(path: str, consumed: Iterable[str] = CONSUMED_CONFIG_FIELDS) -> bool:
    """Whether the runner reads what ``path`` (a dotted path of a config tree, at or below a field) names.

    ``consumed`` is a set of paths as :data:`CONSUMED_CONFIG_FIELDS` holds
    them. A path below a field is read when its field is: a section's field
    (:func:`config_field`) or a top-level one (``"warm_start_path"``). A bare
    section name, as a record that lacks the whole section yields, is read
    when any field of that section is.
    """
    consumed = frozenset(consumed)
    head = _HEAD.match(path)
    if head is not None and head.group(0) in consumed:
        return True
    field = config_field(path)
    section = field.split(".", 1)[0]
    if field in consumed or f"{section}.*" in consumed:
        return True
    return "." not in field and any(entry.startswith(f"{field}.") for entry in consumed)
