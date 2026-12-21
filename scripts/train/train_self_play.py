"""
Training script for self-play RL agents.

Self-play training allows the agent to learn by playing against copies of itself,
enabling continuous improvement without requiring hand-crafted opponents.

Features:
- Fictitious self-play with opponent pool
- Periodic opponent updates (pushed to SubprocVecEnv workers too)
- Mixed training: part of the workers play a scripted bot, the rest self-play
- Win rate tracking and model selection
- Evaluation against a fixed scripted bot

Usage (from the repository root):
    # Self-play with an opponent pool on the shipped settings
    python scripts/train/train_self_play.py --config configs/self_play/self_play.yaml --strict

    # The same on another map
    python scripts/train/train_self_play.py --config configs/self_play/self_play.yaml --map-file maps/1v1/beginner.csv

    # Mixed training (half the workers against SimpleBot, half self-play)
    python scripts/train/train_self_play.py --config configs/self_play/self_play.yaml --mode mixed --bot-ratio 0.5

    # Train a checkpoint for 2,000,000 more timesteps (see below), with the config its run was started with
    python scripts/train/train_self_play.py --config configs/self_play/self_play.yaml \\
        --resume-from logs/self_play_xxx/checkpoints/self_play_100000_steps.zip --total-timesteps 2000000

Start from a config file. Without one the script uses its bare defaults,
which are not the shipped settings: a game is cut off at 200 agent steps even
with ``--max-turns``, a win or a loss pays +/-1000 instead of 50 to 80, and
there is no opponent pool. The env, ppo, self_play, eval and logging sections
are honoured; fields this script does not read are reported, and are an error
with ``--strict``.

``--resume-from`` takes the weights, the policy and the step counter from the
checkpoint. The map, the padding, the limits, the rewards and the opponent
pool's options are the command's, so repeat the ``--config`` file and the
flags the run was started with.

Frequencies (``--opponent-update-freq``, ``--add-to-pool-freq``,
``--eval-freq``, ``--checkpoint-freq``) are in environment timesteps; they are
converted to callback calls (one call = ``n_envs`` timesteps) internally.

``--total-timesteps`` is how many timesteps this run trains. With
``--resume-from`` they are additional: the checkpoint keeps its step counter
(so schedules, checkpoint names and TensorBoard continue from it) and the run
ends at the checkpoint's steps plus the budget. That is what the bootstrap to
self-play hand-off needs (a bootstrap checkpoint already carries the
curriculum's steps), and it means that continuing an interrupted run takes
the steps that run had left, which its stop message and ``run_status.json``
(``trained_timesteps`` of ``requested_timesteps``) give.

When the checkpoint sits in a run directory that has an ``opponent_pool/``
(as this script's ``checkpoints/``, ``final_model.zip`` and
``interrupted_model.zip`` do), ``--use-opponent-pool`` restores the pool from
it: the newest ``--pool-size`` snapshots saved up to the checkpoint's step,
copied into the new run's own ``opponent_pool/``. Otherwise the pool starts
empty, with a warning. ``config.json`` records which under ``resume``.

A resumed run also keeps the checkpoint's action space and discounting:
``ppo.turn_discounting`` and ``env.per_turn_potential`` are the ones it was
trained with unless the command line or the ``--config`` file sets them. The
rewards are this run's own, and the log warns when they differ from the ones
the checkpoint's run recorded. A checkpoint of
``configs/ppo/bootstrap_phase_b.yaml`` continues with
``configs/self_play/self_play_phase_b.yaml``, which has the same rewards.

Each run gets its own directory ``<log-dir>/{self_play,mixed_training}_<UTC>_s<seed>``
(:mod:`reinforcetactics.experiments.run_context`), holding:

- ``config.json``, written when the run starts: the arguments, the resolved
  env settings, and under ``provenance`` the commit, library versions and
  command line;
- ``run_status.json``, written when it ends: ``completed``, ``interrupted``
  (by SIGTERM or Ctrl-C) or ``failed`` (with the exception's type), and the
  timesteps reached. A run that was killed outright has none;
- ``final_model.zip`` and ``final_stats.json`` after a completed run. On
  SIGTERM or Ctrl-C the run stops at the next env step, saves
  ``interrupted_model.zip`` and ``interrupted_stats.json`` and exits with
  143 or 130; a second signal exits at once. A failed run saves neither
  (its periodic ``checkpoints/`` remain).

Exit codes: 0 completed; 1 a failure (an exception, with its traceback);
2 a usage error, one ``train_self_play.py: error: ...`` message on stderr (no
traceback, no usage text) and nothing written (bad arguments, among them a
map file that does not exist and a device torch cannot parse; a ``--config``
file that does not load or validate, or whose ``env.per_turn_potential`` and
``ppo.turn_discounting`` disagree whatever its ``algorithm`` label; with
``--strict`` a field this run does not read); 130 / 143 stopped by Ctrl-C /
SIGTERM.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.utils import ConstantSchedule
from stable_baselines3.common.vec_env import VecMonitor

from reinforcetactics import logsetup
from reinforcetactics.experiments.artifacts import write_json_atomic
from reinforcetactics.experiments.run_context import RunContext, checkpoint_run_record, new_run_dir, resume_settings
from reinforcetactics.experiments.seed_runs import COMPLETED, INTERRUPTED
from reinforcetactics.game.bot_registry import accepted_names
from reinforcetactics.rl.callbacks import (
    AtomicCheckpointCallback,
    PeriodicEvalCallback,
    StopTrainingCallback,
    save_model_atomically,
)
from reinforcetactics.rl.cli_config import (
    ResolvedCli,
    add_config_arguments,
    check_run_inputs,
    resolve_cli_config,
    usage_error,
)
from reinforcetactics.rl.config import TrainingConfig, effective_config
from reinforcetactics.rl.gym_env import (
    FLAT_ACTION_VERSIONS,
    action_space_kind,
    checkpoint_action_space,
    checkpoint_metadata,
    flat_action_version_of,
    parse_agent_seat,
    resolve_flat_action_version,
    stamp_flat_action_version,
    sync_policy_env_settings,
)
from reinforcetactics.rl.masking import make_maskable_env
from reinforcetactics.rl.pointer_policy import policy_requires_action_descriptors
from reinforcetactics.rl.runtime import build_ppo, limit_torch_threads, ppo_class, resolve_device, seed_everything
from reinforcetactics.rl.saved_policy import follow_checkpoint_discounting, model_ppo_settings, reward_config_warnings

# Local imports
from reinforcetactics.rl.self_play import (
    OpponentPool,
    SelfPlayCallback,
    check_worker_split,
    make_self_play_vec_env,
)

logger = logsetup.script_logger(__file__)

_PPO_OVERRIDABLE_KEYS: tuple[str, ...] = (
    "learning_rate",
    "n_steps",
    "batch_size",
    "n_epochs",
    "gamma",
    "gae_lambda",
    "clip_range",
    "ent_coef",
    "vf_coef",
    "max_grad_norm",
)


# Where this trainer's defaults differ from the config dataclasses', on purpose:
# a self-play run is longer and wider than the generic default, is scored
# against SimpleBot (the dataclass value, "random", is train_feudal_rl.py's
# default for the same field), and uses flat_discrete: its masks are exact,
# while a multi_discrete opponent wastes most of its turn on rejected actions.
# They hold with or without --config (a file that names the field wins), and
# configs/self_play/self_play.yaml states the same values.
BASE_DEFAULTS: dict[str, Any] = {
    "total_timesteps": 5_000_000,
    "env.n_envs": 8,
    "env.action_space_type": "flat_discrete",
    "self_play.eval_opponent": "bot",
}

# Settings a --resume-from run keeps from the config.json of the run it
# continues unless a flag names them. The pool gate's default changed (0.55 ->
# 0.0), and a run resumed with the command that started it changed which
# snapshots enter its pool, unannounced.
RESUME_KEPT_SETTINGS = ("min_win_rate_for_pool",)

FINAL_MODEL = "final_model.zip"
FINAL_STATS = "final_stats.json"
# What a run stopped by SIGTERM / Ctrl-C saves instead: its directory must not look like a finished run's.
INTERRUPTED_MODEL = "interrupted_model.zip"
INTERRUPTED_STATS = "interrupted_stats.json"


def _enabled_units_list(value: Any) -> Any:
    """``--enabled-units`` (a comma-separated string) as the config's list."""
    if isinstance(value, str):
        return [u.strip() for u in value.split(",") if u.strip()]
    return value


def training_config(args: argparse.Namespace) -> TrainingConfig:
    """The validated ``TrainingConfig`` that ``args`` amount to.

    The config :func:`parse_args` resolved, with every mapped argument
    written in again, so it also holds for arguments changed after parsing.
    """
    return effective_config(
        getattr(args, "_cfg", None), args, _ARG_TO_CONFIG_PATH, convert={"enabled_units": _enabled_units_list}
    )


POOL_DIR = "opponent_pool"


def resume_pool_dir(checkpoint: str | Path) -> Path | None:
    """The ``opponent_pool/`` of the run directory ``checkpoint`` sits in, if it has one.

    A run keeps its models at its top level (``final_model.zip``,
    ``interrupted_model.zip``) and one level down (``checkpoints/``,
    ``best_model/``).
    """
    parent = Path(checkpoint).parent
    for run_dir in (parent, parent.parent):
        if (run_dir / POOL_DIR).is_dir():
            return run_dir / POOL_DIR
    return None


def restore_opponent_pool(pool: OpponentPool, checkpoint: str | Path) -> dict[str, Any] | None:
    """Refill ``pool`` with the members it had when ``checkpoint`` was saved; None when there is nothing to restore.

    The newest ``pool.max_size`` snapshots saved up to the checkpoint's own
    step, from the ``opponent_pool/`` of the checkpoint's run directory.
    Returns what ``config.json`` records under ``resume.opponent_pool``.
    """
    source = resume_pool_dir(checkpoint)
    if source is None:
        return None
    if not pool.load_from_disk(source, max_timestep=int(checkpoint_metadata(checkpoint)["num_timesteps"])):
        return None
    return {"restored_from": str(source), "timesteps": [int(meta["timestep"]) for meta in pool.metadata]}


def _check_pool_fits(pool: OpponentPool, model: Any) -> None:
    """Restored pool weights must be for the resumed policy's architecture (workers would fail on them mid-run)."""
    expected = {name: tuple(value.shape) for name, value in model.policy.state_dict().items()}
    for params, meta in zip(pool.models, pool.metadata, strict=True):
        if {name: tuple(value.shape) for name, value in params.items()} != expected:
            raise ValueError(
                f"the restored opponent snapshot of timestep {meta['timestep']} is not for the policy "
                f"--resume-from loaded ({type(model.policy).__name__}): its parameters differ in name or shape"
            )


def _checkpoint_has_action_descriptors(path: str | Path) -> bool:
    """Return True if an SB3 archive's observation space includes ``action_descriptors``."""
    from reinforcetactics.rl.saved_policy import checkpoint_has_action_descriptors

    return checkpoint_has_action_descriptors(path)


def follow_resume_action_space(parser: argparse.ArgumentParser, args: argparse.Namespace, resolved: ResolvedCli) -> None:
    """Make the run's action space the ``--resume-from`` checkpoint's; a setting that contradicts it is a usage error.

    A policy only continues on the action space it was trained on:
    ``Discrete(n)`` is ``flat_discrete`` with ``max_flat_actions`` n,
    ``MultiDiscrete`` is ``multi_discrete``. Where neither the command line
    nor the ``--config`` file names ``env.action_space_type`` /
    ``env.max_flat_actions``, the checkpoint's value replaces the default
    (a run recorded when the default was ``multi_discrete`` continues with
    the command that started it). Where one does and differs, SB3 would
    refuse the checkpoint only after the run directory existed.
    """
    try:
        space = checkpoint_action_space(args.resume_from)
    except ValueError as exc:
        usage_error(parser, f"--resume-from: {exc}")
    kind = action_space_kind(space)
    if kind is None:
        usage_error(
            parser,
            f"--resume-from: checkpoint '{args.resume_from}' records the action space {space!r}; this script "
            "continues Discrete (flat_discrete) and MultiDiscrete (multi_discrete) policies",
        )
    if not resolved.given("action_space_type"):
        args.action_space_type = kind
    elif args.action_space_type != kind:
        usage_error(
            parser,
            f"--resume-from: checkpoint '{args.resume_from}' was trained on {kind} ({space!r}), not on "
            f"{args.action_space_type}. Leave out --action-space (with --config: env.action_space_type) to "
            "continue on the checkpoint's action space",
        )
    if kind == "flat_discrete":
        if not resolved.given("max_flat_actions"):
            args.max_flat_actions = int(space.n)
        elif int(args.max_flat_actions) != int(space.n):
            usage_error(
                parser,
                f"--resume-from: checkpoint '{args.resume_from}' has {int(space.n)} flat actions, not "
                f"{args.max_flat_actions}. Leave out --max-flat-actions (with --config: env.max_flat_actions) "
                "to continue with the checkpoint's",
            )
    try:
        # The other settings must hold for the action space the run now has.
        training_config(args)
    except (TypeError, ValueError) as exc:
        usage_error(parser, f"--resume-from: with the checkpoint's action space ({kind}): {exc}")


def follow_resume_recorded_settings(args: argparse.Namespace, resolved: ResolvedCli) -> None:
    """Continue a ``--resume-from`` with the :data:`RESUME_KEPT_SETTINGS` its run recorded, unless a flag names one.

    Read from the ``config.json`` of the checkpoint's run directory; a
    checkpoint without one (a bootstrap stage's, say) keeps the values in
    effect. Only with the opponent pool, the one reader of the gate. A flag
    on the command line wins, with a warning when it differs; a default or a
    ``--config`` value gives way to the recorded one
    (:func:`reinforcetactics.experiments.run_context.resume_settings`). Sets
    ``args``, ``args._resume_recorded_settings`` (what ``config.json``
    records under ``resume``) and ``args._resume_notes`` (what the run logs
    once its log is open).
    """
    args._resume_recorded_settings = None
    args._resume_notes = []
    found = checkpoint_run_record(args.resume_from) if args.use_opponent_pool else None
    if found is None:
        return
    record, path = found
    recorded = {
        key: record[key]
        for key in RESUME_KEPT_SETTINGS
        if isinstance(record.get(key), (int, float)) and not isinstance(record.get(key), bool)
    }
    if not recorded:
        return
    kept, args._resume_notes = resume_settings(
        recorded,
        {key: getattr(args, key) for key in recorded},
        on_command_line=resolved.explicit,
        options={key: "--" + key.replace("_", "-") for key in recorded},
        source=f"recorded in {path}",
        in_config_file=[key for key in recorded if resolved.given(key) and key not in resolved.explicit],
    )
    for key, value in kept.items():
        setattr(args, key, value)
    args._resume_recorded_settings = {"source": str(path), **recorded}


def follow_resume_discounting(parser: argparse.ArgumentParser, args: argparse.Namespace, resolved: ResolvedCli) -> None:
    """Continue a ``--resume-from`` checkpoint with the discounting it was trained with, unless the user set it.

    :func:`reinforcetactics.rl.saved_policy.follow_checkpoint_discounting`
    decides ``turn_discounting`` and ``per_turn_potential``; a pair that
    then disagrees (one of them was set) is a usage error. The rewards stay
    this run's: a difference from the ones the checkpoint's run recorded is
    noted. Adds to ``args._resume_notes``, which
    :func:`follow_resume_recorded_settings` starts.
    """
    cfg = training_config(args)
    dests = ("turn_discounting", "per_turn_potential")
    given = [_ARG_TO_CONFIG_PATH[dest] for dest in dests if resolved.given(dest)]
    args._resume_notes += follow_checkpoint_discounting(cfg, args.resume_from, given=given)
    args.turn_discounting = cfg.ppo.turn_discounting
    args.per_turn_potential = cfg.env.per_turn_potential
    try:
        training_config(args)
    except ValueError as exc:
        usage_error(parser, f"--resume-from: with the discounting the checkpoint was trained with: {exc}")
    args._resume_notes += reward_config_warnings(args.resume_from, cfg.env.reward_config)


def checkpoint_map_seed(path: str | Path) -> int | None:
    """The seed of the generated map an SB3 archive's policy trained on, when its env recorded one."""
    settings = getattr(checkpoint_action_space(path), "policy_env_settings", None) or {}
    seed = settings.get("map_seed")
    return None if seed is None else int(seed)


def _apply_ppo_resume_overrides(model: Any, args: argparse.Namespace, explicit_keys: set[str]) -> None:
    """Apply explicitly requested PPO hyperparameter overrides onto a resumed SB3 model."""
    if not explicit_keys:
        return
    if "learning_rate" in explicit_keys:
        lr = float(args.learning_rate)
        model.learning_rate = lr
        model.lr_schedule = ConstantSchedule(lr)
        optimizer = getattr(getattr(model, "policy", None), "optimizer", None)
        if optimizer is not None:
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
    if "clip_range" in explicit_keys:
        model.clip_range = ConstantSchedule(float(args.clip_range))
    for key in ("ent_coef", "gamma", "gae_lambda", "vf_coef", "max_grad_norm"):
        if key in explicit_keys:
            setattr(model, key, float(getattr(args, key)))
    for key in ("n_epochs", "batch_size"):
        if key in explicit_keys:
            setattr(model, key, int(getattr(args, key)))
    rollout_buffer = getattr(model, "rollout_buffer", None)
    if rollout_buffer is not None:
        if "gamma" in explicit_keys:
            rollout_buffer.gamma = model.gamma
        if "gae_lambda" in explicit_keys:
            rollout_buffer.gae_lambda = model.gae_lambda
    if "n_steps" in explicit_keys and int(args.n_steps) != int(model.n_steps):
        model.n_steps = int(args.n_steps)
        model.rollout_buffer = model.rollout_buffer_class(
            model.n_steps,
            model.observation_space,
            model.action_space,
            device=model.device,
            gamma=model.gamma,
            gae_lambda=model.gae_lambda,
            n_envs=model.n_envs,
        )


def build_env_kwargs(args) -> dict[str, Any]:
    """StrategyGameEnv parameters shared by the training and evaluation envs.

    Every EnvConfig field (``EnvConfig.to_env_kwargs``) except the opponent,
    which the self-play workers, the bot workers and the eval env each set
    themselves. Three settings follow a ``--resume-from`` checkpoint unless
    given explicitly: the discount (potential-based shaping is only
    policy-invariant for the trainer's own), the action descriptors its
    observation space has, and its ``flat_action_version`` (an explicit
    value wins, else the checkpoint's table, else the latest).
    (:func:`follow_resume_action_space` has set the action space itself.)

    Without a map file, ``map_seed`` names the one generated map every env
    of the run plays, the eval env included: the run seed, or on a resume
    the map the checkpoint's policy trained on when its env recorded one.
    With a map file there is no ``map_seed`` (the keys stay the config's).
    """
    cfg = training_config(args)
    explicit_ppo = set(getattr(args, "_explicit_ppo_overrides", ()))
    resume_from = getattr(args, "resume_from", None)
    gamma = (
        float(checkpoint_metadata(resume_from)["gamma"]) if (resume_from and "gamma" not in explicit_ppo) else cfg.ppo.gamma
    )
    include_descriptors = bool(
        cfg.env.include_action_descriptors
        or policy_requires_action_descriptors(cfg.ppo.policy)
        or (resume_from and _checkpoint_has_action_descriptors(resume_from))
    )
    generated_map: dict[str, Any] = {}
    if cfg.env.map_file is None:
        recorded = checkpoint_map_seed(resume_from) if resume_from else None
        generated_map["map_seed"] = cfg.seed if recorded is None else recorded
    return cfg.env.to_env_kwargs(
        gamma=gamma,
        exclude=("opponent", "opponent_kwargs"),
        enabled_units=cfg.env.enabled_units or None,
        pad_to_size=tuple(cfg.env.pad_to_size) if cfg.env.pad_to_size else None,
        include_action_descriptors=include_descriptors,
        flat_action_version=resolve_flat_action_version(
            cfg.env.flat_action_version,
            action_space_type=cfg.env.action_space_type,
            checkpoint_path=resume_from,
        ),
        **generated_map,
    )


def run_record(args, env_kwargs: dict[str, Any], model=None, *, restored_pool: dict[str, Any] | None = None) -> dict[str, Any]:
    """What ``config.json`` records: the arguments, with the env settings as resolved.

    ``env_kwargs`` is what :func:`build_env_kwargs` resolved, which is what
    every env was built with. ``vars(args)`` alone recorded
    ``flat_action_version: null`` whether a resume kept a version-1 table or
    a cold start used the latest policy encoding. With the resumed ``model``,
    the PPO settings are the ones the archive carries, and ``resume`` says
    where the run started: the checkpoint, its step count, and whether the
    opponent pool was restored (``restored_pool``, from
    :func:`restore_opponent_pool`) or starts ``"fresh"``.
    """
    record = {k: v for k, v in vars(args).items() if not k.startswith("_")}
    record["flat_action_version"] = env_kwargs["flat_action_version"]
    record["include_action_descriptors"] = env_kwargs["include_action_descriptors"]
    record["env_kwargs"] = dict(env_kwargs)
    # The --config fields this run does not read (parse_args warned about them).
    record["ignored_config_fields"] = list(getattr(args, "_ignored_config_fields", ()))
    if args.resume_from and model is not None:
        record["resume"] = {
            "from": str(args.resume_from),
            "start_num_timesteps": int(model.num_timesteps),
            "opponent_pool": (restored_pool or "fresh") if args.use_opponent_pool else None,
        }
        recorded = getattr(args, "_resume_recorded_settings", None)
        if recorded:
            # What the resumed run recorded (parse_args kept these unless a flag differs).
            record["resume"]["recorded_settings"] = recorded
        # A continuation inherits the policy and PPO settings from the archive unless
        # explicitly overridden via CLI/config. Retain the requested values separately.
        in_effect = model_ppo_settings(model)
        record["requested_ppo"] = {key: record[key] for key in in_effect}
        record.update(in_effect)
        record["ppo_schedule_progress_remaining_at_resume"] = model._current_progress_remaining
    return record


def setting_warnings(args) -> list[str]:
    """Settings a run accepts but that are known to train badly (configs/self_play/self_play.yaml says why)."""
    warnings = []
    if not args.map_file:
        warnings.append(
            "No --map-file: every env plays one generated 20x20 map, chosen by --seed (on a --resume-from, by the "
            "seed its checkpoint recorded), not a curated map. Pass a map with --map-file "
            "(configs/self_play/self_play.yaml uses maps/1v1/skirmish.csv)"
        )
    if args.max_turns is None:
        warnings.append(
            f"No --max-turns: a game ends only by a win or at --max-steps ({args.max_steps} agent steps), where it "
            "is truncated without a result. Truncated games count as no win, for the win rate and for the pool gate"
        )
    return warnings


def _per_call(freq: int, n_envs: int) -> int:
    """Convert a frequency in timesteps to SB3 callback calls (one per vec step)."""
    return max(1, int(freq) // max(1, int(n_envs)))


class SelfPlayEvalCallback(PeriodicEvalCallback):
    """Select the best greedy policy by its pooled win rate in paired seats."""

    def __init__(self, env, log_dir: Path, args: argparse.Namespace, start_step: int) -> None:
        self.eval_dir = log_dir / "eval"
        best_dir = log_dir / "best_model"
        best_dir.mkdir(exist_ok=True)
        # Evaluate paired seats when self-play swaps seats or agent_seat is
        # random; respect fixed seat when swap_players is explicitly disabled.
        seats: tuple[int, ...] = (1, 2) if (args.swap_players or args.agent_seat == "random") else (int(args.agent_seat),)
        super().__init__(
            env,
            eval_freq=args.eval_freq,
            n_eval_episodes=args.n_eval_episodes,
            eval_seed_base=args.seed + 10_000,
            deterministic=True,
            seats=seats,
            track_breakdown=False,
            save_dir=best_dir,
            results_jsonl_path=self.eval_dir / "outcomes.jsonl",
            last_eval_block=start_step // args.eval_freq,
        )

    def _do_eval(self, block: int | None = None) -> None:
        super()._do_eval(block)
        # Keep SB3's reward/length archive readable by existing analysis tools.
        partial = self.eval_dir / "evaluations.npz.partial"
        try:
            with partial.open("wb") as archive:
                np.savez(
                    archive,
                    timesteps=[row["timesteps"] for row in self.results],
                    results=[row["rewards"] for row in self.results],
                    ep_lengths=[row["lengths"] for row in self.results],
                )
            partial.replace(self.eval_dir / "evaluations.npz")
        finally:
            partial.unlink(missing_ok=True)


def train_self_play(args) -> Path:
    """Self-play (or mixed) training; returns the run directory. See :func:`run_self_play`."""
    return run_self_play(args).run_dir


def run_self_play(args, *, argv: Sequence[str] | None = None) -> RunContext:
    """
    Self-play (or mixed) training in a run directory of its own.

    Args:
        args: Parsed command-line arguments (:func:`parse_args`)
        argv: The command line to record (default: ``sys.argv``)

    Returns:
        The run's context, closed: ``run_dir``, ``status`` (completed, or
        interrupted by a stop signal) and ``exit_code``. A failure raises,
        after ``run_status.json`` has recorded it.
    """
    mixed = args.mode == "mixed"

    logger.info("\n%s", "=" * 60)
    logger.info("Mixed Training (Self-Play + Bots)" if mixed else "Self-Play Training")
    logger.info("%s\n", "=" * 60)

    # Resolved before any output exists: it reads a --resume-from
    # checkpoint's flat table, which can fail.
    cfg = training_config(args)
    env_kwargs = build_env_kwargs(args)

    run = RunContext(
        new_run_dir(args.log_dir, "mixed_training" if mixed else "self_play", seed=args.seed),
        trainer="train_self_play.py",
        seed=args.seed,
        argv=argv,
    )
    with run:
        # Before any env or model exists, so a run that dies building them still says what it was.
        config_path = run.write_config(run_record(args, env_kwargs))
        logger.info("Saved config to %s", config_path)
        if getattr(args, "_reward_config_given", False):
            logger.info("Reward settings (--reward-config over the --config file's): %s", cfg.env.reward_config)
        for level, message in getattr(args, "_resume_notes", ()):
            logger.log(level, "%s", message)
        for warning in setting_warnings(args):
            logger.warning("%s", warning)
        _train(args, cfg, env_kwargs, run)
    return run


def _train(args, cfg: TrainingConfig, env_kwargs: dict[str, Any], run: RunContext) -> None:
    """Build the envs and the model, train ``args.total_timesteps`` steps (or to a stop signal), save."""
    mixed = args.mode == "mixed"
    bot_ratio = args.bot_ratio if mixed else 0.0
    log_dir = run.run_dir

    checkpoint_dir = log_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    pool_dir = log_dir / "opponent_pool" if args.use_opponent_pool else None

    # Set random seed
    seed_everything(args.seed)

    # Create opponent pool if enabled
    opponent_pool = None
    restored_pool = None
    if args.use_opponent_pool:
        opponent_pool = OpponentPool(max_size=args.pool_size, selection_strategy=args.pool_strategy, save_dir=str(pool_dir))
        logger.info("Created opponent pool (max size: %d, strategy: %s)", args.pool_size, args.pool_strategy)
        if args.resume_from:
            # Before the envs exist: each SubprocVecEnv worker gets a copy of the pool as it is now.
            restored_pool = restore_opponent_pool(opponent_pool, args.resume_from)

    logger.info("Env: %s", env_kwargs)

    # One VecEnv for everything. In mixed mode ``round(n_envs * bot_ratio)``
    # workers play ``--bot-opponent`` and the rest self-play: SB3 cannot swap
    # the training env during learn(), so the mix has to live inside it.
    logger.info("Creating %d environments (bot ratio %.2f)...", args.n_envs, bot_ratio)
    vec_env = make_self_play_vec_env(
        n_envs=args.n_envs,
        seed=args.seed,
        use_subprocess=(args.n_envs > 1 and args.subprocess),
        opponent_pool=opponent_pool,
        swap_players=args.swap_players,
        bot_ratio=bot_ratio,
        bot_opponent=args.bot_opponent,
        bot_opponent_kwargs=args.bot_opponent_kwargs,
        latest_opponent_prob=args.latest_opponent_prob,
        **env_kwargs,
    )

    # Wrap with monitor for logging
    vec_env = VecMonitor(vec_env)

    # Evaluate against a fixed scripted bot: a self-play eval opponent moves
    # with the learner, so its win rate says nothing about progress. On the
    # training envs' map: env_kwargs carries the map file or the map seed.
    eval_env = make_maskable_env(opponent=args.eval_opponent, seed=args.seed + 10_000, **env_kwargs)

    model = None
    start_steps: int | None = None
    try:
        algo_cls: Any = ppo_class(cfg.ppo)
        logger.info("Using %s", algo_cls.__name__)

        # Create or load model
        if args.resume_from:
            logger.info("Resuming from checkpoint: %s", args.resume_from)
            # With this run's seed: SB3 reseeds the global RNGs and the envs as
            # it loads, with the seed the archive stored (a curriculum's 42,
            # say) unless given another, which undid --seed. And with the
            # learner's own rollout buffer: MaskablePPO kept the archive's
            # turn-discounted one, so its checkpoints claimed that discount.
            model = algo_cls.load(
                args.resume_from,
                env=vec_env,
                device=args.device,
                tensorboard_log=str(log_dir / "tensorboard"),
                seed=args.seed,
                rollout_buffer_class=None,
            )
            explicit_ppo = set(getattr(args, "_explicit_ppo_overrides", ()))
            if explicit_ppo:
                logger.info("Applying explicit PPO overrides on resume: %s", sorted(explicit_ppo))
                _apply_ppo_resume_overrides(model, args, explicit_ppo)
            # The loaded model keeps the checkpoint's action space. If the envs
            # now use another flat_discrete table (an explicit
            # --flat-action-version), record that on the model so the
            # checkpoints saved from here on decode (ModelBot) with the table
            # the policy actually plays.
            sync_policy_env_settings(model, vec_env)
            env_version = env_kwargs["flat_action_version"]
            if args.action_space_type == "flat_discrete" and flat_action_version_of(model) != env_version:
                logger.info(
                    "Checkpoint was trained on flat_action_version %d; continuing on version %d",
                    flat_action_version_of(model),
                    env_version,
                )
                stamp_flat_action_version(model, env_version)
            if opponent_pool is not None and restored_pool:
                _check_pool_fits(opponent_pool, model)
                logger.info(
                    "Restored %d pool opponents (timesteps %s) from %s; their win rates restart at 0.5",
                    opponent_pool.size,
                    restored_pool["timesteps"],
                    restored_pool["restored_from"],
                )
            elif opponent_pool is not None:
                logger.warning(
                    "No opponent pool to restore: the checkpoint's run directory has no %s/ with snapshots up to its "
                    "step. The pool starts empty and fills from this run's snapshots",
                    POOL_DIR,
                )
            # The record again, now with the PPO settings the archive carries.
            run.write_config(run_record(args, env_kwargs, model, restored_pool=restored_pool))
        else:
            # ppo.policy and ppo.policy_kwargs (net_arch, features extractor;
            # dotted class names resolved) as the curriculum runner builds
            # them. Unseeded, as this trainer's model always was: the global
            # RNGs above and the envs' seeds make a run repeatable.
            model = build_ppo(
                cfg.ppo, vec_env, seed=None, tensorboard_log=str(log_dir / "tensorboard"), device=args.device, verbose=1
            )

        # --total-timesteps is this run's own budget. A resumed model keeps
        # its step counter, and the run trains the budget on top of it.
        start_steps = int(model.num_timesteps) if args.resume_from else 0
        budget = int(args.total_timesteps)
        run.record(start_num_timesteps=start_steps, requested_timesteps=budget)

        # Create callbacks
        callbacks: list[BaseCallback] = []

        # Self-play callback. It gets the VecEnv itself (not a list of env
        # objects): it pushes opponent snapshots through env_method, which
        # reaches SubprocVecEnv workers, and raises if no worker is a
        # SelfPlayEnv. It also initializes the opponents at training start.
        self_play_callback = SelfPlayCallback(
            vec_env,
            opponent_pool=opponent_pool,
            update_freq=_per_call(args.opponent_update_freq, args.n_envs),
            add_to_pool_freq=_per_call(args.add_to_pool_freq, args.n_envs),
            min_win_rate_for_pool=args.min_win_rate_for_pool,
            verbose=1,
        )
        callbacks.append(self_play_callback)

        # Checkpoint callback. Atomic: vertex_train.py syncs logs/ while this runs
        # (and on SIGTERM), and an in-place save could publish a truncated zip.
        checkpoint_callback = AtomicCheckpointCallback(
            save_freq=_per_call(args.checkpoint_freq, args.n_envs),
            save_path=str(checkpoint_dir),
            name_prefix="mixed" if mixed else "self_play",
        )
        callbacks.append(checkpoint_callback)

        callbacks.append(SelfPlayEvalCallback(eval_env, log_dir, args, start_step=model.num_timesteps))

        # Ends learn() at the next env step after SIGTERM / Ctrl-C.
        callbacks.append(StopTrainingCallback(lambda: run.stop_requested))

        # Train
        if args.resume_from:
            logger.info(
                "Resuming at %s timesteps: training %s more, to %s",
                f"{start_steps:,}",
                f"{budget:,}",
                f"{start_steps + budget:,}",
            )
        else:
            logger.info("Starting training for %s timesteps...", f"{budget:,}")
        logger.info("Opponent update frequency: %d timesteps", args.opponent_update_freq)
        if mixed:
            logger.info("Bot ratio: %.2f%% (opponent: %s)", bot_ratio * 100, args.bot_opponent)
        if opponent_pool:
            logger.info("Add to pool frequency: %d timesteps", args.add_to_pool_freq)
            logger.info("Min win rate for pool: %.2f%%", args.min_win_rate_for_pool * 100)

        self_play_callback.prime_opponents(model)
        try:
            model.learn(
                total_timesteps=budget,
                callback=CallbackList(callbacks),
                progress_bar=args.progress_bar,
                # A resumed model continues its step counter (and schedules);
                # SB3 then trains ``budget`` steps on top of it.
                reset_num_timesteps=not args.resume_from,
            )
        except Exception:
            # A terminal's Ctrl-C reaches the env workers too, so after a
            # stop request the next env step can fail on a dead worker.
            # That is the stop, not a crash: the model is intact, save it.
            if not run.stop_requested:
                raise
            logger.warning("Training ended with an error after the stop signal; saving the model", exc_info=True)

        # One read: what is saved and what is recorded must agree, whatever arrives later.
        stopped = run.stop_requested
        model_path = log_dir / (INTERRUPTED_MODEL if stopped else FINAL_MODEL)
        save_model_atomically(model, model_path)

        try:
            final_win_rate = self_play_callback._get_average_win_rate()
        except Exception:
            if not stopped:
                raise
            # The game counts live in the env workers, which a Ctrl-C stops too.
            logger.warning("Could not read the final win rate from the env workers", exc_info=True)
            final_win_rate = None
        trained = int(model.num_timesteps) - start_steps
        stats = {
            "status": INTERRUPTED if stopped else COMPLETED,
            # The model's step counter (a resumed checkpoint's own steps included),
            # the part of it this run trained, and the budget this run was given.
            "total_timesteps": int(model.num_timesteps),
            "start_num_timesteps": start_steps,
            "trained_timesteps": trained,
            "requested_timesteps": budget,
            "final_win_rate": final_win_rate,
            "win_rate_history": self_play_callback.win_rate_history,
            "pool_additions": self_play_callback.pool_additions,
            "pool_size": opponent_pool.size if opponent_pool else 0,
        }
        write_json_atomic(log_dir / (INTERRUPTED_STATS if stopped else FINAL_STATS), stats)

        if stopped:
            run.record(model=model_path.name)
            left = budget - trained
            config = f"--config {args.config} " if args.config else ""
            logger.warning(
                "Training stopped by a signal after %s of this run's %s timesteps. Model saved to %s%s",
                f"{trained:,}",
                f"{budget:,}",
                model_path,
                f"; to train the rest, repeat this run's other flags with: "
                f"{config}--resume-from {model_path} --total-timesteps {left}"
                if left > 0
                else "",
            )
        else:
            run.finish(model=model_path.name)
            logger.info("Training complete! Model saved to %s", model_path)
    finally:
        if model is not None:
            run.record(total_timesteps=int(model.num_timesteps))
            if start_steps is not None:
                run.record(trained_timesteps=int(model.num_timesteps) - start_steps)
        # Through the run: after a second signal the workers are ended, not
        # asked to close (their pipes may be mid-step, and close() would wait).
        run.close(vec_env, "the training envs")
        run.close(eval_env, "the eval env")


_ARG_TO_CONFIG_PATH = {
    "map_file": "env.map_file",
    "action_space_type": "env.action_space_type",
    "max_flat_actions": "env.max_flat_actions",
    "flat_action_version": "env.flat_action_version",
    "max_turns": "env.max_turns",
    "max_actions_per_turn": "env.max_actions_per_turn",
    "reward_config": "env.reward_config",
    "pad_to_size": "env.pad_to_size",
    "enabled_units": "env.enabled_units",
    "fog_of_war": "env.fog_of_war",
    "agent_seat": "env.agent_seat",
    "per_turn_potential": "env.per_turn_potential",
    "include_action_descriptors": "env.include_action_descriptors",
    "engine_overrides": "env.engine_overrides",
    "gold_scale": "env.gold_scale",
    "turn_scale": "env.turn_scale",
    "unit_count_scale": "env.unit_count_scale",
    # The scripted opponent of the bot workers in mixed mode.
    "bot_opponent": "env.opponent",
    "bot_opponent_kwargs": "env.opponent_kwargs",
    "subprocess": "env.use_subprocess",
    "max_steps": "env.max_steps",
    "n_envs": "env.n_envs",
    "total_timesteps": "total_timesteps",
    "seed": "seed",
    "device": "ppo.device",
    "policy": "ppo.policy",
    "turn_discounting": "ppo.turn_discounting",
    "learning_rate": "ppo.learning_rate",
    "n_steps": "ppo.n_steps",
    "batch_size": "ppo.batch_size",
    "n_epochs": "ppo.n_epochs",
    "gamma": "ppo.gamma",
    "gae_lambda": "ppo.gae_lambda",
    "clip_range": "ppo.clip_range",
    "ent_coef": "ppo.ent_coef",
    "vf_coef": "ppo.vf_coef",
    "max_grad_norm": "ppo.max_grad_norm",
    "policy_kwargs": "ppo.policy_kwargs",
    "swap_players": "self_play.swap_players",
    "opponent_update_freq": "self_play.opponent_update_freq",
    "use_opponent_pool": "self_play.use_opponent_pool",
    "pool_size": "self_play.pool_size",
    "pool_strategy": "self_play.pool_strategy",
    "add_to_pool_freq": "self_play.add_to_pool_freq",
    "min_win_rate_for_pool": "self_play.min_win_rate_for_pool",
    "latest_opponent_prob": "self_play.latest_opponent_prob",
    "bot_ratio": "self_play.bot_ratio",
    "eval_freq": "eval.eval_freq",
    "n_eval_episodes": "eval.n_eval_episodes",
    # The fixed scripted opponent of the evaluation env. Used to be unmapped,
    # so the config's value was ignored and the flag's own default ("bot")
    # played instead.
    "eval_opponent": "self_play.eval_opponent",
    "checkpoint_freq": "eval.checkpoint_freq",
    "log_dir": "logging.log_dir",
}

# Config fields only some modes read (review follow-up: the report used to
# treat every mode alike, so a pure self-play run with a bot opponent set, or
# a pool knob with the pool off, passed --strict and did nothing).
# The bot workers exist only in mixed mode.
_BOT_WORKER_FIELDS = frozenset({"env.opponent", "env.opponent_kwargs", "self_play.bot_ratio"})
# The pool settings, read only with the opponent pool on.
_POOL_FIELDS = frozenset(
    {
        "self_play.pool_size",
        "self_play.pool_strategy",
        "self_play.add_to_pool_freq",
        "self_play.min_win_rate_for_pool",
        "self_play.latest_opponent_prob",
    }
)

# Every config field some mode of this script reads: the argparse-mapped
# ones, plus ``self_play.mixed_training`` (selects --mode mixed). A run reads
# the subset :func:`consumed_config_fields` returns for its mode; anything
# else a --config sets away from its default is reported (an error with
# --strict).
CONSUMED_CONFIG_FIELDS: frozenset[str] = frozenset(_ARG_TO_CONFIG_PATH.values()) | {"self_play.mixed_training"}
CONSUMED_ALGORITHMS: tuple[str, ...] = ("self_play", "mixed", "maskable_ppo")


def consumed_config_fields(mode: str, use_opponent_pool: bool) -> frozenset[str]:
    """The config fields a run in ``mode`` (``'self-play'`` / ``'mixed'``) reads."""
    consumed = CONSUMED_CONFIG_FIELDS
    if mode != "mixed":
        consumed -= _BOT_WORKER_FIELDS
    if not use_opponent_pool:
        consumed -= _POOL_FIELDS
    return consumed


def consumed_algorithms(mode: str) -> tuple[str, ...]:
    """The ``algorithm`` labels that describe a run in ``mode``: ``mixed`` only when it is one."""
    return CONSUMED_ALGORITHMS if mode == "mixed" else ("self_play", "maskable_ppo")


IGNORED_FIELD_HINTS: dict[str, str] = {
    "algorithm": "this script trains MaskablePPO by self-play; 'mixed' needs --mode mixed (or self_play.mixed_training: true)",
    "warm_start_path": "use --resume-from to continue a checkpoint",
    "curriculum.*": "read only by train_bootstrap.py",
    "ppo.lr_schedule": "not implemented for the SB3 trainers; the learning rate is constant",
    "self_play.snapshot_freq": "read only by train_feudal_rl.py",
    "env.opponent": "the bot workers' opponent, read only in mixed mode (--mode mixed)",
    "env.opponent_kwargs": "the bot workers' opponent kwargs, read only in mixed mode (--mode mixed)",
    "self_play.bot_ratio": "read only in mixed mode (--mode mixed)",
    "self_play.pool_size": "read only with self_play.use_opponent_pool: true",
    "self_play.pool_strategy": "read only with self_play.use_opponent_pool: true",
    "self_play.add_to_pool_freq": "read only with self_play.use_opponent_pool: true",
    "self_play.min_win_rate_for_pool": "read only with self_play.use_opponent_pool: true",
    "self_play.latest_opponent_prob": "read only with self_play.use_opponent_pool: true",
    "eval.seed_offset": "read only by train_bootstrap.py",
    "eval.resample_eval_seeds": "read only by train_bootstrap.py",
    "eval.best_eligible_after": "read only by train_bootstrap.py",
    "feudal.*": "read only by train_feudal_rl.py",
    "alphazero.*": "read only by train_alphazero.py",
}


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    The options in ``_ARG_TO_CONFIG_PATH`` declare no default here: theirs
    is the config's value (the dataclass defaults with :data:`BASE_DEFAULTS`
    over them, then ``--config``), which :func:`parse_args` sets before
    parsing. ``--help`` shows the values in effect.
    """
    parser = argparse.ArgumentParser(
        description="Train RL agents with self-play",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_config_arguments(parser)

    # Training mode
    parser.add_argument(
        "--mode",
        type=str,
        default="self-play",
        choices=["self-play", "mixed"],
        help="Training mode. 'mixed' trains on one VecEnv where round(n_envs * bot_ratio) workers play "
        "--bot-opponent and the rest self-play",
    )

    # Self-play settings
    parser.add_argument(
        "--swap-players",
        action=argparse.BooleanOptionalAction,
        help="Draw the agent's seat (player 1 or 2) per episode",
    )
    parser.add_argument("--opponent-update-freq", type=int, help="How often to update opponent model (timesteps)")

    # Opponent pool settings
    parser.add_argument(
        "--use-opponent-pool",
        action=argparse.BooleanOptionalAction,
        help="Use pool of historical opponents (--no-use-opponent-pool turns off a config's pool)",
    )
    parser.add_argument("--pool-size", type=int, help="Maximum size of opponent pool")
    parser.add_argument(
        "--pool-strategy",
        type=str,
        choices=["uniform", "recent", "prioritized", "pfsp"],
        help="Opponent selection strategy",
    )
    parser.add_argument("--add-to-pool-freq", type=int, help="How often to add model to pool (timesteps)")
    parser.add_argument(
        "--min-win-rate-for-pool",
        type=float,
        help="Minimum win rate (over the games since the previous pool check) to add the model to the pool "
        "(with --resume-from: the resumed run's, unless given here)",
    )
    parser.add_argument(
        "--latest-opponent-prob",
        type=float,
        help="Once the pool has entries, the per-episode probability of playing the latest snapshot instead of "
        "a pool sample. 0.0 plays a pool sample every episode",
    )

    # Mixed training settings
    parser.add_argument("--bot-ratio", type=float, help="Fraction of workers playing a bot (mixed mode)")
    parser.add_argument(
        "--bot-opponent",
        type=str,
        choices=accepted_names(),
        help="Scripted opponent of the bot workers (mixed mode)",
    )
    parser.add_argument(
        "--bot-opponent-kwargs",
        type=json.loads,
        help="Constructor kwargs for --bot-opponent as a JSON object (e.g. '{\"max_actions\": 10}')",
    )

    # Environment settings
    parser.add_argument("--map-file", type=str, help="Map CSV (none: random 20x20 map)")
    parser.add_argument(
        "--action-space",
        dest="action_space_type",
        type=str,
        choices=["multi_discrete", "flat_discrete"],
        help="Action space type (with --resume-from: the checkpoint's, whatever the default)",
    )
    parser.add_argument(
        "--max-flat-actions",
        type=int,
        help="Action-space size for flat_discrete (with --resume-from: the checkpoint's, whatever the default)",
    )
    parser.add_argument(
        "--flat-action-version",
        type=int,
        choices=FLAT_ACTION_VERSIONS,
        help="Flat policy encoding for actions and unit readiness (none: resume the saved version, else the latest)",
    )
    parser.add_argument("--max-turns", type=int, help="Game-turn limit before a draw (none: no limit)")
    parser.add_argument("--max-actions-per-turn", type=int, help="Per-turn action budget for both seats (none: no budget)")
    parser.add_argument(
        "--reward-config",
        type=json.loads,
        help="Reward weights to change, as a JSON object. They are laid over the --config file's env.reward_config "
        "key by key: a key that is not named keeps the file's value, and one the file does not name either keeps "
        "the env's default",
    )
    parser.add_argument(
        "--pad-to-size",
        type=int,
        nargs=2,
        metavar=("PAD_H", "PAD_W"),
        help="Zero-pad observations to this size (flat_discrete only)",
    )
    parser.add_argument("--n-envs", type=int, help="Number of parallel environments")
    parser.add_argument("--max-steps", type=int, help="Maximum steps per episode")
    parser.add_argument(
        "--subprocess",
        action=argparse.BooleanOptionalAction,
        help="Run envs in worker processes (SubprocVecEnv); --no-subprocess uses DummyVecEnv",
    )
    parser.add_argument("--enabled-units", type=str, help="Comma-separated list of enabled unit types")
    parser.add_argument("--fog-of-war", action=argparse.BooleanOptionalAction, help="Partial observability for both seats")
    parser.add_argument(
        "--agent-seat",
        type=parse_agent_seat,
        help="Seat of the bot workers (mixed mode) and the eval env: 1, 2 or random (drawn per episode). "
        "Self-play workers follow --swap-players.",
    )
    parser.add_argument(
        "--per-turn-potential",
        action=argparse.BooleanOptionalAction,
        help="Apply potential-based shaping only at game-turn boundaries (with --resume-from: as the checkpoint "
        "was trained, unless set)",
    )
    parser.add_argument(
        "--include-action-descriptors",
        action=argparse.BooleanOptionalAction,
        help="Include action_descriptors in flat_discrete observations (auto-enabled for SpatialPointerPolicy)",
    )
    parser.add_argument(
        "--engine-overrides",
        type=json.loads,
        help="Sparse overlay over the engine constants as a JSON object (see EnvConfig.engine_overrides)",
    )
    parser.add_argument("--gold-scale", type=float, help="Observation tanh divisor for gold")
    parser.add_argument("--turn-scale", type=float, help="Observation tanh divisor for the turn")
    parser.add_argument("--unit-count-scale", type=float, help="Observation tanh divisor for unit counts")

    # Training settings
    parser.add_argument(
        "--total-timesteps",
        type=int,
        help="Timesteps this run trains. With --resume-from they are ADDITIONAL steps, on top of the "
        "checkpoint's own (a bootstrap checkpoint keeps the curriculum's count)",
    )
    parser.add_argument("--seed", type=int, help="Random seed")
    parser.add_argument("--device", type=str, help="Device: cpu, cuda, or auto")
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=None,
        help="Cap the trainer process's torch intra-op threads (default: torch's own choice). A self-play worker "
        "process always uses one",
    )
    parser.add_argument("--progress-bar", action=argparse.BooleanOptionalAction, default=True, help="Show SB3's progress bar")

    # PPO hyperparameters
    parser.add_argument(
        "--policy",
        type=str,
        help="Policy class: 'MultiInputPolicy', 'SpatialPointerPolicy', or a dotted 'pkg.module.Class' path",
    )
    parser.add_argument(
        "--turn-discounting",
        action=argparse.BooleanOptionalAction,
        help="Discount PPO returns and GAE only at game-turn boundaries (TurnDiscountedMaskablePPO; with "
        "--resume-from: as the checkpoint was trained, unless set)",
    )
    parser.add_argument("--learning-rate", type=float, help="Learning rate")
    parser.add_argument("--n-steps", type=int, help="Number of steps per update")
    parser.add_argument("--batch-size", type=int, help="Batch size")
    parser.add_argument("--n-epochs", type=int, help="Number of epochs per update")
    parser.add_argument(
        "--gamma", type=float, help="Discount for PPO and shaping (a resume inherits the checkpoint's discount)"
    )
    parser.add_argument("--gae-lambda", type=float, help="GAE lambda")
    parser.add_argument("--clip-range", type=float, help="PPO clip range")
    parser.add_argument("--ent-coef", type=float, help="Entropy coefficient")
    parser.add_argument("--vf-coef", type=float, help="Value function coefficient")
    parser.add_argument("--max-grad-norm", type=float, help="Max gradient norm")
    parser.add_argument(
        "--policy-kwargs",
        type=json.loads,
        help="MaskablePPO policy_kwargs as a JSON object (ignored with --resume-from, which keeps the checkpoint's)",
    )

    # Evaluation settings
    parser.add_argument("--eval-freq", type=int, help="Evaluation frequency (timesteps)")
    parser.add_argument("--n-eval-episodes", type=int, help="Evaluation episodes per seat (the same seeds in both seats)")
    parser.add_argument(
        "--eval-opponent",
        type=str,
        choices=accepted_names(),
        help="Fixed scripted opponent the model is evaluated against (with --config: self_play.eval_opponent)",
    )
    parser.add_argument("--checkpoint-freq", type=int, help="Checkpoint save frequency (timesteps)")

    # Logging settings
    parser.add_argument("--log-dir", type=str, help="Directory the run's own directory is created in")
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Checkpoint to continue: its weights, PPO settings and step counter. The run trains "
        "--total-timesteps more steps in a new run directory, and with --use-opponent-pool restores the "
        "opponent_pool/ of the checkpoint's run directory when it has one",
    )
    logsetup.add_log_level_argument(parser)

    return parser


def _merge_reward_config(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Lay ``--reward-config`` over the ``--config`` file's ``env.reward_config``, key by key.

    The flag used to replace the block: naming one key on top of
    configs/self_play/self_play.yaml dropped the file's +/-50 reward scale
    for the env's default of +/-1000. The parser's default is the file's
    block here, which is also what an absent flag parses to.
    """
    base = parser.get_default("reward_config")
    if isinstance(base, dict) and isinstance(args.reward_config, dict):
        args.reward_config = {**base, **args.reward_config}


def _explicit_ppo_overrides(resolved: ResolvedCli) -> set[str]:
    """The PPO hyperparameters the user chose, on the command line or in the ``--config`` file's ``ppo`` section.

    A ``--resume-from`` run keeps the checkpoint's value for every other one.
    """
    return {key for key in _PPO_OVERRIDABLE_KEYS if resolved.given(key)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line and validate the settings the run will use.

    One path for every setting (:func:`reinforcetactics.rl.cli_config.resolve_cli_config`):
    the config dataclass defaults with :data:`BASE_DEFAULTS` over them, then
    ``--config``, then the flags. So ``parse_args([])`` and ``--config`` with
    an empty file give the same settings.

    With ``--config``, the fields this run's mode does not read are
    reported: a warning, or a usage error with ``--strict``.
    Every mapped flag is then written back into the config and validated
    (:func:`reinforcetactics.rl.config.effective_config`), so a flag cannot
    carry a value the config file would have been rejected for; a bad one
    is a usage error. The run then uses the validated values: the returned
    arguments carry them as coerced (``--reward-config '{"win": "1e3"}'``
    becomes 1000.0, bot kwargs ``{"max_actions": 10.0}`` become 10), not as
    typed. The validated config rides along as ``args._cfg``.

    The vec-env builder's own worker checks run here too
    (:func:`reinforcetactics.rl.self_play.check_worker_split`): in mixed
    mode ``env.opponent: self`` passes config validation (and argparse does
    not check config-seeded defaults against ``--bot-opponent``'s choices),
    but leaves the bot workers without a scripted opponent. So do a
    ``--resume-from`` checkpoint that does not exist, a map file that does
    not exist and a device torch cannot parse
    (:func:`reinforcetactics.rl.cli_config.check_run_inputs`). Each would
    otherwise fail only once the run had created its directory.

    With ``--resume-from`` the action space is the checkpoint's
    (:func:`follow_resume_action_space`): it replaces the default, and a
    different one given on the command line or in the file is a usage error.
    The pool gate is the resumed run's (:func:`follow_resume_recorded_settings`)
    unless ``--min-win-rate-for-pool`` is given, and the discounting is the
    one the checkpoint was trained with (:func:`follow_resume_discounting`)
    unless it is set on the command line or in the file.
    """
    parser = build_parser()
    resolved = resolve_cli_config(
        parser,
        argv,
        arg_to_config=_ARG_TO_CONFIG_PATH,
        base_defaults=BASE_DEFAULTS,
        entry_point=lambda a: f"train_self_play.py --mode {a.mode}",
        consumed=lambda a: consumed_config_fields(a.mode, a.use_opponent_pool),
        algorithms=lambda a: consumed_algorithms(a.mode),
        hints=IGNORED_FIELD_HINTS,
        convert={"enabled_units": _enabled_units_list},
        # ``self_play.mixed_training: true`` selects mixed mode unless
        # --mode is given on the command line.
        extra_defaults=lambda cfg: {"mode": "mixed"} if cfg.self_play.mixed_training else {},
        check_args=_merge_reward_config,
        # Validated as self-play's whatever the file's label: the shaping/discount
        # pairing binds this trainer, which reads both settings.
        validate_as="self_play",
    )
    args = resolved.args
    args._cfg = resolved.config
    args._ignored_config_fields = resolved.ignored
    args._explicit_ppo_overrides = _explicit_ppo_overrides(resolved)
    args._reward_config_given = "reward_config" in resolved.explicit
    if args.torch_threads is not None and args.torch_threads < 1:
        usage_error(parser, "--torch-threads must be >= 1")
    check_run_inputs(parser, map_file=args.map_file, device=args.device)
    try:
        check_worker_split(
            args.n_envs,
            args.bot_ratio if args.mode == "mixed" else 0.0,
            bot_opponent=args.bot_opponent,
            bot_opponent_kwargs=args.bot_opponent_kwargs,
            latest_opponent_prob=args.latest_opponent_prob,
        )
    except (TypeError, ValueError) as exc:
        usage_error(
            parser,
            f"--mode {args.mode}: {exc}. The workers are set by --n-envs, --bot-ratio, --bot-opponent and "
            "--bot-opponent-kwargs (with --config: env.n_envs, self_play.bot_ratio, env.opponent, env.opponent_kwargs)",
        )
    if args.resume_from and not any(Path(p).is_file() for p in (args.resume_from, f"{args.resume_from}.zip")):
        # MaskablePPO.load, like the flat-table version read, also tries the
        # path with ".zip" appended.
        usage_error(parser, f"--resume-from: checkpoint '{args.resume_from}' does not exist")
    if args.resume_from:
        follow_resume_action_space(parser, args, resolved)
        follow_resume_recorded_settings(args, resolved)
        follow_resume_discounting(parser, args, resolved)
    return args


def main(argv: list[str] | None = None) -> int:
    """Main entry point. Returns the exit code: 0, or ``128 + signal`` for a run a signal stopped."""
    args = parse_args(argv)
    logsetup.configure_logging(args.log_level, default="INFO")

    # Set device
    args.device = resolve_device(args.device)
    torch_threads = limit_torch_threads(args.torch_threads)

    # Print settings
    logger.info("Starting training on %s", args.device)
    logger.info("Torch threads: %d", torch_threads)
    logger.info("Mode: %s", args.mode)
    logger.info("Total timesteps: %s", f"{args.total_timesteps:,}")
    logger.info("Parallel envs: %d", args.n_envs)
    logger.info("Opponent pool: %s", "enabled" if args.use_opponent_pool else "disabled")

    # Train
    run = run_self_play(args, argv=sys.argv if argv is None else [Path(__file__).name, *argv])

    if run.status == COMPLETED:
        logger.info("Training complete! Logs saved to: %s", run.run_dir)
    else:
        logger.warning("Training %s (exit code %d). Logs saved to: %s", run.status, run.exit_code, run.run_dir)
    return run.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
