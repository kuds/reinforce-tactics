"""
Train the feudal (manager-worker) agent.

Usage:
    # The shipped config: the 6x6 starter map against an opponent that never moves
    python scripts/train/train_feudal_rl.py --config configs/feudal/feudal_rl.yaml

    # The next phase: the same run against a RandomBot that takes 2 actions a turn
    python scripts/train/train_feudal_rl.py --config configs/feudal/feudal_rl.yaml \
        --resume logs/feudal_rl_<run>/final_model.pt \
        --opponent random --opponent-kwargs '{"max_actions": 2}' --total-timesteps 400000

    # Self-play against snapshots of the agent, then continue the run
    python scripts/train/train_feudal_rl.py --opponent self --map-file maps/1v1/beginner.csv
    python scripts/train/train_feudal_rl.py --opponent self --resume logs/feudal_rl_<run>/final_model.pt

This script trains the feudal agent only. Flat MaskablePPO is trained by
scripts/train/train_bootstrap.py (configs/ppo/maskable_ppo.yaml is a
one-stage starter config for it).

``--total-timesteps`` is the step count the run ends at. A ``--resume``
checkpoint brings its own count, so resuming trains the steps that are left
(none, if the checkpoint already reached the total). It also brings the
reward settings it was trained with (:data:`REWARD_SETTINGS`, from its
``training_state`` or its run's ``config.json``): they replace the defaults
and the ``--config`` file's values, and only a flag on the command line
changes them. So do its learning rate, LR scales and manager horizon
(:func:`recorded_training_settings`). Without a map file it also brings the
generated map it trained on (:func:`follow_resume_map_seed`), whatever ``--seed`` is.

Each run gets its own directory ``<log-dir>/feudal_rl_<UTC>_s<seed>``
(:mod:`reinforcetactics.experiments.run_context`), holding:

- ``config.json``, written when the run starts: the arguments, the effective
  config, the env settings as resolved (``env_kwargs``), and under
  ``provenance`` the commit, library versions and command line;
- ``run_status.json``, written when it ends: ``completed``, ``interrupted``
  (by SIGTERM or Ctrl-C) or ``failed`` (with the exception's type), and the
  timesteps reached. A run that was killed outright has none;
- ``final_model.pt`` after a completed run. On SIGTERM or Ctrl-C the run
  stops at the next env step (or minibatch), saves ``interrupted_model.pt``
  and exits with 143 or 130; a second signal exits at once. Both files
  resume with ``--resume``. A failed run saves neither: its periodic
  ``checkpoints/`` and ``best_model/`` remain.

Exit codes: 0 completed; 1 a failure (an exception, with its traceback);
2 a usage error, one ``train_feudal_rl.py: error: ...`` message on stderr
(no traceback, no usage text) and nothing written (bad arguments, among
them a map file that does not exist, a device torch cannot parse and a
``--resume`` file that does not exist or is not a feudal checkpoint; a
``--config`` file that does not load or validate; with ``--strict`` a field
this run does not read); 130 / 143 stopped by Ctrl-C / SIGTERM.
"""

import argparse
import json
import logging
import random
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

# Local imports
from reinforcetactics import logsetup
from reinforcetactics.experiments.run_context import RunContext, checkpoint_run_record, new_run_dir, resume_settings
from reinforcetactics.experiments.seed_runs import COMPLETED
from reinforcetactics.game.bot_registry import accepted_names
from reinforcetactics.rl.cli_config import (
    ResolvedCli,
    add_config_arguments,
    check_run_inputs,
    explicit_dests,
    resolve_cli_config,
    usage_error,
)
from reinforcetactics.rl.config import FEUDAL_INTRINSIC_REWARD_FORMS, EnvConfig, apply_overrides
from reinforcetactics.rl.gym_env import accepted_opponents, parse_agent_seat
from reinforcetactics.rl.masking import build_env
from reinforcetactics.rl.runtime import limit_torch_threads, resolve_device, seed_everything

logger = logsetup.script_logger(__file__)

_FLAT_PPO_POINTER = (
    "This script trains the feudal agent only. For flat MaskablePPO use scripts/train/train_bootstrap.py "
    "(configs/ppo/maskable_ppo.yaml is a one-stage starter config for it)."
)

# Where this trainer's defaults differ from the config dataclasses', on
# purpose: a feudal run is long (the dataclass budget is 1M steps), an episode
# gets 500 agent steps (at the dataclass's 200 most games are cut off before
# they are decided), and the self-play pool keeps 5 snapshots (each is a whole
# agent held in memory). Each episode draws the agent's seat (the dataclass
# trains seat 1): a self-play snapshot plays the other seat, which the agent
# otherwise never trained. The worker emits 6-vector actions, so the action
# space is multi_discrete (the library default is flat_discrete). They hold
# with or without --config (a file that names the field wins), and
# configs/feudal/feudal_rl.yaml states all but the pool size.
BASE_DEFAULTS: dict[str, Any] = {
    "total_timesteps": 10_000_000,
    "env.max_steps": 500,
    "env.agent_seat": "random",
    "env.action_space_type": "multi_discrete",
    "self_play.pool_size": 5,
}

FINAL_MODEL = "final_model.pt"
# What a run stopped by SIGTERM / Ctrl-C saves instead: its directory must not look like a finished run's.
INTERRUPTED_MODEL = "interrupted_model.pt"

# EnvConfig fields the envs are not given. This trainer discounts per step, so
# shaping must not be paid per game-turn, and its worker emits the 6-vector
# (multi_discrete) action, so the flat_discrete settings apply to nothing.
_ENV_FIELDS_NOT_FORWARDED = ("per_turn_potential", "include_action_descriptors", "max_flat_actions", "flat_action_version")

# The settings that define the rewards the agent's value heads learn. A
# --resume keeps the checkpoint's unless a flag names one: three of their
# defaults changed (reward_scale 1.0 -> 0.001, intrinsic_reward_scale 1.0 ->
# 0.1, and the goal reward's form from "level" to "potential"), and a run
# resumed with the command that started it went on against value targets
# 1000x smaller than the ones its heads had learned, unannounced.
REWARD_SCALES = ("worker_reward_alpha", "reward_scale", "intrinsic_reward_scale")
REWARD_SETTINGS = (*REWARD_SCALES, "intrinsic_reward_form")
# What else a --resume keeps unless a flag names it: loading the checkpoint
# used to put its values back over any flag, while config.json recorded the flag.
TRAINING_SETTINGS = ("learning_rate", "worker_lr_scale", "manager_lr_scale", "manager_horizon")

# A collapsed policy: its entropy at a small fraction of the first update's,
# or the env rejecting most of a rollout's actions.
ENTROPY_COLLAPSE_FRACTION = 0.1
INVALID_RATE_LIMIT = 0.5
# A pre-clip gradient norm this many times ppo.max_grad_norm, two updates in a
# row. On the 6x6 starter map, runs that learned stayed at about 2 times the clip
# or below; with the "level" goal reward the worker was at 40 to 65 times and unlearned.
GRAD_NORM_LIMIT = 20.0


def build_env_kwargs(args) -> dict[str, Any]:
    """The ``StrategyGameEnv`` keywords of this run's envs, from the effective config (``args._cfg``).

    Every ``EnvConfig`` field (``EnvConfig.to_env_kwargs``) except
    :data:`_ENV_FIELDS_NOT_FORWARDED`, plus the trainer's discount: the
    env's potential-based shaping ``gamma * Phi(s') - Phi(s)`` is only
    policy-invariant for the discount the learner uses.

    Without a map file, ``map_seed`` names the one generated map all of the
    run's envs play, the eval env included; left to themselves they would
    each generate another. It is the run seed, or on a ``--resume`` the map
    the checkpoint trained on when it records one
    (:func:`follow_resume_map_seed`). With a map file there is no
    ``map_seed`` (the keys stay the config's).
    """
    cfg = args._cfg
    generated_map: dict[str, Any] = {}
    if cfg.env.map_file is None:
        recorded = getattr(args, "_resume_map_seed", None)
        generated_map["map_seed"] = cfg.seed if recorded is None else recorded
    return cfg.env.to_env_kwargs(gamma=cfg.ppo.gamma, exclude=_ENV_FIELDS_NOT_FORWARDED, **generated_map)


def _run_record(args, env_kwargs: dict[str, Any] | None = None, resume: dict[str, Any] | None = None) -> dict:
    """What ``config.json`` records: the arguments, the effective config and the env settings.

    ``config`` is the effective config as a plain dict (``args._cfg``: the
    defaults and the ``--config`` file with every flag written in, so it
    agrees with the top-level values) and ``config_path`` is the ``--config``
    path. ``env_kwargs`` is what the training envs are built with, which is
    what a later evaluation of a checkpoint reads
    (``saved_policy.recorded_env_kwargs``); a self-play run's leaves the
    opponent out, so that reader falls back to ``eval_opponent``. ``resume``
    says where a resumed run started.
    """
    record = {k: v for k, v in vars(args).items() if not k.startswith("_") and k != "config"}
    record["config_path"] = args.config
    record["config"] = args._cfg.to_dict()
    env_kwargs = dict(build_env_kwargs(args) if env_kwargs is None else env_kwargs)
    if args.opponent == "self":
        env_kwargs.pop("opponent", None)
        env_kwargs.pop("opponent_kwargs", None)
    record["env_kwargs"] = env_kwargs
    # The --config fields this run does not read (parse_args warned about them).
    record["ignored_config_fields"] = list(getattr(args, "_ignored_config_fields", ()))
    record["device_requested"] = getattr(args, "_device_requested", args.device)
    record["torch_threads_in_effect"] = getattr(args, "_torch_threads_in_effect", None)
    if resume is not None:
        record["resume"] = resume
    return record


def _make_strategy_env(args, *, seed: int | None = None, **overrides):
    """Build a plain :class:`StrategyGameEnv` from the effective config (:func:`build_env_kwargs`).

    ``overrides`` replace env keywords (the eval env's ``opponent``). With a
    ``seed`` the env is reset once with it.
    """
    return build_env(seed=seed, mask=False, **{**build_env_kwargs(args), **overrides})


def _make_training_state(
    total_timesteps,
    best_eval_reward,
    best_eval_win_rate,
    last_eval_step,
    last_ckpt_step,
    last_snapshot_step=0,
    reward_settings: dict[str, float] | None = None,
    map_seed: int | None = None,
    best_eval_on: dict[str, Any] | None = None,
):
    """Pack the resumeable counters/best-metric state into a checkpoint dict.

    Including ``last_snapshot_step`` lets self-play resume cleanly: the
    snapshot cadence picks up where it left off rather than firing
    immediately on the first post-resume update. ``reward_settings`` (the
    run's :data:`REWARD_SCALES`; the agent itself saves the form) and ``map_seed`` (its generated map's,
    None on a map file) are what a ``--resume`` keeps. ``best_eval_on``
    (:func:`evaluation_setup`) says what the best eval scores were measured on.
    """
    state: dict[str, Any] = {
        "total_timesteps": int(total_timesteps),
        "best_eval_reward": float(best_eval_reward),
        "best_eval_win_rate": float(best_eval_win_rate),
        "last_eval_step": int(last_eval_step),
        "last_ckpt_step": int(last_ckpt_step),
        "last_snapshot_step": int(last_snapshot_step),
    }
    if reward_settings is not None:
        state["reward_settings"] = {key: float(value) for key, value in reward_settings.items()}
    if map_seed is not None:
        state["map_seed"] = int(map_seed)
    if best_eval_on is not None:
        state["best_eval_on"] = best_eval_on
    return state


def evaluation_setup(args, env_kwargs: dict[str, Any]) -> dict[str, Any]:
    """What this run's eval scores are measured on: the opponent, the map, the seats and the sampled or greedy policy.

    A resumed run keeps its checkpoint's best eval score only while this
    stays the same: a score against another opponent is not one to beat.
    """
    cfg = args._cfg
    self_play = args.opponent == "self"
    return {
        "opponent": args.eval_opponent if self_play else args.opponent,
        "opponent_kwargs": None if self_play else cfg.env.opponent_kwargs,
        "map_file": env_kwargs.get("map_file"),
        "map_seed": env_kwargs.get("map_seed"),
        "seats": cfg.eval.resolve_eval_seats(cfg.env),
        "deterministic": cfg.eval.eval_deterministic,
    }


def recorded_reward_settings(checkpoint: str | Path) -> tuple[dict[str, float], str] | None:
    """The :data:`REWARD_SCALES` a feudal checkpoint was trained with, and the file they were read from; None if unrecorded.

    A checkpoint this trainer saves carries them in its ``training_state``.
    An older one (or a self-play snapshot) is read through the
    ``config.json`` of its run directory, where every run of this trainer
    has recorded them at the top level.
    """
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=True).get("training_state") or {}
    settings = state.get("reward_settings")
    if isinstance(settings, dict):
        return {key: float(settings[key]) for key in REWARD_SCALES if key in settings}, str(checkpoint)
    found = checkpoint_run_record(checkpoint)
    if found is not None:
        record, path = found
        values = {
            key: float(record[key])
            for key in REWARD_SCALES
            if isinstance(record.get(key), (int, float)) and not isinstance(record.get(key), bool)
        }
        if values:
            return values, str(path)
    return None


def recorded_reward_form(checkpoint: str | Path) -> str | None:
    """The goal-reward formula a feudal checkpoint names in its ``hyperparams``; None for one saved before they named it."""
    import torch

    hyperparams = torch.load(checkpoint, map_location="cpu", weights_only=True).get("hyperparams") or {}
    return hyperparams.get("intrinsic_reward_form")


# What every checkpoint this trainer saves holds (FeudalRLAgent.save_checkpoint).
_FEUDAL_CHECKPOINT_KEYS = frozenset({"feature_extractor", "manager", "worker"})


def check_resume_checkpoint(parser: argparse.ArgumentParser, path: str) -> None:
    """End with a usage error when the ``--resume`` file is not a feudal checkpoint this trainer can load.

    Read once with ``torch.load``, as the run's own load reads it. A file
    that exists but does not load (a YAML file, a self-play ``.zip``, a
    checkpoint of the removed 6-head worker) used to create the run
    directory, record the run as failed and exit 1 with a traceback;
    train_alphazero.py and train_self_play.py already refused it as a usage
    error.
    """
    import torch

    from reinforcetactics.rl.feudal_rl import _reject_legacy_worker_checkpoint

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or not _FEUDAL_CHECKPOINT_KEYS <= checkpoint.keys():
            raise ValueError("not a feudal checkpoint (it has no feature_extractor, manager and worker state)")
        _reject_legacy_worker_checkpoint(checkpoint)
    except Exception as exc:  # noqa: BLE001 - torch.load's errors for a file that is not a checkpoint have no common base
        usage_error(parser, f"--resume {path}: {exc}")


def follow_resume_reward_settings(args: argparse.Namespace, resolved: ResolvedCli) -> None:
    """Continue a ``--resume`` with the :data:`REWARD_SETTINGS` its checkpoint was trained with.

    A flag on the command line wins, with a warning when it differs; a
    default or a ``--config`` value gives way to the recorded value
    (:func:`reinforcetactics.experiments.run_context.resume_settings`).
    Sets ``args`` and ``args._cfg``, ``args._resume_reward_settings`` (what
    ``config.json`` records under ``resume``) and ``args._resume_notes`` (what
    the run logs once its log is open). A checkpoint that names no
    ``intrinsic_reward_form`` was trained on ``"level"``, the only one before
    the form was recorded. A file that does not load leaves
    the settings as they are, with a warning: the run's own load of the
    checkpoint reports what is wrong with it.
    """
    current = {key: getattr(args, key) for key in REWARD_SETTINGS}
    settings = ", ".join(f"{key}={value}" for key, value in current.items())
    args._resume_reward_settings = None
    try:
        found = recorded_reward_settings(args.resume)
        form = recorded_reward_form(args.resume)
    except Exception as exc:  # torch.load's errors for a file that is not a checkpoint have no common base
        args._resume_notes = [
            (
                logging.WARNING,
                f"--resume: could not read the reward settings {args.resume} was trained with ({exc}): "
                f"continuing with {settings}",
            )
        ]
        return
    args._resume_notes = []
    _keep_recorded(
        args,
        resolved,
        {"intrinsic_reward_form": form or "level"},
        f"recorded in {args.resume}" if form else f"{args.resume} names none, so it is from before there was another",
    )
    if found is None:
        scales = ", ".join(f"{key}={current[key]}" for key in REWARD_SCALES)
        args._resume_notes.append(
            (
                logging.WARNING,
                f"--resume: {args.resume} does not record the reward scales it was trained with (no "
                f"training_state entry, no config.json in its run directory): continuing with {scales}. If the "
                "run used other values, pass them",
            )
        )
        return
    recorded, source = found
    _keep_recorded(args, resolved, recorded, f"recorded in {source}")
    args._resume_reward_settings = {"source": source, **recorded, "intrinsic_reward_form": form or "level"}


def _keep_recorded(args: argparse.Namespace, resolved: ResolvedCli, recorded: dict[str, Any], source: str) -> None:
    """Set ``args`` and ``args._cfg`` to the ``recorded`` values no flag overrides; adds to ``args._resume_notes``."""
    kept, notes = resume_settings(
        recorded,
        {key: getattr(args, key) for key in recorded},
        on_command_line=resolved.explicit,
        options={key: "--" + key.replace("_", "-") for key in recorded},
        source=source,
        in_config_file=[key for key in recorded if resolved.given(key) and key not in resolved.explicit],
    )
    args._resume_notes += notes
    for key, value in kept.items():
        setattr(args, key, value)
    if kept:
        args._cfg = apply_overrides(args._cfg, {_ARG_TO_CONFIG_PATH[key]: value for key, value in kept.items()})


def recorded_training_settings(checkpoint: str | Path) -> dict[str, float | int]:
    """The :data:`TRAINING_SETTINGS` a feudal checkpoint was trained with; the ones it does not hold are left out.

    The learning rates are the base rates of its optimizer state (what the
    LR schedule multiplies). The run's ``config.json`` is not asked: that of
    an earlier resume records the flags the resume did not apply.
    """
    import torch

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    settings: dict[str, float | int] = {}
    groups = [g for name in ("worker_optimizer", "manager_optimizer") for g in (saved.get(name) or {}).get("param_groups", ())]
    if len(groups) == 3:  # FeudalRLAgent.setup_training: the feature extractor, the worker, the manager
        base, worker, manager = (float(group.get("initial_lr", group["lr"])) for group in groups)
        settings["learning_rate"] = base
        if base > 0:
            # Rounded: 3e-4 * 0.3 / 3e-4 is not 0.3.
            settings["worker_lr_scale"] = float(f"{worker / base:.12g}")
            settings["manager_lr_scale"] = float(f"{manager / base:.12g}")
    horizon = (saved.get("hyperparams") or {}).get("manager_horizon")
    if horizon is not None:
        settings["manager_horizon"] = int(horizon)
    return settings


def follow_resume_training_settings(args: argparse.Namespace, resolved: ResolvedCli) -> None:
    """Continue a ``--resume`` with the :data:`TRAINING_SETTINGS` of its checkpoint, unless a flag names one.

    As :func:`follow_resume_reward_settings`, which is called first. Sets
    ``args._resume_training_settings``, which ``config.json`` records under
    ``resume``. A file that does not load changes nothing: the reward
    settings' note has said so.
    """
    args._resume_training_settings = None
    try:
        recorded = recorded_training_settings(args.resume)
    except Exception:  # torch.load's errors for a file that is not a checkpoint have no common base
        return
    _keep_recorded(args, resolved, recorded, f"recorded in {args.resume}")
    args._resume_training_settings = recorded


def recorded_map_seed(checkpoint: str | Path) -> tuple[int, str] | None:
    """The seed of the generated map a feudal checkpoint trained on, and the file it was read from; None if unrecorded.

    A checkpoint this trainer saves carries it in its ``training_state``
    when its run had no map file. An older one (or a self-play snapshot) is
    read through the ``env_kwargs`` its run's ``config.json`` recorded. A
    run on a map file records none, and neither did the trainer of the base
    commit, whose envs each drew a map of their own.
    """
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=True).get("training_state") or {}
    seed = state.get("map_seed")
    if isinstance(seed, int) and not isinstance(seed, bool):
        return seed, str(checkpoint)
    found = checkpoint_run_record(checkpoint)
    if found is not None:
        record, path = found
        env_kwargs = record.get("env_kwargs")
        seed = env_kwargs.get("map_seed") if isinstance(env_kwargs, dict) else None
        if isinstance(seed, int) and not isinstance(seed, bool):
            return seed, str(path)
    return None


def follow_resume_map_seed(args: argparse.Namespace) -> None:
    """Continue a ``--resume`` without a map file on the generated map its checkpoint trained on.

    The map is part of what the policy learned, as for self-play: the
    recorded seed wins over the run seed (``--seed`` still seeds training),
    with a warning when they differ. A map file (``--map-file`` or the
    ``--config`` file's ``env.map_file``) wins over both; a checkpoint
    that records no map keeps the run seed's, with a note. Called after
    :func:`follow_resume_reward_settings`: sets ``args._resume_map_seed``
    (what :func:`build_env_kwargs` reads) and adds to
    ``args._resume_notes``. A file that does not load changes nothing: the
    reward settings' note has said so.
    """
    args._resume_map_seed = None
    if args._cfg.env.map_file is not None:
        return
    try:
        found = recorded_map_seed(args.resume)
    except Exception:  # torch.load's errors for a file that is not a checkpoint have no common base
        return
    seed = args._cfg.seed
    if found is None:
        args._resume_notes.append(
            (
                logging.INFO,
                f"--resume: {args.resume} does not record a generated map (a run on a map file, or one from "
                f"before map seeds were recorded): the envs play the map seed {seed} generates",
            )
        )
        return
    recorded, source = found
    args._resume_map_seed = recorded
    if recorded != seed:
        args._resume_notes.append(
            (
                logging.WARNING,
                f"--resume: the envs play the generated map the checkpoint trained on (map_seed {recorded}, "
                f"recorded in {source}), not the one this run's seed {seed} would generate; pass --map-file to "
                "train on a map file instead",
            )
        )


class SnapshotPool:
    """The self-play opponents: the newest ``size`` snapshots of the agent under training.

    Each snapshot is a checkpoint file under ``directory`` (kept for the
    record) and that file loaded once, so an env's reset builds its opponent
    from memory. The checkpoint carries the training env's observation
    scales and per-turn action budget, so the opponent plays under the
    learner's settings; like the learner in a rollout, it samples its
    actions.
    """

    def __init__(self, directory: Path, size: int) -> None:
        self.directory = Path(directory)
        self.size = max(int(size), 1)
        # (file, loaded checkpoint), newest first.
        self.snapshots: list[tuple[Path, dict[str, Any]]] = []
        # Env slot -> the opponent of that env's current episode.
        self._live: dict[int, Any] = {}
        self._finished_turn_errors = 0

    def add(self, agent, timestep: int) -> Path:
        """Snapshot ``agent`` as it is now; drops the oldest snapshot beyond ``size``."""
        import torch

        path = self.directory / f"opp_{timestep}.pt"
        agent.save_checkpoint(str(path))
        self.snapshots.insert(0, (path, torch.load(path, map_location="cpu", weights_only=True)))
        while len(self.snapshots) > self.size:
            old, _ = self.snapshots.pop()
            if old != path:
                # Fine if it is already gone (removed by another process).
                old.unlink(missing_ok=True)
        return path

    def factory(self, slot: int) -> Callable[[Any, int], Any]:
        """The opponent factory for env number ``slot`` (``StrategyGameEnv.set_self_play_opponent_factory``).

        Each call (one per env reset) draws a snapshot uniformly and returns
        a fresh ``ModelBot`` for it, bound to the given game state. A
        snapshot that does not load raises: a run must not go on against a
        substitute opponent.
        """

        def build(game_state, opponent_player: int):
            from reinforcetactics.game.model_bot import ModelBot

            if not self.snapshots:
                raise RuntimeError("the self-play snapshot pool is empty: add a snapshot before the first env reset")
            previous = self._live.pop(slot, None)
            if previous is not None:
                self._finished_turn_errors += int(previous.turn_errors)
            path, checkpoint = random.choice(self.snapshots)
            bot = ModelBot(
                game_state,
                player=opponent_player,
                model_path=str(path),
                deterministic=False,
                preloaded_feudal_ckpt=checkpoint,
            )
            self._live[slot] = bot
            return bot

        return build

    @property
    def turn_errors(self) -> int:
        """Turns an opponent of this pool gave up on an exception (``ModelBot`` then only ends its turn)."""
        return self._finished_turn_errors + sum(int(bot.turn_errors) for bot in self._live.values())


def health_warnings(
    losses: dict[str, float],
    first: dict[str, float],
    invalid_rate: float,
    *,
    previous: dict[str, float] | None = None,
    max_grad_norm: float = 0.0,
) -> dict[str, str]:
    """Signs in one update's metrics that the policy has collapsed or is about to, by kind.

    ``first`` holds the first update's entropies. An entropy below
    :data:`ENTROPY_COLLAPSE_FRACTION` of it means the policy has settled on
    (nearly) one action; the measure is relative because the worker's and
    the manager's entropies start at different levels. ``invalid_rate`` is
    the fraction of the rollout's actions the env rejected. ``previous``
    holds the metrics of the update before: a gradient norm above
    :data:`GRAD_NORM_LIMIT` times ``max_grad_norm`` in both is reported.
    """
    found = {}
    for key in ("worker_entropy", "manager_entropy"):
        start, now = first.get(key, 0.0), losses.get(key, 0.0)
        if start > 0.0 and now < ENTROPY_COLLAPSE_FRACTION * start:
            found[key] = (
                f"{key} fell to {now:.4f} from {start:.4f} at the first update: the policy has collapsed to "
                "(nearly) one action. Check feudal.reward_scale and feudal.intrinsic_reward_scale against the "
                "env's reward magnitudes (train/*_value_loss, train/*_grad_norm)"
            )
    if invalid_rate > INVALID_RATE_LIMIT:
        found["invalid_action_rate"] = f"the env rejected {invalid_rate:.0%} of the rollout's actions"
    for key in ("worker_grad_norm", "manager_grad_norm"):
        before, now = (previous or {}).get(key, 0.0), losses.get(key, 0.0)
        if max_grad_norm > 0 and min(before, now) > GRAD_NORM_LIMIT * max_grad_norm:
            found[key] = (
                f"{key} was {before:.1f} and {now:.1f} in the last two updates, more than {GRAD_NORM_LIMIT:.0f} times "
                f"the clip (ppo.max_grad_norm {max_grad_norm}). Check feudal.reward_scale, feudal.intrinsic_reward_scale "
                "and feudal.intrinsic_reward_form (train/*_value_loss, train/worker_intrinsic_mean)"
            )
    return found


def train_feudal_rl(args) -> Path:
    """Train the feudal agent; returns the run directory. See :func:`run_feudal_rl`."""
    return run_feudal_rl(args).run_dir


def run_feudal_rl(args, *, argv: Sequence[str] | None = None) -> RunContext:
    """
    Train the feudal agent (manager-worker hierarchy) in a run directory of its own.

    Args:
        args: Parsed command-line arguments (:func:`parse_args`)
        argv: The command line to record (default: ``sys.argv``)

    Returns:
        The run's context, closed: ``run_dir``, ``status`` (completed, or
        interrupted by a stop signal) and ``exit_code``. A failure raises,
        after ``run_status.json`` has recorded it.
    """
    print("\n" + "=" * 60)
    print("Training Feudal RL Agent (Manager-Worker Hierarchy)")
    print("=" * 60 + "\n")

    env_kwargs = build_env_kwargs(args)
    run = RunContext(
        new_run_dir(args.log_dir, "feudal_rl", seed=args.seed),
        trainer="train_feudal_rl.py",
        seed=args.seed,
        argv=argv,
    )
    with run:
        # Before any env or model exists, so a run that dies building them still says what it was.
        run.write_config(_run_record(args, env_kwargs))
        for level, message in getattr(args, "_resume_notes", ()):
            logger.log(level, "%s", message)
        _train(args, env_kwargs, run)
    return run


def _train(args, env_kwargs: dict[str, Any], run: RunContext) -> None:
    """Build the envs and the agent, train to ``args.total_timesteps`` (or to a stop signal), save."""
    from torch.utils.tensorboard import SummaryWriter

    from reinforcetactics.rl.feudal_rl import FeudalRLAgent, env_settings_of

    log_dir = run.run_dir

    # Seed everything that drives the feudal training path (python, numpy, torch).
    seed_everything(args.seed)

    checkpoint_dir = log_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    (log_dir / "best_model").mkdir(exist_ok=True)

    # Create environments. ``--n-envs > 1`` activates vectorized rollouts via
    # ``FeudalRLAgent.collect_rollout_vec``; per-env state lives inside the
    # agent so the envs themselves can be plain StrategyGameEnv instances.
    # A self-play env is reset only once its opponent factory is set (below):
    # until then it has no opponent at all.
    self_play_enabled = args.opponent == "self"
    first_seed = None if self_play_enabled else args.seed
    env = _make_strategy_env(args, seed=first_seed)
    # Evaluation is against a fixed scripted opponent, so its scores do not
    # drift with the self-play opponent's strength.
    if self_play_enabled:
        eval_env = _make_strategy_env(args, seed=args.seed + 10_000, opponent=args.eval_opponent, opponent_kwargs=None)
    else:
        eval_env = _make_strategy_env(args, seed=args.seed + 10_000)
    vec_envs: list = []
    if args.n_envs > 1:
        # Each env gets a distinct seed so rollouts aren't perfectly correlated.
        for i in range(args.n_envs):
            vec_envs.append(_make_strategy_env(args, seed=None if self_play_enabled else args.seed + i + 1))

    # Create agent
    agent = FeudalRLAgent(
        observation_space=env.observation_space,
        grid_width=env.grid_width,
        grid_height=env.grid_height,
        agent_player=getattr(env, "agent_player", 1),
        device=args.device,
    )
    agent.manager_horizon = args.manager_horizon

    # Setup training
    agent.setup_training(
        learning_rate=args.learning_rate,
        manager_lr_scale=args.manager_lr_scale,
        worker_lr_scale=args.worker_lr_scale,
    )

    def _param_groups() -> list[dict]:
        return [group for opt in (agent.worker_optimizer, agent.manager_optimizer) for group in opt.param_groups]

    base_lrs = [group["lr"] for group in _param_groups()]

    # collect_rollout auto-initializes _last_obs on first call, so no need
    # to prime it here.
    agent.reset_goal()

    # Resume from a prior checkpoint if requested. We restore weights +
    # optimizer state via load_checkpoint, then pull timesteps and the best
    # eval metric out of the returned training_state blob so the run picks
    # up where it left off (eval cadence, best-model tracking, LR schedule).
    resume_state: dict = {}
    if args.resume:
        print(f"Resuming from {args.resume}")
        resume_state = agent.load_checkpoint(args.resume) or {}
        if not resume_state:
            print("  (no training_state in checkpoint — starting counters from 0)")
        # The record again, now that the checkpoint's step count is known.
        resume = {
            "from": str(args.resume),
            "start_timesteps": int(resume_state.get("total_timesteps", 0)),
            # What the checkpoint was trained with (parse_args kept these unless a flag differs).
            "recorded_reward_settings": getattr(args, "_resume_reward_settings", None),
            "recorded_training_settings": getattr(args, "_resume_training_settings", None),
        }
        run.write_config(_run_record(args, env_kwargs, resume))
    # Every checkpoint (the self-play snapshots first of all) records the
    # settings of the env this run trains in, not a resumed checkpoint's.
    agent.env_settings = env_settings_of(env)
    # parse_args took a resumed checkpoint's values over unless a flag named
    # another, and loading the checkpoint has just put all of them back.
    agent.intrinsic_reward_form = args.intrinsic_reward_form
    agent.manager_horizon = args.manager_horizon

    total_timesteps = int(resume_state.get("total_timesteps", 0))
    start_timesteps = total_timesteps
    run.record(start_timesteps=start_timesteps, target_total_timesteps=int(args.total_timesteps))

    # ----- Self-play setup -----
    # When ``--opponent self``, the env's opponent is a snapshot of the agent
    # under training, refreshed every ``--opponent-snapshot-freq`` env steps.
    # A small rolling pool (``--opponent-pool-size`` snapshots) provides
    # diversity — each fresh episode samples one from the pool.
    snapshot_pool = SnapshotPool(log_dir / "snapshots", args.opponent_pool_size)
    last_snapshot_step = int(resume_state.get("last_snapshot_step", 0))

    if self_play_enabled:
        # Every env that plays episodes needs the factory: an opponent='self'
        # env without one has no opponent at all. The vectorized rollout envs
        # (n_envs > 1) used to be left out, so collect_rollout_vec trained
        # every one of them against nothing.
        # The first snapshot comes before the first reset, so episode #1
        # already plays the agent itself.
        snapshot_pool.add(agent, total_timesteps)
        env.set_self_play_opponent_factory(snapshot_pool.factory(0))
        env.reset(seed=args.seed)
        for i, vec_env in enumerate(vec_envs):
            vec_env.set_self_play_opponent_factory(snapshot_pool.factory(i + 1))
            vec_env.reset(seed=args.seed + i + 1)
        print(f"Self-play enabled: snapshot every {args.opponent_snapshot_freq:,} steps, pool={args.opponent_pool_size}")

    writer = SummaryWriter(str(log_dir / "tensorboard"))

    def _log(metrics: dict, step: int):
        for k, v in metrics.items():
            writer.add_scalar(k, v, step)

    def _set_lr(progress_remaining: float) -> float:
        """Apply the chosen LR schedule across both optimizer's param groups.

        progress_remaining ∈ [1.0, 0.0]. Returns the scheduled multiplier
        (1.0 means full base LR) so it can be logged.
        """
        if args.lr_schedule == "linear":
            mult = max(progress_remaining, 0.0)
        else:  # constant
            mult = 1.0
        for group in _param_groups():
            group["lr"] = group["initial_lr"] * mult
        return mult

    # Stash the initial LR on every param group so the schedule has a stable
    # base to multiply against. (Order matters: must run before update 0, and
    # after a --resume loaded the checkpoint's optimizer state over the LRs.)
    for group, base_lr in zip(_param_groups(), base_lrs):
        group["initial_lr"] = group["lr"] = base_lr

    eval_on = evaluation_setup(args, env_kwargs)
    best_eval_reward, best_eval_win_rate = float("-inf"), -1.0
    if resume_state.get("best_eval_on") == eval_on:
        best_eval_reward = float(resume_state.get("best_eval_reward", best_eval_reward))
        best_eval_win_rate = float(resume_state.get("best_eval_win_rate", best_eval_win_rate))
    elif "best_eval_win_rate" in resume_state:
        logger.info(
            "--resume: the checkpoint's best eval score was measured on %s and this run evaluates on %s: "
            "best_model starts over",
            resume_state.get("best_eval_on", "the greedy policy (a run from before this was recorded)"),
            eval_on,
        )
    # The mode that selects the best model comes first; the other is only reported.
    eval_modes = [eval_on["deterministic"]] + ([not eval_on["deterministic"]] if args._cfg.eval.eval_both_modes else [])
    last_eval_step = int(resume_state.get("last_eval_step", total_timesteps))
    last_ckpt_step = int(resume_state.get("last_ckpt_step", total_timesteps))
    if args.n_envs < 1 or args.n_steps < 1:
        raise ValueError("n_envs and n_steps must both be positive")
    steps_per_update = args.n_envs * args.n_steps
    remaining_steps = max(0, args.total_timesteps - total_timesteps)
    # Finish a short rollout when the budget allows fewer than n_steps per env.
    per_env_steps, leftover = divmod(remaining_steps, args.n_envs)
    num_updates = (per_env_steps + args.n_steps - 1) // args.n_steps
    if leftover:
        print(f"Leaving {leftover} transition(s) unused: one vector step advances {args.n_envs} environments.")

    print(f"Manager horizon:        {args.manager_horizon}")
    print(f"Worker reward alpha:    {args.worker_reward_alpha}")
    print(f"Reward scale:           {args.reward_scale}")
    print(f"Intrinsic reward scale: {args.intrinsic_reward_scale}")
    print(f"Intrinsic reward form:  {args.intrinsic_reward_form}")
    print(f"LR schedule:            {args.lr_schedule}")
    print(f"Updates to run:         {num_updates}  (starting at {total_timesteps} transitions)")
    print(f"Steps per full update:  {steps_per_update}\n")

    def _training_state() -> dict:
        return _make_training_state(
            total_timesteps,
            best_eval_reward,
            best_eval_win_rate,
            last_eval_step,
            last_ckpt_step,
            last_snapshot_step,
            reward_settings={key: getattr(args, key) for key in REWARD_SCALES},
            map_seed=env_kwargs.get("map_seed"),
            best_eval_on=eval_on,
        )

    def stop_requested() -> bool:
        return run.stop_requested

    first_entropy: dict[str, float] = {}
    previous_losses: dict[str, float] = {}
    health: dict[str, str] = {}

    try:
        for update_idx in range(num_updates):
            if run.stop_requested:
                break
            rollout_steps = min(args.n_steps, per_env_steps - update_idx * args.n_steps)
            # Apply LR schedule based on progress through total budget.
            progress_remaining = 1.0 - (total_timesteps / max(args.total_timesteps, 1))
            lr_mult = _set_lr(progress_remaining)

            # Collect rollout. With n_envs > 1 use the vectorized path; the
            # merged buffer holds n_envs * n_steps worker transitions.
            if args.n_envs > 1:
                buf = agent.collect_rollout_vec(
                    vec_envs,
                    n_steps=rollout_steps,
                    gamma=args.gamma,
                    gae_lambda=args.gae_lambda,
                    worker_reward_alpha=args.worker_reward_alpha,
                    reward_scale=args.reward_scale,
                    intrinsic_reward_scale=args.intrinsic_reward_scale,
                    should_stop=stop_requested,
                )
            else:
                buf = agent.collect_rollout(
                    env,
                    n_steps=rollout_steps,
                    gamma=args.gamma,
                    gae_lambda=args.gae_lambda,
                    worker_reward_alpha=args.worker_reward_alpha,
                    reward_scale=args.reward_scale,
                    intrinsic_reward_scale=args.intrinsic_reward_scale,
                    should_stop=stop_requested,
                )
            if snapshot_pool.turn_errors:
                raise RuntimeError(
                    f"the self-play opponent failed on {snapshot_pool.turn_errors} of its turns in this rollout and "
                    "only ended them (see the 'Error during model bot turn' records above)"
                )
            if buf.partial:
                # A stop signal cut the rollout short: its steps are neither trained on nor counted.
                break
            total_timesteps += rollout_steps * args.n_envs

            # PPO update
            losses = agent.update(
                buf,
                n_epochs=args.n_epochs,
                batch_size=args.batch_size,
                clip_range=args.clip_range,
                ent_coef=args.ent_coef,
                vf_coef=args.vf_coef,
                max_grad_norm=args.max_grad_norm,
                should_stop=stop_requested,
            )
            if not agent.has_finite_weights():
                # Nothing is saved from here: the last periodic checkpoint is the newest usable one.
                raise FloatingPointError(
                    f"the update at {total_timesteps:,} timesteps left NaN or inf in the agent's weights "
                    f"(worker_value_loss={losses.get('worker_value_loss')}, "
                    f"manager_value_loss={losses.get('manager_value_loss')})"
                )
            if run.stop_requested:
                # The update was cut short too; the weights it leaves are saved below.
                break

            # Self-play: take a fresh snapshot of the agent every
            # ``opponent_snapshot_freq`` steps. Future episodes (after the next
            # env reset) sample from the updated pool via the registered factory.
            if self_play_enabled and total_timesteps - last_snapshot_step >= args.opponent_snapshot_freq:
                snapshot_pool.add(agent, total_timesteps)
                last_snapshot_step = total_timesteps

            # Train metrics: losses + per-rollout summary diagnostics. Surface
            # the env-side reward_breakdown components so the same per-component
            # diagnostics the PPO notebook shows are visible in TensorBoard.
            metrics: dict = {f"train/{k}": v for k, v in losses.items()}
            metrics["train/manager_segments"] = len(buf.m_rewards)
            metrics["train/worker_mean_reward"] = float(buf.w_rewards.mean())
            metrics["train/episode_dones"] = float(buf.w_dones.sum())
            metrics["train/lr_mult"] = lr_mult
            invalid_rate = buf.invalid_actions / max(len(buf.w_rewards), 1)
            metrics["train/invalid_action_rate"] = invalid_rate
            # Intrinsic / extrinsic reward split: tells us whether the worker is
            # being driven mostly by the manager's goal shaping (high intrinsic)
            # or the env's terminal/per-step reward (high extrinsic). Helps
            # calibrate worker_reward_alpha.
            if hasattr(buf, "w_intrinsic"):
                metrics["train/worker_intrinsic_mean"] = float(buf.w_intrinsic.mean())
                metrics["train/worker_extrinsic_mean"] = float(buf.w_extrinsic.mean())
                # Goal-achievement rate: fraction of worker steps where an own unit
                # reached the manager's goal cell. Track to validate the hierarchy
                # is actually doing useful work.
                metrics["train/goal_reached_rate"] = float(buf.w_reached_goal.mean())
            for k, v in getattr(buf, "reward_breakdown", {}).items():
                metrics[f"train/reward_{k}"] = float(v)
            # End-reason histogram per rollout (one counter per reason).
            for reason in getattr(buf, "end_reasons", []):
                key = f"train/end_reason_{reason}"
                metrics[key] = metrics.get(key, 0.0) + 1.0
            _log(metrics, total_timesteps)

            # An unhealthy policy keeps training and keeps saving checkpoints;
            # say so once per kind, in the log and in run_status.json.
            if not first_entropy:
                first_entropy = {k: float(losses.get(k, 0.0)) for k in ("worker_entropy", "manager_entropy")}
            found = health_warnings(
                losses, first_entropy, invalid_rate, previous=previous_losses, max_grad_norm=args.max_grad_norm
            )
            previous_losses = losses
            for kind, message in found.items():
                if kind not in health:
                    health[kind] = f"at {total_timesteps:,} timesteps: {message}"
                    logger.warning("Policy health, %s", health[kind])
                    run.record(health_warnings=list(health.values()))

            # Progress logging
            if (update_idx + 1) % 10 == 0:
                reasons = getattr(buf, "end_reasons", [])
                reason_str = ",".join(reasons) if reasons else "—"
                print(
                    f"[{total_timesteps:,}] w_policy={losses.get('worker_policy_loss', 0):.3f} "
                    f"m_policy={losses.get('manager_policy_loss', 0):.3f} "
                    f"w_entropy={losses.get('worker_entropy', 0):.3f} "
                    f"w_grad={losses.get('worker_grad_norm', 0):.2f} "
                    f"invalid={invalid_rate:.1%} "
                    f"end={reason_str}"
                )

            # Periodic evaluation. Use a high-watermark (last_eval_step) instead
            # of modular arithmetic so the trigger is robust when n_steps doesn't
            # divide eval_freq cleanly (and won't repeat-fire if eval_freq < n_steps).
            if total_timesteps - last_eval_step >= args.eval_freq or update_idx == num_updates - 1:
                evals = [
                    agent.evaluate(
                        eval_env,
                        n_episodes=args.n_eval_episodes,
                        should_stop=stop_requested,
                        deterministic=deterministic,
                        seats=eval_on["seats"],
                    )
                    for deterministic in eval_modes
                ]
                eval_results = evals[0]
                if run.stop_requested:
                    # Cut short: scores over a part of the episodes select nothing.
                    break
                last_eval_step = total_timesteps
                _log(
                    {
                        "eval/mean_reward": eval_results["mean_reward"],
                        "eval/std_reward": eval_results["std_reward"],
                        "eval/win_rate": eval_results["win_rate"],
                        "eval/mean_length": eval_results["mean_length"],
                        "eval/invalid_action_rate": eval_results["invalid_action_rate"],
                        **{
                            f"eval/{rate}_seat{seat}": outcomes[rate]
                            for seat, outcomes in eval_results["by_seat"].items()
                            for rate in ("win_rate", "draw_rate", "loss_rate")
                        },
                        **{
                            f"eval/win_rate_{'greedy' if deterministic else 'stochastic'}": result["win_rate"]
                            for deterministic, result in zip(eval_modes, evals)
                        },
                    },
                    total_timesteps,
                )
                for deterministic, result in zip(eval_modes, evals):
                    seats = " ".join(
                        f"seat{seat}={outcomes['wins']}W/{outcomes['draws']}D/{outcomes['losses']}L"
                        for seat, outcomes in result["by_seat"].items()
                    )
                    print(
                        f"  EVAL [{total_timesteps:,}] {'greedy ' if deterministic else 'sampled'} "
                        f"reward={result['mean_reward']:.1f} "
                        f"win_rate={result['win_rate']:.2f} ({seats}) "
                        f"length={result['mean_length']:.0f} "
                        f"invalid={result['invalid_action_rate']:.1%}"
                    )

                # Best-model selection, on the first of ``eval_modes`` (the
                # sampled policy, which PPO trains, unless eval.eval_deterministic
                # is set): prefer higher win_rate, break ties on
                # mean_reward. For win/loss-dominant envs win_rate is the more
                # meaningful score; reward fluctuates with shaping noise.
                wr = eval_results["win_rate"]
                mr = eval_results["mean_reward"]
                improved = (wr > best_eval_win_rate) or (wr == best_eval_win_rate and mr > best_eval_reward)
                if improved:
                    best_eval_win_rate = wr
                    best_eval_reward = mr
                    agent.save_checkpoint(str(log_dir / "best_model" / "best_feudal.pt"), training_state=_training_state())
                    print(f"     [BEST] win_rate={best_eval_win_rate:.2f} reward={best_eval_reward:.1f}")

            # Periodic checkpoint (also high-watermark gated).
            if total_timesteps - last_ckpt_step >= args.checkpoint_freq:
                last_ckpt_step = total_timesteps
                agent.save_checkpoint(str(checkpoint_dir / f"feudal_{total_timesteps}.pt"), training_state=_training_state())

        # Reached only when the loop ended by itself or by a stop signal: a
        # run that raised saves no model, so its directory cannot pass for a
        # finished one. One read: what is saved and what is recorded agree.
        stopped = run.stop_requested
        model_path = log_dir / (INTERRUPTED_MODEL if stopped else FINAL_MODEL)
        agent.save_checkpoint(str(model_path), training_state=_training_state())
        if stopped:
            run.record(model=model_path.name)
            logger.warning(
                "Training stopped by a signal at %s of %s timesteps. Model saved to %s; to continue: --resume %s",
                f"{total_timesteps:,}",
                f"{args.total_timesteps:,}",
                model_path,
                model_path,
            )
        else:
            run.finish(model=model_path.name)
            print(f"\nTraining complete! Model saved to {model_path}")
    finally:
        run.record(total_timesteps=int(total_timesteps), trained_timesteps=int(total_timesteps - start_timesteps))
        writer.close()


_ARG_TO_CONFIG_PATH = {
    "opponent": "env.opponent",
    "opponent_kwargs": "env.opponent_kwargs",
    "n_envs": "env.n_envs",
    "map_file": "env.map_file",
    "max_turns": "env.max_turns",
    "agent_seat": "env.agent_seat",
    "total_timesteps": "total_timesteps",
    "seed": "seed",
    "device": "ppo.device",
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
    "manager_horizon": "feudal.manager_horizon",
    "worker_reward_alpha": "feudal.worker_reward_alpha",
    "manager_lr_scale": "feudal.manager_lr_scale",
    "worker_lr_scale": "feudal.worker_lr_scale",
    "reward_scale": "feudal.reward_scale",
    "intrinsic_reward_scale": "feudal.intrinsic_reward_scale",
    "intrinsic_reward_form": "feudal.intrinsic_reward_form",
    "lr_schedule": "ppo.lr_schedule",
    "max_steps": "env.max_steps",
    "opponent_snapshot_freq": "self_play.snapshot_freq",
    "opponent_pool_size": "self_play.pool_size",
    "eval_opponent": "self_play.eval_opponent",
    "eval_freq": "eval.eval_freq",
    "n_eval_episodes": "eval.n_eval_episodes",
    "checkpoint_freq": "eval.checkpoint_freq",
    "log_dir": "logging.log_dir",
}

# Config fields the run reads: the argparse-mapped ones and the env fields
# ``build_env_kwargs`` forwards. Anything else a --config sets away from its
# default is reported (an error with --strict). ``env.action_space_type`` is
# among them: it is forwarded, and :func:`parse_args` refuses any value but
# multi_discrete, so a config that states multi_discrete is not warned about.
_ENV_FIELDS_FROM_CFG = frozenset(f"env.{name}" for name in EnvConfig().to_env_kwargs(exclude=_ENV_FIELDS_NOT_FORWARDED))
# Read only in self-play (--opponent self): the snapshot cadence, the
# snapshot pool and the fixed eval opponent. With a scripted training
# opponent they used to count as read, so --strict passed a config whose
# self_play section did nothing.
_SELF_PLAY_FIELDS = frozenset({"self_play.snapshot_freq", "self_play.pool_size", "self_play.eval_opponent"})
_EVAL_FIELDS = frozenset({"eval.eval_deterministic", "eval.eval_both_modes", "eval.eval_seats"})
_COMMON_FIELDS = (
    (frozenset(_ARG_TO_CONFIG_PATH.values()) - _SELF_PLAY_FIELDS) | _ENV_FIELDS_FROM_CFG | _EVAL_FIELDS | {"feudal.*"}
)


def consumed_config_fields(opponent: str | None = None) -> frozenset[str]:
    """The config fields a run against ``opponent`` reads."""
    return _COMMON_FIELDS | _SELF_PLAY_FIELDS if opponent == "self" else _COMMON_FIELDS


# The widest set a run reads (with --opponent self); :func:`consumed_config_fields` gives a run's own.
CONSUMED_CONFIG_FIELDS: frozenset[str] = consumed_config_fields("self")
CONSUMED_ALGORITHMS: tuple[str, ...] = ("feudal",)
IGNORED_FIELD_HINTS: dict[str, str] = {
    "algorithm": "this script trains the feudal agent whatever the label; flat MaskablePPO is train_bootstrap.py",
    "warm_start_path": "use --resume to continue a feudal checkpoint",
    "curriculum.*": "read only by train_bootstrap.py",
    "env.use_subprocess": "the feudal trainer steps its envs in this process",
    "env.max_flat_actions": "a flat_discrete setting; the feudal worker emits multi_discrete actions",
    "env.flat_action_version": "a flat_discrete setting; the feudal worker emits multi_discrete actions",
    "env.per_turn_potential": "this trainer discounts per step, so shaping is paid per step too",
    "env.include_action_descriptors": "a flat_discrete setting; the feudal worker emits multi_discrete actions",
    "ppo.policy_kwargs": "not forwarded by this script",
    "self_play.*": "read only with --opponent self (snapshot_freq, pool_size, eval_opponent)",
    "eval.seed_offset": "read only by train_bootstrap.py",
    "eval.resample_eval_seeds": "read only by train_bootstrap.py",
    "eval.best_eligible_after": "read only by train_bootstrap.py",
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
        description="Train the feudal (manager-worker) agent for Reinforce Tactics",
        epilog=_FLAT_PPO_POINTER,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_config_arguments(parser)

    # Environment args
    parser.add_argument(
        "--opponent",
        type=str,
        choices=accepted_opponents(),
        help="Opponent: a scripted bot from the registry, or 'self' (self-play against snapshots of the agent)",
    )
    parser.add_argument(
        "--opponent-kwargs",
        type=json.loads,
        help="Constructor kwargs for --opponent as a JSON object (e.g. '{\"max_actions\": 2}' for random)",
    )
    parser.add_argument(
        "--map-file",
        type=str,
        help="Path to map CSV. None = one random 20x20 map drawn from --seed (with --resume: the map the "
        "checkpoint trained on). "
        "YAML ``env.map_file`` is the more flexible knob.",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        help="Max game turns before auto-draw. None = unlimited. YAML ``env.max_turns`` is the more flexible knob.",
    )
    parser.add_argument(
        "--agent-seat",
        type=parse_agent_seat,
        help="The agent's seat: 1, 2 or random (drawn per episode). The evals play the same seats, both for random",
    )
    parser.add_argument("--n-envs", type=int, help="Number of parallel environments")

    # Training args
    parser.add_argument(
        "--total-timesteps",
        type=int,
        help="Timesteps the run ends at. A --resume checkpoint's own steps count toward it",
    )
    parser.add_argument("--seed", type=int, help="Random seed")
    parser.add_argument("--device", type=str, help="Device: cpu, cuda, or auto")
    parser.add_argument(
        "--torch-threads", type=int, default=None, help="Cap torch's intra-op threads (default: torch's own choice)"
    )

    # PPO hyperparameters
    parser.add_argument("--learning-rate", type=float, help="Learning rate")
    parser.add_argument("--n-steps", type=int, help="Number of steps per update")
    parser.add_argument("--batch-size", type=int, help="Batch size")
    parser.add_argument("--n-epochs", type=int, help="Number of epochs per update")
    parser.add_argument("--gamma", type=float, help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, help="GAE lambda")
    parser.add_argument("--clip-range", type=float, help="PPO clip range")
    parser.add_argument("--ent-coef", type=float, help="Entropy coefficient")
    parser.add_argument("--vf-coef", type=float, help="Value function coefficient")
    parser.add_argument("--max-grad-norm", type=float, help="Max gradient norm")

    # Feudal RL hyperparameters
    parser.add_argument("--manager-horizon", type=int, help="Worker steps between manager goal updates")
    parser.add_argument(
        "--worker-reward-alpha",
        type=float,
        help="Weight of the env (extrinsic) reward in the worker's reward, which is "
        "intrinsic_reward_scale * intrinsic + alpha * reward_scale * extrinsic: "
        "0 = the goal (intrinsic) reward alone, 1 = the goal reward plus the whole env reward "
        "(with --resume: the checkpoint's, unless given here)",
    )
    parser.add_argument("--manager-lr-scale", type=float, help="Manager learning rate multiplier relative to base LR")
    parser.add_argument("--worker-lr-scale", type=float, help="Worker learning rate multiplier relative to base LR")
    parser.add_argument(
        "--reward-scale",
        type=float,
        help="Multiplier applied to the env (extrinsic) reward inside collect_rollout. The env pays +/-1000 at "
        "the end of a game; at 1.0 the value losses blow up and the policy collapses within two updates "
        "(with --resume: the checkpoint's, unless given here)",
    )
    parser.add_argument(
        "--intrinsic-reward-scale",
        type=float,
        help="Multiplier applied to the worker's goal (intrinsic) reward inside collect_rollout, where reaching the "
        "goal cell pays about +5 unscaled (with --resume: the checkpoint's, unless given here)",
    )
    parser.add_argument(
        "--intrinsic-reward-form",
        type=str,
        choices=FEUDAL_INTRINSIC_REWARD_FORMS,
        help="How the goal reward is paid: 'potential' pays progress towards the goal and its achievement once; "
        "'level' pays the state itself on every step, which rewards standing on the goal above achieving it "
        "(with --resume: the checkpoint's, unless given here)",
    )
    parser.add_argument(
        "--lr-schedule",
        type=str,
        choices=["constant", "linear"],
        help="LR schedule: constant or linear-anneal-to-zero across the total budget.",
    )
    parser.add_argument("--max-steps", type=int, help="Max env steps per episode")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a checkpoint to resume from (restores weights, optimizers, and total_timesteps / "
        "best-metric counters, and keeps the reward settings, learning rate, LR scales and manager horizon it was "
        "trained with unless a flag names them). "
        "The run continues in a new run directory",
    )
    parser.add_argument(
        "--opponent-snapshot-freq",
        type=int,
        help="Self-play only: snapshot the agent every N env steps; subsequent "
        "episodes sample opponents from the rolling pool.",
    )
    parser.add_argument(
        "--opponent-pool-size",
        type=int,
        help="Self-play only: max number of agent snapshots kept as opponents. Each episode samples one uniformly at reset.",
    )
    parser.add_argument(
        "--eval-opponent",
        type=str,
        choices=accepted_names(),
        help="Self-play only: scripted opponent to use for periodic evaluation, "
        "so eval scores don't drift with training opponent strength.",
    )

    # Evaluation args
    parser.add_argument("--eval-freq", type=int, help="Evaluation frequency")
    parser.add_argument("--n-eval-episodes", type=int, help="Evaluation episodes per seat and mode (sampled, then greedy)")
    parser.add_argument("--checkpoint-freq", type=int, help="Checkpoint save frequency")

    # Logging args
    parser.add_argument("--log-dir", type=str, help="Directory the run's own directory is created in")
    logsetup.add_log_level_argument(parser)
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line (``argv``, default ``sys.argv``) into the training args.

    One path for every setting (:func:`reinforcetactics.rl.cli_config.resolve_cli_config`):
    the config dataclass defaults with :data:`BASE_DEFAULTS` over them, then
    ``--config``, then the flags. So ``parse_args([])`` and ``--config`` with
    an empty file give the same settings. The fields of a ``--config`` file
    the run does not read are reported (a usage error with ``--strict``).
    The effective config rides along as ``args._cfg``.

    Usage errors (exit 2, one line on stderr; a ``--config`` file that does
    not load or validate is one too): a flag the run would never read (the self-play flags
    without ``--opponent self``), a ``--resume`` path that does not exist
    or is not a feudal checkpoint (:func:`check_resume_checkpoint`),
    an ``env.action_space_type`` other than
    ``multi_discrete`` (the worker emits 6-vector actions only; it used to
    fail on the first env step, after the run directory existed), and a map
    file that does not exist or a device torch cannot parse
    (:func:`reinforcetactics.rl.cli_config.check_run_inputs`).

    With ``--resume`` the reward settings are the checkpoint's
    (:func:`follow_resume_reward_settings`) unless a flag names them, as are
    the learning rate, the LR scales and the manager horizon
    (:func:`follow_resume_training_settings`), and
    without a map file so is the generated map (:func:`follow_resume_map_seed`).
    """
    parser = build_parser()

    def check_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
        # A flag the run never reads is a usage error, as a config field it never
        # reads is reported: these used to be accepted and dropped without a word.
        if args.opponent != "self":
            given = explicit_dests(parser, argv)
            unread = sorted(
                option
                for action in parser._actions
                if action.dest in given and _ARG_TO_CONFIG_PATH.get(action.dest) in _SELF_PLAY_FIELDS
                for option in action.option_strings[:1]
            )
            if unread:
                usage_error(
                    parser,
                    f"{', '.join(unread)}: read only in self-play (--opponent self); this run trains against "
                    f"--opponent {args.opponent}",
                )
        if args.resume and not Path(args.resume).is_file():
            usage_error(parser, f"--resume: checkpoint not found: {args.resume}")
        if args.torch_threads is not None and args.torch_threads < 1:
            usage_error(parser, "--torch-threads must be >= 1")

    resolved = resolve_cli_config(
        parser,
        argv,
        arg_to_config=_ARG_TO_CONFIG_PATH,
        base_defaults=BASE_DEFAULTS,
        entry_point="train_feudal_rl.py",
        consumed=lambda a: consumed_config_fields(a.opponent),
        algorithms=CONSUMED_ALGORITHMS,
        hints=IGNORED_FIELD_HINTS,
        check_args=check_args,
        validate_as="feudal",
    )
    args = resolved.args
    if resolved.config.env.action_space_type != "multi_discrete":
        usage_error(
            parser,
            f"env.action_space_type is {resolved.config.env.action_space_type!r}: the feudal worker emits "
            "multi_discrete (6-vector) actions and cannot train on another action space",
        )
    # Carry the effective config (the defaults and the file with every flag
    # written in): the envs are built from it, and config.json records it.
    # ``algorithm`` is a label; this script trains one thing.
    args._cfg = apply_overrides(resolved.config, {"algorithm": "feudal"})
    args._ignored_config_fields = resolved.ignored
    check_run_inputs(parser, map_file=args._cfg.env.map_file, device=args._cfg.ppo.device)
    if args.resume:
        check_resume_checkpoint(parser, args.resume)
        follow_resume_reward_settings(args, resolved)
        follow_resume_training_settings(args, resolved)
        follow_resume_map_seed(args)
    return args


def main(argv: list[str] | None = None) -> int:
    """Main entry point. Returns the exit code: 0, or ``128 + signal`` for a run a signal stopped."""
    args = parse_args(argv)
    logsetup.configure_logging(args.log_level, default="INFO")

    # Set device
    args._device_requested = args.device
    args.device = resolve_device(args.device)
    args._cfg.ppo.device = args.device  # config.json records the device that ran
    args._torch_threads_in_effect = limit_torch_threads(args.torch_threads)

    print(f"\n🚀 Starting feudal training on {args.device} ({args._torch_threads_in_effect} torch threads)")
    print(f"Total timesteps: {args.total_timesteps:,}")
    print(f"Parallel envs: {args.n_envs}")

    run = run_feudal_rl(args, argv=sys.argv if argv is None else [Path(__file__).name, *argv])

    if run.status == COMPLETED:
        print("\n✅ Training complete!")
        print(f"Logs saved to: {run.run_dir}")
    else:
        logger.warning("Training %s (exit code %d). Logs saved to: %s", run.status, run.exit_code, run.run_dir)
    return run.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
