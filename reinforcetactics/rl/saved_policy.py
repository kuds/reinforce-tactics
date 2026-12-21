"""Load and evaluate SB3 checkpoints using the policy's saved spaces and run settings."""

from __future__ import annotations

import inspect
import json
import logging
import zipfile
from collections.abc import Collection, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from io import BufferedIOBase
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from gymnasium import spaces

from reinforcetactics.experiments.artifacts import read_json
from reinforcetactics.experiments.run_context import checkpoint_run_record

if TYPE_CHECKING:
    from reinforcetactics.rl.config import TrainingConfig

logger = logging.getLogger(__name__)

# The settings that decide which game an evaluation plays. When neither the
# training record, the checkpoint nor the caller supplies one, the env's
# default applies and the settings report says so.
MATCH_SETTINGS = ("map_file", "opponent", "max_steps", "max_turns", "agent_seat")

# The rollout buffer an archive of TurnDiscountedMaskablePPO names.
TURN_DISCOUNTED_BUFFER = "TurnDiscountedRolloutBuffer"


def inspect_pt_checkpoint(path_or_ckpt: str | Path | BinaryIO | dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Identify a PyTorch ``.pt`` checkpoint as ``'feudal'``, ``'alphazero'``, or ``'unknown'``.

    ``path_or_ckpt`` is the file, its contents as an open binary stream, or
    the dict ``torch.load`` already read from it. Returns ``(kind,
    loaded_dict)`` so callers do not have to run ``torch.load`` a second
    time. Uses ``weights_only=True``.
    """
    if isinstance(path_or_ckpt, dict):
        ckpt = path_or_ckpt
    else:
        import torch

        source = str(path_or_ckpt) if isinstance(path_or_ckpt, (str, Path)) else path_or_ckpt
        ckpt = torch.load(source, map_location="cpu", weights_only=True)

    if not isinstance(ckpt, dict):
        return "unknown", {}

    if "feature_extractor" in ckpt and "worker" in ckpt and "manager" in ckpt:
        return "feudal", ckpt

    state = ckpt.get("model_state_dict")
    if isinstance(state, dict) and (
        "config" in ckpt
        or any(isinstance(k, str) and (k.startswith("res_blocks.") or k.startswith("input_conv.")) for k in state)
    ):
        return "alphazero", ckpt

    return "unknown", ckpt


def checkpoint_has_action_descriptors(path: str | Path) -> bool:
    """Return True if an SB3 archive's observation space includes ``action_descriptors``."""
    from stable_baselines3.common.save_util import json_to_data

    from reinforcetactics.rl.gym_env import checkpoint_metadata

    meta = checkpoint_metadata(path)
    obs_space = json_to_data(json.dumps({"observation_space": meta.get("observation_space")})).get("observation_space")
    return isinstance(obs_space, spaces.Dict) and "action_descriptors" in obs_space.spaces


def checkpoint_turn_discounting(path: str | Path) -> tuple[bool, str]:
    """Whether an SB3 checkpoint's learner discounted at game-turn boundaries, and where that was read.

    The archive says so through its rollout buffer class, but only when the
    run that saved it used that buffer: ``train_self_play.py`` used to
    continue a turn-discounted checkpoint as plain ``MaskablePPO``, which
    discounts every step, and saved archives that still name
    ``TurnDiscountedRolloutBuffer``. Its ``config.json`` records the learner
    that ran (``turn_discounting``), so that record is preferred where the
    checkpoint's run directory has one.
    """
    from reinforcetactics.rl.gym_env import checkpoint_metadata

    found = checkpoint_run_record(path)
    if found is not None and isinstance(found[0].get("turn_discounting"), bool):
        record, source = found
        return record["turn_discounting"], f"recorded in {source}"
    archived = TURN_DISCOUNTED_BUFFER in str(checkpoint_metadata(path).get("rollout_buffer_class", ""))
    return archived, "from the archive's rollout buffer class"


def follow_checkpoint_discounting(
    cfg: TrainingConfig, path: str | Path, *, given: Collection[str] = ()
) -> list[tuple[int, str]]:
    """Set ``cfg`` to continue the checkpoint at ``path`` with the discounting it was trained with.

    Its critic predicts returns under that discounting, so
    ``ppo.turn_discounting`` follows the checkpoint
    (:func:`checkpoint_turn_discounting`) and ``env.per_turn_potential``
    follows ``ppo.turn_discounting``, which it must agree with
    (:meth:`~reinforcetactics.rl.config.TrainingConfig.check_turn_shaping_pairing`,
    which the caller runs afterwards). A setting whose dotted path is in
    ``given`` was chosen by the user and stays. Call it before the envs are
    built: they pay the shaping reward per step or per turn accordingly.

    Returns:
        ``(logging level, message)`` pairs for the caller to log: what
        changed, or that the user's choice differs from the checkpoint.
    """
    before = (cfg.ppo.turn_discounting, cfg.env.per_turn_potential)
    trained, source = checkpoint_turn_discounting(path)
    how = "at game-turn boundaries" if trained else "on every step"
    if "ppo.turn_discounting" not in given:
        cfg.ppo.turn_discounting = trained
    if "env.per_turn_potential" not in given:
        cfg.env.per_turn_potential = cfg.ppo.turn_discounting
    settings = f"ppo.turn_discounting={cfg.ppo.turn_discounting}, env.per_turn_potential={cfg.env.per_turn_potential}"
    if cfg.ppo.turn_discounting != trained:
        return [
            (
                logging.WARNING,
                f"The checkpoint was trained discounting {how} ({source}), but this run sets {settings}: "
                "its critic predicts returns under the other discount",
            )
        ]
    if (cfg.ppo.turn_discounting, cfg.env.per_turn_potential) != before:
        return [(logging.INFO, f"The checkpoint was trained discounting {how} ({source}): continuing with {settings}")]
    return []


def reward_config_warnings(path: str | Path, reward_config: Mapping[str, float] | None) -> list[tuple[int, str]]:
    """What to log when envs with ``reward_config`` pay other rewards than the checkpoint at ``path`` was trained on.

    Compares the weights in effect (the overlay on the env's defaults) with
    the ones in the checkpoint's training record. Empty when they are the
    same, or when there is no record to compare with.
    """
    from yaml import YAMLError

    from reinforcetactics.rl.gym_env import DEFAULT_REWARD_CONFIG

    try:
        recorded, source = recorded_env_kwargs(path)
    except (KeyError, OSError, TypeError, ValueError, YAMLError) as exc:
        message = (
            f"Could not read the rewards the checkpoint was trained with, so they were not compared with this run's: {exc}"
        )
        return [(logging.WARNING, message)]
    if "reward_config" not in recorded:
        return []
    old = {**DEFAULT_REWARD_CONFIG, **(recorded["reward_config"] or {})}
    new = {**DEFAULT_REWARD_CONFIG, **(reward_config or {})}
    changed = [f"{key} {old.get(key)} -> {new.get(key)}" for key in {**old, **new} if old.get(key) != new.get(key)]
    if not changed:
        return []
    message = (
        f"This run pays other rewards than the checkpoint was trained with ({source}): {', '.join(changed)}. "
        "Its critic predicts returns under the old ones. Set env.reward_config to keep them; for a "
        "configs/ppo/bootstrap_phase_b.yaml checkpoint, configs/self_play/self_play_phase_b.yaml does"
    )
    return [(logging.WARNING, message)]


# The PPO settings a checkpoint carries: a run that continues it trains with
# these, not with its config's, unless it sets them on the loaded model.
MODEL_PPO_SETTINGS = (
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
    "policy_kwargs",
)


def model_ppo_settings(model: Any) -> dict[str, Any]:
    """The policy and :data:`MODEL_PPO_SETTINGS` ``model`` trains with, for the record of a run that continues it.

    ``policy`` and ``policy_kwargs`` are spelled as the config spells them
    (an SB3 name, an alias or a dotted path for a class, None for no
    ``policy_kwargs``), so the values compare with the config's. A schedule
    is recorded as its current value.
    """
    from reinforcetactics.rl.pointer_policy import KNOWN_POLICY_ALIASES

    policy = type(model.policy)
    names = {cls: name for name, cls in {**type(model).policy_aliases, **KNOWN_POLICY_ALIASES}.items()}
    settings: dict[str, Any] = {"policy": names.get(policy, f"{policy.__module__}.{policy.__qualname__}")}
    for key in MODEL_PPO_SETTINGS:
        value = getattr(model, key)
        settings[key] = value(model._current_progress_remaining) if callable(value) else value
    policy_kwargs = dict(settings["policy_kwargs"] or {})
    extractor = policy_kwargs.get("features_extractor_class")
    if isinstance(extractor, type):
        policy_kwargs["features_extractor_class"] = f"{extractor.__module__}.{extractor.__qualname__}"
    settings["policy_kwargs"] = policy_kwargs or None
    return settings


def load_saved_policy(
    path: str | Path | BufferedIOBase,
    *,
    device: str = "cpu",
    env: Any = None,
    tensorboard_log: str | None = None,
    turn_discounting: bool | None = None,
    seed: int | None = None,
):
    """Select the SB3 class from archive metadata and load the checkpoint.

    For inference/evaluation, leave ``env=None`` and ``turn_discounting=None``.
    For training continuation or warm-starting (e.g. ``ppo_training.ipynb`` or
    self-play handoff), pass ``env=vec_env``, the run's ``seed`` and optionally
    ``tensorboard_log`` and ``turn_discounting``. When ``turn_discounting`` is
    ``None`` and the saved archive recorded ``TurnDiscountedRolloutBuffer``,
    loads as :class:`~reinforcetactics.rl.ppo_extensions.TurnDiscountedMaskablePPO`.
    A run that continues training resolves it first, before it builds the envs
    (:func:`follow_checkpoint_discounting`), and passes the result: with
    ``False`` the model does not keep the archive's turn-discounted buffer,
    so what it saves does not claim a discount it was not trained with.

    SB3 seeds Python, NumPy, torch and the env as it loads, with the seed the
    archive stored unless ``seed`` gives another. A run that continues a
    checkpoint must therefore pass its own seed, or every run started from
    that checkpoint draws the same random numbers.
    """
    from stable_baselines3 import A2C, DQN, PPO
    from stable_baselines3.common.base_class import BaseAlgorithm
    from stable_baselines3.common.policies import ActorCriticPolicy
    from stable_baselines3.common.save_util import json_to_data
    from stable_baselines3.dqn.policies import DQNPolicy

    archive_context: AbstractContextManager[BufferedIOBase]
    if isinstance(path, (str, Path)):
        filename = Path(path)
        if not filename.is_file() and filename.suffix != ".zip":
            filename = Path(f"{filename}.zip")
        archive_context = filename.open("rb")
    else:
        archive_context = nullcontext(path)
    load_kwargs: dict[str, Any] = {"device": device}
    with archive_context as archive:
        with zipfile.ZipFile(archive) as checkpoint:
            data = json.loads(checkpoint.read("data"))
        policy = json_to_data(json.dumps({"policy_class": data["policy_class"]}))["policy_class"]
        cls: type[BaseAlgorithm]
        if issubclass(policy, DQNPolicy):
            cls = DQN
        elif issubclass(policy, ActorCriticPolicy):
            cls = PPO if "clip_range" in data else A2C
        else:
            from sb3_contrib import MaskablePPO
            from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

            if not issubclass(policy, MaskableActorCriticPolicy):
                raise ValueError(f"Unsupported policy class {policy} in {path}")
            archived_turn_disc = TURN_DISCOUNTED_BUFFER in str(data.get("rollout_buffer_class", ""))
            use_turn_disc = archived_turn_disc if turn_discounting is None else bool(turn_discounting)
            if use_turn_disc:
                from reinforcetactics.rl.ppo_extensions import TurnDiscountedMaskablePPO

                cls = TurnDiscountedMaskablePPO
            else:
                cls = MaskablePPO
                if archived_turn_disc:
                    load_kwargs["rollout_buffer_class"] = None  # MaskablePPO's own
        archive.seek(0)
        if env is not None:
            load_kwargs["env"] = env
        if tensorboard_log is not None:
            load_kwargs["tensorboard_log"] = tensorboard_log
        if seed is not None:
            load_kwargs["seed"] = seed
        return cls.load(archive, **load_kwargs)


def _final_stage_name(run_dir: Path, stage_names: list[str]) -> str:
    """Use the trainer's completion record to identify a run-level final_model.zip.

    A torn ``run_status.json`` (logged) counts as missing, so the manifest
    is asked instead.
    """
    status = read_json(run_dir / "run_status.json", on_error="warn", expect=dict, default={})
    if status.get("status") == "completed_curriculum" and stage_names:
        return stage_names[-1]
    if status.get("status") == "curriculum_stalled" and status.get("stalled_stage") in stage_names:
        return status["stalled_stage"]
    if len(stage_names) == 1:
        return stage_names[0]
    if not status:
        manifest = read_json(run_dir / "run_manifest.json", on_error="warn", expect=dict, default={})
        completed = manifest.get("completed") or []
        if completed and not manifest.get("current") and isinstance(completed[-1], dict):
            last = completed[-1]
            # A stage that did not promote ended the run; a promoted one is the source only when it is the last.
            if last.get("stage") in stage_names and (last.get("promoted") is False or last["stage"] == stage_names[-1]):
                return last["stage"]
    raise ValueError(
        f"Cannot identify the source stage of {run_dir}/final_model.zip. "
        "Select the intended stage using scripts/eval/evaluate_checkpoint.py --stage."
    )


# Folders a trainer writes checkpoints into, one level below the run directory
# that holds the training record: bootstrap stages' best_model/, the trainers'
# checkpoints/, notebooks' models/, self-play's opponent_pool/ and the feudal
# trainer's self-play snapshots/. Only these look one level up, so a file in
# any other folder is never paired with an unrelated config.json above it.
CHECKPOINT_FOLDERS = frozenset({"best_model", "checkpoints", "models", "opponent_pool", "snapshots"})


def recorded_env_kwargs(path: str | Path) -> tuple[dict[str, Any], Path | None]:
    """Read environment settings from a stage, notebook, or self-play training record."""
    directory = Path(path).parent
    directories = [directory]
    if directory.name in CHECKPOINT_FOLDERS:
        directories.append(directory.parent)
    for folder in directories:
        record_path = folder / "config.json"
        if record_path.is_file():
            data = read_json(record_path, on_error="raise", expect=dict, default={})
            if "env_config" in data or "env_kwargs" in data:
                settings = dict(data.get("env_config", data.get("env_kwargs")))
                settings.setdefault("map_file", data.get("map_file"))
                if "opponent" not in settings:
                    settings["opponent"] = data.get("eval_opponent", data.get("opponent", "bot"))
                extra = data.get("extra") or {}
                if extra.get("eval_opponent"):
                    # Bootstrap stores the training mix in env_config and the opponent
                    # used for checkpoint selection in extra. Replace both together.
                    settings["opponent"] = extra["eval_opponent"]
                    settings["opponent_kwargs"] = extra.get("eval_opponent_kwargs")
                if "gamma" in data.get("hyperparams", {}):
                    settings.setdefault("gamma", data["hyperparams"]["gamma"])
                return settings, record_path
            if data.get("mode") == "flat":
                raise ValueError(
                    f"{record_path} was written by the flat-PPO baseline mode of train_feudal_rl.py, "
                    "which has been removed; its environment settings are no longer read. "
                    "To evaluate the checkpoint anyway, copy it out of that directory and supply --map-file and --opponent."
                )
        # An active or interrupted bootstrap stage may have only the run-wide YAML.
        final = Path(path).stem == "final_model" and (folder / "resolved_config.yaml").is_file()
        resolved = (folder if final else folder.parent) / "resolved_config.yaml"
        if resolved.is_file():
            from reinforcetactics.rl.bootstrap import _stage_env_kwargs, load_recorded_config

            cfg = load_recorded_config(resolved)
            stages = {s.name: s for s in cfg.curriculum.stages}
            name = _final_stage_name(folder, list(stages)) if final else folder.name
            if folder.name == "checkpoints":
                # The CLI and notebook copy stage_final.zip / best_model.zip
                # to checkpoints/<stage>.zip and <stage>_best.zip.
                matches = [s for s in stages if Path(path).stem in (s, f"{s}_best")]
                if len(matches) != 1:
                    raise ValueError(f"Cannot identify the stage of {path}. Use scripts/eval/evaluate_checkpoint.py --stage.")
                name = matches[0]
            if name in stages:
                return {**_stage_env_kwargs(stages[name].for_evaluation(), cfg.env), "gamma": cfg.ppo.gamma}, resolved
    return {}, None


def resolve_saved_policy_env(
    model,
    *,
    env_kwargs: dict[str, Any],
    source: str | Path | None = None,
    map_file: str | None = None,
    opponent: str | None = None,
    seed: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The env keywords a saved policy is evaluated with, and a report of where they came from.

    ``env_kwargs`` / ``source`` are what :func:`recorded_env_kwargs` returned
    for the checkpoint. The report says how far the evaluation env can be
    trusted to be the one the policy was trained and gated on:

    * ``source``: the training record the settings were read from, or None.
    * ``effective_kwargs``: what the env is built with.
    * ``dropped_keys``: recorded keys the env does not accept (``unknown_keys``
      is the subset that is not a known training-only setting such as
      ``n_envs``: a typo, or a setting this checkout no longer has).
    * ``substitutions``: recorded values that were replaced, with the reason.
    * ``defaulted_keys``: the :data:`MATCH_SETTINGS` nobody supplied, so the
      env's own default applies.
    """
    from reinforcetactics.rl.config import ENV_CONFIG_VEC_FIELDS
    from reinforcetactics.rl.gym_env import StrategyGameEnv, flat_action_version_of
    from reinforcetactics.rl.masking import ENV_KWARG_NAMES

    env_params = ENV_KWARG_NAMES - {"render_mode"}
    # Notebook env records can also carry training-only settings (e.g. n_envs).
    training_only = ENV_CONFIG_VEC_FIELDS | {"seed", "render_mode"}
    kwargs = {k: v for k, v in env_kwargs.items() if k in env_params}
    dropped = sorted(k for k in env_kwargs if k not in env_params)
    kwargs.update(getattr(model.action_space, "policy_env_settings", {}))
    substitutions: list[dict[str, Any]] = []
    if map_file is not None:
        kwargs["map_file"] = map_file
    if not kwargs.get("map_file") and seed is not None:
        # The generated map the checkpoint recorded (its env's map_seed) is the
        # one it trained on; the eval seed only picks a map when none is recorded.
        kwargs.setdefault("map_seed", seed)
    if opponent is not None and opponent != kwargs.get("opponent"):
        kwargs["opponent"] = opponent
        kwargs.pop("opponent_kwargs", None)
    if "opponent" in kwargs and kwargs["opponent"] in (None, "self"):
        # Standalone evaluation needs a scripted opponent.
        substitutions.append(
            {
                "key": "opponent",
                "recorded": kwargs["opponent"],
                "used": "bot",
                "reason": "standalone evaluation needs a scripted opponent",
            }
        )
        kwargs["opponent"] = "bot"
        kwargs.pop("opponent_kwargs", None)
    if kwargs.get("map_file") and not Path(kwargs["map_file"]).is_file():
        raise FileNotFoundError(f"Evaluation map {kwargs['map_file']} is unavailable. Supply --map-file.")
    # What nobody supplied, before the checkpoint-derived defaults below.
    defaulted = [k for k in MATCH_SETTINGS if k not in kwargs]
    if "opponent" in defaulted:
        kwargs["opponent"] = "bot"
        kwargs.pop("opponent_kwargs", None)
    obs = model.observation_space
    if not isinstance(obs, spaces.Dict) or "grid" not in obs.spaces:
        raise ValueError("Expected a StrategyGameEnv checkpoint with a grid observation")
    grid_shape = obs["grid"].shape
    if grid_shape is None or len(grid_shape) != 3:
        raise ValueError("Expected the checkpoint grid shape to be (height, width, channels)")
    kwargs.setdefault("fog_of_war", "visibility" in obs.spaces)
    kwargs.setdefault("include_action_descriptors", "action_descriptors" in obs.spaces)
    kwargs.setdefault("gamma", model.gamma)
    if isinstance(model.action_space, spaces.Discrete):
        kwargs.setdefault("action_space_type", "flat_discrete")
        kwargs.setdefault("max_flat_actions", int(model.action_space.n))
        if kwargs.get("flat_action_version") is None:
            kwargs["flat_action_version"] = flat_action_version_of(model)
        if kwargs.get("pad_to_size") is None:
            kwargs["pad_to_size"] = grid_shape[:2]
    elif isinstance(model.action_space, spaces.MultiDiscrete):
        kwargs.setdefault("action_space_type", "multi_discrete")
    else:
        raise ValueError(f"Unsupported StrategyGameEnv action space {model.action_space}")
    if not kwargs.get("map_file") and min(grid_shape[:2]) < 20:
        raise ValueError("The checkpoint expects a smaller board than the default random map. Supply --map-file.")
    effective = dict(kwargs)
    env_defaults = inspect.signature(StrategyGameEnv).parameters
    for key in defaulted:
        effective.setdefault(key, env_defaults[key].default)
    report = {
        "source": str(source) if source is not None else None,
        "effective_kwargs": effective,
        "dropped_keys": dropped,
        "unknown_keys": [k for k in dropped if k not in training_only],
        "substitutions": substitutions,
        "defaulted_keys": defaulted,
    }
    return kwargs, report


def settings_warnings(report: dict[str, Any]) -> list[str]:
    """Why an evaluation built from ``report`` may not play the game the policy was trained on (empty: no reason)."""
    problems = []
    if report["source"] is None:
        problems.append("no training record was found next to the checkpoint")
    if report["unknown_keys"]:
        problems.append(f"recorded settings the env does not accept were dropped: {', '.join(report['unknown_keys'])}")
    for sub in report["substitutions"]:
        problems.append(f"{sub['key']} {sub['recorded']!r} was replaced by {sub['used']!r} ({sub['reason']})")
    if report["defaulted_keys"]:
        defaults = ", ".join(f"{k}={report['effective_kwargs'].get(k)!r}" for k in report["defaulted_keys"])
        problems.append(f"env defaults were used for {defaults}")
    return problems


def _build_saved_policy_env(model, kwargs: dict[str, Any], *, render: bool):
    from stable_baselines3.common.utils import check_for_correct_spaces

    from reinforcetactics.rl.gym_env import check_flat_action_version
    from reinforcetactics.rl.masking import make_maskable_env

    env = make_maskable_env(**kwargs, render_mode="human" if render else None)
    try:
        check_for_correct_spaces(env, model.observation_space, model.action_space)
        check_flat_action_version(model, env, what="the evaluation env")
    except ValueError:
        env.close()
        raise
    return env


def make_saved_policy_env(
    model,
    *,
    env_kwargs: dict[str, Any],
    map_file: str | None = None,
    opponent: str | None = None,
    render: bool = False,
    seed: int | None = None,
):
    """Rebuild the observation and action contracts before running a single episode."""
    kwargs, _ = resolve_saved_policy_env(model, env_kwargs=env_kwargs, map_file=map_file, opponent=opponent, seed=seed)
    return _build_saved_policy_env(model, kwargs, render=render)


def evaluate_saved_policy(
    path: str | Path,
    n_episodes: int,
    *,
    map_file: str | None = None,
    opponent: str | None = None,
    render: bool = False,
    save_replays: bool = False,
    seed: int | None = None,
    deterministic: bool = True,
    seats: Sequence[int] | None = None,
) -> dict:
    """Evaluate ``n_episodes`` using the recorded or explicitly requested match settings.

    ``deterministic=False`` samples from the policy (what the bootstrap gate
    measures by default) and ``seats=[1, 2]`` plays ``n_episodes`` in each
    seat; the defaults play the policy's argmax in the env's own seat.

    The result's ``settings`` is :func:`resolve_saved_policy_env`'s report. A
    WARNING is logged when it shows the evaluation may not be playing the
    game the policy was trained on (no training record, dropped or replaced
    settings, env defaults for the map, opponent, clock or seat).
    """
    from reinforcetactics.rl.evaluation import evaluate_model

    if n_episodes < 1:
        raise ValueError("n_episodes must be positive")
    model = load_saved_policy(path)
    settings, source = recorded_env_kwargs(path)
    kwargs, report = resolve_saved_policy_env(
        model, env_kwargs=settings, source=source, map_file=map_file, opponent=opponent, seed=seed
    )
    problems = settings_warnings(report)
    if problems:
        logger.warning(
            "Evaluating %s with settings that may differ from the ones it was trained and gated on: %s",
            path,
            "; ".join(problems),
        )
    env = _build_saved_policy_env(model, kwargs, render=render)
    eval_map = kwargs.get("map_file") or "random"
    print(
        f"Model: {type(model).__name__} | map: {eval_map} | "
        f"opponent: {env.opponent_type} | settings: {source or 'checkpoint and environment defaults'}"
    )
    try:
        result = evaluate_model(
            model,
            env,
            n_episodes=n_episodes,
            seed=seed,
            deterministic=deterministic,
            seats=seats,
            render=render,
            replay_dir=Path("replays") if save_replays else None,
        )
        return {
            **result,
            "model_path": str(path),
            "n_episodes": n_episodes,
            "seed": seed,
            "deterministic": deterministic,
            "map_file": eval_map,
            "opponent": env.opponent_type,
            "opponent_kwargs": env.opponent_kwargs,
            "avg_invalid": sum(result["invalid_actions"]) / max(1, len(result["invalid_actions"])),
            "settings": report,
        }
    finally:
        env.close()
