"""Load and evaluate SB3 checkpoints using the policy's saved spaces and run settings."""

from __future__ import annotations

import inspect
import json
import zipfile
from contextlib import AbstractContextManager, nullcontext
from io import BufferedIOBase
from pathlib import Path
from typing import Any

from gymnasium import spaces


def inspect_pt_checkpoint(path_or_ckpt: str | Path | dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Identify a PyTorch ``.pt`` checkpoint as ``'feudal'``, ``'alphazero'``, or ``'unknown'``.

    Returns ``(kind, loaded_dict)`` so callers do not have to run ``torch.load``
    a second time. Uses ``weights_only=True``.
    """
    if isinstance(path_or_ckpt, dict):
        ckpt = path_or_ckpt
    else:
        import torch

        ckpt = torch.load(str(path_or_ckpt), map_location="cpu", weights_only=True)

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


def load_saved_policy(
    path: str | Path | BufferedIOBase,
    *,
    device: str = "cpu",
    env: Any = None,
    tensorboard_log: str | None = None,
    turn_discounting: bool | None = None,
):
    """Select the SB3 class from archive metadata and load the checkpoint.

    For inference/evaluation, leave ``env=None`` and ``turn_discounting=None``.
    For training continuation or warm-starting (e.g. ``ppo_training.ipynb`` or
    self-play handoff), pass ``env=vec_env`` and optionally ``tensorboard_log``
    and ``turn_discounting``. When ``turn_discounting`` is ``None`` and the
    saved archive recorded ``TurnDiscountedRolloutBuffer``, loads as
    :class:`~reinforcetactics.rl.ppo_extensions.TurnDiscountedMaskablePPO`.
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
            use_turn_disc = (
                bool(turn_discounting)
                if turn_discounting is not None
                else "TurnDiscountedRolloutBuffer" in str(data.get("rollout_buffer_class", ""))
            )
            if use_turn_disc:
                from reinforcetactics.rl.ppo_extensions import TurnDiscountedMaskablePPO

                cls = TurnDiscountedMaskablePPO
            else:
                cls = MaskablePPO
        archive.seek(0)
        load_kwargs: dict[str, Any] = {"device": device}
        if env is not None:
            load_kwargs["env"] = env
        if tensorboard_log is not None:
            load_kwargs["tensorboard_log"] = tensorboard_log
        return cls.load(archive, **load_kwargs)


def _final_stage_name(run_dir: Path, stage_names: list[str]) -> str:
    """Use the trainer's completion record to identify a run-level final_model.zip."""
    status_path = run_dir / "run_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
    if status.get("status") == "completed_curriculum" and stage_names:
        return stage_names[-1]
    if status.get("status") == "curriculum_stalled" and status.get("stalled_stage") in stage_names:
        return status["stalled_stage"]
    if len(stage_names) == 1:
        return stage_names[0]
    manifest_path = run_dir / "run_manifest.json"
    if not status and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        completed = manifest.get("completed") or []
        if completed and not manifest.get("current"):
            last = completed[-1]
            if last.get("stage") in stage_names and (not last["promoted"] or last["stage"] == stage_names[-1]):
                return last["stage"]
    raise ValueError(
        f"Cannot identify the source stage of {run_dir}/final_model.zip. "
        "Select the intended stage using scripts/eval/evaluate_checkpoint.py --stage."
    )


def recorded_env_kwargs(path: str | Path) -> tuple[dict[str, Any], Path | None]:
    """Read environment settings from a stage, notebook, or self-play training record."""
    directory = Path(path).parent
    directories = [directory]
    if directory.name in {"best_model", "checkpoints", "models", "opponent_pool"}:
        directories.append(directory.parent)
    for folder in directories:
        record_path = folder / "config.json"
        if record_path.is_file():
            data = json.loads(record_path.read_text(encoding="utf-8"))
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
                # train_feudal_rl.py's flat PPO baseline records its resolved CLI
                # flags and, when supplied, the full TrainingConfig.
                settings = dict((data.get("config") or {}).get("env", {}))
                for key in ("map_file", "opponent", "max_steps", "max_turns", "gamma"):
                    if key in data:
                        settings[key] = data[key]
                return settings, record_path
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
    from stable_baselines3.common.utils import check_for_correct_spaces

    from reinforcetactics.rl.gym_env import check_flat_action_version, flat_action_version_of
    from reinforcetactics.rl.masking import make_maskable_env

    # Notebook env records can also carry training-only settings (e.g. n_envs).
    env_params = inspect.signature(make_maskable_env).parameters.keys() - {"render_mode", "seed"}
    kwargs = {k: v for k, v in env_kwargs.items() if k in env_params}
    kwargs.update(getattr(model.action_space, "policy_env_settings", {}))
    if map_file is not None:
        kwargs["map_file"] = map_file
    if not kwargs.get("map_file") and seed is not None:
        kwargs["map_seed"] = seed
    if opponent is not None and opponent != kwargs.get("opponent"):
        kwargs["opponent"] = opponent
        kwargs.pop("opponent_kwargs", None)
    if kwargs.get("opponent") in (None, "self"):
        kwargs["opponent"] = "bot"  # Standalone evaluation needs a scripted opponent.
        kwargs.pop("opponent_kwargs", None)
    if kwargs.get("map_file") and not Path(kwargs["map_file"]).is_file():
        raise FileNotFoundError(f"Evaluation map {kwargs['map_file']} is unavailable. Supply --map-file.")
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
    env = make_maskable_env(**kwargs, render_mode="human" if render else None)
    try:
        check_for_correct_spaces(env, obs, model.action_space)
        check_flat_action_version(model, env, what="the evaluation env")
    except ValueError:
        env.close()
        raise
    return env


def evaluate_saved_policy(
    path: str | Path,
    n_episodes: int,
    *,
    map_file: str | None = None,
    opponent: str | None = None,
    render: bool = False,
    save_replays: bool = False,
    seed: int | None = None,
) -> dict:
    """Evaluate exactly n_episodes using the recorded or explicitly requested match settings."""
    from reinforcetactics.rl.evaluation import evaluate_model

    if n_episodes < 1:
        raise ValueError("n_episodes must be positive")
    model = load_saved_policy(path)
    settings, source = recorded_env_kwargs(path)
    env = make_saved_policy_env(model, env_kwargs=settings, map_file=map_file, opponent=opponent, render=render, seed=seed)
    embedded = getattr(model.action_space, "policy_env_settings", {})
    eval_map = map_file or embedded.get("map_file", settings.get("map_file")) or "random"
    print(
        f"Model: {type(model).__name__} | map: {eval_map} | "
        f"opponent: {env.opponent_type} | settings: {source or 'checkpoint and environment defaults'}"
    )
    try:
        result = evaluate_model(
            model, env, n_episodes=n_episodes, seed=seed, render=render, replay_dir=Path("replays") if save_replays else None
        )
        return {
            **result,
            "model_path": str(path),
            "n_episodes": n_episodes,
            "map_file": eval_map,
            "opponent": env.opponent_type,
            "opponent_kwargs": env.opponent_kwargs,
            "avg_invalid": sum(result["invalid_actions"]) / n_episodes,
        }
    finally:
        env.close()
