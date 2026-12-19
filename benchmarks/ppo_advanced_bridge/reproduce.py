"""Run one fixed-budget PPO pilot arm, or score a v1 checkpoint on the study's held-out panels.

For the published run, start Python with PYTHONHASHSEED=0 and use the recorded
incoming checkpoint. Each command writes its results to a new output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import torch  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.utils import check_for_correct_spaces  # noqa: E402

from reinforcetactics import logsetup  # noqa: E402
from reinforcetactics.game.bot import AdvancedBot  # noqa: E402
from reinforcetactics.game.bot_registry import SCRIPTED_BOTS  # noqa: E402
from reinforcetactics.game.difficulty import AdvancedDifficultyBot  # noqa: E402
from reinforcetactics.rl import bootstrap  # noqa: E402
from reinforcetactics.rl.callbacks import save_model_atomically  # noqa: E402
from reinforcetactics.rl.config import TrainingConfig, load_config, save_config  # noqa: E402
from reinforcetactics.rl.evaluation import EvalEnvPool, evaluate_model_vec  # noqa: E402
from reinforcetactics.rl.gym_env import check_flat_action_version  # noqa: E402
from reinforcetactics.rl.saved_policy import load_saved_policy  # noqa: E402
from reinforcetactics.utils.run_config import write_run_config  # noqa: E402


@dataclass(frozen=True)
class Panel:
    stage_name: str
    opponent: str | None
    first_seed: int
    episodes_per_seat: int


STUDY_PANELS = {
    "advanced": Panel("beginner_advanced", "difficulty_advanced", 18_435_000, 60),
    "medium": Panel("beginner_advanced", "difficulty_medium", 18_445_000, 20),
    "historical_advanced": Panel("beginner_advanced", "advanced", 18_455_000, 20),
    "retention": Panel("starter_medium", "medium", 18_465_000, 20),
}


# The separate entry-readiness diagnostic inherits the predecessor's configured
# opponent and kwargs. The fixed-budget comparison uses only STUDY_PANELS.
PANELS = {**STUDY_PANELS, "predecessor": Panel("beginner_mixed_50", None, 18_475_000, 60)}


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def state_checksum(state: Any) -> str:
    """The study's deterministic tensor-state digest, independent of zip metadata."""
    digest = hashlib.sha256()

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key in sorted(value, key=str):
                visit(key)
                visit(value[key])
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
        elif torch.is_tensor(value):
            array = value.detach().cpu().numpy()
            digest.update(str(array.dtype).encode())
            digest.update(str(array.shape).encode())
            digest.update(array.tobytes())
        else:
            digest.update(repr(value).encode())
        digest.update(b"\x00")

    visit(state)
    return digest.hexdigest()


def pilot_config(checkpoint: Path) -> TrainingConfig:
    cfg = load_config(ROOT / "configs/ppo/advanced_bridge_pilot.yaml")
    cfg.warm_start_path = str(checkpoint)
    cfg.ppo.device = "cpu"
    cfg.env.use_subprocess = False
    cfg = bootstrap.resolve_config(cfg)
    if cfg.env.flat_action_version != 1:
        raise ValueError("This study uses flat action table version 1. Supply a compatible v1 checkpoint.")
    return cfg


class EpisodeExposure(BaseCallback):
    """Count transitions and completed episodes by the actual rollout bot and learner seat."""

    def __init__(self, vec_env):
        super().__init__()
        self.vec_env = vec_env
        self.transitions: Counter[str] = Counter()
        self.completed: Counter[str] = Counter()
        self.roles: list[str] = []

    def _roles(self) -> list[str]:
        return [f"{type(env.unwrapped.opponent._inner).__name__}_P{env.unwrapped.agent_player}" for env in self.vec_env.envs]

    def _on_training_start(self) -> None:
        self.roles = self._roles()

    def _on_step(self) -> bool:
        # DummyVecEnv has already reset finished workers, so count the step
        # under the previous role before reading the newly sampled opponent.
        dones = self.locals["dones"]
        for role, done in zip(self.roles, dones, strict=True):
            self.transitions[role] += 1
            if done:
                self.completed[role] += 1
        if any(dones):
            self.roles = self._roles()
        return True


def train(checkpoint: Path, arm: str, seed: int, out: Path) -> None:
    cfg = pilot_config(checkpoint)
    cfg.seed = seed
    (stage,) = cfg.curriculum.stages
    if arm == "control":
        assert stage.opponent_kwargs is not None
        stage.opponent_kwargs["hard"] = "advanced"
    cfg.validate(check_files=True)
    out.mkdir(parents=True, exist_ok=False)
    save_config(cfg, out / "resolved_config.yaml")
    started = time.monotonic()
    with closing(bootstrap._default_train_env_factory(stage, cfg)) as env:
        model = bootstrap._default_model_factory(env, cfg, out)
        source = load_saved_policy(checkpoint, device="cpu")
        check_for_correct_spaces(env, source.observation_space, source.action_space)
        check_flat_action_version(source, env)
        del source
        # Bootstrap creates a new PPO run and copies both policy and optimizer.
        model.set_parameters(str(checkpoint), exact_match=True)
        initial_state = {name: state_checksum(state) for name, state in model.get_parameters().items()}
        model.set_random_seed(seed)
        exposure = EpisodeExposure(env)
        model.learn(total_timesteps=stage.max_timesteps, callback=exposure, reset_num_timesteps=True, progress_bar=False)
        if model.num_timesteps != stage.max_timesteps or exposure.transitions.total() != model.num_timesteps:
            raise RuntimeError("The endpoint missed the declared transition budget.")
        endpoint = out / "endpoint.zip"
        save_model_atomically(model, endpoint)
        write_run_config(
            {
                "arm": arm,
                "seed": seed,
                "input_sha256": checksum(checkpoint),
                "output_sha256": checksum(endpoint),
                "initial_state": initial_state,
                "output_state": state_checksum(model.policy.state_dict()),
                "transitions": model.num_timesteps,
                "rollouts": model.num_timesteps // (cfg.ppo.n_steps * env.num_envs),
                "updates": model._n_updates,
                "transitions_by_bot_and_seat": dict(exposure.transitions),
                "complete_by_bot_and_seat": dict(exposure.completed),
                "wall_seconds": time.monotonic() - started,
            },
            out / "result.json",
        )
    print(f"Saved {model.num_timesteps:,}-transition endpoint to {endpoint}")


def evaluate(checkpoint: Path, panels: dict[str, Panel], out: Path) -> None:
    cfg = pilot_config(checkpoint)
    canonical = load_config(ROOT / "configs/ppo/bootstrap.yaml")
    stages = {stage.name: stage for stage in canonical.curriculum.stages}
    model = load_saved_policy(checkpoint, device="cpu")
    digest = checksum(checkpoint)
    out.mkdir(parents=True, exist_ok=False)
    for name, panel in panels.items():
        build = partial(
            bootstrap.make_stage_env,
            stages[panel.stage_name],
            cfg.env,
            opponent=panel.opponent,
            opponent_kwargs={} if panel.opponent is not None else None,
            seed=panel.first_seed,
            gamma=cfg.ppo.gamma,
        )
        envs = [build() for _ in range(8)]
        with closing(EvalEnvPool.from_envs(envs)) as pool:
            check_for_correct_spaces(envs[0], model.observation_space, model.action_space)
            check_flat_action_version(model, pool)
            for mode in ("stochastic", "greedy"):
                started = time.monotonic()
                result = evaluate_model_vec(
                    model,
                    pool,
                    n_episodes=panel.episodes_per_seat,
                    deterministic=mode == "greedy",
                    seed=panel.first_seed,
                    track_breakdown=True,
                    seats=[1, 2],
                    pair_seat_seeds=False,
                )
                if result["episodes"] != panel.episodes_per_seat * 2 or sum(result["invalid_actions"]):
                    raise RuntimeError(f"Incomplete or invalid games in {name}/{mode}.")
                result.update(
                    panel=name,
                    mode=mode,
                    checkpoint_sha256=digest,
                    seed=panel.first_seed,
                    wall_seconds=time.monotonic() - started,
                )
                target = out / f"{name}_{mode}.json"
                write_run_config(result, target)
                print(f"{target}: {result['wins']} wins, {result['draws']} draws, {result['losses']} losses", flush=True)


class WarriorPriorityOnly(AdvancedDifficultyBot):
    """Public Warrior priorities with the historical single recruitment pass."""

    move_and_act_units_enhanced = AdvancedBot.move_and_act_units_enhanced


class PostMovementRecruitmentOnly(AdvancedDifficultyBot):
    """Public post-movement recruitment with historical purchase priorities."""

    _purchase_targets = AdvancedBot._purchase_targets


def ablate(checkpoint: Path, out: Path) -> None:
    # Only this in-process benchmark can select these two partial policies.
    variants = {"warrior_priority_only": WarriorPriorityOnly, "post_movement_recruitment_only": PostMovementRecruitmentOnly}
    opponents = {"historical": "advanced", **{name: name for name in variants}, "full_public": "difficulty_advanced"}
    panels = {name: Panel("beginner_advanced", opponent, 18_485_000, 20) for name, opponent in opponents.items()}
    with patch.dict(SCRIPTED_BOTS, variants):
        evaluate(checkpoint, panels, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train", help="Train one matched arm for four canonical rollouts (65,536 transitions)")
    training.add_argument("--arm", choices=("control", "treatment"), required=True)
    training.add_argument("--seed", type=int, required=True)
    scoring = sub.add_parser("eval", help="Score the incoming baseline or a trained endpoint in both policy modes")
    scoring.add_argument("--panel", choices=PANELS, help="Run one panel (default: the four study panels)")
    diagnostic = sub.add_parser("ablate", help="Isolate Warrior priority and post-movement recruitment on the Beginner map")
    for command in (training, scoring, diagnostic):
        command.add_argument("--checkpoint", type=Path, required=True, help="Compatible flat v1 MaskablePPO checkpoint zip")
        command.add_argument("--out", type=Path, required=True, help="New output directory")
        logsetup.add_log_level_argument(command)
    args = parser.parse_args()
    logsetup.configure_logging(args.log_level, default="ERROR", log_file=False)
    checkpoint, out = args.checkpoint.resolve(), args.out.resolve()
    # Stage map paths in the canonical configs are relative to the repository.
    os.chdir(ROOT)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.command == "train":
        train(checkpoint, args.arm, args.seed, out)
    elif args.command == "ablate":
        ablate(checkpoint, out)
    else:
        evaluate(checkpoint, {args.panel: PANELS[args.panel]} if args.panel else STUDY_PANELS, out)


if __name__ == "__main__":
    main()
