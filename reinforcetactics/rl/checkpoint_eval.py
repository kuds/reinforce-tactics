"""Evaluate a frozen bootstrap policy on held-out episodes, including earlier curriculum stages."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

from stable_baselines3.common.utils import check_for_correct_spaces

from reinforcetactics.experiments.seed_runs import confirmation_seed_ranges, git_info, seed_streams
from reinforcetactics.experiments.stats import wilson_interval
from reinforcetactics.rl.bootstrap import (
    _handoff_checkpoint,
    _stage_env_kwargs,
    make_stage_env,
    recorded_config_from_dict,
    resolve_config,
)
from reinforcetactics.rl.config import CurriculumStage, TrainingConfig, read_config_tree
from reinforcetactics.rl.evaluation import evaluate_model
from reinforcetactics.rl.gym_env import flat_action_version_of
from reinforcetactics.rl.saved_policy import load_saved_policy
from reinforcetactics.utils.file_io import FileIO


def _check_seeds(cfg: TrainingConfig, seed: int, n_episodes: int, *, resample: bool) -> None:
    """Keep every requested episode outside the training and gate seed ranges."""
    if n_episodes < 1 or seed < 0:
        raise ValueError("episodes must be positive and seed must be nonnegative")
    streams = seed_streams(cfg)
    stop = seed + n_episodes
    if seed < cfg.seed + streams.n_envs and stop > cfg.seed:
        raise ValueError("Held-out episode seeds overlap the training env seeds")
    for batches in confirmation_seed_ranges(cfg).values():
        if seed < batches.stop and stop > batches.start:
            raise ValueError("Held-out episode seeds overlap promotion confirmation seeds")
    gate = cfg.seed + streams.seed_offset
    # The last gate block starting before our range ends is the only one
    # we need to test. A PPO attempt can overshoot its budget by one rollout.
    block = 0
    if resample:
        attempts = sum(1 + s.resolve_max_retries(cfg.curriculum) for s in cfg.curriculum.stages)
        extra_steps = attempts * cfg.ppo.n_steps * cfg.env.n_envs
        last_block = streams.max_blocks + (extra_steps + cfg.eval.eval_freq - 1) // cfg.eval.eval_freq
        block = min(last_block, (stop - 1 - gate) // 1000)
    start = gate + 1000 * block
    if block >= 0 and start < stop and start + streams.n_eval > seed:
        raise ValueError(f"Held-out episode seeds overlap gate seeds starting at {start}")


def score_checkpoint(model: Any, env: Any, *, n_episodes: int, seed: int, deterministic: bool) -> dict[str, Any]:
    """Play paired seeds in both seats, retaining outcomes, tactical diagnostics, and uncertainty."""
    check_for_correct_spaces(env, model.observation_space, model.action_space)
    result = evaluate_model(
        model,
        env,
        n_episodes=n_episodes,
        seed=seed,
        deterministic=deterministic,
        seats=(1, 2),
        track_breakdown=True,
        track_policy_health=True,
    )
    by_seat = result["by_seat"]
    for counts in by_seat.values():
        counts["win_rate_ci95"] = wilson_interval(counts["wins"], counts["episodes"])
    # The same episode seed drives both seats. Combining the two seat
    # intervals with a Bonferroni adjustment avoids assuming independent seats.
    bounds = [wilson_interval(c["wins"], c["episodes"], 0.975) for c in by_seat.values()]
    pooled: dict[str, Any] = {
        k: result[k]
        for k in (
            "wins",
            "losses",
            "draws",
            "episodes",
            "win_rate",
            "avg_reward",
            "avg_length",
            "std_length",
            "avg_turns",
            "std_turns",
        )
        if k in result
    }
    pooled["win_rate_ci95"] = [sum(b[i] for b in bounds) / len(bounds) for i in (0, 1)]
    out: dict[str, Any] = {
        "pooled": pooled,
        "by_seat": by_seat,
        "by_seat_details": result.get("by_seat_details", {}),
        "end_reasons": result["end_reasons"],
        "outcome_reasons": result["outcome_reasons"],
        "units_built": result.get("units_built", {}),
        "combat_stats": result.get("combat_stats", {}),
        "ability_stats": result.get("ability_stats", {}),
        "captures_by_type": result["captures_by_type"],
        "action_counts": result.get("action_counts", {}),
        "reward_components": result.get("reward_components", {}),
        "seize_available_rate": result.get("seize_available_rate", 0.0),
        "flat_truncated_rate": result["flat_truncated_rate"],
        "passive_turn_rate": result.get("passive_turn_rate", 0.0),
        "ep_mean_own_units": result.get("ep_mean_own_units", 0.0),
        "ep_mean_gold_banked": result.get("ep_mean_gold_banked", 0.0),
        "episode_outcomes": [
            {"seat": seat, "seed": seed + (i % n_episodes), "outcome": outcome}
            for i, (seat, outcome) in enumerate(zip(result["seats"], result["outcomes"], strict=True))
        ],
    }
    if "policy_health" in result:
        out["policy_health"] = result["policy_health"]
    return out


def _retention_stages(cfg: TrainingConfig, through_stage: str, transfer_map: Path | None) -> list[CurriculumStage]:
    """Last stage reached on each map up to the milestone, then an optional unseen map."""
    visited: dict[Path, CurriculumStage] = {}
    for stage in cfg.curriculum.stages:
        visited[Path(stage.map_file).resolve()] = stage
        if stage.name == through_stage:
            break
    else:
        raise ValueError(f"Unknown curriculum milestone {through_stage!r}")
    panel = list(visited.values())
    if transfer_map is not None:
        # Check contents as a renamed copy of a trained map gives the same positions.
        board = FileIO.load_map(transfer_map)
        if board is None:
            raise ValueError(f"Cannot load transfer map {transfer_map}")
        training_maps = {Path(s.map_file).resolve() for s in cfg.curriculum.stages}
        if any(board.equals(FileIO.load_map(path)) for path in training_maps):
            raise ValueError(f"Transfer map {transfer_map} is already in the training curriculum")
        panel.append(replace(stage, name=f"transfer:{through_stage}", map_file=str(transfer_map)))
    return panel


def evaluate_checkpoint(
    checkpoint: Path | None,
    config_path: Path,
    stages: Sequence[str],
    *,
    config_source: str,
    n_episodes: int = 60,
    seed: int = 100_000,
    mode: str = "both",
    device: str = "cpu",
    through_stage: str | None = None,
    transfer_map: Path | None = None,
) -> dict[str, Any]:
    """Score the same bytes on each requested stage using its recorded environment."""
    raw = read_config_tree(config_path)
    cfg = recorded_config_from_dict(raw)
    by_name = {s.name: s for s in cfg.curriculum.stages}
    if through_stage is not None:
        if stages:
            raise ValueError("Select either explicit stages or a retention milestone")
        targets = _retention_stages(cfg, through_stage, transfer_map)
    else:
        if transfer_map is not None:
            raise ValueError("A transfer map requires a retention milestone")
        if not stages or len(set(stages)) != len(stages):
            raise ValueError("Select at least one stage and name each stage once")
        unknown = [s for s in stages if s not in by_name]
        if unknown:
            raise ValueError(f"Unknown stages {unknown}. Available stages: {', '.join(by_name)}")
        targets = [by_name[s] for s in stages]
    if mode not in ("both", "greedy", "stochastic"):
        raise ValueError(f"Unknown policy mode {mode!r}")

    if checkpoint is None:
        if through_stage is None or config_source != "run_resolved_config":
            raise ValueError("Supply --checkpoint, or select a promoted milestone with --run-dir and --through-stage")
        stage_dir = config_path.parent / through_stage
        stage_record = json.loads((stage_dir / "config.json").read_text(encoding="utf-8")).get("extra", {})
        if not stage_record.get("promoted"):
            raise ValueError(f"Stage {through_stage!r} has no promoted checkpoint")
        checkpoint = _handoff_checkpoint(cfg, stage_dir, stage_record.get("gate"))

    # Old configs without the resampling knob rotated their gate seeds.
    config_bytes = config_path.read_bytes()
    supplied_eval = raw.get("eval") or {}
    resample = cfg.eval.resample_eval_seeds if "resample_eval_seeds" in supplied_eval else True
    _check_seeds(cfg, seed, n_episodes, resample=resample)
    # Keep one descriptor open across the digest and load: a concurrent atomic
    # checkpoint replacement cannot make the report describe another file.
    with checkpoint.open("rb") as archive:
        digest = hashlib.file_digest(archive, "sha256").hexdigest()
        archive.seek(0)
        model = load_saved_policy(archive, device=device)
    flat_version = None
    if cfg.env.action_space_type == "flat_discrete":
        flat_version = flat_action_version_of(model)
        if cfg.env.flat_action_version is None:
            cfg.env.flat_action_version = flat_version
    cfg = resolve_config(cfg)
    resolved_json = json.dumps(cfg.to_dict(), sort_keys=True, separators=(",", ":"))
    modes = ("stochastic", "greedy") if mode == "both" else (mode,)
    rows = []
    for stage in targets:
        eval_stage = stage.for_evaluation()
        with closing(make_stage_env(eval_stage, cfg.env, seed=seed, gamma=cfg.ppo.gamma)) as env:
            scores = {
                m: score_checkpoint(model, env, n_episodes=n_episodes, seed=seed, deterministic=m == "greedy") for m in modes
            }
        rows.append(
            {
                "stage": stage.name,
                "map_sha256": hashlib.sha256(Path(stage.map_file).read_bytes()).hexdigest(),
                "training_opponent": stage.opponent,
                "training_opponent_kwargs": stage.opponent_kwargs,
                "gate_seat_aggregate": stage.resolve_seat_aggregate(cfg.eval),
                "env": _stage_env_kwargs(eval_stage, cfg.env),
                "scores": scores,
            }
        )
    return {
        "schema_version": 1,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": digest,
        "checkpoint_timesteps": int(model.num_timesteps),
        "flat_action_version": flat_version,
        "config": str(config_path.resolve()),
        "config_source": config_source,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "resolved_config_sha256": hashlib.sha256(resolved_json.encode("utf-8")).hexdigest(),
        "checked_resampled_gate_seeds": resample,
        "through_stage": through_stage,
        "evaluation_git": git_info(),
        "device": str(model.device),
        "algorithm": type(model).__name__,
        "gamma": cfg.ppo.gamma,
        "seed": seed,
        "episodes_per_seat": n_episodes,
        "seats": [1, 2],
        "interval_method": "Two-sided Wilson 95% by seat. Pooled bounds average the Bonferroni-adjusted seat bounds.",
        "stages": rows,
    }
