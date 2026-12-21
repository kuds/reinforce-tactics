"""Evaluate a frozen bootstrap policy on held-out episodes, including earlier curriculum stages.

The report (:func:`evaluate_checkpoint`) and the trainer's final sanity eval
(:func:`sanity_eval_record`) share one record shape: checkpoint identity at the
top, then one entry per stage whose ``scores`` map a policy mode to
:func:`score_from_result`'s block. ``kind`` tells them apart.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

from stable_baselines3.common.utils import check_for_correct_spaces

from reinforcetactics.experiments.artifacts import read_json, write_json_atomic
from reinforcetactics.experiments.seed_runs import confirmation_seed_ranges, git_info, seed_streams
from reinforcetactics.experiments.stats import paired_seat_interval, wilson_interval
from reinforcetactics.rl.bootstrap import (
    _handoff_checkpoint,
    _stage_env_kwargs,
    make_stage_env,
    recorded_config_from_dict,
    resolve_config,
)
from reinforcetactics.rl.config import CurriculumStage, TrainingConfig, read_config_tree
from reinforcetactics.rl.evaluation import evaluate_model
from reinforcetactics.rl.gym_env import action_space_kind, flat_action_version_of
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


PAIRED_INTERVAL_METHOD = "Two-sided Wilson 95% by seat. Pooled bounds average the Bonferroni-adjusted seat bounds."
POOLED_INTERVAL_METHOD = "Two-sided Wilson 95% by seat, and of the pooled episodes (each seat played its own seeds)."

# Run-level file the trainer's final sanity eval is written to. Not under
# ``evals/``: the seed report reads every JSON there as a held-out evaluation,
# and the sanity eval's seeds are not checked against the gate's.
SANITY_EVAL_NAME = "sanity_eval.json"


def score_from_result(
    result: Mapping[str, Any], *, n_episodes: int, seed: int, pair_seat_seeds: bool = True
) -> dict[str, Any]:
    """One policy mode's block of an eval record, from an :func:`evaluate_model` result.

    ``n_episodes`` is per seat and ``pair_seat_seeds`` is how the evaluation
    assigned seeds: paired seats replay the same seeds, so their pooled
    interval combines the seat intervals with a Bonferroni adjustment instead
    of assuming independent episodes; unpaired seats (and a single seat) get
    the plain Wilson interval of the pooled episodes.
    """
    by_seat = {seat: dict(counts) for seat, counts in (result.get("by_seat") or {}).items()}
    for counts in by_seat.values():
        counts["win_rate_ci95"] = wilson_interval(counts["wins"], counts["episodes"])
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
    paired = paired_seat_interval([(c["wins"], c["episodes"]) for c in by_seat.values()]) if pair_seat_seeds else None
    interval = paired if paired is not None else wilson_interval(result.get("wins", 0), result.get("episodes", 0))
    pooled["win_rate_ci95"] = list(interval)
    seats = result.get("seats") or []
    outcomes = result.get("outcomes") or []
    out: dict[str, Any] = {
        "pooled": pooled,
        "by_seat": by_seat,
        "by_seat_details": result.get("by_seat_details", {}),
        "end_reasons": result.get("end_reasons", {}),
        "outcome_reasons": result.get("outcome_reasons", {}),
        "units_built": result.get("units_built", {}),
        "combat_stats": result.get("combat_stats", {}),
        "ability_stats": result.get("ability_stats", {}),
        "captures_by_type": result.get("captures_by_type", {}),
        "action_counts": result.get("action_counts", {}),
        "reward_components": result.get("reward_components", {}),
        "seize_available_rate": result.get("seize_available_rate", 0.0),
        "flat_truncated_rate": result.get("flat_truncated_rate", 0.0),
        "passive_turn_rate": result.get("passive_turn_rate", 0.0),
        "ep_mean_own_units": result.get("ep_mean_own_units", 0.0),
        "ep_mean_gold_banked": result.get("ep_mean_gold_banked", 0.0),
        "episode_outcomes": [
            # Episodes are in seat-major order: paired seats replay seeds
            # seed..seed+n-1, unpaired seats continue the sequence.
            {"seat": seat, "seed": seed + (i % n_episodes if pair_seat_seeds else i), "outcome": outcome}
            for i, (seat, outcome) in enumerate(zip(seats, outcomes, strict=True))
        ],
    }
    if "policy_health" in result:
        out["policy_health"] = result["policy_health"]
    return out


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
    return score_from_result(result, n_episodes=n_episodes, seed=seed)


def _resolved_config_sha256(cfg: TrainingConfig) -> str:
    resolved_json = json.dumps(cfg.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(resolved_json.encode("utf-8")).hexdigest()


def _stage_entry(cfg: TrainingConfig, stage: CurriculumStage, scores: Mapping[str, Any]) -> dict[str, Any]:
    """The per-stage part of an eval record: which board and opponent ``scores`` were measured on."""
    eval_stage = stage.for_evaluation()
    return {
        "stage": stage.name,
        "map_sha256": hashlib.sha256(Path(stage.map_file).read_bytes()).hexdigest(),
        "training_opponent": stage.opponent,
        "training_opponent_kwargs": stage.opponent_kwargs,
        "gate_seat_aggregate": stage.resolve_seat_aggregate(cfg.eval),
        "env": _stage_env_kwargs(eval_stage, cfg.env),
        "scores": dict(scores),
    }


def sanity_eval_record(
    cfg: TrainingConfig,
    stage: CurriculumStage,
    checkpoint: str | Path,
    model: Any,
    results: Mapping[bool, Mapping[str, Any]],
    *,
    n_episodes: int,
    seed: int,
    seats: Sequence[int] | None,
    pair_seat_seeds: bool,
    gate: Mapping[str, Any],
) -> dict[str, Any]:
    """The trainer's final sanity eval of ``checkpoint`` on ``stage``, in the held-out report's shape.

    ``results`` maps ``deterministic`` to the :func:`evaluate_model` result of
    that mode. ``gate`` is the stage's promotion rule with the sanity eval's
    own ``mode``, ``score`` and ``below_threshold`` (None for a rolling gate,
    which one block cannot decide). ``kind`` is ``"sanity"``: the episodes are
    not held out from the gate's seeds the way :func:`evaluate_checkpoint`
    checks, so the record must not be pooled with held-out reports.
    """
    checkpoint = Path(checkpoint)
    with checkpoint.open("rb") as archive:
        digest = hashlib.file_digest(archive, "sha256").hexdigest()
    scores = {
        "greedy" if deterministic else "stochastic": score_from_result(
            result, n_episodes=n_episodes, seed=seed, pair_seat_seeds=pair_seat_seeds
        )
        for deterministic, result in results.items()
    }
    paired = pair_seat_seeds and seats is not None and len(seats) > 1
    return {
        "schema_version": 1,
        "kind": "sanity",
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": digest,
        "checkpoint_timesteps": int(getattr(model, "num_timesteps", 0) or 0),
        "flat_action_version": cfg.env.flat_action_version if cfg.env.action_space_type == "flat_discrete" else None,
        "resolved_config_sha256": _resolved_config_sha256(cfg),
        "evaluation_git": git_info(),
        "device": str(getattr(model, "device", cfg.ppo.device)),
        "algorithm": type(model).__name__,
        "gamma": cfg.ppo.gamma,
        "seed": seed,
        "episodes_per_seat": n_episodes,
        "seats": [int(s) for s in seats] if seats is not None else None,
        "pair_seat_seeds": bool(pair_seat_seeds),
        "interval_method": PAIRED_INTERVAL_METHOD if paired else POOLED_INTERVAL_METHOD,
        "stages": [{**_stage_entry(cfg, stage, scores), "gate": dict(gate)}],
    }


def write_eval_report(path: str | Path, record: Mapping[str, Any]) -> Path:
    """Write an eval record as JSON, atomically (the previous file, or none, survives a kill)."""
    path = Path(path)
    write_json_atomic(path, record, default=str)
    return path


def _mirrored_stages(panel: Sequence[CurriculumStage], directory: Path) -> list[CurriculumStage]:
    """The same stages on left-right mirrored copies of their maps, written to ``directory``.

    Every curriculum map puts player 1's headquarters at the top left, so a
    policy can pass its gates by learning positions. A mirrored map is the
    same game in positions it has not seen. A map that is its own mirror
    image is left out.
    """
    mirrored = []
    for index, stage in enumerate(panel):
        board = FileIO.load_map(stage.map_file)
        if board is None:
            raise ValueError(f"Cannot load map {stage.map_file}")
        flipped = board.iloc[:, ::-1]
        if (flipped.to_numpy() == board.to_numpy()).all():
            continue
        path = directory / f"{index}_{Path(stage.map_file).stem}_mirrored.csv"
        flipped.to_csv(path, index=False, header=False)
        mirrored.append(replace(stage, name=f"mirrored:{stage.name}", map_file=str(path)))
    return mirrored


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
    mirrored_maps: bool = False,
) -> dict[str, Any]:
    """Score the same bytes on each requested stage using its recorded environment.

    With ``mirrored_maps`` every stage is also scored on a mirrored copy of its
    map (:func:`_mirrored_stages`), as ``mirrored:<stage>``.
    """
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
        record = read_json(stage_dir / "config.json", on_error="raise", expect=dict, default={})
        stage_record = record.get("extra") or {}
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
    if "action_space_type" not in (raw.get("env") or {}):
        # A supplied YAML that leaves the space out was written for the default
        # of its day (multi_discrete in earlier versions): the checkpoint's is the one.
        cfg.env.action_space_type = action_space_kind(model.action_space) or "multi_discrete"
    flat_version = None
    if cfg.env.action_space_type == "flat_discrete":
        flat_version = flat_action_version_of(model)
        if cfg.env.flat_action_version is None:
            cfg.env.flat_action_version = flat_version
    cfg = resolve_config(cfg)
    modes = ("stochastic", "greedy") if mode == "both" else (mode,)
    rows = []
    with tempfile.TemporaryDirectory(prefix="mirrored_maps_") as map_dir:
        if mirrored_maps:
            targets = [*targets, *_mirrored_stages(targets, Path(map_dir))]
        for stage in targets:
            eval_stage = stage.for_evaluation()
            with closing(make_stage_env(eval_stage, cfg.env, seed=seed, gamma=cfg.ppo.gamma)) as env:
                scores = {
                    m: score_checkpoint(model, env, n_episodes=n_episodes, seed=seed, deterministic=m == "greedy")
                    for m in modes
                }
            rows.append(_stage_entry(cfg, stage, scores))
    return {
        "schema_version": 1,
        "kind": "held_out",
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": digest,
        "checkpoint_timesteps": int(model.num_timesteps),
        "flat_action_version": flat_version,
        "config": str(config_path.resolve()),
        "config_source": config_source,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "resolved_config_sha256": _resolved_config_sha256(cfg),
        "checked_resampled_gate_seeds": resample,
        "through_stage": through_stage,
        "evaluation_git": git_info(),
        "device": str(model.device),
        "algorithm": type(model).__name__,
        "gamma": cfg.ppo.gamma,
        "seed": seed,
        "episodes_per_seat": n_episodes,
        "seats": [1, 2],
        "pair_seat_seeds": True,
        "interval_method": PAIRED_INTERVAL_METHOD,
        "stages": rows,
    }
