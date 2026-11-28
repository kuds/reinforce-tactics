"""A frozen bootstrap policy is scored on disjoint seeds with its original decoder."""

import hashlib
import json
import runpy
from pathlib import Path

import pytest
import yaml
from sb3_contrib import MaskablePPO
from stable_baselines3 import DQN

from reinforcetactics.rl.bootstrap import load_recorded_config, make_stage_env, resolve_config
from reinforcetactics.rl.checkpoint_eval import _check_seeds, evaluate_checkpoint
from reinforcetactics.rl.config import save_config


@pytest.fixture
def run(tmp_path):
    raw = {
        "seed": 10,
        "env": {"n_envs": 1, "max_steps": 2, "action_space_type": "flat_discrete", "max_flat_actions": 32},
        "eval": {"seed_offset": 1000, "n_eval_episodes": 3, "eval_freq": 5},
        "curriculum": {
            "stages": [
                {"name": name, "map_file": f"maps/1v1/{name}.csv", "opponent": "noop", "max_timesteps": 40}
                for name in ("beginner", "starter")
            ]
        },
    }
    source = tmp_path / "source.yaml"
    source.write_text(yaml.safe_dump(raw))
    cfg = load_recorded_config(source)
    cfg.env.flat_action_version = 1
    cfg = resolve_config(cfg)
    save_config(cfg, tmp_path / "resolved_config.yaml")
    env = make_stage_env(cfg.curriculum.stages[0], cfg.env, seed=0, gamma=cfg.ppo.gamma)
    try:
        model = MaskablePPO("MultiInputPolicy", env, n_steps=2, batch_size=2, seed=1, policy_kwargs={"net_arch": [8]})
        checkpoint = tmp_path / "frozen.zip"
        model.save(checkpoint)
    finally:
        env.close()
    return cfg, checkpoint, source


def test_loaded_checkpoint_both_modes_and_retention(run, tmp_path):
    main = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "eval" / "evaluate_checkpoint.py"))["main"]
    cfg, checkpoint, source = run
    dest = tmp_path / "heldout.json"
    argv = ["--checkpoint", str(checkpoint), "--episodes", "1", "--seed", "400"]
    assert main(["--run-dir", str(tmp_path), "--stage", "starter", "--stage", "beginner", "--output", str(dest), *argv]) == 0
    report = json.loads(dest.read_text())
    assert report["config_source"] == "run_resolved_config"
    assert report["flat_action_version"] == 1
    assert report["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert [s["stage"] for s in report["stages"]] == ["starter", "beginner"]
    for stage in report["stages"]:
        assert set(stage["scores"]) == {"greedy", "stochastic"}
        for scores in stage["scores"].values():
            assert scores["pooled"]["episodes"] == 2
            assert [(r["seat"], r["seed"]) for r in scores["episode_outcomes"]] == [(1, 400), (2, 400)]
            for summary in [scores["pooled"], *scores["by_seat"].values()]:
                assert sum(summary[k] for k in ("wins", "losses", "draws")) == summary["episodes"]
                low, high = summary["win_rate_ci95"]
                assert 0 <= low <= summary["win_rate"] <= high <= 1

    # Old YAML lacks a flat-action stamp. The checkpoint supplies its own.
    second = tmp_path / "legacy.json"
    assert main(["--config", str(source), "--stage", "beginner", "--mode", "stochastic", "--output", str(second), *argv]) == 0
    legacy_report = json.loads(second.read_text())
    assert legacy_report["config_source"] == "supplied_yaml"
    assert legacy_report["flat_action_version"] == 1
    assert legacy_report["stages"][0]["scores"]["stochastic"] == report["stages"][1]["scores"]["stochastic"]

    # An explicitly conflicting decoder is detectable even though spaces match.
    cfg.env.flat_action_version = 2
    save_config(cfg, source)
    with pytest.raises(SystemExit) as ex:
        main(["--config", str(source), "--stage", "beginner", "--output", str(tmp_path / "bad.json"), *argv])
    assert ex.value.code == 1
    assert not (tmp_path / "bad.json").exists()


def test_seed_overlap_at_edge_and_later_resampled_blocks(run):
    cfg, _, _ = run
    gate = cfg.seed + cfg.eval.seed_offset
    with pytest.raises(ValueError, match="training"):
        _check_seeds(cfg, cfg.seed - 1, 2, resample=False)
    with pytest.raises(ValueError, match="gate"):
        _check_seeds(cfg, gate - 1, 2, resample=False)
    with pytest.raises(ValueError, match="gate"):
        _check_seeds(cfg, gate + 1002, 1, resample=True)
    _check_seeds(cfg, gate + 1003, 997, resample=True)
    _check_seeds(cfg, gate + 1002, 1, resample=False)


def test_inherited_gate_settings_and_report_fingerprint(run, tmp_path):
    cfg, checkpoint, _ = run
    cfg.curriculum.max_retries = 3
    cfg.eval.eval_freq = 40
    cfg.ppo.n_steps = 4
    cfg.ppo.batch_size = 4
    cfg.eval.resample_eval_seeds = True
    parent = tmp_path / "parent.yaml"
    child = tmp_path / "child.yaml"
    save_config(cfg, parent)
    child.write_text("extends: parent.yaml\n")
    # The fifth block can be reached only with the retries inherited from
    # the parent. A leaf-only check silently allowed its first gate seed.
    heldout_seed = cfg.seed + cfg.eval.seed_offset + 5000
    options = dict(config_source="supplied_yaml", n_episodes=1, mode="greedy", seed=heldout_seed)
    with pytest.raises(ValueError, match="gate seeds"):
        evaluate_checkpoint(checkpoint, child, ["starter"], **options)

    cfg.eval.resample_eval_seeds = False
    save_config(cfg, parent)
    first = evaluate_checkpoint(checkpoint, child, ["starter"], **options)
    assert first["checked_resampled_gate_seeds"] is False
    assert load_recorded_config(child).curriculum.max_retries == 3
    cfg.ppo.gamma = 0.9
    save_config(cfg, parent)
    second = evaluate_checkpoint(checkpoint, child, ["starter"], **options)
    assert second["config_sha256"] == first["config_sha256"]
    assert second["resolved_config_sha256"] != first["resolved_config_sha256"]


def test_dqn_on_heldout_cli(run, tmp_path):
    cfg, _, _ = run
    env = make_stage_env(cfg.curriculum.stages[0], cfg.env, seed=0)
    checkpoint = tmp_path / "dqn.zip"
    try:
        model = DQN("MultiInputPolicy", env, buffer_size=4, seed=1)
        model.exploration_rate = 0.5
        model.save(checkpoint)
    finally:
        env.close()
    main = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "eval" / "evaluate_checkpoint.py"))["main"]
    output = tmp_path / "score.json"
    argv = [
        "--run-dir",
        str(tmp_path),
        "--checkpoint",
        str(checkpoint),
        "--stage",
        "beginner",
        "--episodes",
        "1",
        "--output",
        str(output),
    ]
    assert main(argv) == 0
    report = json.loads(output.read_text())
    assert report["algorithm"] == "DQN"
    assert set(report["stages"][0]["scores"]) == {"greedy", "stochastic"}
