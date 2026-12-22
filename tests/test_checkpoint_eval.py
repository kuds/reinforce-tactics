"""A frozen bootstrap policy is scored on disjoint seeds with its original decoder."""

import hashlib
import json
import runpy
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import yaml
from sb3_contrib import MaskablePPO
from stable_baselines3 import DQN

from reinforcetactics.rl.bootstrap import load_recorded_config, make_stage_env, resolve_config
from reinforcetactics.rl.checkpoint_eval import _check_seeds, _mirrored_stages, evaluate_checkpoint
from reinforcetactics.rl.config import save_config
from reinforcetactics.utils.file_io import FileIO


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


def test_heldout_seed_guard_includes_second_independent_seat(run):
    cfg, _, _ = run
    cfg.eval.eval_seats = [1, 2]
    cfg.eval.pair_seat_seeds = False
    gate = cfg.seed + cfg.eval.seed_offset
    # Each seat plays three games: offsets 3, 4 and 5 belong to seat two.
    with pytest.raises(ValueError, match="gate"):
        _check_seeds(cfg, gate + 5, 1, resample=False)
    _check_seeds(cfg, gate + 6, 1, resample=False)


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


def test_map_milestone_retention_scores_only_reached_maps_and_transfer(run, tmp_path):
    cfg, checkpoint, source = run
    beginner, starter = cfg.curriculum.stages
    starter = replace(
        starter,
        opponent="mixed",
        opponent_kwargs={"easy": "simple", "hard": "difficulty_advanced", "p_hard": 0.25},
        eval_opponent="difficulty_advanced",
        eval_seat_aggregate="min",
    )
    cfg.curriculum.stages = [
        replace(beginner, name="intro"),
        beginner,
        starter,
        replace(beginner, name="future", map_file=starter.map_file, opponent="medium"),
    ]
    save_config(cfg, source)
    # Mirror a compatible map to get a genuinely different board.
    heldout = tmp_path / "transfer.csv"
    pd.read_csv(starter.map_file, header=None).iloc[:, ::-1].to_csv(heldout, index=False, header=False)
    main = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/eval/evaluate_checkpoint.py"))["main"]
    output = tmp_path / "panel.json"
    argv = [
        "--config", str(source), "--checkpoint", str(checkpoint), "--through-stage", "starter",
        "--transfer-map", str(heldout), "--output", str(output), "--episodes", "1",
    ]  # fmt: skip
    assert main(argv) == 0
    rows = json.loads(output.read_text())["stages"]
    assert [row["stage"] for row in rows] == ["beginner", "starter", "transfer:starter"]
    assert rows[-1]["env"] == {**rows[1]["env"], "map_file": str(heldout)}
    assert rows[0]["env"]["opponent"] == "noop"
    for row in rows[1:]:
        assert row["training_opponent"] == "mixed"
        assert row["training_opponent_kwargs"]["p_hard"] == 0.25
        assert row["env"]["opponent"] == "difficulty_advanced"
        assert not row["env"]["opponent_kwargs"]
        assert row["gate_seat_aggregate"] == "min"
    for row in rows:
        assert set(row["scores"]) == {"greedy", "stochastic"}
        assert row["scores"]["greedy"]["pooled"]["episodes"] == 2
    heldout.write_text(Path(starter.map_file).read_text().replace(",", ", ") + "\n")
    with pytest.raises(ValueError, match="already in the training curriculum"):
        evaluate_checkpoint(
            checkpoint, source, [], config_source="supplied_yaml", through_stage="starter", transfer_map=heldout
        )


def test_mirrored_maps_are_scored_beside_the_selected_stages(run, tmp_path):
    main = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/eval/evaluate_checkpoint.py"))["main"]
    cfg, checkpoint, source = run
    output = tmp_path / "mirrored.json"
    argv = [
        "--config", str(source), "--checkpoint", str(checkpoint), "--stage", "beginner", "--stage", "starter",
        "--mirrored-maps", "--output", str(output), "--episodes", "1", "--mode", "greedy",
    ]  # fmt: skip
    assert main(argv) == 0
    rows = {row["stage"]: row for row in json.loads(output.read_text())["stages"]}
    assert list(rows) == ["beginner", "starter", "mirrored:beginner", "mirrored:starter"]
    for name in ("beginner", "starter"):
        plain, mirrored = rows[name], rows[f"mirrored:{name}"]
        assert mirrored["map_sha256"] != plain["map_sha256"]
        assert {**mirrored["env"], "map_file": None} == {**plain["env"], "map_file": None}
        assert mirrored["scores"]["greedy"]["pooled"]["episodes"] == 2


def test_a_mirrored_map_swaps_the_columns_and_a_symmetric_map_is_left_out(run, tmp_path):
    cfg, _, _ = run
    beginner = cfg.curriculum.stages[0]
    symmetric = tmp_path / "symmetric.csv"
    symmetric.write_text("p,h_1,p\np,p,p\np,h_2,p\n")
    (stage,) = _mirrored_stages([beginner, replace(beginner, name="same", map_file=str(symmetric))], tmp_path)
    assert stage.name == "mirrored:beginner" and stage.opponent == beginner.opponent
    board, mirrored = FileIO.load_map(beginner.map_file), FileIO.load_map(stage.map_file)
    assert mirrored.to_numpy().tolist() == board.to_numpy()[:, ::-1].tolist()


def test_confirmation_blocks_exclude_training_screening_and_held_out_seeds(run):
    from reinforcetactics.experiments.seed_runs import confirmation_seed_ranges

    cfg, _, _ = run
    cfg.curriculum.max_retries = 1
    cfg.eval.confirmation_episodes = 3
    cfg.eval.eval_seats = [1, 2]
    cfg.eval.pair_seat_seeds = False
    cfg.eval.resample_eval_seeds = True
    cfg.env.n_envs = 2
    cfg.ppo.n_steps = 4
    cfg.eval.seed_offset = 1 << 32  # force the reservation above a high resampled screen
    locations = list(confirmation_seed_ranges(cfg).values())
    assert len(locations) == 4  # two stages, each with one retry
    assert all(batch.step == 6 for batch in locations)
    for prev, following in zip(locations, locations[1:]):
        assert prev.stop == following.start
    max_steps = (40 + 4 * 2) * 4
    last_gate = cfg.seed + cfg.eval.seed_offset + 1000 * (max_steps // cfg.eval.eval_freq)
    assert locations[0].start >= last_gate + 6
    assert locations[0].start >= cfg.seed + cfg.env.n_envs
    for seed in (locations[0].start - 1, locations[-1].stop - 1):
        with pytest.raises(ValueError, match="confirmation"):
            _check_seeds(cfg, seed, 2, resample=True)
    _check_seeds(cfg, locations[-1].stop, 2, resample=True)
    cfg.seed += 1
    assert min(b.start for b in confirmation_seed_ranges(cfg).values()) >= locations[-1].stop
    cfg.eval.confirmation_episodes = 0
    assert confirmation_seed_ranges(cfg) == {}


def test_milestone_scores_the_recorded_handoff_weights(run, tmp_path):
    cfg, checkpoint, _ = run
    cfg.curriculum.restore_best_checkpoint_between_stages = True
    config = tmp_path / "resolved_config.yaml"
    save_config(cfg, config)
    stage = tmp_path / "starter"
    stage.mkdir()
    # A rejected screening best can remain in the directory after a newer
    # candidate passes confirmation. Only the recorded handoff can load.
    (stage / "best_model.zip").write_bytes(b"rejected checkpoint")
    (stage / "stage_final.zip").write_bytes(checkpoint.read_bytes())
    record = {"promoted": True, "gate": {"confirmed_checkpoint": "stage_final"}}
    (stage / "config.json").write_text(json.dumps({"extra": record}))
    options = dict(config_source="run_resolved_config", n_episodes=1, seed=400, through_stage="starter")
    result = evaluate_checkpoint(None, config, [], **options)
    assert Path(result["checkpoint"]) == stage / "stage_final.zip"
    record["promoted"] = False
    (stage / "config.json").write_text(json.dumps({"extra": record}))
    with pytest.raises(ValueError, match="no promoted checkpoint"):
        evaluate_checkpoint(None, config, [], **options)
    # A stage record cut short by a kill is named; a missing one is a stage that never promoted.
    (stage / "config.json").write_text('{"extra": {"promoted": tr')
    with pytest.raises(ValueError, match=r"starter/config\.json: is not valid JSON"):
        evaluate_checkpoint(None, config, [], **options)
    (stage / "config.json").unlink()
    with pytest.raises(ValueError, match="no promoted checkpoint"):
        evaluate_checkpoint(None, config, [], **options)
