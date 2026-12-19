"""CLI evaluation must reproduce the saved policy's inference contract."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from sb3_contrib import MaskablePPO
from stable_baselines3 import A2C, DQN, PPO

from reinforcetactics.game.model_bot import ModelBot
from reinforcetactics.rl.gym_env import StrategyGameEnv
from reinforcetactics.rl.saved_policy import (
    evaluate_saved_policy,
    load_saved_policy,
    make_saved_policy_env,
    recorded_env_kwargs,
)

MAP = str(Path(__file__).resolve().parents[1] / "maps/1v1/beginner.csv")


@pytest.mark.parametrize("algorithm", [PPO, A2C, DQN, MaskablePPO])
def test_load_without_algorithm_in_filename(tmp_path, algorithm):
    env = StrategyGameEnv(map_file=MAP, action_space_type="flat_discrete", max_flat_actions=31)
    policy = algorithm("MultiInputPolicy", env, **({"buffer_size": 2} if algorithm is DQN else {}))
    path = tmp_path / "best_model.zip"
    policy.save(path)
    assert type(load_saved_policy(path)) is algorithm
    env.reset(seed=7)
    bot = ModelBot(env.game_state, player=2, model_path=str(path))
    assert type(bot.model) is algorithm
    result = evaluate_saved_policy(path, 1, map_file=MAP, opponent="noop", seed=7)
    assert result["episodes"] == 1
    env.close()


def test_masked_checkpoint_uses_run_record_and_replays(tmp_path, monkeypatch):
    env = StrategyGameEnv(
        map_file=MAP,
        action_space_type="flat_discrete",
        max_flat_actions=31,
        pad_to_size=(8, 9),
        flat_action_version=1,
        fog_of_war=True,
    )
    model = MaskablePPO("MultiInputPolicy", env)
    path = tmp_path / "best_model.zip"
    model.save(path)
    env.close()
    record = {
        "run_type": "ppo_bootstrap",
        "opponent": "noop",
        "env_config": {
            "max_steps": 2,
            "agent_seat": 2,
            "n_envs": 4,
            "map_file": MAP,
            "reward_config": {"truncation": -17},
            "enabled_units": ["W"],
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(record))
    monkeypatch.chdir(tmp_path)

    predictions = []
    predict = MaskablePPO.predict

    def masked_predict(self, obs, *, deterministic, action_masks):
        assert obs["grid"].shape[:2] == (8, 9)
        action, state = predict(self, obs, deterministic=deterministic, action_masks=action_masks)
        assert action_masks.shape == (31,) and action_masks[int(action)]
        predictions.append(int(action))
        return action, state

    with patch.object(MaskablePPO, "predict", masked_predict):
        result = evaluate_saved_policy(path, 2, seed=42, save_replays=True)
    assert len(predictions) == 4
    assert result["seats"] == [2, 2]
    assert result["wins"] == result["losses"] == 0
    assert result["draws"] == 2 and result["invalid_actions"] == [0, 0]
    assert result["opponent"] == "noop"
    assert len(list((tmp_path / "replays").glob("*.json"))) == 2


def test_explicit_map_and_action_version_compatibility(tmp_path):
    env = StrategyGameEnv(map_file=MAP, action_space_type="flat_discrete", max_flat_actions=32, flat_action_version=1)
    model = MaskablePPO("MultiInputPolicy", env)
    env.close()
    rebuilt = make_saved_policy_env(
        model,
        env_kwargs={"map_file": "missing", "opponent": "random", "opponent_kwargs": {"max_actions": 1}},
        map_file=MAP,
        opponent="noop",
    )
    assert rebuilt.flat_action_version == 1
    assert rebuilt.observation_space["grid"].shape[:2] == (6, 6)
    rebuilt.close()
    with pytest.raises(ValueError, match="flat_action_version"):
        make_saved_policy_env(model, map_file=MAP, env_kwargs={"flat_action_version": 2})


def test_stage_archive_uses_recorded_gate_opponent_and_drops_training_mix_kwargs(tmp_path):
    from reinforcetactics.rl.config import load_config, save_config

    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/ppo/bootstrap.yaml")
    stage = next(s for s in cfg.curriculum.stages if s.opponent == "mixed")
    stage.eval_opponent = "difficulty_advanced"
    saved = tmp_path / stage.name / "best_model.zip"
    saved.parent.mkdir()
    save_config(cfg, tmp_path / "resolved_config.yaml")
    settings, _ = recorded_env_kwargs(saved)
    assert settings["opponent"] == "difficulty_advanced"
    assert not settings["opponent_kwargs"]

    record = {"env_config": {"opponent": "mixed", "opponent_kwargs": stage.opponent_kwargs}}
    (saved.parent / "config.json").write_text(json.dumps(record))
    historical, _ = recorded_env_kwargs(saved)
    assert historical["opponent"] == "mixed" and historical["opponent_kwargs"] == stage.opponent_kwargs
    record["extra"] = {"eval_opponent": "difficulty_advanced", "eval_opponent_kwargs": None}
    (saved.parent / "config.json").write_text(json.dumps(record))
    settings, _ = recorded_env_kwargs(saved)
    assert settings["opponent"] == "difficulty_advanced"
    assert not settings["opponent_kwargs"]


def test_run_level_final_checkpoint_selects_source_stage(tmp_path):
    from reinforcetactics.rl.config import load_config

    template = Path(__file__).resolve().parents[1] / "configs/ppo/bootstrap.yaml"
    cfg = load_config(template)
    resolved = tmp_path / "resolved_config.yaml"
    import yaml

    resolved.write_text(yaml.safe_dump(cfg.to_dict()))
    path = tmp_path / "final_model.zip"
    stages = cfg.curriculum.stages
    with pytest.raises(ValueError, match="--stage"):
        recorded_env_kwargs(path)
    for suffix in (".zip", "_best.zip"):
        flat_settings, flat_src = recorded_env_kwargs(tmp_path / "checkpoints" / f"{stages[1].name}{suffix}")
        assert flat_src == resolved and flat_settings["map_file"] == stages[1].map_file
    status = tmp_path / "run_status.json"
    for stage, state in [
        (stages[1], {"status": "curriculum_stalled", "stalled_stage": stages[1].name}),
        (stages[-1], {"status": "completed_curriculum"}),
    ]:
        status.write_text(json.dumps(state))
        settings, src = recorded_env_kwargs(path)
        assert src == resolved
        assert settings["map_file"] == stage.map_file
        assert settings["opponent"] == stage.opponent
        assert settings["max_steps"] == stage.resolve_max_steps(cfg.env)


def test_final_checkpoint_stage_survives_a_torn_status_and_a_manifest_without_promoted(tmp_path, caplog):
    """A kill mid-write left run_status.json unparseable (a JSONDecodeError), and a manifest entry without
    ``promoted`` raised KeyError; both now fall through to what the records do say."""
    from reinforcetactics.rl.saved_policy import _final_stage_name

    names = ["a", "b", "c"]
    (tmp_path / "run_status.json").write_text('{"status": "completed_curr')
    manifest = tmp_path / "run_manifest.json"
    manifest.write_text(json.dumps({"completed": [{"stage": "a", "promoted": True}, {"stage": "b", "promoted": False}]}))
    with caplog.at_level("WARNING"):
        assert _final_stage_name(tmp_path, names) == "b"  # the stage that did not promote ended the run
    assert "run_status.json" in caplog.text and "not valid JSON" in caplog.text

    manifest.write_text(json.dumps({"completed": [{"stage": "a", "promoted": True}, {"stage": "c"}]}))
    assert _final_stage_name(tmp_path, names) == "c"  # the last stage, whatever its record says
    for unknown in ({"completed": [{"stage": "a"}]}, {"completed": ["a"]}, {"completed": [{"stage": "a", "promoted": True}]}):
        manifest.write_text(json.dumps(unknown))
        with pytest.raises(ValueError, match="--stage"):
            _final_stage_name(tmp_path, names)
    manifest.write_text('{"completed": [')  # torn too: nothing identifies the stage
    with pytest.raises(ValueError, match="--stage"):
        _final_stage_name(tmp_path, names)


def test_a_torn_training_record_is_named(tmp_path):
    (tmp_path / "config.json").write_text('{"env_config": {"map_file"')
    with pytest.raises(ValueError, match=r"config\.json: is not valid JSON"):
        recorded_env_kwargs(tmp_path / "model.zip")


def test_seeded_checkpoint_eval_uses_reproducible_random_terrain(tmp_path):
    env = StrategyGameEnv(action_space_type="flat_discrete", max_flat_actions=32)
    model = MaskablePPO("MultiInputPolicy", env)
    path = tmp_path / "model.zip"
    model.save(path)
    env.close()
    (tmp_path / "config.json").write_text(json.dumps({"env_config": {"max_steps": 1, "opponent": "noop"}}))
    grids = []
    predict = MaskablePPO.predict

    def capture_grid(self, obs, **kwargs):
        grids.append(obs["grid"].copy())
        return predict(self, obs, **kwargs)

    with patch.object(MaskablePPO, "predict", capture_grid):
        for seed in (42, 42, 43):
            evaluate_saved_policy(path, 1, seed=seed)
    np.testing.assert_array_equal(grids[0], grids[1])
    assert not np.array_equal(grids[0], grids[2])


def test_a_recorded_map_seed_is_the_map_the_checkpoint_is_evaluated_on(tmp_path):
    """The eval seed picks a generated map only when the checkpoint recorded none (it used to replace the record)."""
    from reinforcetactics.rl.saved_policy import resolve_saved_policy_env

    env = StrategyGameEnv(map_seed=7, action_space_type="flat_discrete", max_flat_actions=32, max_steps=1, opponent="noop")
    trained_grid = env.reset(seed=0)[0]["grid"].copy()
    model = MaskablePPO("MultiInputPolicy", env)
    path = tmp_path / "model.zip"
    model.save(path)
    env.close()
    saved = load_saved_policy(path)
    assert saved.action_space.policy_env_settings["map_seed"] == 7
    for seed in (42, 43):
        kwargs, report = resolve_saved_policy_env(saved, env_kwargs={}, seed=seed)
        assert kwargs["map_seed"] == 7 and report["effective_kwargs"]["map_seed"] == 7
    unrecorded = MaskablePPO("MultiInputPolicy", StrategyGameEnv(action_space_type="flat_discrete", max_flat_actions=32))
    assert resolve_saved_policy_env(unrecorded, env_kwargs={}, seed=42)[0]["map_seed"] == 42
    # An explicit map file still replaces the generated map.
    assert resolve_saved_policy_env(saved, env_kwargs={}, map_file=MAP, seed=42)[0]["map_file"] == MAP

    grids = []
    predict = MaskablePPO.predict

    def capture_grid(self, obs, **kwargs):
        grids.append(obs["grid"].copy())
        return predict(self, obs, **kwargs)

    with patch.object(MaskablePPO, "predict", capture_grid):
        for seed in (42, 43):
            evaluate_saved_policy(path, 1, seed=seed, opponent="noop")
    np.testing.assert_array_equal(grids[0], trained_grid)
    np.testing.assert_array_equal(grids[1], trained_grid)


def test_a_snapshot_archive_reads_the_run_record_one_level_up(tmp_path):
    """The feudal trainer's self-play snapshots live in <run>/snapshots/, its record in <run>/config.json."""
    run = tmp_path / "feudal_run"
    (run / "snapshots").mkdir(parents=True)
    record = {"env_kwargs": {"map_file": MAP, "max_turns": 40, "opponent": "simple"}}
    (run / "config.json").write_text(json.dumps(record))
    settings, source = recorded_env_kwargs(run / "snapshots" / "opp_2048.pt")
    assert source == run / "config.json"
    assert settings["map_file"] == MAP and settings["max_turns"] == 40 and settings["opponent"] == "simple"
    # Any other folder is not paired with the config.json above it.
    (run / "exports").mkdir()
    assert recorded_env_kwargs(run / "exports" / "opp_2048.pt") == ({}, None)
