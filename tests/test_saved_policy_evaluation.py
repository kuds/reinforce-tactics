"""CLI evaluation must reproduce the saved policy's inference contract."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from sb3_contrib import MaskablePPO
from stable_baselines3 import A2C, DQN, PPO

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
    param = load_saved_policy(path)
    assert type(param) is algorithm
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
