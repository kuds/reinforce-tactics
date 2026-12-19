"""``python main.py``: play, evaluate and stats. Training is not one of its modes.

``--mode train`` was a third training path (unmasked PPO/A2C/DQN with
hard-coded hyperparameters, no seed and no run directory) and has been
removed; scripts/train/train_bootstrap.py trains. ``--mode evaluate`` stays
and reads the settings a curriculum run recorded next to its checkpoint.
"""

import json
import os
import sys
from pathlib import Path

import pytest

from reinforcetactics import cli as cli_package
from reinforcetactics.cli import main as cli

REPO_ROOT = Path(__file__).resolve().parents[1]
MAP = str(REPO_ROOT / "maps" / "1v1" / "beginner.csv")


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["main.py", *argv])
    cli.main()


def test_train_is_not_a_mode(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        _run(monkeypatch, "--mode", "train")
    assert exit_info.value.code == 2
    assert "invalid choice: 'train'" in capsys.readouterr().err
    assert os.listdir(tmp_path) == []  # nothing trained, nothing written


@pytest.mark.parametrize(
    "flags",
    [
        ["--algorithm", "ppo"],
        ["--timesteps", "100"],
        ["--model-name", "probe"],
        ["--reward-income", "0.1"],
        ["--reward-units", "0.1"],
        ["--reward-structures", "0.1"],
    ],
    ids=lambda flags: flags[0],
)
def test_the_removed_trainer_flags_are_usage_errors(flags, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        _run(monkeypatch, "--mode", "stats", *flags)
    assert exit_info.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_help_names_the_trainer(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exit_info:
        _run(monkeypatch, "--help")
    assert exit_info.value.code == 0
    text = capsys.readouterr().out
    assert "{evaluate,play,stats}" in text
    assert "scripts/train/train_bootstrap.py" in text
    assert "--mode train" not in text


def test_the_package_exports_no_train_mode():
    assert sorted(cli_package.__all__) == ["evaluate_mode", "play_mode", "stats_mode"]
    assert not hasattr(cli_package, "train_mode")
    assert set(cli.LOG_DEFAULTS) == {"evaluate", "play", "stats"}


def test_evaluate_plays_a_curriculum_stage_checkpoint_with_its_recorded_settings(tmp_path, monkeypatch, capsys):
    """A stage's best_model.zip is evaluated on the map and against the gate opponent its config.json records."""
    from sb3_contrib import MaskablePPO

    from reinforcetactics.rl.masking import make_maskable_env

    env_config = {"map_file": MAP, "action_space_type": "flat_discrete", "max_flat_actions": 31, "max_steps": 4}
    stage_dir = tmp_path / "run" / "stage_one"
    stage_dir.mkdir(parents=True)
    env = make_maskable_env(opponent="noop", **env_config)
    try:
        MaskablePPO("MultiInputPolicy", env, n_steps=8, batch_size=8, seed=3).save(stage_dir / "best_model.zip")
    finally:
        env.close()
    # What a bootstrap stage records: the training mix in env_config, the gate opponent in extra.
    record = {"env_config": {**env_config, "opponent": "random", "n_envs": 4}, "extra": {"eval_opponent": "noop"}}
    (stage_dir / "config.json").write_text(json.dumps(record), encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    # A headless installation: evaluation without --render must not need pygame.
    monkeypatch.setattr(cli, "check_dependencies", lambda: False)
    model_path = stage_dir / "best_model.zip"
    _run(monkeypatch, "--mode", "evaluate", "--model", str(model_path), "--episodes", "2", "--seed", "7")
    output = capsys.readouterr().out
    assert f"Model: MaskablePPO | map: {MAP} | opponent: noop | settings: {stage_dir / 'config.json'}" in output
    assert "Episode 1:" in output and "Episode 2:" in output
    assert "Steps: 4" in output  # the recorded max_steps, not the env default
    assert "Win rate:" in output
    assert os.listdir(tmp_path) == ["run"]  # no replays/, models/ or settings.json in the working directory

    # --opponent replaces the recorded gate opponent.
    _run(monkeypatch, "--mode", "evaluate", "--model", str(model_path), "--episodes", "1", "--opponent", "random")
    assert "| opponent: random |" in capsys.readouterr().out
