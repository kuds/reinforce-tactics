"""The single-opponent public CLI should produce a playable archive."""

import sys
from pathlib import Path

from gymnasium import spaces

from reinforcetactics.cli import main as cli
from reinforcetactics.rl.saved_policy import load_saved_policy

MAP = Path(__file__).resolve().parents[1] / "maps" / "1v1" / "beginner.csv"


def test_dqn_cli_trains_and_evaluates_its_saved_matchup(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    # A headless installation only needs the base RL dependencies.
    monkeypatch.setattr(cli, "check_dependencies", lambda: False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py", "--mode", "train", "--algorithm", "dqn",
            "--map-file", str(MAP), "--opponent", "noop", "--reward-income", "0.125",
            "--timesteps", "104", "--model-name", "probe.zip",
        ],
    )  # fmt: skip
    cli.main()
    path = Path("models/probe.zip")
    assert "Model saved to models/probe.zip\n" in capsys.readouterr().out
    model = load_saved_policy(path)
    assert isinstance(model.action_space, spaces.Discrete)
    assert model._n_updates > 0
    assert model.action_space.policy_env_settings["reward_config"]["income_diff"] == 0.125

    monkeypatch.setattr(sys, "argv", ["main.py", "--mode", "evaluate", "--model", str(path), "--episodes", "1", "--seed", "7"])
    cli.main()
    output = capsys.readouterr().out
    assert f"Model: DQN | map: {MAP} | opponent: noop" in output
    assert "Episode 1:" in output
