"""Run real PPO through mixed training, pure-opponent gates, and checkpoint evaluation."""

import json
import runpy
from pathlib import Path

import pytest
import yaml
from sb3_contrib import MaskablePPO

from reinforcetactics.game.bot import MixedBot
from reinforcetactics.game.difficulty import AdvancedDifficultyBot
from reinforcetactics.rl.bootstrap import CurriculumStalled, load_recorded_config, run_curriculum
from reinforcetactics.rl.callbacks import _policy_fingerprint, gate_statistic
from reinforcetactics.rl.checkpoint_eval import evaluate_checkpoint
from reinforcetactics.rl.config import config_from_dict
from reinforcetactics.rl.gym_env import StrategyGameEnv

MIXTURE = {"easy": "difficulty_medium", "hard": "difficulty_advanced", "p_hard": 0.25}


def tiny_curriculum():
    earlier = {
        "name": "earlier",
        "opponent": "difficulty_medium",
        "map_file": "maps/1v1/beginner.csv",
        "promotion_win_rate": 0.0,
        "patience": 1,
        "min_timesteps_before_promotion": 16,
        "max_timesteps": 32,
    }
    bridge = {
        **earlier,
        "name": "bridge",
        "opponent": "mixed",
        "opponent_kwargs": dict(MIXTURE),
        "eval_opponent": "difficulty_advanced",
        "eval_seat_aggregate": "min",
    }
    return {
        "seed": 8,
        "env": {
            "n_envs": 1,
            "use_subprocess": False,
            "agent_seat": "random",
            "max_steps": 2,
            "action_space_type": "flat_discrete",
            "max_flat_actions": 32,
        },
        "ppo": {"device": "cpu", "n_steps": 8, "batch_size": 4, "n_epochs": 1, "policy_kwargs": {"net_arch": [8]}},
        "eval": {
            "eval_freq": 8,
            "best_eligible_after": 16,
            "eval_both_modes": False,
            "eval_seats": [1, 2],
            "n_eval_episodes": 2,
            "confirmation_episodes": 2,
            "pair_seat_seeds": False,
            "seat_aggregate": "mean",
        },
        "curriculum": {"promotion_criterion": "wilson", "max_retries": 0, "stages": [earlier, bridge]},
    }


def test_real_mixed_training_pure_confirmation_and_heldout_archive(tmp_path, monkeypatch):
    seen = []
    sampled_children = set()
    reset = StrategyGameEnv.reset

    def observe(env, seed=None, options=None):
        result = reset(env, seed=seed, options=options)
        if isinstance(env.opponent, MixedBot):
            if seed is None:
                sampled_children.add(env.opponent.hard if env.opponent.use_hard else env.opponent.easy)
            assert {"easy": env.opponent.easy, "hard": env.opponent.hard, "p_hard": env.opponent.p_hard} == MIXTURE
        seen.append((seed, env.agent_player, type(env.opponent)))
        return result

    monkeypatch.setattr(StrategyGameEnv, "reset", observe)
    config = tiny_curriculum()
    source = tmp_path / "smoke.yaml"
    source.write_text(yaml.safe_dump(config))
    folder = tmp_path / "run"
    train = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/train/train_bootstrap.py"))["main"]
    assert (
        train(
            [
                "--config",
                str(source),
                "--output-dir",
                str(folder),
                "--strict",
                "--device",
                "cpu",
                "--skip-plots",
                "--skip-videos",
                "--no-gcs",
                "--sanity-episodes",
                "0",
            ]
        )
        == 0
    )

    # SB3 resets training episodes without an explicit seed after rollout collection begins.
    assert sampled_children == {MIXTURE["easy"], MIXTURE["hard"]}
    rows = json.loads((folder / "bridge/eval_results.json").read_text())
    accepted = rows[-1]["confirmation"]
    assert accepted["passed"] and rows[-1]["gate_passed"]
    assert all(row["seat_aggregate"] == "min" and row["eval_opponent"] == MIXTURE["hard"] for row in rows)
    for first in (rows[-1]["eval_seed"], accepted["seed"]):
        for offset, seat in enumerate((1, 1, 2, 2)):
            assert (first + offset, seat, AdvancedDifficultyBot) in seen
    final = folder / "final_model.zip"
    assert _policy_fingerprint(MaskablePPO.load(final, device="cpu")) == accepted["policy_sha256"]

    # Recreate a shutdown between stage completion and writing the final archive.
    final.unlink()
    count = len(seen)
    resolved = folder / "resolved_config.yaml"
    run_curriculum(load_recorded_config(resolved), folder, resume=True)
    assert len(seen) == count
    assert _policy_fingerprint(MaskablePPO.load(final, device="cpu")) == accepted["policy_sha256"]

    options = {"n_episodes": 1, "seed": 100_000, "mode": "both"}
    report = evaluate_checkpoint(final, resolved, ["earlier", "bridge"], config_source="run_resolved_config", **options)
    assert [r["env"]["opponent"] for r in report["stages"]] == [MIXTURE["easy"], MIXTURE["hard"]]
    assert report["stages"][1]["training_opponent_kwargs"] == MIXTURE
    assert all((options["seed"], seat, AdvancedDifficultyBot) in seen[count:] for seat in (1, 2))

    # A pre-override config scores the archived mixture, including its child selection probability.
    old_bridge = config["curriculum"]["stages"][-1]
    del old_bridge["eval_opponent"]
    del old_bridge["eval_seat_aggregate"]
    source.write_text(yaml.safe_dump(config))
    seen.clear()
    legacy = evaluate_checkpoint(final, source, ["bridge"], config_source="supplied_yaml", **options)["stages"][0]
    assert legacy["env"]["opponent"] == "mixed" and legacy["env"]["opponent_kwargs"] == MIXTURE
    assert all(bot is MixedBot for _, _, bot in seen)
    assert {seat for _, seat, _ in seen} == {1, 2}


@pytest.mark.parametrize("weak_panel", ["screen", "confirmation"])
def test_weaker_seat_blocks_bridge_at_each_gate(tmp_path, monkeypatch, weak_panel):
    config = tiny_curriculum()
    bridge = config["curriculum"]["stages"].pop()
    bridge.update(promotion_win_rate=0.10, max_timesteps=8, min_timesteps_before_promotion=0)
    config["curriculum"]["stages"] = [bridge]
    config["eval"].update(best_eligible_after=0, n_eval_episodes=4, confirmation_episodes=4)
    cfg = config_from_dict(config)
    seeds = {}
    closed = set()
    reset, step, close = StrategyGameEnv.reset, StrategyGameEnv.step, StrategyGameEnv.close
    screen = cfg.seed + cfg.eval.seed_offset

    def remember_seed(env, seed=None, options=None):
        seeds[env] = seed
        return reset(env, seed=seed, options=options)

    def seat_outcome(env, action):
        obs, reward, terminated, truncated, info = step(env, action)
        if (terminated or truncated) and isinstance(env.opponent, AdvancedDifficultyBot):
            seed = seeds[env]
            panel = "screen" if screen <= seed < screen + 8 else "confirmation"
            # 4/4 wins in seat one, 1/4 in seat two on the selected panel.
            lose = panel == weak_panel and env.agent_player == 2 and seed % 4 != 0
            winner = 3 - env.agent_player if lose else env.agent_player
            info["episode_stats"]["winner"] = info["winner"] = winner
        return obs, reward, terminated, truncated, info

    def remember_close(env):
        closed.add(env)
        return close(env)

    monkeypatch.setattr(StrategyGameEnv, "close", remember_close)
    monkeypatch.setattr(StrategyGameEnv, "reset", remember_seed)
    monkeypatch.setattr(StrategyGameEnv, "step", seat_outcome)
    with pytest.raises(CurriculumStalled):
        run_curriculum(cfg, tmp_path)
    assert closed == set(seeds)
    rows = json.loads((tmp_path / "bridge/eval_results.json").read_text())
    if weak_panel == "screen":
        assert all(not row["gate_passed"] and "confirmation" not in row for row in rows)
        failed = rows[0]
    else:
        assert rows[0]["gate_passed"] and rows[0]["win_rate"] == 1.0
        failed = rows[0]["confirmation"]
        assert not failed["passed"] and failed["statistic"] < 0.10
    assert failed["win_rate"] == 0.625
    assert gate_statistic(failed, criterion="wilson", seat_aggregate="mean") > 0.10
    assert {s: v["win_rate"] for s, v in failed["by_seat"].items()} == {"1": 1.0, "2": 0.25}
    assert not json.loads((tmp_path / "bridge/config.json").read_text())["extra"]["promoted"]
