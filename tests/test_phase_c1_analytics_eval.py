"""Regression tests for Phase C1 — Analytics, Telemetry & Evaluation Unification."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from pathlib import Path
from unittest.mock import MagicMock

import matplotlib
import numpy as np
import pytest
import torch
from gymnasium import spaces

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

from reinforcetactics.core.game_state import GameState
from reinforcetactics.experiments import run_summary as rs
from reinforcetactics.experiments.stats import wilson_interval
from reinforcetactics.game.model_bot import ModelBot
from reinforcetactics.rl.callbacks import PeriodicEvalCallback, TrainingMetricsCallback
from reinforcetactics.rl.checkpoint_eval import score_checkpoint
from reinforcetactics.rl.evaluation import (
    ABILITY_STAT_KEYS,
    ALL_COMBAT_STAT_KEYS,
    COUNTER_COMBAT_STAT_KEYS,
    EvalEnvPool,
    FirstActionPolicy,
    evaluate_model,
    evaluate_model_vec,
    merge_eval_results,
)
from reinforcetactics.rl.feudal_rl import FeudalRLAgent
from reinforcetactics.rl.gym_env import StrategyGameEnv
from reinforcetactics.rl.masking import make_maskable_env
from reinforcetactics.rl.observation import GLOBAL_FEATURES_DIM, GRID_CHANNELS, UNIT_CHANNELS
from reinforcetactics.rl.self_play import SelfPlayCallback
from reinforcetactics.rl.viz import (
    load_train_metrics_csv,
    plot_combat_summary,
    plot_curriculum_composition_summary,
    plot_curriculum_metrics,
)
from reinforcetactics.tournament import (
    BotDescriptor,
    GameResult,
    MapConfig,
    TournamentConfig,
    TournamentResults,
    TournamentRunner,
)
from reinforcetactics.utils.file_io import FileIO
from tests.helpers.run_dirs import eval_row, stage, write_run

REPO_ROOT = Path(__file__).resolve().parents[1]
STARTER_MAP = "maps/1v1/starter.csv"
BEGINNER_MAP = "maps/1v1/beginner.csv"


def _load_script_module(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_tiny_maskable_ppo(map_file: str = STARTER_MAP, *, seed: int = 0):
    sb3_contrib = pytest.importorskip("sb3_contrib")
    env = make_maskable_env(
        map_file=map_file,
        opponent="noop",
        action_space_type="flat_discrete",
        max_flat_actions=64,
        max_steps=60,
        max_turns=12,
        seed=seed,
    )
    model = sb3_contrib.MaskablePPO(
        "MultiInputPolicy",
        env,
        n_steps=8,
        batch_size=8,
        n_epochs=1,
        policy_kwargs={"net_arch": [16]},
        seed=seed,
        device="cpu",
    )
    return model, env


# ---------------------------------------------------------------------------
# 1. Environment & evaluation metrics, policy health, vec parity, replays
# ---------------------------------------------------------------------------


class TestGymEnvTacticalTelemetry:
    def test_passive_turns_and_opening_build_order(self):
        env = StrategyGameEnv(
            map_file=BEGINNER_MAP,
            opponent="noop",
            action_space_type="flat_discrete",
            max_flat_actions=64,
            max_turns=10,
            max_steps=50,
            enabled_units=["W", "M", "A"],
        )
        try:
            env.reset(seed=7)
            env.action_masks()
            # First turn: take end_turn immediately while create_unit is legal -> passive turn.
            end_idx = next(i for i, a in enumerate(env._current_actions) if int(a[0]) == 5)
            assert len(env._current_actions) > 1
            _, _, _, _, _ = env.step(end_idx)
            stats = env.episode_stats
            assert stats["agent_turns"] == 1
            assert stats["passive_turns"] == 1
            assert stats["opening_build_order"] == []

            # Second turn: create a unit then end turn -> NOT a passive turn, build recorded.
            env.action_masks()
            create_idx = next(i for i, a in enumerate(env._current_actions) if int(a[0]) == 0)
            _, _, _, _, _ = env.step(create_idx)
            env.action_masks()
            end_idx = next(i for i, a in enumerate(env._current_actions) if int(a[0]) == 5)
            _, _, _, _, _ = env.step(end_idx)
            stats = env.episode_stats
            assert stats["agent_turns"] == 2
            assert stats["passive_turns"] == 1
            assert len(stats["opening_build_order"]) == 1
            for key in ("moves", "heals", "cures", "paralyzes", "hastes", "defence_buffs", "attack_buffs"):
                assert key in stats
            assert "first_capture_turn" in stats
            assert "first_combat_turn" in stats
        finally:
            env.close()


class TestEvaluationPhaseC1:
    def test_enriched_fields_policy_health_and_by_seat_contract(self):
        model, env = _make_tiny_maskable_ppo(STARTER_MAP, seed=0)
        try:
            res = evaluate_model(
                model,
                env,
                n_episodes=2,
                seed=100,
                deterministic=False,
                seats=(1, 2),
                track_breakdown=True,
                track_policy_health=True,
            )
            # Exact 8-key contract on by_seat preserved; tactical breakdown in by_seat_details.
            for seat in ("1", "2"):
                assert set(res["by_seat"][seat]) == {
                    "wins",
                    "losses",
                    "draws",
                    "episodes",
                    "win_rate",
                    "draw_rate",
                    "loss_rate",
                    "avg_reward",
                }
                detail = res["by_seat_details"][seat]
                assert {"avg_length", "avg_turns", "end_reasons", "units_built", "captures_by_type", "combat_stats"} <= set(
                    detail
                )
            for k in ALL_COMBAT_STAT_KEYS:
                assert k in res["combat_stats"]
            for k in COUNTER_COMBAT_STAT_KEYS:
                assert k in res["combat_stats"]
            for k in ABILITY_STAT_KEYS:
                assert k in res["ability_stats"]
            for k in (
                "ep_mean_own_units",
                "ep_mean_gold_banked",
                "ep_seize_available_rate",
                "ep_flat_truncated_rate",
                "passive_turn_rate",
                "agent_turns",
                "passive_turns",
                "episodes_with_capture",
                "episodes_with_combat",
                "opening_build_orders",
            ):
                assert k in res

            ph = res["policy_health"]
            assert 0.0 <= ph["mean_norm_entropy"] <= 1.0 + 1e-6
            assert 0.0 < ph["mean_top1_prob"] <= 1.0 + 1e-6
            assert 0.0 <= ph["mean_top1_margin"] <= 1.0 + 1e-6
            assert 0.0 <= ph["greedy_disagreement_rate"] <= 1.0
            assert ph["value_mae"] >= 0.0
            assert math.isfinite(ph["value_bias"])
            assert math.isfinite(ph["mean_value_pred"])
            assert math.isfinite(ph["mean_initial_value_pred"])

            res_no_ph = evaluate_model(model, env, n_episodes=1, seed=100, deterministic=True, track_policy_health=False)
            assert "policy_health" not in res_no_ph
        finally:
            env.close()

    def test_serial_and_vec_stochastic_parity_across_pool_sizes(self):
        model, env = _make_tiny_maskable_ppo(STARTER_MAP, seed=1)
        env_kwargs = {
            "map_file": STARTER_MAP,
            "opponent": "noop",
            "action_space_type": "flat_discrete",
            "max_flat_actions": 64,
            "max_steps": 60,
            "max_turns": 12,
        }
        try:
            serial = evaluate_model(
                model,
                env,
                n_episodes=3,
                seed=500,
                deterministic=False,
                seats=(1, 2),
                track_breakdown=True,
                track_policy_health=True,
            )
            from contextlib import closing
            from functools import partial

            for n_envs in (1, 2, 3):
                fns = [partial(make_maskable_env, **env_kwargs) for _ in range(n_envs)]
                with closing(EvalEnvPool(fns, use_subprocess=False)) as pool:
                    vec = evaluate_model_vec(
                        model,
                        pool,
                        n_episodes=3,
                        seed=500,
                        deterministic=False,
                        seats=(1, 2),
                        track_breakdown=True,
                        track_policy_health=True,
                    )
                assert vec["outcomes"] == serial["outcomes"]
                assert vec["lengths"] == serial["lengths"]
                assert vec["turns"] == serial["turns"]
                assert vec["rewards"] == pytest.approx(serial["rewards"])
                assert vec["combat_stats"] == serial["combat_stats"]
                assert vec["ability_stats"] == serial["ability_stats"]
                assert vec["by_seat_details"] == serial["by_seat_details"]
                for k, v in serial["policy_health"].items():
                    assert vec["policy_health"][k] == pytest.approx(v, abs=1e-5), k
        finally:
            env.close()

    def test_bounded_replay_capture_serial_and_vec_subprocess(self, tmp_path):
        from contextlib import closing
        from functools import partial

        model, env = _make_tiny_maskable_ppo(STARTER_MAP, seed=2)
        env_kwargs = {
            "map_file": STARTER_MAP,
            "opponent": "noop",
            "action_space_type": "flat_discrete",
            "max_flat_actions": 64,
            "max_steps": 15,
            "max_turns": 3,
        }
        all_reasons = ("hq_capture", "elimination", "max_turns_draw", "max_steps_truncate", "resign")
        try:
            serial_dir = tmp_path / "serial_replays"
            res_s = evaluate_model(
                model,
                env,
                n_episodes=4,
                seed=700,
                deterministic=True,
                replay_dir=serial_dir,
                replay_end_reasons=all_reasons,
                max_replays=2,
            )
            assert len(res_s["replays"]) == 2
            for p in res_s["replays"]:
                payload = json.loads(Path(p).read_text(encoding="utf-8"))
                assert "actions" in payload and "game_info" in payload

            vec_dir = tmp_path / "vec_replays"
            fns = [partial(make_maskable_env, **env_kwargs) for _ in range(2)]
            with closing(EvalEnvPool(fns, use_subprocess=True)) as pool:
                res_v = evaluate_model_vec(
                    model,
                    pool,
                    n_episodes=4,
                    seed=700,
                    deterministic=True,
                    replay_dir=vec_dir,
                    replay_end_reasons=all_reasons,
                    max_replays=2,
                )
            assert len(res_v["replays"]) == 2
            for p in res_v["replays"]:
                payload = json.loads(Path(p).read_text(encoding="utf-8"))
                assert "actions" in payload and "game_info" in payload
        finally:
            env.close()

    def test_merge_eval_results_exact_parity_across_new_fields(self):
        model, env = _make_tiny_maskable_ppo(STARTER_MAP, seed=3)
        try:
            part_a = evaluate_model(
                model,
                env,
                n_episodes=2,
                seed=200,
                deterministic=False,
                seats=(1, 2),
                track_breakdown=True,
                track_policy_health=True,
            )
            part_b = evaluate_model(
                model,
                env,
                n_episodes=2,
                seed=202,
                deterministic=False,
                seats=(1, 2),
                track_breakdown=True,
                track_policy_health=True,
            )
            combined = evaluate_model(
                model,
                env,
                n_episodes=4,
                seed=200,
                deterministic=False,
                seats=(1, 2),
                track_breakdown=True,
                track_policy_health=True,
            )
            merged = merge_eval_results(part_a, part_b)
            assert merged["combat_stats"] == combined["combat_stats"]
            assert merged["ability_stats"] == combined["ability_stats"]
            assert merged["agent_turns"] == combined["agent_turns"]
            assert merged["passive_turns"] == combined["passive_turns"]
            assert merged["passive_turn_rate"] == pytest.approx(combined["passive_turn_rate"])
            assert merged["ep_mean_own_units"] == pytest.approx(combined["ep_mean_own_units"])
            assert merged["ep_mean_gold_banked"] == pytest.approx(combined["ep_mean_gold_banked"])
            assert merged["ep_seize_available_rate"] == pytest.approx(combined["ep_seize_available_rate"])
            assert merged["ep_flat_truncated_rate"] == pytest.approx(combined["ep_flat_truncated_rate"])
            assert merged["episodes_with_capture"] == combined["episodes_with_capture"]
            assert merged["episodes_with_combat"] == combined["episodes_with_combat"]
            for seat in ("1", "2"):
                assert merged["by_seat_details"][seat]["combat_stats"] == combined["by_seat_details"][seat]["combat_stats"]
                assert merged["by_seat_details"][seat]["avg_length"] == pytest.approx(
                    combined["by_seat_details"][seat]["avg_length"]
                )
            for k in (
                "mean_norm_entropy",
                "mean_top1_prob",
                "mean_top1_margin",
                "greedy_disagreement_rate",
                "greedy_first_action_rate",
                "mean_value_pred",
                "mean_initial_value_pred",
                "value_mae",
                "value_bias",
            ):
                assert merged["policy_health"][k] == pytest.approx(combined["policy_health"][k], abs=1e-5), k
            # The merge mirrors the aggregate key for key: a field added to one and not the other shows here.
            assert set(merged) == set(combined)
            assert set(merged["policy_health"]) == set(combined["policy_health"])
            assert merged["policy_health"]["value_target"] == combined["policy_health"]["value_target"] == "discounted"
            for k in ("wins", "losses", "draws", "episodes", "win_rate", "by_seat", "end_reasons", "outcome_reasons"):
                if k == "by_seat":
                    for seat in ("1", "2"):
                        for count in ("wins", "losses", "draws", "episodes", "win_rate"):
                            assert merged[k][seat][count] == combined[k][seat][count]
                else:
                    assert merged[k] == combined[k], k
        finally:
            env.close()

    def test_merged_value_target_names_what_the_blocks_compared(self):
        def block(target, n):
            health = {"value_target": target, "n_episodes_with_value": n, "n_steps": 4, "value_mae": 1.0, "value_bias": 0.5}
            return {"episodes": 2, "wins": 1, "losses": 1, "draws": 0, "lengths": [2, 2], "policy_health": health}

        def merged_target(first, second):
            return merge_eval_results(first, second)["policy_health"]["value_target"]

        assert merged_target(block("discounted", 2), block("discounted", 2)) == "discounted"
        assert merged_target(block("discounted", 2), block("undiscounted", 2)) == "mixed"
        # A block with no value estimates has no say.
        assert merged_target(block("discounted", 2), block(None, 0)) == "discounted"
        assert merged_target(block(None, 0), block(None, 0)) is None

    def test_a_greedy_policy_stuck_on_the_first_action_is_measured_and_plays_the_baselines_games(self):
        """A state-independent head that prefers index 0 is FirstActionPolicy; one that prefers the last entry is not."""
        model, env = _make_tiny_maskable_ppo(STARTER_MAP, seed=5)
        n_actions = env.action_space.n
        kwargs = {"n_episodes": 2, "seed": 40, "seats": (1, 2)}

        def constant_head(slope: float) -> None:
            with torch.no_grad():
                model.policy.action_net.weight.zero_()
                model.policy.action_net.bias.copy_(slope * torch.arange(n_actions, dtype=torch.float32))

        try:
            constant_head(-0.01)
            stuck = evaluate_model(model, env, **kwargs, track_policy_health=True)
            assert stuck["policy_health"]["greedy_first_action_rate"] == 1.0
            baseline = evaluate_model(FirstActionPolicy(), env, **kwargs)
            pooled = evaluate_model_vec(FirstActionPolicy(), EvalEnvPool.from_envs([env]), **kwargs)
            for key in ("outcomes", "lengths", "turns", "rewards", "by_seat"):
                assert stuck[key] == baseline[key] == pooled[key], key
            assert sum(baseline["invalid_actions"]) == 0

            # It is the policy's argmax that counts, also when the eval samples its actions.
            sampled = evaluate_model(model, env, **kwargs, deterministic=False, track_policy_health=True)
            assert sampled["policy_health"]["greedy_disagreement_rate"] > 0.5
            assert sampled["policy_health"]["greedy_first_action_rate"] == 1.0

            constant_head(0.01)
            last = evaluate_model(model, env, **kwargs, track_policy_health=True)
            assert last["policy_health"]["greedy_first_action_rate"] == 0.0
        finally:
            env.close()

    def test_the_first_action_rate_is_not_measured_for_multi_discrete(self):
        sb3_contrib = pytest.importorskip("sb3_contrib")
        env = make_maskable_env(
            map_file=STARTER_MAP, opponent="noop", action_space_type="multi_discrete", max_steps=10, max_turns=4
        )
        model = sb3_contrib.MaskablePPO(
            "MultiInputPolicy", env, n_steps=8, batch_size=8, policy_kwargs={"net_arch": [16]}, seed=0, device="cpu"
        )
        try:
            block = evaluate_model(model, env, n_episodes=1, seed=1, track_policy_health=True)
        finally:
            env.close()
        assert block["policy_health"]["n_decision_steps_multi"] > 0
        assert block["policy_health"]["greedy_first_action_rate"] is None
        assert merge_eval_results(block, block)["policy_health"]["greedy_first_action_rate"] is None

    def test_merged_first_action_rate_weights_blocks_by_their_decisions(self):
        def block(rate, n):
            health = {"greedy_first_action_rate": rate, "n_decision_steps_multi": n, "n_steps": n}
            return {"episodes": 2, "wins": 1, "losses": 1, "draws": 0, "lengths": [2, 2], "policy_health": health}

        def merged_rate(first, second):
            return merge_eval_results(first, second)["policy_health"]["greedy_first_action_rate"]

        assert merged_rate(block(1.0, 30), block(0.0, 10)) == pytest.approx(0.75)
        # A block without a decision to make has no say.
        assert merged_rate(block(None, 0), block(0.5, 10)) == pytest.approx(0.5)
        assert merged_rate(block(None, 0), block(None, 0)) is None

    def test_first_action_policy_picks_the_lowest_legal_index(self):
        policy = FirstActionPolicy()
        assert policy.predict(None, action_masks=np.array([False, True, True])) == (1, None)
        actions, _state = policy.predict(None, action_masks=np.array([[True, True, False], [False, False, True]]))
        assert actions.tolist() == [0, 2]
        with pytest.raises(ValueError, match="action masks"):
            policy.predict(None)


# ---------------------------------------------------------------------------
# 2. Observability sinks (callbacks, self_play, checkpoint_eval, eval_agent, viz)
# ---------------------------------------------------------------------------


class TestObservabilitySinks:
    def test_training_metrics_attempt_truncate_and_ent_coef_tb(self, tmp_path):
        csv_path = tmp_path / "train_metrics.csv"
        cb = TrainingMetricsCallback(csv_path=csv_path)
        recorded: dict[str, float] = {}
        mock_logger = MagicMock()
        mock_logger.name_to_value = {"train/approx_kl": 0.01, "train/explained_variance": 0.6}
        mock_logger.record.side_effect = lambda k, v: recorded.__setitem__(k, v)
        mock_model = MagicMock()
        mock_model.logger = mock_logger
        mock_model.ent_coef = 0.025
        mock_model.ep_info_buffer = [{"r": 10.0, "l": 50}]
        cb.model = mock_model

        cb.context = "stage_a"
        cb.attempt = 1
        for ts in (1000, 2000, 3000):
            cb.num_timesteps = ts
            cb._on_rollout_end()
            cb._on_rollout_start()
        cb._on_training_end()

        assert recorded.get("train/ent_coef") == pytest.approx(0.025)
        rows = load_train_metrics_csv(csv_path)
        assert [r["timesteps"] for r in rows] == [1000, 2000, 3000]
        assert all(r["attempt"] == 1 for r in rows)

        # Resume rollback: truncate_after drops timesteps > 2000 atomically.
        cb.truncate_after(2000)
        rows_after = load_train_metrics_csv(csv_path)
        assert [r["timesteps"] for r in rows_after] == [1000, 2000]
        assert [r["timesteps"] for r in cb.records] == [1000, 2000]

    def test_periodic_eval_callback_logs_rich_tb_scalars(self, capsys):
        env = StrategyGameEnv(map_file=STARTER_MAP, opponent="noop", action_space_type="flat_discrete", max_flat_actions=64)
        try:
            cb = PeriodicEvalCallback(eval_env=env, eval_freq=100, n_eval_episodes=2, verbose=1)
            recorded: dict[str, float] = {}
            mock_logger = MagicMock()
            mock_logger.record.side_effect = lambda k, v: recorded.__setitem__(k, v)
            cb.model = MagicMock()
            cb.model.logger = mock_logger
            cb.num_timesteps = 500
            sample = {
                "timesteps": 500,
                "episodes": 4,
                "wins": 3,
                "losses": 0,
                "draws": 1,
                "win_rate": 0.75,
                "gate_win_rate": 0.75,
                "gate_value": 0.68,
                "gate_passed": True,
                "eval_seconds": 1.25,
                "avg_reward": 20.0,
                "std_reward": 5.0,
                "avg_length": 40.0,
                "avg_turns": 10.0,
                "passive_turn_rate": 0.1,
                "end_reasons": {"hq_capture": 3, "max_turns_draw": 1},
                "units_built": {"W": 8, "M": 4},
                "captures_by_type": {"tower": 4, "building": 2, "hq": 3},
                "combat_stats": {
                    "kills": 6,
                    "units_lost": 2,
                    "damage_dealt": 80,
                    "damage_taken": 30,
                    "counter_kills": 1,
                    "own_heal_gold": 20,
                    "own_heal_hp": 10,
                    "opp_heal_gold": 10,
                    "opp_heal_hp": 5,
                },
                "invalid_actions": [0, 1, 1, 0],
                "reward_components": {"action": 12.0, "shaping_delta": 4.0, "invalid_penalty": -1.0, "terminal": 65.0},
                "policy_health": {
                    "mean_norm_entropy": 0.42,
                    "mean_top1_prob": 0.7,
                    "mean_top1_margin": 0.5,
                    "greedy_disagreement_rate": 0.2,
                    "greedy_first_action_rate": 0.97,
                    "value_mae": 3.5,
                    "value_bias": -0.5,
                },
            }
            cb._log(sample)
            for key in (
                "eval/gate_value",
                "eval/gate_passed",
                "eval/eval_seconds",
                "eval/passive_turn_rate",
                "eval/end_reason_hq_capture",
                "eval/units_built_W_per_ep",
                "eval/captures_hq_per_ep",
                "eval/kills_per_ep",
                "eval/units_lost_per_ep",
                "eval/counter_kills_per_ep",
                "eval/invalid_actions_per_ep",
                "eval/reward_comp_terminal_per_ep",
                "eval/policy_mean_norm_entropy",
                "eval/policy_value_mae",
            ):
                assert key in recorded, f"missing TB key {key}"
            assert recorded["eval/kills_per_ep"] == pytest.approx(1.5)
            assert recorded["eval/invalid_actions_per_ep"] == pytest.approx(0.5)
            assert recorded["eval/policy_greedy_first_action_rate"] == pytest.approx(0.97)
            assert "greedy_first_action=97%" in capsys.readouterr().out
        finally:
            env.close()

    def test_self_play_callback_windowed_and_pool_opponent_wr_scalars(self):
        pool_mock = MagicMock()
        pool_mock.size = 2
        pool_mock.win_rates_by_timestep.return_value = {1000: 0.6, 2000: 0.8}
        env_mock = MagicMock()
        env_mock.get_self_play_stats.return_value = {"agent_wins": 3, "total_games": 4}
        cb = SelfPlayCallback(envs=[env_mock], opponent_pool=pool_mock, verbose=0)
        recorded: dict[str, float] = {}
        mock_logger = MagicMock()
        mock_logger.record.side_effect = lambda k, v: recorded.__setitem__(k, v)
        cb.model = MagicMock()
        cb.model.logger = mock_logger
        cb.pool_additions = 3
        cb._log_stats()
        assert recorded["self_play/window_win_rate"] == pytest.approx(0.75)
        assert recorded["self_play/window_games"] == 4
        assert recorded["self_play/pool_additions"] == 3
        assert recorded["self_play/pool_mean_opponent_wr"] == pytest.approx(0.7)
        assert recorded["self_play/pool_min_opponent_wr"] == pytest.approx(0.6)
        assert recorded["self_play/pool_max_opponent_wr"] == pytest.approx(0.8)

        # Next window only counts newly finished games (0 wins in 2 new games -> 0.0).
        env_mock.get_self_play_stats.return_value = {"agent_wins": 3, "total_games": 6}
        cb._log_stats()
        assert recorded["self_play/window_win_rate"] == pytest.approx(0.0)
        assert recorded["self_play/window_games"] == 2

    def test_score_checkpoint_retains_tactical_and_policy_health_fields(self):
        model, env = _make_tiny_maskable_ppo(STARTER_MAP, seed=4)
        try:
            scored = score_checkpoint(model, env, n_episodes=2, seed=900, deterministic=False)
            assert {"avg_length", "std_length", "avg_turns", "std_turns"} <= set(scored["pooled"])
            for key in (
                "by_seat_details",
                "units_built",
                "combat_stats",
                "ability_stats",
                "action_counts",
                "reward_components",
                "seize_available_rate",
                "passive_turn_rate",
                "ep_mean_own_units",
                "ep_mean_gold_banked",
                "policy_health",
            ):
                assert key in scored, f"missing key {key}"
        finally:
            env.close()

    def test_eval_agent_natural_numeric_checkpoint_sort(self):
        mod = _load_script_module("eval_agent_under_test", "scripts/eval_agent.py")
        paths = [Path("ckpt_100000.zip"), Path("ckpt_50000.zip"), Path("ckpt_5000.zip"), Path("ckpt_200000.zip")]
        ordered = [p.name for p in sorted(paths, key=mod._checkpoint_sort_key)]
        assert ordered == ["ckpt_5000.zip", "ckpt_50000.zip", "ckpt_100000.zip", "ckpt_200000.zip"]

    def test_viz_combat_shading_carry_in_dedup_and_composition_rates(self):
        rows_stage1 = [
            {
                "timesteps": 100,
                "episodes": 10,
                "win_rate": 0.5,
                "avg_length": 40.0,
                "avg_turns": 10.0,
                "end_reasons": {"hq_capture": 5, "max_turns_draw": 5},
                "reward_components": {"action": 10.0, "shaping_delta": 2.0, "invalid_penalty": 0.0, "terminal": 25.0},
                "action_counts": {"create_unit": 20, "move": 40, "end_turn": 100},
                "units_built": {"W": 15, "M": 5},
                "captures_by_type": {"tower": 5, "building": 5, "hq": 5},
                "combat_stats": {
                    "captures": 15,
                    "kills": 10,
                    "damage_dealt": 120,
                    "damage_taken": 60,
                    "attacks": 20,
                    "seize_attempts": 15,
                },
                "best_eligible": True,
            },
            {
                "timesteps": 200,
                "episodes": 10,
                "win_rate": 0.8,
                "avg_length": 35.0,
                "avg_turns": 9.0,
                "end_reasons": {"hq_capture": 8, "max_turns_draw": 2},
                "reward_components": {"action": 15.0, "shaping_delta": 3.0, "invalid_penalty": 0.0, "terminal": 40.0},
                "action_counts": {"create_unit": 25, "move": 50, "end_turn": 90},
                "units_built": {"W": 20, "M": 5},
                "captures_by_type": {"tower": 8, "building": 4, "hq": 8},
                "combat_stats": {
                    "captures": 20,
                    "kills": 15,
                    "damage_dealt": 80,
                    "damage_taken": 140,
                    "attacks": 25,
                    "seize_attempts": 20,
                },
                "best_eligible": True,
            },
        ]
        # Stage 2 begins with a carry-in eval at timesteps=200 (best_eligible=False).
        rows_stage2 = [
            {**rows_stage1[-1], "timesteps": 200, "win_rate": 0.3, "best_eligible": False},
            {**rows_stage1[-1], "timesteps": 300, "win_rate": 0.9, "best_eligible": True},
        ]
        history = [{"stage": "s1", "results": rows_stage1}, {"stage": "s2", "results": rows_stage2}]
        fig_c = plot_combat_summary(rows_stage1)
        try:
            dmg_ax = fig_c.axes[1]
            polys = [c for c in dmg_ax.collections if isinstance(c, PolyCollection)]
            assert len(polys) >= 2  # both positive and negative net-damage fills shaded
        finally:
            plt.close(fig_c)

        figs = plot_curriculum_metrics(history)
        try:
            # Carry-in row at t=200 dropped so plotted x-axis has 3 unique timesteps (100, 200, 300).
            len_ax = figs["episode_length"].axes[0]
            x_data = len_ax.lines[0].get_xdata()
            assert list(x_data) == [100, 200, 300]
        finally:
            for f in figs.values():
                if f is not None:
                    plt.close(f)

        fig_comp = plot_curriculum_composition_summary(history)
        try:
            texts = [t.get_text() for ax in fig_comp.axes for t in ax.texts]
            assert any("/ep" in t for t in texts)
        finally:
            plt.close(fig_comp)


# ---------------------------------------------------------------------------
# 3. run_summary.py ingestion, paired-seat CI, tactical & held-out reports
# ---------------------------------------------------------------------------


class TestRunSummaryPhaseC1:
    def test_train_metrics_tactical_paired_ci_and_held_out_evals(self, tmp_path):
        row = eval_row(200, 14, 2, 4, other=(16, 2, 2))
        row["pair_seat_seeds"] = True
        row["by_seat"] = {
            "1": {"wins": 8, "draws": 1, "losses": 1, "episodes": 10, "win_rate": 0.8},
            "2": {"wins": 6, "draws": 1, "losses": 3, "episodes": 10, "win_rate": 0.6},
        }
        row["units_built"] = {"W": 30, "M": 10}
        row["combat_stats"] = {"kills": 20, "units_lost": 10, "damage_dealt": 200, "damage_taken": 100, "counter_kills": 4}
        row["seize_available_rate"] = 0.25
        row["passive_turn_rate"] = 0.05
        row["ep_mean_own_units"] = 3.5
        row["ep_mean_gold_banked"] = 120.0
        row["confirmation"] = {"passed": True, "statistic": 0.68, "episodes": 40, "win_rate": 0.75}
        row["policy_health"] = {
            "mean_norm_entropy": 0.35,
            "greedy_disagreement_rate": 0.15,
            "value_mae": 4.2,
            "value_bias": -0.8,
        }
        run_dir = write_run(tmp_path, "20261211_120000_c1_s42", [stage("A", [row], promoted=True, start=0, end=200)], seed=42)

        # Write train_metrics.csv
        with (run_dir / "train_metrics.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "timesteps",
                    "stage",
                    "attempt",
                    "train/approx_kl",
                    "train/explained_variance",
                    "train/ent_coef",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "timesteps": 100,
                    "stage": "A",
                    "attempt": 0,
                    "train/approx_kl": 0.01,
                    "train/explained_variance": 0.5,
                    "train/ent_coef": 0.03,
                }
            )
            writer.writerow(
                {
                    "timesteps": 200,
                    "stage": "A",
                    "attempt": 0,
                    "train/approx_kl": 0.03,
                    "train/explained_variance": 0.8,
                    "train/ent_coef": 0.02,
                }
            )

        # Write held-out checkpoint_eval report
        (run_dir / "evals").mkdir()
        (run_dir / "evals" / "checkpoint_eval_A.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "checkpoint": str(run_dir / "A" / "best_model.zip"),
                    "checkpoint_sha256": "deadbeef",
                    "checkpoint_timesteps": 200,
                    "through_stage": "A",
                    "episodes_per_seat": 30,
                    "seed": 100000,
                    "stages": [
                        {
                            "stage": "A",
                            "scores": {
                                "stochastic": {"pooled": {"win_rate": 0.65, "win_rate_ci95": [0.5, 0.78]}},
                                "greedy": {"pooled": {"win_rate": 0.75, "win_rate_ci95": [0.6, 0.86]}},
                            },
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        rec = rs.read_run_dir(run_dir)
        summary = rs.build_summary([rec])
        run_m = summary["runs"][0]
        st_m = run_m["stages"][0]

        # Paired-seat Bonferroni Wilson CI
        assert st_m["stoch_ci_method"] == "paired_seat_bonferroni_wilson"
        lo1, hi1 = wilson_interval(8, 10, 0.975)
        lo2, hi2 = wilson_interval(6, 10, 0.975)
        assert st_m["stoch_wr_lo"] == pytest.approx(0.5 * (lo1 + lo2))
        assert st_m["stoch_wr_hi"] == pytest.approx(0.5 * (hi1 + hi2))

        # Tactical, confirmation, policy_health, and train_metrics fields
        assert st_m["units_built_per_ep"] == pytest.approx(2.0)
        assert st_m["warrior_share"] == pytest.approx(0.75)
        assert st_m["kills_per_ep"] == pytest.approx(1.0)
        assert st_m["units_lost_per_ep"] == pytest.approx(0.5)
        assert st_m["counter_kills_per_ep"] == pytest.approx(0.2)
        assert st_m["passive_turn_rate"] == pytest.approx(0.05)
        assert st_m["confirmation"]["passed"] is True
        assert st_m["policy_norm_entropy"] == pytest.approx(0.35)
        assert st_m["train_approx_kl_mean"] == pytest.approx(0.02)
        assert st_m["train_approx_kl_max"] == pytest.approx(0.03)
        assert st_m["train_explained_variance_last"] == pytest.approx(0.8)
        assert st_m["train_ent_coef_last"] == pytest.approx(0.02)

        # Held-out checkpoint eval matched against at-gate WR
        assert len(run_m["held_out_evals"]) == 1
        ho_stage = run_m["held_out_evals"][0]["stages"][0]
        assert ho_stage["delta_vs_gate_stoch"] == pytest.approx(0.65 - 0.70)
        assert ho_stage["delta_vs_gate_greedy"] == pytest.approx(0.75 - 0.80)

        # Optional sections appear in report.md
        report = rs.render_report(summary)
        assert "Tactical, policy health, and PPO optimization diagnostics:" in report
        assert "Held-out checkpoint evaluations" in report

        # With pair_seat_seeds=False, falls back to standard Wilson
        row["pair_seat_seeds"] = False
        run_dir_unpaired = write_run(
            tmp_path, "20261211_120000_c1u_s43", [stage("A", [row], promoted=True, start=0, end=200)], seed=43
        )
        st_u = rs.run_metrics(rs.read_run_dir(run_dir_unpaired))["stages"][0]
        assert st_u["stoch_ci_method"] == "wilson"
        assert (st_u["stoch_wr_lo"], st_u["stoch_wr_hi"]) == pytest.approx(wilson_interval(14, 20, 0.95))


# ---------------------------------------------------------------------------
# 4. ModelBot parity, bot_ladder upgrades, TournamentResults analytics
# ---------------------------------------------------------------------------


class TestModelBotPhaseC1:
    def test_feudal_single_load_preserves_seat_and_env_settings(self, tmp_path, monkeypatch):
        env = StrategyGameEnv(
            map_file=BEGINNER_MAP,
            opponent="noop",
            max_steps=20,
            max_turns=5,
            enabled_units=["W", "M"],
        )
        env.reset(seed=0)
        agent = FeudalRLAgent(
            observation_space=env.observation_space,
            grid_width=env.grid_width,
            grid_height=env.grid_height,
            agent_player=1,
            device="cpu",
        )
        ckpt_path = tmp_path / "feudal_p1.pt"
        agent.save_checkpoint(str(ckpt_path))
        # Add env settings into hyperparams to verify ModelBot reads them.
        blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        blob["hyperparams"]["max_actions_per_turn"] = 33
        blob["hyperparams"]["gold_scale"] = 450.0
        torch.save(blob, str(ckpt_path))
        env.close()

        load_calls = 0
        orig_load = torch.load

        def counting_load(*args, **kwargs):
            nonlocal load_calls
            load_calls += 1
            return orig_load(*args, **kwargs)

        monkeypatch.setattr(torch, "load", counting_load)

        gs = GameState(FileIO.load_map(BEGINNER_MAP), num_players=2, enabled_units=["W", "M"])
        bot = ModelBot(gs, player=2, model_path=str(ckpt_path), deterministic=False)
        assert load_calls == 1, "Feudal checkpoint should only be torch.load'd once"
        assert bot.feudal_agent is not None
        assert bot.feudal_agent.agent_player == 2, "agent_player must stay pinned to bot_player=2"
        assert bot._max_actions_per_turn == 33
        assert bot._observation_scales["gold_scale"] == pytest.approx(450.0)
        assert bot.deterministic is False

    def test_take_turn_ownership_guard_invalid_retry_and_error_counter(self):
        map_data = np.array([["p"] * 6 for _ in range(6)], dtype=object)
        map_data[0][0] = "h_1"
        map_data[1][1] = "b_1"
        map_data[5][5] = "h_2"
        map_data[4][4] = "b_2"
        gs = GameState(map_data, num_players=2)

        # Out-of-turn guard: player 2 bot must be a no-op on player 1's turn.
        bot_p2 = ModelBot(gs, player=2)
        bot_p2.take_turn()
        assert gs.current_player == 1

        # Stochastic retry recovers after an invalid action instead of aborting on 1st invalid.
        gs.player_gold[1] = 1000
        obs_space = spaces.Dict(
            {
                "grid": spaces.Box(0.0, 1.0, shape=(6, 6, GRID_CHANNELS), dtype=np.float32),
                "units": spaces.Box(0.0, 1.0, shape=(6, 6, UNIT_CHANNELS), dtype=np.float32),
                "global_features": spaces.Box(0.0, 1.0, shape=(GLOBAL_FEATURES_DIM,), dtype=np.float32),
            }
        )

        class _Stub:
            def __init__(self, script):
                self.observation_space = obs_space
                self.action_space = spaces.MultiDiscrete([10, 8, 6, 6, 6, 6])
                self._script = list(script)
                self.seen_det = []

            def predict(self, obs, deterministic=True):
                self.seen_det.append(deterministic)
                return self._script.pop(0), None

        # 1st action invalid (create unit on plains (2,2)), 2nd valid (create W at (1,1)), 3rd end_turn.
        stub = _Stub(
            [
                np.array([0, 0, 0, 0, 2, 2]),
                np.array([0, 0, 0, 0, 1, 1]),
                np.array([5, 0, 0, 0, 0, 0]),
            ]
        )
        bot_p1 = ModelBot(gs, player=1, deterministic=False, max_invalid_actions_per_turn=3, preloaded_model=stub)
        bot_p1.take_turn()
        assert bot_p1.invalid_actions == 1
        assert bot_p1.turn_errors == 0
        assert stub.seen_det == [False, False, False]
        assert gs.get_unit_at_position(1, 1) is not None
        assert gs.current_player == 2

        # Exception inside predict increments turn_errors and ends turn safely.
        class _BrokenStub(_Stub):
            def predict(self, obs, deterministic=True):
                raise RuntimeError("boom")

        bot_err = ModelBot(gs, player=2, preloaded_model=_BrokenStub([]))
        bot_err.take_turn()
        assert bot_err.turn_errors == 1
        assert gs.current_player == 1


class TestBotLadderPhaseC1:
    def test_full_fisher_se_matches_exact_two_player_covariance(self):
        ladder = _load_script_module("bot_ladder_c1_test", "scripts/eval/bot_ladder.py")
        # 2 equal players, 50 games (25-25), prior=1.0:
        # H_11 = H_22 = 2*1*0.25 + 50*0.25 = 13.0, H_12 = -12.5
        # Centered variance of theta_1 - mean = 1 / (2 * (H_11 - H_12)) = 1 / (2 * 25.5) = 1 / 51.
        elo, se = ladder.bradley_terry(2, {(0, 1): (25.0, 50)}, prior=1.0)
        scale = 400.0 / math.log(10.0)
        expected_se = scale / math.sqrt(51.0)
        old_diag_se = scale / math.sqrt(13.0)
        assert elo == pytest.approx([0.0, 0.0], abs=1e-6)
        assert se[0] == pytest.approx(expected_se, rel=1e-6)
        assert se[1] == pytest.approx(expected_se, rel=1e-6)
        # Diagonal Fisher overstated centered SE by nearly 2x!
        assert old_diag_se / se[0] > 1.9

    def test_wilson_paired_seats_matches_bonferroni_average(self):
        ladder = _load_script_module("bot_ladder_c1_test2", "scripts/eval/bot_ladder.py")
        s1 = ladder.WDL(w=8, d=0, l=2)
        s2 = ladder.WDL(w=4, d=0, l=6)
        lo, hi = ladder.wilson_paired_seats(s1, s2)
        lo1, hi1 = wilson_interval(8, 10, 0.975)
        lo2, hi2 = wilson_interval(4, 10, 0.975)
        assert lo == pytest.approx(0.5 * (lo1 + lo2), abs=1e-4)
        assert hi == pytest.approx(0.5 * (hi1 + hi2), abs=1e-4)
        # Paired-seat Bonferroni interval is wider than naive pooled 20-game Wilson.
        naive_lo, naive_hi = ladder.wilson(12.0, 20)
        assert (hi - lo) > (naive_hi - naive_lo)

    def test_model_bot_opponent_spec_and_cached_ladder_run(self, tmp_path, monkeypatch):
        ladder = _load_script_module("bot_ladder_c1_test3", "scripts/eval/bot_ladder.py")
        model, env = _make_tiny_maskable_ppo(STARTER_MAP, seed=5)
        ckpt = tmp_path / "ppo_starter.zip"
        model.save(str(ckpt))
        env.close()

        spec = ladder.OpponentSpec.parse(f"model:{ckpt},deterministic=false,label=ppo_v1")
        assert spec.name == "model"
        assert spec.label == "ppo_v1"
        assert spec.kwargs == {"path": str(ckpt), "deterministic": False, "label": "ppo_v1"}
        assert ladder.OpponentSpec.parse(f"model:{ckpt}") == ladder.OpponentSpec.parse(f"model:{ckpt},deterministic=true")

        # Verify checkpoint is loaded only once across multiple games via _load_model_artifact cache.
        ladder._load_model_artifact.cache_clear()
        load_count = 0
        from reinforcetactics.rl import saved_policy

        orig_loader = saved_policy.load_saved_policy

        def counting_loader(*args, **kwargs):
            nonlocal load_count
            load_count += 1
            return orig_loader(*args, **kwargs)

        monkeypatch.setattr(saved_policy, "load_saved_policy", counting_loader)

        boards = ladder.boards_for([(STARTER_MAP, 6)])
        res = ladder.run_ladder(boards, [spec, ladder.OpponentSpec.parse("noop")], n_seeds=2, workers=1)
        assert not res.errors
        assert load_count == 1
        assert len(res.boards[0].pairings) == 1
        pairing = next(iter(res.boards[0].pairings.values()))
        assert pairing.total.n == 4


class TestTournamentResultsPhaseC1:
    def test_end_reasons_seats_wilson_ci_and_order_invariant_bradley_terry(self, tmp_path):
        games = [
            GameResult(1, "Alpha", "Beta", 1, "Alpha", 18, "m1.csv", end_reason="hq_capture"),
            GameResult(2, "Beta", "Alpha", 2, "Alpha", 22, "m1.csv", end_reason="elimination"),
            GameResult(3, "Alpha", "Gamma", 1, "Alpha", 15, "m2.csv", end_reason="hq_capture"),
            GameResult(4, "Gamma", "Beta", 0, "Draw", 30, "m2.csv", end_reason="max_turns_draw"),
            GameResult(5, "Beta", "Gamma", 1, "Beta", 20, "m2.csv", end_reason="elimination"),
        ]
        res_fwd = TournamentResults()
        for g in games:
            res_fwd.add_game_result(g)

        res_rev = TournamentResults()
        for g in reversed(games):
            res_rev.add_game_result(g)

        d_fwd = res_fwd.to_dict()
        d_rev = res_rev.to_dict()

        # Order-invariant Bradley-Terry overall & per-map ratings must match identically!
        assert d_fwd["bradley_terry"]["overall"] == d_rev["bradley_terry"]["overall"]
        assert d_fwd["bradley_terry"]["by_map"]["m1.csv"] == d_rev["bradley_terry"]["by_map"]["m1.csv"]
        assert d_fwd["bradley_terry"]["by_map"]["m2.csv"] == d_rev["bradley_terry"]["by_map"]["m2.csv"]
        assert d_fwd["bradley_terry"]["overall"]["Alpha"]["elo"] > d_fwd["bradley_terry"]["overall"]["Beta"]["elo"]
        assert d_fwd["bradley_terry"]["overall"]["Beta"]["elo"] > d_fwd["bradley_terry"]["overall"]["Gamma"]["elo"]

        # End reasons & seat summary
        assert d_fwd["end_reasons"] == {"hq_capture": 2, "elimination": 2, "max_turns_draw": 1}
        assert d_fwd["end_reasons_by_map"]["m1.csv"] == {"hq_capture": 1, "elimination": 1}
        assert d_fwd["seat_summary"]["p1_wins"] == 3
        assert d_fwd["seat_summary"]["p2_wins"] == 1
        assert d_fwd["seat_summary"]["draws"] == 1

        # Per-bot Wilson CI and seat stats
        alpha = next(s for s in res_fwd.get_standings() if s.bot_name == "Alpha")
        assert alpha.p1_stats == {"wins": 2, "losses": 0, "draws": 0}
        assert alpha.p2_stats == {"wins": 1, "losses": 0, "draws": 0}
        assert alpha.win_rate_ci95 == pytest.approx(wilson_interval(3, 3, 0.95))
        assert alpha.bradley_terry_elo == d_fwd["bradley_terry"]["overall"]["Alpha"]["elo"]

        # End-to-end TournamentRunner populates end_reason on GameResult
        cfg = TournamentConfig(
            maps=[MapConfig(path=STARTER_MAP, max_turns=10)],
            output_dir=str(tmp_path / "tourney_out"),
            games_per_side=1,
            save_replays=False,
            rng_seed=42,
        )
        runner = TournamentRunner(cfg)
        t_res = runner.run([BotDescriptor.simple_bot("Simple"), BotDescriptor.medium_bot("Medium")])
        assert len(t_res.game_results) == 2
        assert all(g.end_reason in {"hq_capture", "elimination", "max_turns_draw"} for g in t_res.game_results)
        assert sum(t_res.end_reasons.values()) == 2
