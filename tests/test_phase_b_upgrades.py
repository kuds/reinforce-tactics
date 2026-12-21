"""Regression and feature tests for RL Pipeline Phase B upgrades.

Covers all four Phase B pillars:
1. Progressive screening evaluation (Wilson UCB early-stop + exact merge).
2. Turn-level discounting (TurnDiscountedMaskablePPO / TurnDiscountedRolloutBuffer),
   per-turn potential shaping (exact Ng et al. invariance), and non-farmable
   ``seize_progress_potential``.
3. Action-conditioned ``SpatialPointerPolicy`` + ``obs["action_descriptors"]``
   (permutation equivariance, ``end_turn`` origin invariance, FOW, separate VF,
   ``ModelBot``, ``EvalEnvPool``, ``SelfPlayEnv``, ``load_saved_policy``).
4. Self-play & Behavior Cloning fixes (numeric pool sort, PFSP + dynamic worker
   win-rate sync, in-place opponent policy reuse, resume PPO overrides,
   guaranteed env cleanup, fixed-seat eval, flat_discrete + SpatialPointerPolicy
   + pad_to_size + dual-seat BC, and ``configs/ppo/bootstrap_phase_b.yaml``).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from reinforcetactics.core.game_state import GameState
from reinforcetactics.core.unit import Unit
from reinforcetactics.game.model_bot import ModelBot
from reinforcetactics.rl import bootstrap
from reinforcetactics.rl.callbacks import PeriodicEvalCallback, PromotionCallback
from reinforcetactics.rl.config import ignored_config_fields, load_config
from reinforcetactics.rl.evaluation import (
    EvalEnvPool,
    evaluate_model,
    evaluate_model_vec,
    merge_eval_results,
    wilson_lower_bound,
    wilson_upper_bound,
    z_for_confidence,
)
from reinforcetactics.rl.gym_env import StrategyGameEnv
from reinforcetactics.rl.imitation import (
    DemonstrationScenario,
    collect_demonstrations,
    collect_demonstrations_multi,
    make_warm_started_model,
)
from reinforcetactics.rl.masking import make_maskable_env, make_maskable_vec_env
from reinforcetactics.rl.pointer_policy import SpatialPointerPolicy
from reinforcetactics.rl.ppo_extensions import TurnDiscountedMaskablePPO, TurnDiscountedRolloutBuffer
from reinforcetactics.rl.saved_policy import evaluate_saved_policy, load_saved_policy
from reinforcetactics.rl.self_play import (
    OpponentPool,
    SelfPlayCallback,
    make_self_play_env,
    make_self_play_vec_env,
    params_checksum,
    policy_snapshot,
)
from reinforcetactics.utils.file_io import FileIO

MaskablePPO = pytest.importorskip("sb3_contrib").MaskablePPO

REPO_ROOT = Path(__file__).resolve().parents[1]
MAP_BEGINNER = "maps/1v1/beginner.csv"
MAP_STARTER = "maps/1v1/starter.csv"
MAP_INTERMEDIATE = "maps/1v1/intermediate.csv"


def _tiny_pointer_kwargs() -> dict[str, Any]:
    return {
        "channels": 16,
        "num_res_blocks": 1,
        "global_hidden_dim": 32,
        "action_hidden_dim": 16,
        "coord_conv": True,
        "net_arch": {"vf": [32]},
    }


def _load_self_play_script():
    path = REPO_ROOT / "scripts" / "train" / "train_self_play.py"
    spec = importlib.util.spec_from_file_location("train_self_play_phase_b_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ==============================================================================
# 1. Progressive Screening Evaluation
# ==============================================================================


class TestProgressiveScreening:
    def test_wilson_upper_bound_symmetry_and_edges(self):
        z = z_for_confidence(0.95)
        for k, n in [(0, 10), (3, 10), (8, 10), (25, 40), (10, 10)]:
            ucb = wilson_upper_bound(k, n, z)
            lcb_comp = wilson_lower_bound(n - k, n, z)
            assert ucb == pytest.approx(1.0 - lcb_comp, abs=1e-9)
        assert wilson_upper_bound(0, 0, z) == 1.0
        assert wilson_upper_bound(10, 10, z) == pytest.approx(1.0)
        assert wilson_upper_bound(7, 10, 0.0) == pytest.approx(0.7)
        assert wilson_upper_bound(12, 20, z) > wilson_upper_bound(60, 100, z) > 0.6

    def test_merge_eval_results_exact_match_with_single_full_eval(self):
        env = make_maskable_env(
            map_file=MAP_BEGINNER,
            opponent="noop",
            max_steps=10,
            action_space_type="flat_discrete",
            max_flat_actions=128,
        )
        try:
            model = MaskablePPO(
                "MultiInputPolicy",
                env,
                n_steps=16,
                batch_size=16,
                n_epochs=1,
                policy_kwargs={"net_arch": [16]},
                seed=0,
                device="cpu",
                verbose=0,
            )
            full = evaluate_model(
                model,
                env,
                n_episodes=3,
                deterministic=True,
                seed=100,
                seats=(1, 2),
                pair_seat_seeds=True,
            )
            part1 = evaluate_model(
                model,
                env,
                n_episodes=1,
                deterministic=True,
                seed=100,
                seats=(1, 2),
                pair_seat_seeds=True,
            )
            # With pair_seat_seeds=True, part1 uses seed 100 in both seats; part2 uses seeds 101, 102 in both seats.
            part2 = evaluate_model(
                model,
                env,
                n_episodes=2,
                deterministic=True,
                seed=101,
                seats=(1, 2),
                pair_seat_seeds=True,
            )
            merged = merge_eval_results(part1, part2)
            assert merged["wins"] == full["wins"]
            assert merged["losses"] == full["losses"]
            assert merged["draws"] == full["draws"]
            assert merged["episodes"] == full["episodes"] == 6
            assert merged["win_rate"] == pytest.approx(full["win_rate"])
            assert merged["avg_reward"] == pytest.approx(full["avg_reward"])
            assert merged["std_reward"] == pytest.approx(full["std_reward"])
            assert merged["avg_turns"] == pytest.approx(full["avg_turns"])
            assert merged["avg_length"] == pytest.approx(full["avg_length"])
            assert sorted(merged["rewards"]) == pytest.approx(sorted(full["rewards"]))
            assert sorted(merged["lengths"]) == sorted(full["lengths"])
            assert merged["end_reasons"] == full["end_reasons"]
            assert merged["by_seat"].keys() == full["by_seat"].keys()
            for seat in full["by_seat"]:
                assert merged["by_seat"][seat]["wins"] == full["by_seat"][seat]["wins"]
                assert merged["by_seat"][seat]["episodes"] == full["by_seat"][seat]["episodes"]
                assert merged["by_seat"][seat]["win_rate"] == pytest.approx(full["by_seat"][seat]["win_rate"])
        finally:
            env.close()

    def test_periodic_eval_screens_out_weak_policy_early(self, monkeypatch, tmp_path):
        cb = PeriodicEvalCallback(
            eval_env=None,
            eval_freq=100,
            n_eval_episodes=40,
            eval_seed_base=1000,
            deterministic=True,
            save_dir=tmp_path,
            screen_episodes=10,
            screen_threshold=0.60,
            screen_confidence=0.99,
            screen_score="win_rate",
        )
        cb.model = Mock()
        cb.model.save.side_effect = lambda p: Path(p).write_text("saved")
        cb.num_timesteps = 100

        calls: list[tuple[int, int]] = []

        def fake_eval(*, n_episodes: int, seed: int, **kwargs):
            calls.append((n_episodes, seed))
            return {
                "wins": 0,
                "losses": n_episodes,
                "draws": 0,
                "episodes": n_episodes,
                "win_rate": 0.0,
                "avg_reward": -10.0,
                "std_reward": 0.0,
                "avg_turns": 5.0,
                "avg_length": 10.0,
                "rewards": [-10.0] * n_episodes,
                "lengths": [10] * n_episodes,
                "end_reasons": {"loss": n_episodes},
                "invalid_actions": [0] * n_episodes,
                "reward_breakdown": {},
                "units_built": {},
                "captures": 0,
                "captures_by_type": {"tower": 0, "building": 0, "hq": 0},
                "kills": 0,
                "attacks": 0,
                "seize_attempts": 0,
                "damage_dealt": 0.0,
                "damage_taken": 0.0,
                "counter_damage_dealt": 0.0,
                "counter_damage_taken": 0.0,
                "counter_kills": 0,
                "units_lost": 0,
                "structures_lost_neutral": 0,
                "structures_lost_owned": 0,
                "seize_available_rate": 0.0,
                "seize_taken_rate": 0.0,
                "flat_truncated_rate": 0.0,
                "max_legal_actions": 10,
                "mean_own_units": 1.0,
                "peak_own_units": 1,
                "mean_gold_banked": 100.0,
                "peak_gold_banked": 100.0,
                "own_heal_hp": 0,
                "own_heal_gold": 0,
                "opp_heal_hp": 0,
                "opp_heal_gold": 0,
            }

        promo = PromotionCallback(cb, threshold=0.0, patience=1, criterion="point")
        promo.num_timesteps = 100
        monkeypatch.setattr(cb, "_evaluate", fake_eval)
        cb._do_eval(block=1)

        assert calls == [(10, 1000)], "Weak policy must stop after screen_episodes without running the rest"
        assert len(cb.results) == 1
        row = cb.results[0]
        assert row["screened_out"] is True
        assert row["episodes"] == 10
        assert row["screen_ucb"] < 0.60
        assert row["gate_passed"] is False

        assert promo._on_step() is True
        assert promo.promoted is False
        assert promo.passes == 0

    def test_periodic_eval_expands_promising_policy_on_disjoint_seeds(self, monkeypatch, tmp_path):
        cb = PeriodicEvalCallback(
            eval_env=None,
            eval_freq=100,
            n_eval_episodes=40,
            eval_seed_base=2000,
            deterministic=True,
            save_dir=tmp_path,
            screen_episodes=10,
            screen_threshold=0.60,
            screen_confidence=0.99,
            screen_score="win_rate",
        )
        cb.model = Mock()
        cb.model.save.side_effect = lambda p: Path(p).write_text("saved")
        cb.num_timesteps = 100

        calls: list[tuple[int, int]] = []
        wins_seq = iter([8, 21])

        def fake_eval(*, n_episodes: int, seed: int, **kwargs):
            calls.append((n_episodes, seed))
            w = next(wins_seq)
            return {
                "wins": w,
                "losses": n_episodes - w,
                "draws": 0,
                "episodes": n_episodes,
                "win_rate": w / n_episodes,
                "avg_reward": 5.0,
                "std_reward": 1.0,
                "avg_turns": 5.0,
                "avg_length": 10.0,
                "rewards": [5.0] * n_episodes,
                "lengths": [10] * n_episodes,
                "end_reasons": {"win": w, "loss": n_episodes - w},
                "invalid_actions": [0] * n_episodes,
                "reward_breakdown": {},
                "units_built": {},
                "captures": 0,
                "captures_by_type": {"tower": 0, "building": 0, "hq": 0},
                "kills": 0,
                "attacks": 0,
                "seize_attempts": 0,
                "damage_dealt": 0.0,
                "damage_taken": 0.0,
                "counter_damage_dealt": 0.0,
                "counter_damage_taken": 0.0,
                "counter_kills": 0,
                "units_lost": 0,
                "structures_lost_neutral": 0,
                "structures_lost_owned": 0,
                "seize_available_rate": 0.0,
                "seize_taken_rate": 0.0,
                "flat_truncated_rate": 0.0,
                "max_legal_actions": 10,
                "mean_own_units": 1.0,
                "peak_own_units": 1,
                "mean_gold_banked": 100.0,
                "peak_gold_banked": 100.0,
                "own_heal_hp": 0,
                "own_heal_gold": 0,
                "opp_heal_hp": 0,
                "opp_heal_gold": 0,
            }

        monkeypatch.setattr(cb, "_evaluate", fake_eval)
        cb._do_eval(block=1)

        assert calls == [(10, 2000), (30, 2010)]
        row = cb.results[0]
        assert row["screened_out"] is False
        assert row["episodes"] == 40
        assert row["wins"] == 29
        assert row["win_rate"] == pytest.approx(29 / 40)


# ==============================================================================
# 2. Turn-Level Discounting & Reward Geometry
# ==============================================================================


class TestTurnDiscountingAndRewardGeometry:
    def test_exact_ng_telescoping_with_per_turn_potential(self):
        gamma = 0.92
        env = StrategyGameEnv(
            map_file=MAP_BEGINNER,
            opponent="noop",
            max_steps=200,
            max_turns=3,
            action_space_type="flat_discrete",
            gamma=gamma,
            per_turn_potential=True,
            reward_config={
                "income_diff": 0.1,
                "structure_control": 2.0,
                "seize_progress_potential": 1.5,
                "seize_progress": 0.0,
            },
        )
        try:
            env.reset(seed=0)
            phi_0 = env._compute_potential()
            # Give player 1 extra gold & units so Phi changes across turns.
            env.game_state.player_gold[1] = 1000
            env._prev_potential = phi_0

            discount = 1.0
            discounted_shaping = 0.0
            intra_turn_steps = 0
            turn_end_steps = 0

            terminated = False
            while not terminated:
                env.action_masks()
                # Take one non-end_turn action if available before ending turn.
                non_end = [i for i, a in enumerate(env._current_actions) if int(a[0]) != 5]
                end_idx = next(i for i, a in enumerate(env._current_actions) if int(a[0]) == 5)
                act = non_end[0] if (non_end and env._actions_this_turn == 0) else end_idx
                _, _, terminated, truncated, info = env.step(act)
                assert not truncated

                delta = info["reward_breakdown"]["shaping_delta"]
                discounted_shaping += discount * delta

                if not terminated and not info["is_turn_end"]:
                    assert delta == 0.0, "Intra-turn shaping delta must be 0 when per_turn_potential=True"
                    intra_turn_steps += 1
                if info["is_turn_end"]:
                    turn_end_steps += 1
                    discount *= gamma

            assert intra_turn_steps > 0
            assert turn_end_steps > 0
            # Exact Ng et al. (1999) invariance: sum_t (prod_{j<t} gamma_j) * F_t == -Phi(s_0)
            assert discounted_shaping == pytest.approx(-phi_0, abs=1e-6)
        finally:
            env.close()

    def test_turn_discounted_rollout_buffer_gae_matches_manual_formula(self):
        from gymnasium import spaces

        obs_space = spaces.Dict({"x": spaces.Box(0.0, 1.0, shape=(2,), dtype=np.float32)})
        act_space = spaces.Discrete(4)
        gamma = 0.9
        lam = 0.8
        buf = TurnDiscountedRolloutBuffer(
            buffer_size=5,
            observation_space=obs_space,
            action_space=act_space,
            device="cpu",
            gamma=gamma,
            gae_lambda=lam,
            n_envs=1,
        )

        rewards = [1.0, 2.0, -0.5, 3.0, 4.0]
        values = [0.5, 1.0, 1.5, 0.8, 1.2]
        episode_starts = [1.0, 0.0, 0.0, 0.0, 0.0]
        turn_ends = [False, False, True, False, True]
        last_val = 2.0
        dones = np.array([False])

        for t in range(5):
            buf.add(
                {"x": np.zeros((1, 2), dtype=np.float32)},
                np.array([0]),
                np.array([rewards[t]], dtype=np.float32),
                np.array([episode_starts[t]], dtype=np.float32),
                torch.tensor([values[t]], dtype=torch.float32),
                torch.tensor([0.0], dtype=torch.float32),
                action_masks=np.ones((1, 4), dtype=bool),
                turn_ends=np.array([turn_ends[t]], dtype=bool),
            )

        buf.compute_returns_and_advantage(last_values=torch.tensor([last_val], dtype=torch.float32), dones=dones)

        # Manual backward GAE with per-step (gamma_t, lam_t) = (gamma, lam) on turn end else (1.0, 1.0)
        expected_adv = np.zeros(5, dtype=np.float32)
        gae = 0.0
        for step in reversed(range(5)):
            if step == 4:
                next_non_terminal = 1.0 - float(dones[0])
                next_val = last_val
            else:
                next_non_terminal = 1.0 - episode_starts[step + 1]
                next_val = values[step + 1]
            step_gamma = gamma if turn_ends[step] else 1.0
            step_lam = lam if turn_ends[step] else 1.0
            delta = rewards[step] + step_gamma * next_val * next_non_terminal - values[step]
            gae = delta + step_gamma * step_lam * next_non_terminal * gae
            expected_adv[step] = gae

        np.testing.assert_allclose(buf.advantages[:, 0], expected_adv, atol=1e-5)
        np.testing.assert_allclose(buf.returns[:, 0], expected_adv + np.array(values, dtype=np.float32), atol=1e-5)

    def test_turn_discounted_ppo_train_save_load_roundtrip(self, tmp_path):
        vec_env = make_maskable_vec_env(
            n_envs=2,
            map_file=MAP_BEGINNER,
            opponent="noop",
            max_steps=16,
            use_subprocess=False,
            action_space_type="flat_discrete",
            max_flat_actions=128,
            per_turn_potential=True,
        )
        try:
            model = TurnDiscountedMaskablePPO(
                "MultiInputPolicy",
                vec_env,
                n_steps=8,
                batch_size=8,
                n_epochs=1,
                policy_kwargs={"net_arch": [16]},
                seed=0,
                device="cpu",
                verbose=0,
            )
            assert isinstance(model.rollout_buffer, TurnDiscountedRolloutBuffer)
            model.learn(total_timesteps=16)

            ckpt = tmp_path / "td_ppo.zip"
            model.save(ckpt)
            reloaded = TurnDiscountedMaskablePPO.load(ckpt, env=vec_env, device="cpu")
            assert isinstance(reloaded.rollout_buffer, TurnDiscountedRolloutBuffer)
            via_saved = load_saved_policy(ckpt, device="cpu")
            obs = vec_env.reset()
            masks = np.asarray(vec_env.env_method("action_masks"))
            a1, _ = reloaded.predict(obs, deterministic=True, action_masks=masks)
            a2, _ = via_saved.predict(obs, deterministic=True, action_masks=masks)
            np.testing.assert_array_equal(a1, a2)
        finally:
            vec_env.close()

    def test_seize_progress_potential_is_non_farmable(self):
        env = StrategyGameEnv(
            map_file=MAP_BEGINNER,
            opponent="noop",
            action_space_type="flat_discrete",
            gamma=1.0,
            per_turn_potential=False,
            reward_config={
                "income_diff": 0.0,
                "unit_diff": 0.0,
                "structure_control": 0.0,
                "seize_progress": 0.0,
                "seize_progress_potential": 2.0,
            },
        )
        try:
            env.reset(seed=0)
            # Find a neutral capturable tile and place a ready P1 warrior on it.
            neutral = next(t for t in env.game_state.grid.get_capturable_tiles() if t.player in (None, 0))
            warrior = Unit("W", neutral.x, neutral.y, player=1)
            warrior.can_move = True
            warrior.can_attack = True
            env.game_state.units.append(warrior)
            env.game_state._invalidate_cache()
            env._prev_potential = env._compute_potential()
            assert env._prev_potential == pytest.approx(0.0)

            env.action_masks()
            seize_idx = next(i for i, a in enumerate(env._current_actions) if int(a[0]) == 3)
            _, _, _, _, info1 = env.step(seize_idx)
            delta1 = info1["reward_breakdown"]["shaping_delta"]
            assert delta1 > 0.0, "Damaging a neutral structure must increase seize potential"

            # Simulate structure regenerating back to full HP on abandonment.
            neutral.health = neutral.max_health
            _, breakdown2 = env._calculate_reward(0.0, True, terminated=False, is_turn_end=False)
            delta2 = breakdown2["shaping_delta"]
            assert delta1 + delta2 == pytest.approx(0.0, abs=1e-6), "Abandoning partial seize must net zero shaping"
        finally:
            env.close()

    @pytest.mark.parametrize("agent_seat", [1, 2])
    @pytest.mark.parametrize(
        ("owner", "seizer", "expected"),
        [
            ("neutral", "agent", 1.0),
            ("opponent", "agent", 1.0),
            ("neutral", "opponent", -1.0),
            ("agent", "opponent", -1.0),
            ("neutral", None, 0.0),
            ("agent", "agent", 0.0),
            ("opponent", "opponent", 0.0),
        ],
    )
    def test_seize_progress_potential_follows_the_seizing_side(self, agent_seat, owner, seizer, expected):
        env = StrategyGameEnv(
            map_file=MAP_BEGINNER,
            opponent="noop",
            action_space_type="flat_discrete",
            reward_config={
                "income_diff": 0.0,
                "unit_diff": 0.0,
                "structure_control": 0.0,
                "seize_progress": 0.0,
                "seize_progress_potential": 2.0,
            },
        )
        try:
            env.reset(seed=0)
            env.set_agent_seat(agent_seat)
            players = {"agent": agent_seat, "opponent": 3 - agent_seat}
            gs = env.game_state
            tile = next(t for t in gs.grid.get_capturable_tiles() if t.player in (None, 0))
            if owner != "neutral":
                tile.player = players[owner]
            if seizer is not None:
                gs.units.append(Unit("W", tile.x, tile.y, player=players[seizer]))
            gs._invalidate_cache()
            assert env._compute_potential() == pytest.approx(0.0)

            tile.health = tile.max_health / 2
            assert env._compute_potential() == pytest.approx(expected)
        finally:
            env.close()


# ==============================================================================
# 3. Action-Conditioned SpatialPointerPolicy
# ==============================================================================


class TestSpatialPointerPolicy:
    def test_permutation_equivariance_and_masking_invariances(self):
        env = make_maskable_env(
            map_file=MAP_BEGINNER,
            opponent="noop",
            action_space_type="flat_discrete",
            max_flat_actions=128,
            pad_to_size=(8, 8),
            include_action_descriptors=True,
            seed=0,
        )
        try:
            model = MaskablePPO(
                SpatialPointerPolicy,
                env,
                n_steps=16,
                batch_size=16,
                n_epochs=1,
                policy_kwargs=_tiny_pointer_kwargs(),
                seed=0,
                device="cpu",
                verbose=0,
            )
            obs_np, _ = env.reset(seed=0)
            obs_t, _ = model.policy.obs_to_tensor(obs_np)

            with torch.no_grad():
                sp, gc = model.policy._encode(obs_t, model.policy.pi_features_extractor)
                desc = obs_t["action_descriptors"]
                logits = model.policy.pointer_head(sp, gc, desc)

                # Exact permutation equivariance over candidate slots
                perm = torch.randperm(desc.shape[1])
                logits_perm = model.policy.pointer_head(sp, gc, desc[:, perm, :])
                assert torch.allclose(logits[:, perm], logits_perm, atol=1e-6)

                # end_turn must be completely invariant to cell (0, 0) spatial features
                sp_mod = sp.clone()
                sp_mod[:, :, 0, 0] = 1234.5
                end_desc = torch.tensor([[[5, 0, 0, 0, 0, 0]]], dtype=torch.int16)
                assert torch.equal(
                    model.policy.pointer_head(sp, gc, end_desc),
                    model.policy.pointer_head(sp_mod, gc, end_desc),
                )

                # create_unit must ignore source coords (fx, fy) and depend only on target building + unit_type
                c1 = torch.tensor([[[0, 1, 0, 0, 2, 3]]], dtype=torch.int16)
                c2 = torch.tensor([[[0, 1, 5, 4, 2, 3]]], dtype=torch.int16)
                assert torch.equal(
                    model.policy.pointer_head(sp, gc, c1),
                    model.policy.pointer_head(sp, gc, c2),
                )

                # move must ignore unit_type column (maps to dedicated 'none' slot)
                m1 = torch.tensor([[[1, 0, 1, 1, 2, 1]]], dtype=torch.int16)
                m2 = torch.tensor([[[1, 5, 1, 1, 2, 1]]], dtype=torch.int16)
                assert torch.equal(
                    model.policy.pointer_head(sp, gc, m1),
                    model.policy.pointer_head(sp, gc, m2),
                )

                # Sparse masked scoring must match dense path on all legal slots
                mask = torch.as_tensor(env.action_masks(), dtype=torch.bool).unsqueeze(0)
                logits_sparse = model.policy.pointer_head(sp, gc, desc, action_masks=mask)
                assert torch.allclose(logits[mask], logits_sparse[mask], atol=1e-6)
                assert torch.all(logits_sparse[~mask] == 0.0)

            # Sparse vs dense gradients on masked softmax loss must also match
            mask = torch.as_tensor(env.action_masks(), dtype=torch.bool).unsqueeze(0)
            model.policy.zero_grad()
            sp_d, gc_d = model.policy._encode(obs_t, model.policy.pi_features_extractor)
            lg_d = model.policy.pointer_head(sp_d, gc_d, obs_t["action_descriptors"], action_masks=None)
            loss_d = lg_d[mask].sum()
            loss_d.backward()
            grads_d = [p.grad.clone() for p in model.policy.pointer_head.parameters() if p.grad is not None]

            model.policy.zero_grad()
            sp_s, gc_s = model.policy._encode(obs_t, model.policy.pi_features_extractor)
            lg_s = model.policy.pointer_head(sp_s, gc_s, obs_t["action_descriptors"], action_masks=mask)
            loss_s = lg_s[mask].sum()
            loss_s.backward()
            grads_s = [p.grad.clone() for p in model.policy.pointer_head.parameters() if p.grad is not None]

            assert len(grads_d) == len(grads_s) > 0
            for gd, gs in zip(grads_d, grads_s):
                assert torch.allclose(gd, gs, atol=1e-5)
        finally:
            env.close()

    def test_train_save_load_eval_and_model_bot(self, tmp_path):
        vec_env = make_maskable_vec_env(
            n_envs=2,
            map_file=MAP_BEGINNER,
            opponent="noop",
            max_steps=16,
            use_subprocess=False,
            action_space_type="flat_discrete",
            max_flat_actions=128,
            pad_to_size=(8, 8),
            per_turn_potential=True,
            include_action_descriptors=True,
        )
        try:
            model = TurnDiscountedMaskablePPO(
                SpatialPointerPolicy,
                vec_env,
                n_steps=8,
                batch_size=8,
                n_epochs=1,
                policy_kwargs=_tiny_pointer_kwargs(),
                seed=0,
                device="cpu",
                verbose=0,
            )
            model.learn(total_timesteps=16)

            ckpt = tmp_path / "pointer.zip"
            model.save(ckpt)

            loaded = load_saved_policy(ckpt, device="cpu")
            assert isinstance(loaded.policy, SpatialPointerPolicy)

            saved_res = evaluate_saved_policy(ckpt, n_episodes=2, map_file=MAP_BEGINNER, opponent="noop", seed=0)
            assert saved_res["n_episodes"] == 2

            def _make_eval_env():
                return make_maskable_env(
                    map_file=MAP_BEGINNER,
                    opponent="noop",
                    max_steps=16,
                    action_space_type="flat_discrete",
                    max_flat_actions=128,
                    pad_to_size=(8, 8),
                    include_action_descriptors=True,
                )

            pool = EvalEnvPool([_make_eval_env, _make_eval_env], use_subprocess=False)
            try:
                vec_res = evaluate_model_vec(loaded, pool, n_episodes=2, seed=0)
                assert vec_res["avg_length"] > 0
            finally:
                pool.close()

            gs = GameState(FileIO.load_map(MAP_BEGINNER), num_players=2)
            bot = ModelBot(gs, player=1, model_path=str(ckpt))
            assert bot._include_action_descriptors is True
            bot.take_turn()
            assert gs.current_player == 2 or gs.game_over
        finally:
            vec_env.close()

    def test_fow_and_separate_vf_extractor(self):
        env = make_maskable_env(
            map_file=MAP_BEGINNER,
            opponent="noop",
            max_steps=16,
            fog_of_war=True,
            action_space_type="flat_discrete",
            max_flat_actions=128,
            include_action_descriptors=True,
            seed=0,
        )
        try:
            kwargs = {**_tiny_pointer_kwargs(), "share_features_extractor": False}
            model = MaskablePPO(
                SpatialPointerPolicy,
                env,
                n_steps=8,
                batch_size=8,
                n_epochs=1,
                policy_kwargs=kwargs,
                seed=0,
                device="cpu",
                verbose=0,
            )
            assert model.policy.pi_features_extractor is not model.policy.vf_features_extractor
            model.learn(total_timesteps=16)
        finally:
            env.close()

    def test_self_play_with_spatial_pointer_policy(self):
        vec_env = make_self_play_vec_env(
            n_envs=2,
            map_file=MAP_BEGINNER,
            max_steps=12,
            use_subprocess=False,
            swap_players=True,
            action_space_type="flat_discrete",
            max_flat_actions=128,
            include_action_descriptors=True,
        )
        try:
            model = TurnDiscountedMaskablePPO(
                SpatialPointerPolicy,
                vec_env,
                n_steps=8,
                batch_size=8,
                n_epochs=1,
                policy_kwargs=_tiny_pointer_kwargs(),
                seed=0,
                device="cpu",
                verbose=0,
            )
            cb = SelfPlayCallback(vec_env, update_freq=4, add_to_pool_freq=10**9, verbose=0)
            cb.prime_opponents(model)
            model.learn(total_timesteps=32, callback=cb)
            assert all(d["source"] == "latest" for d in vec_env.env_method("describe_opponent"))
        finally:
            vec_env.close()


# ==============================================================================
# 4. Self-Play Fixes (Numeric Sort, PFSP, In-Place Reuse, Resume Overrides)
# ==============================================================================


class TestSelfPlayPhaseBFixes:
    def test_opponent_pool_load_from_disk_numeric_sort(self, tmp_path):
        env = make_maskable_env(
            map_file=MAP_BEGINNER,
            opponent="noop",
            action_space_type="flat_discrete",
            max_flat_actions=64,
        )
        try:
            model = MaskablePPO(
                "MultiInputPolicy",
                env,
                n_steps=8,
                batch_size=8,
                n_epochs=1,
                policy_kwargs={"net_arch": [8]},
                seed=0,
                device="cpu",
                verbose=0,
            )
            # Lexicographically "100000" < "50000" < "90000"; numeric order is 50000, 90000, 100000.
            for ts in (50_000, 90_000, 100_000):
                model.save(tmp_path / f"opponent_{ts}.zip")

            pool = OpponentPool(max_size=2, save_dir=str(tmp_path))
            # Only the newest max_size snapshots are read (all three used to be loaded, the oldest then dropped).
            assert pool.load_from_disk() == 2
            assert [m["timestep"] for m in pool.metadata] == [90_000, 100_000]
        finally:
            env.close()

    def test_pfsp_favors_harder_opponents_while_prioritized_preserves_legacy(self):
        pfsp = OpponentPool(max_size=4, selection_strategy="pfsp")
        pfsp.add_params({"w": np.array([1.0])}, timestep=1, win_rate=0.95)  # easy (learner wins 95%)
        pfsp.add_params({"w": np.array([2.0])}, timestep=2, win_rate=0.10)  # hard (learner wins 10%)
        assert pfsp._selection_weights[1] > 10.0 * pfsp._selection_weights[0]

        legacy = OpponentPool(max_size=4, selection_strategy="prioritized")
        legacy.add_params({"w": np.array([1.0])}, timestep=1, win_rate=0.95)
        legacy.add_params({"w": np.array([2.0])}, timestep=2, win_rate=0.10)
        assert legacy._selection_weights[0] > legacy._selection_weights[1]

    def test_dynamic_pool_outcome_sync_updates_pfsp_weights(self):
        pool = OpponentPool(max_size=4, selection_strategy="pfsp")
        vec_env = make_self_play_vec_env(
            n_envs=2,
            map_file=MAP_BEGINNER,
            max_steps=12,
            use_subprocess=False,
            opponent_pool=pool,
            swap_players=False,
            action_space_type="flat_discrete",
            max_flat_actions=64,
        )
        try:
            model = MaskablePPO(
                "MultiInputPolicy",
                vec_env,
                n_steps=8,
                batch_size=8,
                n_epochs=1,
                policy_kwargs={"net_arch": [8]},
                seed=0,
                device="cpu",
                verbose=0,
            )
            pool.add_model(model, timestep=100, win_rate=0.5, save_to_disk=False)
            pool.add_model(model, timestep=200, win_rate=0.5, save_to_disk=False)
            cb = SelfPlayCallback(vec_env, update_freq=4, opponent_pool=pool, verbose=0)
            cb.init_callback(model)
            cb.prime_opponents(model)

            # Simulate worker 0 crushing opponent 100 (10/10 wins) and worker 1 losing to opponent 200 (0/10 wins).
            env0, env1 = vec_env.envs[0], vec_env.envs[1]
            env0._opponent_source = "pool"
            env0._current_pool_timestep = 100
            for _ in range(10):
                env0._record_outcome(winner=env0.agent_player, terminated=True)
            env1._opponent_source = "pool"
            env1._current_pool_timestep = 200
            for _ in range(10):
                env1._record_outcome(winner=3 - env1.agent_player, terminated=True)

            cb._update_opponents(log=False)

            rates = pool.win_rates_by_timestep()
            assert rates[100] > 0.80
            assert rates[200] < 0.20
            # PFSP must now heavily favor harder opponent 200 over easy opponent 100.
            assert pool._selection_weights[1] > 5.0 * pool._selection_weights[0]
        finally:
            vec_env.close()

    def test_install_pending_snapshot_reuses_opponent_policy_in_place(self):
        env = make_self_play_env(
            map_file=MAP_BEGINNER,
            swap_players=False,
            action_space_type="flat_discrete",
            max_flat_actions=64,
            seed=0,
        )
        try:
            model = MaskablePPO(
                "MultiInputPolicy",
                env,
                n_steps=8,
                batch_size=8,
                n_epochs=1,
                policy_kwargs={"net_arch": [8]},
                seed=0,
                device="cpu",
                verbose=0,
            )
            snap1 = policy_snapshot(model)
            env.set_opponent_snapshot(snap1)
            env.reset(seed=1)
            policy_id_before = id(env._opponent_policy)
            sum1 = params_checksum(snap1["state_dict"])
            assert env.describe_opponent()["params_checksum"] == pytest.approx(sum1)

            with torch.no_grad():
                for p in model.policy.parameters():
                    p.add_(0.5)
            snap2 = policy_snapshot(model)
            sum2 = params_checksum(snap2["state_dict"])
            assert sum2 != pytest.approx(sum1)

            env.set_opponent_snapshot(snap2)
            env.reset(seed=2)
            assert id(env._opponent_policy) == policy_id_before, "Opponent policy should be reused in place"
            assert env.describe_opponent()["params_checksum"] == pytest.approx(sum2)
        finally:
            env.close()

    def test_train_self_play_resume_overrides_and_fixed_seat_and_cleanup(self, tmp_path, monkeypatch):
        sp_script = _load_self_play_script()

        # Build an initial checkpoint with distinct hyperparams.
        env = make_maskable_env(
            map_file=MAP_BEGINNER,
            opponent="noop",
            action_space_type="flat_discrete",
            max_flat_actions=64,
        )
        ckpt = tmp_path / "base.zip"
        try:
            MaskablePPO(
                "MultiInputPolicy",
                env,
                gamma=0.91,
                ent_coef=0.05,
                learning_rate=3e-4,
                n_steps=8,
                batch_size=8,
                n_epochs=1,
                policy_kwargs={"net_arch": [8]},
                seed=0,
                device="cpu",
                verbose=0,
            ).save(ckpt)
        finally:
            env.close()

        # Resume with explicit PPO overrides and fixed seat 2 (--no-swap-players --agent-seat 2).
        args = sp_script.parse_args(
            [
                "--map-file",
                MAP_BEGINNER,
                "--action-space",
                "flat_discrete",
                "--max-flat-actions",
                "64",
                "--resume-from",
                str(ckpt),
                "--n-envs",
                "1",
                "--no-subprocess",
                "--device",
                "cpu",
                "--total-timesteps",
                "16",
                "--eval-freq",
                "16",
                "--n-eval-episodes",
                "1",
                "--no-swap-players",
                "--agent-seat",
                "2",
                "--learning-rate",
                "1e-4",
                "--ent-coef",
                "0.01",
                "--gamma",
                "0.96",
                "--n-steps",
                "16",
                "--log-dir",
                str(tmp_path / "logs"),
                "--no-progress-bar",
            ]
        )
        log_dir = sp_script.train_self_play(args)
        record = json.loads((log_dir / "config.json").read_text())
        assert record["learning_rate"] == pytest.approx(1e-4)
        assert record["ent_coef"] == pytest.approx(0.01)
        assert record["gamma"] == pytest.approx(0.96)
        assert record["env_kwargs"]["gamma"] == pytest.approx(0.96)
        assert record["n_steps"] == 16
        assert "_explicit_ppo_overrides" not in record

        row = json.loads((log_dir / "eval" / "outcomes.jsonl").read_text())
        assert row["seats"] == [2]

        resumed = MaskablePPO.load(log_dir / "final_model.zip", device="cpu")
        assert resumed.ent_coef == pytest.approx(0.01)
        assert resumed.gamma == pytest.approx(0.96)
        assert resumed.n_steps == 16

        # Verify envs are closed even if learn() raises.
        closed = {"vec": False, "eval": False}
        orig_make_vec = sp_script.make_self_play_vec_env
        orig_make_eval = sp_script.make_maskable_env

        def tracked_vec(*a, **kw):
            v = orig_make_vec(*a, **kw)
            orig_close = v.close

            def _c():
                closed["vec"] = True
                return orig_close()

            v.close = _c
            return v

        def tracked_eval(*a, **kw):
            e = orig_make_eval(*a, **kw)
            orig_close = e.close

            def _c():
                closed["eval"] = True
                return orig_close()

            e.close = _c
            return e

        monkeypatch.setattr(sp_script, "make_self_play_vec_env", tracked_vec)
        monkeypatch.setattr(sp_script, "make_maskable_env", tracked_eval)
        monkeypatch.setattr(MaskablePPO, "learn", Mock(side_effect=RuntimeError("boom")))
        with pytest.raises(RuntimeError, match="boom"):
            sp_script.train_self_play(args)
        assert closed == {"vec": True, "eval": True}


# ==============================================================================
# 5. Behavior Cloning Upgrades & Phase B Config
# ==============================================================================


class TestBehaviorCloningPhaseBAndConfig:
    def test_flat_discrete_pointer_bc_with_mixed_map_sizes_and_both_seats(self):
        scenarios = [
            DemonstrationScenario(
                name="starter_both",
                map_file=MAP_STARTER,
                enabled_units=["W", "A"],
                demonstrator="medium",
                opponent="random",
                n_episodes=2,
                max_turns=10,
                demonstrator_player="both",
                stochastic_tiebreak=True,
            ),
            DemonstrationScenario(
                name="intermediate_both",
                map_file=MAP_INTERMEDIATE,
                enabled_units=["W", "A"],
                demonstrator="medium",
                opponent="random",
                n_episodes=2,
                max_turns=10,
                demonstrator_player="both",
                stochastic_tiebreak=True,
            ),
        ]
        # Verify multi-size collection pads cleanly to (8, 8) and includes action_descriptors
        ds = collect_demonstrations_multi(
            scenarios,
            seed=42,
            progress=False,
            action_space_type="flat_discrete",
            max_flat_actions=128,
            pad_to_size=(8, 8),
            include_action_descriptors=True,
        )
        assert ds.action_space_type == "flat_discrete"
        assert ds.actions.ndim == 1
        assert ds.masks_concat.shape == (len(ds), 128)
        assert ds.obs["grid"].shape[1:3] == (8, 8)
        assert ds.obs["action_descriptors"].shape == (len(ds), 128, 6)
        assert ds.obs["action_descriptors"].dtype == np.int16
        # Every target flat action index must lie inside its mask.
        assert all(ds.masks_concat[i, int(ds.actions[i])] for i in range(len(ds)))

        env = make_maskable_env(
            map_file=MAP_STARTER,
            opponent="noop",
            max_steps=12,
            enabled_units=["W", "A"],
            action_space_type="flat_discrete",
            max_flat_actions=128,
            pad_to_size=(8, 8),
            include_action_descriptors=True,
        )
        try:
            model, _, bc_stats = make_warm_started_model(
                env=env,
                n_epochs=2,
                batch_size=32,
                learning_rate=1e-3,
                seed=7,
                scenarios=scenarios,
                policy="SpatialPointerPolicy",
                turn_discounting=True,
                ppo_kwargs={"n_steps": 8, "batch_size": 8, "n_epochs": 1, "policy_kwargs": _tiny_pointer_kwargs()},
            )
            assert isinstance(model, TurnDiscountedMaskablePPO)
            assert isinstance(model.policy, SpatialPointerPolicy)
            assert len(bc_stats) == 2
            assert bc_stats[1].loss <= bc_stats[0].loss + 1e-5
            model.learn(total_timesteps=16, progress_bar=False)
        finally:
            env.close()

    def test_collect_demonstrations_both_seats_and_seeded_warmstart_reproducibility(self):
        ds = collect_demonstrations(
            n_episodes=2,
            demonstrator="medium",
            opponent="random",
            map_file=MAP_STARTER,
            max_turns=8,
            seed=11,
            demonstrator_player="both",
        )
        assert len(ds) > 0
        with pytest.raises(ValueError, match="demonstrator_player"):
            collect_demonstrations(n_episodes=1, demonstrator_player="invalid", map_file=MAP_STARTER, max_turns=4)

        env1 = make_maskable_env(
            map_file=MAP_STARTER,
            opponent="noop",
            action_space_type="flat_discrete",
            max_flat_actions=64,
            include_action_descriptors=True,
        )
        env2 = make_maskable_env(
            map_file=MAP_STARTER,
            opponent="noop",
            action_space_type="flat_discrete",
            max_flat_actions=64,
            include_action_descriptors=True,
        )
        try:
            m1, _, _ = make_warm_started_model(
                env=env1,
                n_episodes=1,
                n_epochs=1,
                map_file=MAP_STARTER,
                max_turns=6,
                seed=123,
                policy="SpatialPointerPolicy",
                ppo_kwargs={"n_steps": 8, "batch_size": 8, "device": "cpu", "policy_kwargs": _tiny_pointer_kwargs()},
            )
            m2, _, _ = make_warm_started_model(
                env=env2,
                n_episodes=1,
                n_epochs=1,
                map_file=MAP_STARTER,
                max_turns=6,
                seed=123,
                policy="SpatialPointerPolicy",
                ppo_kwargs={"n_steps": 8, "batch_size": 8, "device": "cpu", "policy_kwargs": _tiny_pointer_kwargs()},
            )
            for (k1, v1), (k2, v2) in zip(m1.policy.state_dict().items(), m2.policy.state_dict().items(), strict=True):
                assert k1 == k2
                torch.testing.assert_close(v1, v2)
        finally:
            env1.close()
            env2.close()

    def test_bootstrap_phase_b_config_loads_resolves_and_is_strict_clean(self):
        cfg = load_config(REPO_ROOT / "configs" / "ppo" / "bootstrap_phase_b.yaml")
        cfg.validate(check_files=True)
        assert ignored_config_fields(cfg, bootstrap.CONSUMED_CONFIG_FIELDS, algorithms=bootstrap.CONSUMED_ALGORITHMS) == []

        resolved = bootstrap.resolve_config(cfg)
        assert resolved.ppo.policy == "SpatialPointerPolicy"
        assert resolved.ppo.turn_discounting is True
        assert resolved.env.per_turn_potential is True
        assert resolved.env.include_action_descriptors is True
        assert resolved.env.pad_to_size == (10, 12)
        assert resolved.eval.screen_episodes == 24
        assert resolved.eval.screen_confidence == pytest.approx(0.99)
        assert resolved.env.reward_config is not None
        assert resolved.env.reward_config["seize_progress"] == 0.0
        assert resolved.env.reward_config["seize_progress_potential"] == 1.5
        by_name = {s.name: s for s in resolved.curriculum.stages}
        assert by_name["beginner_advanced"].ent_coef == {"start": 0.05, "end": 0.01, "schedule": "linear"}
