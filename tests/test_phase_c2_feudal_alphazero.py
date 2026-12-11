"""Comprehensive Phase C2 regression tests for Feudal RL, AlphaZero, and cross-wiring."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from gymnasium import spaces

from reinforcetactics.core.game_state import GameState
from reinforcetactics.core.unit import Unit
from reinforcetactics.game.alphazero_bot import AlphaZeroBot
from reinforcetactics.game.model_bot import ModelBot
from reinforcetactics.rl.alphazero_net import (
    RICH_NUM_ACTION_PLANES,
    AlphaZeroNet,
)
from reinforcetactics.rl.alphazero_trainer import AlphaZeroTrainer, ReplayBuffer, self_play_game
from reinforcetactics.rl.feudal_rl import (
    AutoregressiveActionHead,
    FeudalRLAgent,
    FeudalRolloutBuffer,
    StructuredMaskProvider,
    _apply_action_masks,
    compute_intrinsic_reward,
    merge_finalized_buffers,
)
from reinforcetactics.rl.gym_env import StrategyGameEnv, StructuredActionMasks
from reinforcetactics.rl.mcts import MCTS, MCTSNode, _clone_state_for_mcts
from reinforcetactics.rl.observation import (
    GLOBAL_FEATURES_DIM,
    GRID_CHANNELS,
    NUM_TILE_TYPES,
    NUM_UNIT_TYPES,
    TILE_TYPE_ORDER,
    UNIT_CHANNELS,
)
from reinforcetactics.rl.saved_policy import inspect_pt_checkpoint
from reinforcetactics.utils.file_io import FileIO

REPO_ROOT = Path(__file__).resolve().parents[1]
BEGINNER_MAP = "maps/1v1/beginner.csv"


def _load_script(rel_path: str, module_name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_obs_space(h: int = 6, w: int = 6, *, fog_of_war: bool = False) -> spaces.Dict:
    d: dict[str, spaces.Space] = {
        "grid": spaces.Box(low=0.0, high=1.0, shape=(h, w, GRID_CHANNELS), dtype=np.float32),
        "units": spaces.Box(low=0.0, high=1.0, shape=(h, w, UNIT_CHANNELS), dtype=np.float32),
        "global_features": spaces.Box(low=0.0, high=1.0, shape=(GLOBAL_FEATURES_DIM,), dtype=np.float32),
    }
    if fog_of_war:
        d["visibility"] = spaces.Box(low=0, high=2, shape=(h, w), dtype=np.uint8)
    return spaces.Dict(d)


def _make_obs(h: int = 6, w: int = 6, *, fog_of_war: bool = False, seed: int | None = None) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    units = np.zeros((h, w, UNIT_CHANNELS), dtype=np.float32)
    units[0, 0, 0] = 1.0
    units[0, 0, NUM_UNIT_TYPES + 0] = 1.0
    units[0, 0, NUM_UNIT_TYPES + 3] = 1.0
    obs: dict[str, np.ndarray] = {
        "grid": rng.random((h, w, GRID_CHANNELS), dtype=np.float32),
        "units": units,
        "global_features": rng.random(GLOBAL_FEATURES_DIM, dtype=np.float32),
    }
    if fog_of_war:
        obs["visibility"] = np.full((h, w), 2, dtype=np.uint8)
    return obs


class _DeterministicMockEnv:
    """Controllable mock env for Feudal rollout/GAE/truncation regression tests."""

    def __init__(
        self,
        *,
        h: int = 6,
        w: int = 6,
        episode_length: int = 20,
        step_reward: float = 1.0,
        truncate_at_end: bool = False,
        fog_of_war: bool = False,
    ):
        self.h = h
        self.w = w
        self.grid_height = h
        self.grid_width = w
        self.episode_length = episode_length
        self.step_reward = step_reward
        self.truncate_at_end = truncate_at_end
        self.fog_of_war = fog_of_war
        self.observation_space = _make_obs_space(h, w, fog_of_war=fog_of_war)
        self.step_count = 0

    def reset(self, **kwargs):
        self.step_count = 0
        return _make_obs(self.h, self.w, fog_of_war=self.fog_of_war, seed=100), {}

    def step(self, action):
        self.step_count += 1
        obs = _make_obs(self.h, self.w, fog_of_war=self.fog_of_war, seed=100 + self.step_count)
        done = self.step_count >= self.episode_length
        terminated = done and not self.truncate_at_end
        truncated = done and self.truncate_at_end
        return obs, self.step_reward, terminated, truncated, {}


def _save_tiny_feudal_ckpt(path: Path, map_file: str = BEGINNER_MAP, *, fog_of_war: bool = False) -> Path:
    env = StrategyGameEnv(
        map_file=map_file,
        opponent="noop",
        max_steps=20,
        max_turns=5,
        fog_of_war=fog_of_war,
        enabled_units=["W", "A"],
    )
    env.reset(seed=0)
    agent = FeudalRLAgent(
        observation_space=env.observation_space,
        grid_width=env.grid_width,
        grid_height=env.grid_height,
        agent_player=1,
        device="cpu",
    )
    agent.save_checkpoint(str(path))
    return path


def _save_tiny_alphazero_ckpt(
    path: Path,
    map_file: str = BEGINNER_MAP,
    *,
    num_res_blocks: int = 1,
    channels: int = 8,
    num_action_types: int = RICH_NUM_ACTION_PLANES,
    fog_of_war: bool = False,
    iteration: int = 3,
) -> Path:
    gs = GameState(FileIO.load_map(map_file), num_players=2, fog_of_war=fog_of_war)
    net = AlphaZeroNet(
        grid_height=gs.grid.height,
        grid_width=gs.grid.width,
        num_action_types=num_action_types,
        num_res_blocks=num_res_blocks,
        channels=channels,
        policy_head_type="conv",
        fog_of_war=fog_of_war,
    )
    torch.save(
        {
            "iteration": iteration,
            "model_state_dict": net.state_dict(),
            "config": {
                "map_file": map_file,
                "grid_height": gs.grid.height,
                "grid_width": gs.grid.width,
                "num_res_blocks": num_res_blocks,
                "channels": channels,
                "num_action_types": num_action_types,
                "policy_head_type": "conv",
                "fog_of_war": fog_of_war,
            },
        },
        path,
    )
    return path


# ---------------------------------------------------------------------------
# 1. Feudal RL fixes
# ---------------------------------------------------------------------------


class TestPhaseC2FeudalRL:
    def test_apply_action_masks_per_row_all_false_produces_no_nan(self):
        logits = [torch.tensor([[1.0, 2.0, 3.0], [0.5, -0.5, 0.2]])]
        # Row 0 has one valid action; row 1 is all-False.
        masks = [torch.tensor([[True, False, False], [False, False, False]])]
        masked = _apply_action_masks(logits, masks)[0]

        probs = torch.softmax(masked, dim=-1)
        assert torch.isfinite(probs).all()
        assert probs[0, 0].item() == pytest.approx(1.0)
        assert probs[0, 1].item() == pytest.approx(0.0)
        # Row 1 fell back to unmasked logits rather than all -inf -> NaN.
        torch.testing.assert_close(probs[1], torch.softmax(logits[0][1], dim=-1))

    def test_ar_head_gates_unit_type_logprob_and_entropy_on_create_only(self):
        torch.manual_seed(0)
        head = AutoregressiveActionHead(feature_dim=32, grid_height=6, grid_width=6)
        features = torch.randn(2, 32)
        # Row 0: non-create (atype=5 end_turn); Row 1: create_unit (atype=0).
        actions = torch.tensor([[5, 2, 0, 0, 0, 0], [0, 2, 1, 1, 1, 1]], dtype=torch.long)

        lp1, ent1 = head.evaluate(features, actions)
        # Perturb ut_head weights dramatically.
        with torch.no_grad():
            for p in head.ut_head.parameters():
                p.add_(10.0)
        lp2, ent2 = head.evaluate(features, actions)

        # Non-create row must be completely invariant to ut_head (zero phantom entropy/log_prob).
        torch.testing.assert_close(lp1[0], lp2[0], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(ent1[0], ent2[0], atol=1e-6, rtol=1e-6)
        # Create row must depend on ut_head.
        assert not torch.allclose(lp1[1], lp2[1])

    def test_structured_mask_provider_non_create_unit_type_mask_is_degenerate(self):
        h, w = 6, 6
        raw = StructuredActionMasks(
            atype=np.ones(10, dtype=bool),
            source=np.ones((10, h, w), dtype=bool),
            target={},
            unit_type={(1, 1): np.array([True, True, False, False, False, False, False, False], dtype=bool)},
        )
        provider = StructuredMaskProvider(raw, grid_height=h, grid_width=w)

        # Non-create atype=1 (move): degenerate single canonical slot [True, False, ...].
        m_move = provider.unit_type_mask(torch.tensor([1]), torch.tensor([1]), torch.tensor([1]))
        assert m_move.shape == (1, 8)
        assert int(m_move.sum().item()) == 1
        assert bool(m_move[0, 0].item()) is True

        # Create atype=0: preserves the actual legal unit types at (1, 1).
        m_create = provider.unit_type_mask(torch.tensor([0]), torch.tensor([1]), torch.tensor([1]))
        assert int(m_create.sum().item()) == 2

    def test_unmasked_ar_update_does_not_crash_with_typeerror(self):
        torch.manual_seed(0)
        env = _DeterministicMockEnv(episode_length=30)
        agent = FeudalRLAgent(
            env.observation_space,
            grid_width=env.grid_width,
            grid_height=env.grid_height,
            device="cpu",
            autoregressive_worker=True,
        )
        agent.manager_horizon = 4
        agent.setup_training(learning_rate=1e-3)
        with pytest.warns(RuntimeWarning, match="structured_action_masks"):
            buf = agent.collect_rollout(env, n_steps=12, gamma=0.99, gae_lambda=0.95)
        assert not buf.store_masks
        metrics = agent.update(buf, n_epochs=2, batch_size=6, clip_range=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5)
        assert all(np.isfinite(v) for v in metrics.values())

    def test_manager_update_runs_before_worker_encoder_mutation(self):
        torch.manual_seed(1)
        env = _DeterministicMockEnv(episode_length=30)
        agent = FeudalRLAgent(env.observation_space, grid_width=6, grid_height=6, device="cpu")
        agent.manager_horizon = 3
        agent.setup_training(learning_rate=1e-2)
        buf = agent.collect_rollout(env, n_steps=12, gamma=0.99, gae_lambda=0.95)
        assert len(buf.m_rewards) >= 2

        observed_initial_ratio = []
        orig_eval = agent.manager.evaluate_goal

        def _spy_eval(features, goals):
            new_lp, ent, val = orig_eval(features, goals)
            if not observed_initial_ratio:
                observed_initial_ratio.append(new_lp.detach().clone())
            return new_lp, ent, val

        agent.manager.evaluate_goal = _spy_eval  # type: ignore[method-assign]
        # Use batch_size >= n_manager so first manager call evaluates all manager samples at epoch 0.
        np.random.seed(0)
        perm = np.random.permutation(len(buf.m_rewards))
        np.random.seed(0)
        agent.update(buf, n_epochs=1, batch_size=64, clip_range=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5)

        assert observed_initial_ratio
        expected_old_lp = torch.as_tensor(buf.m_log_probs[perm])
        torch.testing.assert_close(observed_initial_ratio[0], expected_old_lp, atol=1e-5, rtol=1e-5)

    def test_manager_segment_no_prefix_carryover_and_discounted_rewards(self):
        torch.manual_seed(0)
        env = _DeterministicMockEnv(episode_length=50, step_reward=1.0)
        agent = FeudalRLAgent(env.observation_space, grid_width=6, grid_height=6, device="cpu")
        agent.manager_horizon = 4
        agent.setup_training(learning_rate=1e-3)

        # First rollout of 2 steps opens a goal and leaves goal_step_counter == 2.
        obs, _ = env.reset()
        agent._last_obs = obs
        agent.reset_goal()
        buf1 = agent.collect_rollout(env, n_steps=2, gamma=0.5, gae_lambda=0.95)
        assert agent.goal_step_counter == 2
        assert len(buf1.m_rewards) == 1
        assert buf1.m_segment_lengths[0] == 2
        # Discounted sum for 2 steps with r=1.0, gamma=0.5: 1.0 + 0.5*1.0 = 1.5.
        assert buf1.m_rewards[0] == pytest.approx(1.5, abs=1e-5)

        # Second rollout starts mid-goal (2 prefix steps before opening new segment at step 2).
        # Collect 6 steps -> 2 prefix steps (not owned by any segment in buf2) + 4 steps in new segment.
        buf2 = agent.collect_rollout(env, n_steps=6, gamma=0.5, gae_lambda=0.95)
        assert len(buf2.m_rewards) == 1
        assert buf2.m_segment_lengths[0] == 4
        # Discounted sum for 4 steps with r=1.0, gamma=0.5: 1 + 0.5 + 0.25 + 0.125 = 1.875
        # (prefix carryover bug would have produced length 6 and undiscounted reward 6.0!).
        assert buf2.m_rewards[0] == pytest.approx(1.875, abs=1e-5)

    def test_timelimit_truncation_bootstraps_while_terminal_does_not(self):
        torch.manual_seed(0)
        gamma = 0.9
        env_term = _DeterministicMockEnv(episode_length=3, step_reward=1.0, truncate_at_end=False)
        env_trunc = _DeterministicMockEnv(episode_length=3, step_reward=1.0, truncate_at_end=True)

        agent = FeudalRLAgent(env_term.observation_space, grid_width=6, grid_height=6, device="cpu")
        agent.manager_horizon = 10
        agent.setup_training()
        # Bias both value heads strongly positive so bootstrap delta is unmistakable.
        with torch.no_grad():
            agent.worker.value_head.bias.fill_(5.0)
            agent.manager.value_head.bias.fill_(7.0)

        torch.manual_seed(42)
        agent._last_obs, _ = env_term.reset()
        agent.reset_goal()
        buf_term = agent.collect_rollout(env_term, n_steps=3, gamma=gamma, gae_lambda=0.95)

        torch.manual_seed(42)
        agent._last_obs, _ = env_trunc.reset()
        agent.reset_goal()
        buf_trunc = agent.collect_rollout(env_trunc, n_steps=3, gamma=gamma, gae_lambda=0.95)

        # Truncated final step must receive positive worker & manager bootstrap value.
        assert buf_trunc.w_rewards[2] > buf_term.w_rewards[2] + 3.0
        assert buf_trunc.m_rewards[0] > buf_term.m_rewards[0] + 3.0
        # Episode boundary is still marked done so next episode cannot bleed back across reset.
        assert buf_trunc.w_dones[2] == 1.0

    def test_collect_rollout_vec_persists_per_env_goals_across_rollouts(self):
        torch.manual_seed(0)
        envs = [_DeterministicMockEnv(episode_length=50) for _ in range(2)]
        agent = FeudalRLAgent(envs[0].observation_space, grid_width=6, grid_height=6, device="cpu")
        agent.manager_horizon = 5
        agent.setup_training()

        buf1 = agent.collect_rollout_vec(envs, n_steps=2, gamma=0.99, gae_lambda=0.95)
        goals_after_first = [g.clone() for g in agent._vec_goals]
        assert agent._vec_goal_counters == [2, 2]
        assert len(buf1.w_rewards) == 4

        # Next rollout of 2 steps stays within manager_horizon=5, keeping the exact same goals!
        buf2 = agent.collect_rollout_vec(envs, n_steps=2, gamma=0.99, gae_lambda=0.95)
        assert agent._vec_goal_counters == [4, 4]
        for g1, g2 in zip(goals_after_first, agent._vec_goals):
            torch.testing.assert_close(g1, g2)
        # Neither env opened a new manager segment during steps 2..3 (within horizon 5).
        assert len(buf2.m_rewards) == 0

    def test_merge_finalized_buffers_mixed_empty_and_nonempty_manager(self):
        obs = _make_obs()
        b_empty = FeudalRolloutBuffer()
        b_empty.add_worker_step(obs, np.zeros(6), -1.0, 0.5, np.zeros(3), 1.0, 0.5, False, 0.5)
        b_empty.finalize()
        b_empty.compute_advantages(0.5, 0.0, 0.99, 0.95)
        # Even simulate a legacy 1-D empty manager array to verify defensive handling.
        b_empty.m_obs_grid = np.empty((0,), dtype=np.float32)

        b_full = FeudalRolloutBuffer()
        b_full.add_manager_step(obs, np.array([1.0, 2.0, 0.0]), -0.5, 1.0)
        b_full.add_worker_step(obs, np.zeros(6), -1.0, 0.5, np.zeros(3), 1.0, 0.5, False, 0.5)
        b_full.end_manager_segment(2.0, False, 1)
        b_full.finalize()
        b_full.compute_advantages(0.5, 1.0, 0.99, 0.95)

        merged = merge_finalized_buffers([b_empty, b_full])
        assert len(merged.w_rewards) == 2
        assert len(merged.m_rewards) == 1
        assert merged.m_obs_grid.shape == (1, 6, 6, GRID_CHANNELS)

    def test_feudal_fow_visibility_rollout_update_and_checkpoint_roundtrip(self, tmp_path):
        torch.manual_seed(0)
        env = StrategyGameEnv(
            map_file=BEGINNER_MAP,
            opponent="noop",
            max_steps=20,
            max_turns=5,
            fog_of_war=True,
            enabled_units=["W", "A"],
        )
        env.reset(seed=0)
        agent = FeudalRLAgent(
            observation_space=env.observation_space,
            grid_width=env.grid_width,
            grid_height=env.grid_height,
            agent_player=1,
            device="cpu",
        )
        agent.manager_horizon = 4
        agent.setup_training(learning_rate=1e-3)
        buf = agent.collect_rollout(env, n_steps=8, gamma=0.99, gae_lambda=0.95, intrinsic_reward_scale=0.1)
        assert buf.w_obs_vis is not None
        assert buf.w_obs_vis.shape == (8, env.grid_height, env.grid_width)
        metrics = agent.update(buf, n_epochs=1, batch_size=4, clip_range=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5)
        assert all(np.isfinite(v) for v in metrics.values())

        ckpt_path = tmp_path / "feudal_fow.pt"
        agent.save_checkpoint(str(ckpt_path))
        assert ckpt_path.is_file()
        assert not (tmp_path / "feudal_fow.pt.partial").exists()

        # Loads into ModelBot on FOW game, rejects non-FOW game loudly.
        gs_fow = GameState(FileIO.load_map(BEGINNER_MAP), num_players=2, fog_of_war=True)
        bot = ModelBot(gs_fow, player=2, model_path=str(ckpt_path))
        assert bot.is_feudal

        gs_nofow = GameState(FileIO.load_map(BEGINNER_MAP), num_players=2, fog_of_war=False)
        with pytest.raises(ValueError, match="fog-of-war"):
            ModelBot(gs_nofow, player=2, model_path=str(ckpt_path))

    def test_compute_intrinsic_reward_fixes_attack_and_capture_bugs(self):
        h, w = 8, 8
        self_unit_ch = NUM_UNIT_TYPES + 0
        opp_unit_ch = NUM_UNIT_TYPES + 1
        hp_ch = NUM_UNIT_TYPES + 3
        self_tile_ch = NUM_TILE_TYPES + 0
        building_idx = TILE_TYPE_ORDER.index("b")

        def _state(own_pos, opp_specs=(), tile_at=None):
            units = np.zeros((h, w, UNIT_CHANNELS), dtype=np.float32)
            grid = np.zeros((h, w, GRID_CHANNELS), dtype=np.float32)
            grid[:, :, 0] = 1.0
            for y, x in own_pos:
                units[y, x, self_unit_ch] = 1.0
                units[y, x, hp_ch] = 1.0
            for y, x, hp in opp_specs:
                units[y, x, opp_unit_ch] = 1.0
                units[y, x, hp_ch] = hp
            if tile_at is not None:
                ty, tx, tidx, self_owned = tile_at
                grid[ty, tx, :NUM_TILE_TYPES] = 0.0
                grid[ty, tx, tidx] = 1.0
                if self_owned:
                    grid[ty, tx, self_tile_ch] = 1.0
            return {"grid": grid, "units": units, "global_features": np.zeros(GLOBAL_FEATURES_DIM, dtype=np.float32)}

        # Attack: 5 surviving enemies near goal must NOT pay more than 1, and killing one pays MORE than leaving it alive.
        goal_atk = np.array([4, 3, 0])
        s_one_enemy = _state([(3, 4)], [(3, 5, 1.0)])
        s_five_enemies = _state([(3, 4)], [(3, 5, 1.0), (3, 6, 1.0), (4, 5, 1.0), (2, 5, 1.0), (4, 4, 1.0)])
        assert compute_intrinsic_reward(s_five_enemies, goal_atk) == pytest.approx(
            compute_intrinsic_reward(s_one_enemy, goal_atk)
        )
        # Enemy killed near goal pays strictly more than enemy left alive.
        s_after_kill = _state([(3, 4)], [])
        r_kill = compute_intrinsic_reward(s_after_kill, goal_atk, prev_state=s_one_enemy)
        r_alive = compute_intrinsic_reward(s_one_enemy, goal_atk, prev_state=s_one_enemy)
        assert r_kill > r_alive + 2.0

        # Capture: standing on own already-owned building pays 0 capture bonus (only +5.0 unit_at_goal).
        goal_cap = np.array([2, 2, 2])
        s_own_b = _state([(2, 2)], tile_at=(2, 2, building_idx, True))
        s_neutral_b = _state([(2, 2)], tile_at=(2, 2, building_idx, False))
        assert compute_intrinsic_reward(s_own_b, goal_cap, prev_state=s_own_b) == pytest.approx(5.0)
        assert compute_intrinsic_reward(s_neutral_b, goal_cap) == pytest.approx(9.0)
        # Completing capture (flipping ownership neutral -> self) pays +6.0 on top of +5.0.
        assert compute_intrinsic_reward(s_own_b, goal_cap, prev_state=s_neutral_b) == pytest.approx(11.0)


# ---------------------------------------------------------------------------
# 2. AlphaZero Net, MCTS, Trainer & CLI fixes
# ---------------------------------------------------------------------------


class TestPhaseC2AlphaZero:
    def test_conv_policy_head_cuts_parameters_and_supports_fow_and_rich_planes(self):
        conv_net = AlphaZeroNet(
            grid_height=20,
            grid_width=20,
            num_action_types=RICH_NUM_ACTION_PLANES,
            num_res_blocks=6,
            channels=128,
            policy_head_type="conv",
            fog_of_war=True,
        )
        total_params = sum(p.numel() for p in conv_net.parameters())
        policy_params = sum(p.numel() for p in conv_net.policy_head.parameters()) + sum(
            p.numel() for p in conv_net.end_turn_head.parameters()
        )
        # Legacy FC head alone was 51.2M params on 20x20; conv policy head is < 10k params!
        assert policy_params < 10_000
        assert total_params < 2_500_000

        grid = torch.randn(2, 20, 20, GRID_CHANNELS)
        units = torch.randn(2, 20, 20, UNIT_CHANNELS)
        gf = torch.randn(2, GLOBAL_FEATURES_DIM)
        vis = torch.randint(0, 3, (2, 20, 20)).float()
        logits, val = conv_net(grid, units, gf, visibility=vis)
        assert logits.shape == (2, RICH_NUM_ACTION_PLANES * 20 * 20)
        assert val.shape == (2, 1)
        (logits.sum() + val.sum()).backward()
        for name, p in conv_net.named_parameters():
            assert p.grad is not None, f"Missing gradient on {name}"

    def test_mcts_collision_free_unit_types_cure_and_multi_source(self):
        # 1) Create unit: all affordable unit types at the same building are preserved on distinct planes.
        gs = GameState(FileIO.load_map(BEGINNER_MAP), num_players=2, enabled_units=["W", "M", "C", "A"])
        gs.player_gold[1] = 1000
        node = MCTSNode(game_state=gs)
        entries = node.get_legal_action_entries(gs.grid.width, gs.grid.height, num_action_types=RICH_NUM_ACTION_PLANES)
        create_types = {info["action"]["unit_type"] for _k, _idx, info in entries if info["key"] == "create_unit"}
        create_indices = {idx for _k, idx, info in entries if info["key"] == "create_unit"}
        assert create_types == {"W", "M", "C", "A"}
        # All 4 unit types at the same building get distinct flat indices in 18-plane layout!
        assert len(create_indices) >= 4

        # 2) Heal vs Cure on the same paralyzed damaged ally: both preserved on distinct planes (11 vs 12).
        map_data = np.full((6, 6), "p", dtype=object)
        map_data[0, 0] = "h_1"
        map_data[5, 5] = "h_2"
        gs_hc = GameState(map_data, num_players=2)
        cleric = Unit("C", 2, 2, player=1)
        cleric.can_move = True
        cleric.can_attack = True
        ally = Unit("W", 2, 3, player=1)
        ally.health = max(1, ally.max_health - 5)
        ally.paralyzed_turns = 2
        gs_hc.units.extend([cleric, ally])
        gs_hc._invalidate_cache()

        node_hc = MCTSNode(game_state=gs_hc)
        hc_entries = node_hc.get_legal_action_entries(6, 6, num_action_types=RICH_NUM_ACTION_PLANES)
        heal_entries = [e for e in hc_entries if e[2]["key"] == "heal"]
        cure_entries = [e for e in hc_entries if e[2]["key"] == "cure"]
        assert len(heal_entries) == 1 and len(cure_entries) == 1
        assert heal_entries[0][1] != cure_entries[0][1]  # Distinct flat indices (plane 11 vs 12)

        # 3) Multi-source targeting the same enemy cell: both attackers preserved as distinct edges.
        gs_ms = GameState(map_data, num_players=2)
        u1 = Unit("W", 2, 1, player=1)
        u2 = Unit("W", 2, 3, player=1)
        enemy = Unit("W", 2, 2, player=2)
        u1.can_move = True
        u1.can_attack = True
        u2.can_move = True
        u2.can_attack = True
        gs_ms.units.extend([u1, u2, enemy])
        gs_ms._invalidate_cache()
        node_ms = MCTSNode(game_state=gs_ms)
        atk_entries = [
            e
            for e in node_ms.get_legal_action_entries(6, 6, num_action_types=RICH_NUM_ACTION_PLANES)
            if e[2]["key"] == "attack"
        ]
        assert len(atk_entries) == 2
        assert atk_entries[0][0] != atk_entries[1][0]

    def test_mcts_select_child_preserves_terminal_on_rejected_action(self):
        gs = GameState(FileIO.load_map(BEGINNER_MAP), num_players=2)
        net = AlphaZeroNet(grid_height=gs.grid.height, grid_width=gs.grid.width, num_res_blocks=1, channels=8)
        mcts = MCTS(net, grid_width=gs.grid.width, grid_height=gs.grid.height, num_simulations=2)

        root = MCTSNode(game_state=gs.clone_for_search())
        # Add an impossible create_unit action (0 gold / occupied) that engine rejects with accepted=False.
        bad_child = MCTSNode(
            game_state=None,
            parent=root,
            action=0,
            prior=1.0,
            action_key=("create_unit", "W", 0, 0),
        )
        bad_child._action_info = {"key": "create_unit", "action": {"unit_type": "W", "x": 0, "y": 0}}
        root.game_state.player_gold[1] = 0
        root.children[("create_unit", "W", 0, 0)] = bad_child

        _akey, selected = mcts._select_child(root)
        assert selected is bad_child
        assert bad_child.is_terminal is True
        assert bad_child.failed_action is True
        assert mcts._terminal_value(bad_child, root_player=1) == -1.0

    def test_mcts_isolates_search_rng_and_scrubs_fow_hidden_enemies(self):
        gs = GameState(FileIO.load_map(BEGINNER_MAP), num_players=2, fog_of_war=True, seed=123)
        # Place a hidden enemy unit far in player 2's corner (outside player 1's vision).
        p2_hq = next(t for row in gs.grid.tiles for t in row if t.type == "h" and t.player == 2)
        hidden_enemy = Unit("R", p2_hq.x, p2_hq.y, player=2)
        gs.units.append(hidden_enemy)
        gs._invalidate_cache()
        gs.fog.update()
        assert not gs.fog.is_visible(hidden_enemy.x, hidden_enemy.y, 1)

        rng_state_before = gs.rng.getstate()
        import random as _random

        clone = _clone_state_for_mcts(gs, _random.Random(99), sanitize_fog_for_player=1)
        # Live RNG is untouched AND clone has an independent RNG state.
        assert gs.rng.getstate() == rng_state_before
        assert clone.rng.getstate() != rng_state_before
        # Hidden enemy unit was scrubbed from player 1's MCTS search state.
        assert not any(u.player == 2 and u.x == hidden_enemy.x and u.y == hidden_enemy.y for u in clone.units)

    def test_mcts_batched_leaf_eval_and_tree_reuse(self):
        gs = GameState(FileIO.load_map(BEGINNER_MAP), num_players=2)
        net = AlphaZeroNet(
            grid_height=gs.grid.height,
            grid_width=gs.grid.width,
            num_action_types=RICH_NUM_ACTION_PLANES,
            num_res_blocks=1,
            channels=8,
        )
        net.eval()
        mcts = MCTS(
            net,
            grid_width=gs.grid.width,
            grid_height=gs.grid.height,
            num_simulations=12,
            eval_batch_size=4,
            reuse_tree=True,
            seed=7,
        )

        batch_sizes: list[int] = []
        orig_eval_batch = mcts._evaluate_batch

        def _spy_batch(states):
            batch_sizes.append(len(states))
            return orig_eval_batch(states)

        mcts._evaluate_batch = _spy_batch  # type: ignore[method-assign]
        _flat, probs, info = mcts.select_action_with_info(gs, temperature=0, add_noise=False)
        assert abs(probs.sum() - 1.0) < 1e-5
        assert any(bs > 1 for bs in batch_sizes), f"Expected batched leaf evaluation >1, got {batch_sizes}"
        assert mcts._last_root is not None
        assert mcts._last_root.virtual_loss_count == 0
        assert all(c.virtual_loss_count == 0 for c in mcts._last_root.children.values())

        # Execute a non-end-turn action if chosen, advance root, and verify reuse works cleanly.
        if info is not None and info["key"] != "end_turn":
            gs.apply_action(info["key"], info["action"])
            reused = mcts.advance_root()
            assert reused is True
            probs2, _ = mcts.search(gs, add_noise=False)
            assert abs(probs2.sum() - 1.0) < 1e-5

    def test_replay_buffer_ring_storage_and_full_epochs_in_trainer(self, tmp_path):
        buf = ReplayBuffer(capacity=5)
        for i in range(8):
            buf.push([(i,)])
        assert len(buf) == 5
        assert len(buf.sample(3)) == 3
        assert len(buf.sample(10)) == 5

        trainer = AlphaZeroTrainer(
            map_file=BEGINNER_MAP,
            num_res_blocks=1,
            channels=8,
            num_simulations=2,
            batch_size=4,
            epochs_per_iteration=2,
            max_game_steps=4,
            eval_games=0,
            checkpoint_dir=str(tmp_path),
            seed=0,
        )
        gs = GameState(trainer.map_data, num_players=2)
        net = trainer.network
        net.eval()
        mcts = MCTS(net, grid_width=gs.grid.width, grid_height=gs.grid.height, num_simulations=2)
        ex, _ = self_play_game(mcts, trainer.map_data, max_steps=4, temperature_threshold=2, seed=0)
        # Populate 20 examples -> 2 epochs * (20 // 4) = 10 minibatches (not 2!).
        trainer.replay_buffer.push(ex * (20 // max(len(ex), 1) + 1))
        while len(trainer.replay_buffer) > 20:
            trainer.replay_buffer._data.pop()

        trainer.network.train()
        stats = trainer._training_phase()
        assert stats["num_batches"] == 10
        assert np.isfinite(stats["total_loss"])

    def test_trainer_eval_scores_draws_as_half_and_reverts_optimizer_on_reject(self, tmp_path, monkeypatch):
        trainer = AlphaZeroTrainer(
            map_file=BEGINNER_MAP,
            num_res_blocks=1,
            channels=8,
            num_simulations=2,
            batch_size=4,
            epochs_per_iteration=1,
            games_per_iteration=1,
            num_iterations=5,
            max_game_steps=3,
            eval_games=20,
            eval_win_threshold=0.55,
            checkpoint_dir=str(tmp_path),
            seed=42,
        )
        # Simulate 1 win + 19 draws: old code computed 1/(1+0) = 1.0, new code computes (1 + 9.5)/20 = 0.525.
        outcomes = [1] + [None] * 19
        it = iter(outcomes)
        monkeypatch.setattr(trainer, "_play_eval_game", lambda *a, **kw: next(it))
        before_state = {k: v.clone() for k, v in trainer.network.state_dict().items()}
        score = trainer._evaluation_phase(before_state)
        assert score == pytest.approx(0.525)
        assert trainer.last_eval_stats == {"wins": 1, "losses": 0, "draws": 19, "score": pytest.approx(0.525)}

        # Now verify candidate rejection restores BOTH network weights AND optimizer state.
        # Run 5 fast iterations where evaluation always rejects (score=0.0).
        trainer2 = AlphaZeroTrainer(
            map_file=BEGINNER_MAP,
            num_res_blocks=1,
            channels=8,
            num_simulations=1,
            batch_size=2,
            epochs_per_iteration=1,
            games_per_iteration=1,
            num_iterations=5,
            max_game_steps=3,
            eval_games=2,
            eval_win_threshold=0.9,
            checkpoint_dir=str(tmp_path / "rej"),
            seed=1,
        )
        init_weights = {k: v.clone() for k, v in trainer2.network.state_dict().items()}
        monkeypatch.setattr(trainer2, "_evaluation_phase", lambda _best: 0.0)
        trainer2.train()

        # Rejected at iteration 5 -> network weights reverted to init_weights AND optimizer state reverted to empty!
        for k, v in trainer2.network.state_dict().items():
            assert torch.equal(v, init_weights[k]), f"Weight {k} was not reverted"
        assert trainer2.optimizer.state_dict()["state"] == {}

    def test_train_alphazero_project_root_and_resume_preserves_config(self, tmp_path):
        script = _load_script("scripts/train/train_alphazero.py", "train_alphazero_c2_test")
        assert (script.project_root / "reinforcetactics").is_dir()

        ckpt_dir = tmp_path / "az_run"
        trainer1 = AlphaZeroTrainer(
            map_file=BEGINNER_MAP,
            num_res_blocks=1,
            channels=8,
            num_simulations=2,
            batch_size=4,
            epochs_per_iteration=1,
            games_per_iteration=1,
            num_iterations=1,
            max_game_steps=3,
            eval_games=0,
            lr=5e-4,
            enabled_units=["W", "A"],
            checkpoint_dir=str(ckpt_dir),
            seed=7,
        )
        trainer1.train()
        ckpt = ckpt_dir / "alphazero_iter_0001.pt"
        assert ckpt.is_file()
        assert not (ckpt_dir / "alphazero_iter_0001.pt.partial").exists()

        args = script.parse_args(
            [
                "--resume",
                str(ckpt),
                "--iterations",
                "2",
                "--games-per-iter",
                "1",
                "--epochs-per-iter",
                "1",
                "--checkpoint-dir",
                str(ckpt_dir),
            ]
        )
        resumed = script.build_trainer(args)
        assert resumed.start_iteration == 1
        assert resumed.map_file == BEGINNER_MAP
        assert resumed.enabled_units == ["W", "A"]
        assert resumed.lr == pytest.approx(5e-4)
        assert resumed.num_res_blocks == 1
        assert resumed.channels == 8

        history = resumed.train()
        assert history["iteration"] == [1, 2]


# ---------------------------------------------------------------------------
# 3. AlphaZeroBot & .pt disambiguation cross-wiring
# ---------------------------------------------------------------------------


class TestPhaseC2Wiring:
    def test_inspect_pt_checkpoint_distinguishes_feudal_alphazero_and_unknown(self, tmp_path):
        feudal_ckpt = _save_tiny_feudal_ckpt(tmp_path / "feudal.pt")
        az_ckpt = _save_tiny_alphazero_ckpt(tmp_path / "az.pt")
        other_ckpt = tmp_path / "other.pt"
        torch.save({"foo": 1}, other_ckpt)

        assert inspect_pt_checkpoint(feudal_ckpt)[0] == "feudal"
        assert inspect_pt_checkpoint(az_ckpt)[0] == "alphazero"
        assert inspect_pt_checkpoint(other_ckpt)[0] == "unknown"

    def test_alphazero_bot_restores_custom_arch_validates_map_and_takes_turn(self, tmp_path):
        az_ckpt = _save_tiny_alphazero_ckpt(
            tmp_path / "az_custom.pt",
            num_res_blocks=1,
            channels=8,
            num_action_types=RICH_NUM_ACTION_PLANES,
        )
        gs = GameState(FileIO.load_map(BEGINNER_MAP), num_players=2)
        bot = AlphaZeroBot(gs, player=2, model_path=str(az_ckpt), num_simulations=3, eval_batch_size=2)
        assert bot.network.num_res_blocks == 1
        assert bot.network.channels == 8
        assert bot.network.num_action_types == RICH_NUM_ACTION_PLANES

        # Take turn cleanly as player 2
        gs.end_turn()
        assert gs.current_player == 2
        bot.take_turn()
        assert gs.current_player == 1 or gs.game_over
        assert bot.turn_errors == 0

        # Mismatched map size raises loudly
        bigger_gs = GameState(FileIO.generate_random_map(10, 10, num_players=2), num_players=2)
        with pytest.raises(ValueError, match="grid"):
            AlphaZeroBot(bigger_gs, player=2, model_path=str(az_ckpt), num_simulations=2)

        # Mismatched FOW raises loudly
        fow_gs = GameState(FileIO.load_map(BEGINNER_MAP), num_players=2, fog_of_war=True)
        with pytest.raises(ValueError, match="fog-of-war"):
            AlphaZeroBot(fow_gs, player=2, model_path=str(az_ckpt), num_simulations=2)

        # ModelBot refuses AlphaZero .pt with an actionable ValueError
        with pytest.raises(ValueError, match="AlphaZero"):
            ModelBot(gs, player=2, model_path=str(az_ckpt))

    def test_bot_factory_creates_alphazero_directly_and_autoroutes_modelbot_pt(self, tmp_path):
        from reinforcetactics.app.bot_factory import create_bot, get_player_name

        az_ckpt = _save_tiny_alphazero_ckpt(tmp_path / "my_az.pt")
        feudal_ckpt = _save_tiny_feudal_ckpt(tmp_path / "my_feudal.pt")
        gs = GameState(FileIO.load_map(BEGINNER_MAP), num_players=2)
        settings = MagicMock()

        az_direct = create_bot(gs, 2, "AlphaZeroBot", settings, model_path=str(az_ckpt))
        assert isinstance(az_direct, AlphaZeroBot)
        assert get_player_name(az_direct, "AlphaZeroBot", str(az_ckpt)) == "my_az"

        az_via_model = create_bot(gs, 2, "ModelBot", settings, model_path=str(az_ckpt))
        assert isinstance(az_via_model, AlphaZeroBot)

        feudal_via_model = create_bot(gs, 2, "ModelBot", settings, model_path=str(feudal_ckpt))
        assert isinstance(feudal_via_model, ModelBot) and feudal_via_model.is_feudal

    def test_tournament_discovers_and_builds_feudal_and_alphazero_pt(self, tmp_path):
        from reinforcetactics.tournament.bots import BotType, create_bot_instance, discover_model_bots
        from reinforcetactics.tournament.config import parse_bots_from_config

        feudal_ckpt = _save_tiny_feudal_ckpt(tmp_path / "a_feudal.pt")
        az_ckpt = _save_tiny_alphazero_ckpt(tmp_path / "b_az.pt")

        discovered = discover_model_bots(str(tmp_path), test_models=True)
        by_type = {b.bot_type: b for b in discovered}
        assert set(by_type) == {BotType.MODEL, BotType.ALPHAZERO}
        assert by_type[BotType.MODEL].model_path == str(feudal_ckpt)
        assert by_type[BotType.ALPHAZERO].model_path == str(az_ckpt)

        gs = GameState(FileIO.load_map(BEGINNER_MAP), num_players=2)
        feudal_bot = create_bot_instance(by_type[BotType.MODEL], gs, player=1)
        az_bot = create_bot_instance(by_type[BotType.ALPHAZERO], gs, player=2)
        assert isinstance(feudal_bot, ModelBot) and feudal_bot.is_feudal
        assert isinstance(az_bot, AlphaZeroBot)

        parsed = parse_bots_from_config(
            {"bots": [{"name": "AZCfg", "type": "alphazero", "model_path": str(az_ckpt), "num_simulations": 4}]}
        )
        assert len(parsed) == 1
        assert parsed[0].bot_type == BotType.ALPHAZERO
        assert parsed[0].extra_kwargs["num_simulations"] == 4

    def test_gui_player_config_menu_validates_both_feudal_and_alphazero_pt(self, tmp_path):
        import pygame

        from reinforcetactics.ui.menus.game_setup.player_config_menu import PlayerConfigMenu

        pygame.init()
        pygame.display.set_mode((900, 700))

        feudal_ckpt = _save_tiny_feudal_ckpt(tmp_path / "feudal_gui.pt")
        az_ckpt = _save_tiny_alphazero_ckpt(tmp_path / "az_gui.pt")
        bad_ckpt = tmp_path / "bad.pt"
        torch.save({"bogus": 1}, bad_ckpt)

        menu = PlayerConfigMenu(game_mode="1v1", selected_map=BEGINNER_MAP)
        assert menu._validate_model(str(feudal_ckpt)) == {"valid": True, "error": None}
        assert menu._validate_model(str(az_ckpt)) == {"valid": True, "error": None}
        assert menu._validate_model(str(bad_ckpt))["valid"] is False

    def test_bot_ladder_supports_alphazero_spec_and_model_pt_autoroute(self, tmp_path):
        ladder = _load_script("scripts/eval/bot_ladder.py", "bot_ladder_c2_test")
        try:
            az_ckpt = _save_tiny_alphazero_ckpt(tmp_path / "az_ladder.pt")
            spec = ladder.OpponentSpec.parse(f"alphazero:{az_ckpt},num_simulations=2,eval_batch_size=2,label=az_tiny")
            assert spec.name == "alphazero"
            assert spec.label == "az_tiny(eval_batch_size=2,num_simulations=2)"
            assert spec.slow is True
            default_spec = ladder.OpponentSpec.parse(f"alphazero:{az_ckpt},label=az_default")
            assert default_spec.label == "az_default"

            board = ladder.Board(BEGINNER_MAP, max_turns=3)
            rec = ladder.play_game(board, spec, ladder.OpponentSpec.parse("noop"), seed=0, a_seat=1)
            assert rec.error is None
            assert rec.end_reason in {"hq_capture", "elimination", "max_turns_draw"}

            # Auto-routing model:<az.pt> also constructs AlphaZeroBot cleanly.
            model_spec = ladder.OpponentSpec.parse(f"model:{az_ckpt}")
            gs = GameState(FileIO.load_map(BEGINNER_MAP), num_players=2)
            import random as _random

            built = model_spec.build(gs, player=2, rng=_random.Random(0))
            assert isinstance(built, AlphaZeroBot)
        finally:
            sys.modules.pop("bot_ladder_c2_test", None)
