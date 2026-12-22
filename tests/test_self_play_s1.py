"""Regression tests for the self-play pipeline fixes (review §1.3).

Covers: the seat swap reaching the base env and producing a legal
player-2 game; ActionMaskedEnv attribute forwarding and pickling; the
opponent observing / masking / decoding for its own seat; the MaskablePPO
mask layout; game-outcome accounting for games ended by either side;
seeding from ``np_random``; opponent and pool updates reaching
SubprocVecEnv workers; mixed bot/self-play VecEnvs; and the
``train_self_play.py`` entry point honouring its env config.

Review IDs: prior-2, rltrain-1, rltrain-2, critic-gaps-1, critic-gaps-2,
rlenv-4, rlenv-12, consolidate-4, tests-3.
"""

import copy
import importlib.util
import json
import pickle
import random
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import gymnasium as gym
import numpy as np
import pytest
import torch

from reinforcetactics.core.unit import Unit
from reinforcetactics.rl import self_play
from reinforcetactics.rl.gym_env import StrategyGameEnv, build_flat_actions, build_per_dim_masks
from reinforcetactics.rl.masking import ActionMaskedEnv, make_maskable_env, make_maskable_vec_env
from reinforcetactics.rl.observation import build_observation
from reinforcetactics.rl.self_play import (
    OpponentPool,
    SelfPlayCallback,
    SelfPlayEnv,
    make_self_play_env,
    make_self_play_vec_env,
)

# The snapshot helpers are reached through the module (not imported by name)
# so that this file still collects against code that predates them and each
# regression test fails on its own.
policy_snapshot: Any = getattr(self_play, "policy_snapshot", None)
params_checksum: Any = getattr(self_play, "params_checksum", None)

MaskablePPO = pytest.importorskip("sb3_contrib").MaskablePPO

MAP = "maps/1v1/beginner.csv"  # 6x6; P1 HQ at (0, 0), P2 HQ at (5, 5)
END_TURN = np.array([5, 0, 0, 0, 0, 0])
SPACES = ["multi_discrete", "flat_discrete"]
REPO_ROOT = Path(__file__).resolve().parents[1]


def _tiny_model(env, **kwargs):
    """An untrained MaskablePPO with a small network (fast to build and run)."""
    return MaskablePPO(
        "MultiInputPolicy",
        env,
        n_steps=32,
        batch_size=32,
        n_epochs=1,
        policy_kwargs={"net_arch": [32]},
        verbose=0,
        seed=0,
        device="cpu",
        **kwargs,
    )


def _model_checksum(model) -> float:
    return params_checksum({k: v.detach().cpu().numpy() for k, v in model.policy.state_dict().items()})


def _end_turn_action(env):
    """The end_turn action in the env's own action space (flat index or 6-vector)."""
    base = env.unwrapped
    if base.action_space_type == "flat_discrete":
        env.action_masks()  # rebuilds the agent's flat action table
        keys = [tuple(int(v) for v in a) for a in base._current_actions]
        return keys.index(tuple(int(v) for v in END_TURN))
    return END_TURN.copy()


def _flat_index(env, action) -> int:
    env.action_masks()
    keys = [tuple(int(v) for v in a) for a in env.unwrapped._current_actions]
    return keys.index(tuple(int(v) for v in action))


def _swapped_self_play_env(**kwargs) -> SelfPlayEnv:
    """A SelfPlayEnv reset into an episode where the agent plays seat 2."""
    env = make_self_play_env(map_file=MAP, swap_players=True, **kwargs)
    base: Any = env.unwrapped
    for seed in range(40):
        env.reset(seed=seed)
        if base.agent_player == 2:
            return env
    raise AssertionError("no seat-2 episode in 40 seeded resets")


def _seat_one_env(**env_kwargs) -> SelfPlayEnv:
    """SelfPlayEnv (agent = player 1) around a hand-built base env, reset with seed 0.

    Built by hand (base env with ``opponent=None``) rather than through
    ``make_self_play_env`` so the construction path is the same one older
    code supported: these tests then fail on the behaviour, not on a
    missing keyword argument.
    """
    base = StrategyGameEnv(map_file=MAP, opponent=None, **env_kwargs)
    env = SelfPlayEnv(ActionMaskedEnv(base), swap_players=False)
    env.reset(seed=0)
    return env


def _place_unit(game_state, unit_type, x, y, player):
    """Put a ready-to-act unit on the board (new units normally wait a turn)."""
    unit = Unit(unit_type, x, y, player)
    unit.can_move = True
    unit.can_attack = True
    game_state.units.append(unit)
    game_state._invalidate_cache()


# ==============================================================================
# ActionMaskedEnv attribute handling (rlenv-12)
# ==============================================================================


class TestActionMaskedEnvAttributes:
    def test_pickle_and_deepcopy_round_trip(self):
        """__getattr__ must not recurse while the instance has no ``env`` yet."""
        env = make_maskable_env(map_file=MAP, opponent="noop", seed=0)
        for clone in (pickle.loads(pickle.dumps(env)), copy.deepcopy(env)):
            assert clone.agent_player == 1
            np.testing.assert_array_equal(clone.action_masks(), env.action_masks())

    def test_attribute_write_reaches_base_env(self):
        env = make_maskable_env(map_file=MAP, opponent="noop")
        env.agent_player = 2
        assert env.unwrapped.agent_player == 2
        assert "agent_player" not in env.__dict__

    def test_unknown_attribute_write_raises(self):
        env = make_maskable_env(map_file=MAP, opponent="noop")
        with pytest.raises(AttributeError):
            env.agent_playr = 2  # typo: must not silently create a wrapper-only attribute

    def test_wrapper_owned_attribute_stays_on_wrapper(self):
        """``action_space`` is gym.Wrapper's own property: setting it must not rewrite the base env's space."""
        env = make_maskable_env(map_file=MAP, opponent="noop")
        base_space = env.unwrapped.action_space
        replacement = gym.spaces.Discrete(3)
        env.action_space = replacement
        assert env.action_space is replacement
        assert env.unwrapped.action_space is base_space


# ==============================================================================
# Base-env seat support (critic-gaps-2, as far as self-play needs it)
# ==============================================================================


class TestBaseEnvSeat:
    def test_seat_two_reset_plays_player_one_opening_turn(self):
        env = StrategyGameEnv(map_file=MAP, opponent="noop", action_space_type="flat_discrete")
        env.set_agent_seat(2)
        env.reset(seed=0)
        gs = env.game_state

        assert env.agent_player == 2
        assert gs.current_player == 2, "the first observation must be on the agent's own turn"
        assert [a["type"] for a in gs.action_history] == ["end_turn"]
        assert gs.action_history[0]["player"] == 1
        # Masks, observation and potential all belong to seat 2.
        env.action_masks()
        expected = build_flat_actions(gs, 2, 512, version=env.flat_action_version)
        assert [tuple(a) for a in env._current_actions] == [tuple(a) for a in expected]
        for key, value in build_observation(gs, perspective_player=2).items():
            np.testing.assert_array_equal(env._get_obs()[key], value)
        assert env._prev_potential == pytest.approx(env._compute_potential())

    def test_seat_two_agent_builds_for_player_two(self):
        env = StrategyGameEnv(map_file=MAP, opponent="noop", action_space_type="flat_discrete")
        env.set_agent_seat(2)
        env.reset(seed=0)
        env.action_masks()
        create = next(i for i, a in enumerate(env._current_actions) if int(a[0]) == 0)
        env.step(create)
        assert [u.player for u in env.game_state.units] == [2]

    def test_random_seat_is_drawn_from_np_random(self):
        env = StrategyGameEnv(map_file=MAP, opponent="noop")
        env.set_agent_seat("random")
        seats = []
        for seed in range(20):
            env.reset(seed=seed)
            seats.append(env.agent_player)
            assert env.game_state.current_player == env.agent_player
        assert set(seats) == {1, 2}
        replay = []
        for seed in range(20):
            env.reset(seed=seed)
            replay.append(env.agent_player)
        assert replay == seats

    @pytest.mark.parametrize("seat", [0, 3, "p2"])
    def test_invalid_seat_rejected(self, seat):
        env = StrategyGameEnv(map_file=MAP, opponent="noop")
        with pytest.raises(ValueError):
            env.set_agent_seat(seat)


# ==============================================================================
# SelfPlayEnv seat swap (prior-2, rltrain-1, rlenv-12, tests-3)
# ==============================================================================


class TestSelfPlaySeatSwap:
    @pytest.mark.parametrize("space", SPACES)
    def test_swapped_reset_sets_base_env_seat(self, space):
        env = _swapped_self_play_env(action_space_type=space)
        base = env.unwrapped
        masked = env.env

        assert base.agent_player == 2
        assert env.agent_player == 2
        assert "agent_player" not in masked.__dict__
        # Player 1 (the opponent) has already moved: it is the agent's turn.
        assert base.game_state.current_player == 2
        assert base.game_state.action_history[-1] == {**base.game_state.action_history[-1], "player": 1}

        expected = build_per_dim_masks(base.game_state, base.grid_width, base.grid_height, player=2)[1:]
        if space == "multi_discrete":
            np.testing.assert_array_equal(env.action_masks(), np.concatenate(expected))

    def test_agent_actions_execute_for_its_own_seat(self):
        env = _swapped_self_play_env(action_space_type="flat_discrete")
        gs = env.unwrapped.game_state
        env.action_masks()
        before = {u.unit_id for u in gs.units}
        create = next(i for i, a in enumerate(env.unwrapped._current_actions) if int(a[0]) == 0)
        _, _, _, _, info = env.step(create)
        assert info["valid_action"]
        new_units = [u for u in gs.units if u.unit_id not in before]
        assert [u.player for u in new_units] == [2]

    def test_swap_players_false_keeps_seat_one(self):
        env = make_self_play_env(map_file=MAP, swap_players=False)
        for seed in range(10):
            env.reset(seed=seed)
            assert env.unwrapped.agent_player == 1
            assert env.unwrapped.game_state.current_player == 1


# ==============================================================================
# Opponent acts for its own seat (prior-2, rltrain-1, tests-3)
# ==============================================================================


class TestOpponentOwnSeat:
    @pytest.mark.parametrize("space", SPACES)
    def test_opponent_predict_gets_its_own_masks_and_obs(self, space):
        env = make_self_play_env(map_file=MAP, swap_players=False, action_space_type=space, max_steps=50)
        model = _tiny_model(env)
        env.set_opponent_snapshot(policy_snapshot(model))
        env.reset(seed=0)
        base = env.unwrapped
        gs = base.game_state

        calls = []
        policy = env._opponent_policy
        real_predict = policy.predict

        def spy(obs, **kwargs):
            player = gs.current_player
            if space == "flat_discrete":
                expected = np.zeros(base.max_flat_actions, dtype=bool)
                expected[: len(build_flat_actions(gs, player, base.max_flat_actions))] = True
            else:
                per_dim = build_per_dim_masks(gs, base.grid_width, base.grid_height, player=player)[1:]
                expected = np.concatenate(per_dim)
            version = base.flat_action_version if space == "flat_discrete" else None
            expected_obs = build_observation(gs, player, flat_policy_version=version)
            calls.append((player, kwargs.get("action_masks"), expected, obs, expected_obs))
            return real_predict(obs, **kwargs)

        policy.predict = spy
        executed = []
        real_execute = base.execute_game_action

        def execute_spy(action_dict, player):
            result, ok = real_execute(action_dict, player)
            executed.append((player, gs.current_player, ok))
            return result, ok

        base.execute_game_action = execute_spy

        for _ in range(3):
            env.step(_end_turn_action(env))

        assert calls, "the opponent policy was never consulted"
        for player, masks, expected, obs, expected_obs in calls:
            assert player == 2
            assert masks is not None, "predict() got no action_masks"
            np.testing.assert_array_equal(np.asarray(masks, dtype=bool), expected)
            for key, value in expected_obs.items():
                np.testing.assert_array_equal(obs[key], value)
        opponent_actions = [(p, cur, ok) for p, cur, ok in executed if p == 2]
        assert opponent_actions, "the opponent never executed a game action"
        assert all(cur == 2 for _, cur, _ in opponent_actions)
        if space == "flat_discrete":
            # Exact masks + its own decode table: every opponent action is legal.
            assert all(ok for _, _, ok in opponent_actions)

    @pytest.mark.parametrize("cap", [4, 60])
    def test_opponent_gets_the_configured_action_budget(self, cap, monkeypatch):
        env = make_self_play_env(map_file=MAP, swap_players=False, max_actions_per_turn=cap)
        env.reset(seed=0)
        monkeypatch.setattr(env, "_get_opponent_action", lambda player: np.array([1, 0, 0, 0, 0, 1]))
        env.unwrapped.game_state.end_turn()  # hand play to the snapshot's seat
        execute = Mock(return_value=({}, True))
        monkeypatch.setattr(env.unwrapped, "execute_game_action", execute)
        env.unwrapped.opponent.take_turn()
        assert execute.call_count == cap
        assert env.unwrapped.game_state.current_player == env.agent_player

    def test_random_fallback_draws_legal_actions_for_the_opponent(self):
        env = make_self_play_env(map_file=MAP, swap_players=False)
        env.reset(seed=0)
        gs = env.unwrapped.game_state
        legal = {tuple(int(v) for v in a) for a in build_flat_actions(gs, 2, 512)}
        for _ in range(20):
            action = env._get_random_valid_action()
            assert tuple(int(v) for v in action) in legal


# ==============================================================================
# Seeding (rltrain-1 item 5)
# ==============================================================================


class TestSeeding:
    def _global_rng_state(self):
        return random.getstate(), np.random.get_state()[1].copy(), torch.random.get_rng_state().clone()

    def _assert_same_global_state(self, before, after):
        assert before[0] == after[0]
        np.testing.assert_array_equal(before[1], after[1])
        assert torch.equal(before[2], after[2])

    def _history_after(self, env, seed, turns=4):
        env.reset(seed=seed)
        for _ in range(turns):
            _, _, terminated, truncated, _ = env.step(_end_turn_action(env))
            if terminated or truncated:
                break
        return [(a["type"], a.get("player")) for a in env.unwrapped.game_state.action_history], env.agent_player

    def test_random_opponent_and_seat_use_env_rng_only(self):
        env_a = make_self_play_env(map_file=MAP, swap_players=True, action_space_type="flat_discrete")
        env_b = make_self_play_env(map_file=MAP, swap_players=True, action_space_type="flat_discrete")
        before = self._global_rng_state()
        run_a = self._history_after(env_a, seed=5)
        after = self._global_rng_state()
        self._assert_same_global_state(before, after)
        assert run_a == self._history_after(env_b, seed=5)

    def test_policy_opponent_sampling_is_seeded_and_isolated(self):
        env_a = make_self_play_env(map_file=MAP, swap_players=False, action_space_type="flat_discrete")
        env_b = make_self_play_env(map_file=MAP, swap_players=False, action_space_type="flat_discrete")
        snapshot = policy_snapshot(_tiny_model(env_a))
        env_a.set_opponent_snapshot(snapshot)
        env_b.set_opponent_snapshot(snapshot)
        before = self._global_rng_state()
        run_a = self._history_after(env_a, seed=11)
        after = self._global_rng_state()
        self._assert_same_global_state(before, after)
        assert run_a == self._history_after(env_b, seed=11)
        assert any(player == 2 and kind != "end_turn" for kind, player in run_a[0])


# ==============================================================================
# Mask layout for MaskablePPO (critic-gaps-1)
# ==============================================================================


class TestMaskLayout:
    @pytest.mark.parametrize("space", SPACES)
    def test_action_masks_is_flat_bool_vector(self, space):
        env = _seat_one_env(action_space_type=space)
        masks = env.action_masks()
        assert masks.dtype == np.bool_ and masks.ndim == 1
        if space == "flat_discrete":
            assert masks.shape == (env.action_space.n,)
        else:
            assert masks.shape == (int(sum(env.action_space.nvec)),)
        np.testing.assert_array_equal(masks, np.concatenate(env.get_action_masks_tuple()))


# ==============================================================================
# Outcome accounting (rltrain-1 item 4, rlenv-4 terminal part)
# ==============================================================================


class TestOutcomeAccounting:
    def test_agent_win_on_its_own_move_is_recorded(self):
        reward_config = {"win": 300.0, "win_speed_bonus": 100.0}
        env = _seat_one_env(action_space_type="flat_discrete", reward_config=reward_config, max_turns=20)
        gs = env.unwrapped.game_state
        _place_unit(gs, "W", 5, 5, 1)
        _place_unit(gs, "W", 3, 4, 2)  # loser keeps a unit: an HQ capture, not an elimination
        gs.grid.get_tile(5, 5).health = 1

        _, _, terminated, _, info = env.step(_flat_index(env, [3, 0, 5, 5, 5, 5]))

        assert terminated and info["winner"] == 1 and info["end_reason"] == "hq_capture"
        remaining = 20 - gs.turn_number
        assert info["reward_breakdown"]["terminal"] == pytest.approx(300.0 + 100.0 * remaining / 20)
        assert env.stats["agent_wins"] == 1 and env.stats["total_games"] == 1
        assert env.stats["opponent_wins"] == 0 and env.stats["draws"] == 0
        assert env.get_win_rate() == 1.0

    def test_opponent_win_on_its_move_gets_base_env_terminal_accounting(self):
        env = _seat_one_env()
        base = env.unwrapped
        gs = base.game_state
        _place_unit(gs, "W", 0, 0, 2)
        _place_unit(gs, "W", 2, 1, 1)  # loser keeps a unit: an HQ capture, not an elimination
        gs.grid.get_tile(0, 0).health = 1
        # Script the opponent: seize the agent's HQ with the unit standing on it.
        env._get_opponent_action = lambda *_: np.array([3, 0, 0, 0, 0, 0])
        base._prev_potential = base._compute_potential()
        prev_potential = base._prev_potential

        _, _, terminated, _, info = env.step(_end_turn_action(env))

        assert terminated and info["winner"] == 2
        assert info["end_reason"] == "hq_capture"
        assert info["episode_stats"]["winner"] == 2
        assert info["reward_breakdown"]["terminal"] == base.reward_config["loss"]
        # Terminal step charges -Phi(s_prev) so the shaping stays policy-invariant.
        assert info["reward_breakdown"]["shaping_delta"] == pytest.approx(-prev_potential)
        assert env.stats["opponent_wins"] == 1 and env.stats["total_games"] == 1

    def test_draw_on_opponent_end_turn_is_scored_and_recorded(self):
        # The max_turns check runs when player 2 ends the round, i.e. on the
        # opponent's move when the agent is player 1.
        env = _seat_one_env(max_turns=1, action_space_type="multi_discrete")
        _, reward, terminated, _, info = env.step(END_TURN)

        assert terminated and info["winner"] is None
        assert info["end_reason"] == "max_turns_draw"
        assert info["reward_breakdown"]["terminal"] == env.unwrapped.reward_config["draw"]
        assert env.stats["draws"] == 1 and env.stats["total_games"] == 1

    def test_truncation_is_recorded(self):
        env = _seat_one_env(max_steps=2, action_space_type="multi_discrete")
        env.step(END_TURN)
        _, _, terminated, truncated, info = env.step(END_TURN)
        assert truncated and not terminated
        assert info["self_play_stats"]["total_games"] == 1
        assert info["self_play_stats"]["truncations"] == 1
        assert env.get_win_rate() == 0.0


# ==============================================================================
# Opponent pool (tests-3)
# ==============================================================================


class TestOpponentPoolRoundTrip:
    def test_add_model_sample_and_load_from_disk(self, tmp_path):
        env = make_self_play_env(map_file=MAP, swap_players=False, action_space_type="flat_discrete")
        model = _tiny_model(env)
        pool = OpponentPool(max_size=3, save_dir=str(tmp_path))

        params = pool.add_model(model, timestep=7, win_rate=0.6)

        assert params is not None and pool.size == 1
        assert params_checksum(params) == pytest.approx(_model_checksum(model))
        assert pool.sample_opponent(rng=np.random.default_rng(0)) is params
        assert (tmp_path / "opponent_7.zip").exists()

        reloaded = OpponentPool(max_size=3, save_dir=str(tmp_path))
        assert reloaded.load_from_disk() == 1
        assert reloaded.metadata[0]["timestep"] == 7
        assert params_checksum(reloaded.models[0]) == pytest.approx(params_checksum(params))

        # A pool member is what the opponent plays once an architecture is known.
        env.opponent_pool = reloaded
        env.set_opponent_snapshot(policy_snapshot(model))
        with torch.no_grad():
            for p in model.policy.parameters():
                p.add_(1.0)
        env.set_opponent_snapshot(policy_snapshot(model))
        env.reset(seed=0)
        described = env.describe_opponent()
        assert described["source"] == "pool"
        assert described["params_checksum"] == pytest.approx(params_checksum(params))

    def test_unloadable_parameters_are_not_added(self):
        class NoPolicy:
            pass

        pool = OpponentPool()
        assert pool.add_model(NoPolicy(), timestep=1) is None
        assert pool.size == 0


# ==============================================================================
# Vectorized envs and the callback (prior-2, rltrain-2, tests-3)
# ==============================================================================


class TestVecEnvWiring:
    def test_subproc_opponent_and_pool_updates_reach_workers(self):
        pool = OpponentPool(max_size=3)
        vec_env = make_self_play_vec_env(
            n_envs=2,
            map_file=MAP,
            use_subprocess=True,
            opponent_pool=pool,
            action_space_type="flat_discrete",
            max_steps=2,
        )
        try:
            assert type(vec_env).__name__ == "SubprocVecEnv"
            model = _tiny_model(vec_env)
            callback = SelfPlayCallback(vec_env, opponent_pool=pool, add_to_pool_freq=1, min_win_rate_for_pool=0.0, verbose=0)
            callback.init_callback(model)
            callback.on_training_start(locals(), globals())

            vec_env.reset()
            for described in vec_env.env_method("describe_opponent"):
                assert described["source"] == "latest"
                assert described["params_checksum"] == pytest.approx(_model_checksum(model))

            for _ in range(2):  # max_steps=2: every worker finishes an episode
                vec_env.step(np.array([_flat_end_turn_index(vec_env, i) for i in range(2)]))
            callback._add_to_pool()

            assert pool.size == 1
            assert [d["pool_size"] for d in vec_env.env_method("describe_opponent")] == [1, 1]
            assert sum(s["total_games"] for s in vec_env.env_method("get_self_play_stats")) == 2
        finally:
            vec_env.close()

    @pytest.mark.parametrize("use_subprocess", [True, False])
    def test_only_self_play_worker_processes_get_one_torch_thread(self, monkeypatch, use_subprocess):
        """--torch-threads limits the trainer only: each worker ran the opponent's policy on a thread per core.

        The workers' constructors are called here one by one, after setting
        two threads, instead of in worker processes: how many threads torch
        starts with there depends on the machine and on OMP_NUM_THREADS.
        """
        from reinforcetactics.rl import masking

        built: dict[str, Any] = {}
        monkeypatch.setattr(masking, "build_vec_env", lambda fns, **kwargs: built.update(fns=list(fns), **kwargs))
        make_self_play_vec_env(n_envs=3, bot_ratio=0.34, bot_opponent="noop", map_file=MAP, use_subprocess=use_subprocess)
        assert built["use_subprocess"] is use_subprocess

        before = torch.get_num_threads()
        threads = []
        try:
            for env_fn in built["fns"]:
                torch.set_num_threads(2)
                env_fn().close()
                threads.append(torch.get_num_threads())
        finally:
            torch.set_num_threads(before)
        # Two self-play workers, then the bot worker. In-process, the trainer's own count is left alone.
        assert threads == ([1, 1, 2] if use_subprocess else [2, 2, 2])

    def test_callback_raises_without_self_play_envs(self):
        bot_vec_env = make_maskable_vec_env(n_envs=1, map_file=MAP, opponent="noop", use_subprocess=False)
        model = _tiny_model(bot_vec_env)
        callback = SelfPlayCallback(bot_vec_env, verbose=0)
        callback.init_callback(model)
        with pytest.raises(ValueError, match="SelfPlayEnv"):
            callback.on_training_start(locals(), globals())
        with pytest.raises(ValueError):
            SelfPlayCallback(envs=[])

    def test_mixed_vec_env_targets_only_self_play_workers(self):
        vec_env = make_self_play_vec_env(
            n_envs=4, map_file=MAP, use_subprocess=False, bot_ratio=0.5, action_space_type="flat_discrete"
        )
        assert vec_env.env_is_wrapped(SelfPlayEnv) == [True, True, False, False]
        assert [e.unwrapped.opponent_type for e in vec_env.envs] == ["self", "self", "bot", "bot"]
        model = _tiny_model(vec_env)
        callback = SelfPlayCallback(vec_env, verbose=0)
        callback.init_callback(model)
        callback.on_training_start(locals(), globals())
        vec_env.reset()
        assert [e.describe_opponent()["source"] for e in vec_env.envs[:2]] == ["latest", "latest"]
        with pytest.raises(ValueError):
            make_self_play_vec_env(n_envs=2, map_file=MAP, use_subprocess=False, bot_ratio=0.1)


def _flat_end_turn_index(vec_env, i) -> int:
    masks = vec_env.env_method("action_masks", indices=[i])[0]
    # End turn is always the last entry of the legal list.
    return int(np.flatnonzero(masks)[-1])


# ==============================================================================
# MaskablePPO smoke test (critic-gaps-1, tests-3)
# ==============================================================================


@pytest.mark.parametrize("space", SPACES)
def test_maskable_ppo_learns_on_swapped_self_play_vec_env(space):
    vec_env = make_self_play_vec_env(
        n_envs=2, map_file=MAP, use_subprocess=False, swap_players=True, action_space_type=space, max_steps=16
    )
    model = _tiny_model(vec_env)
    callback = SelfPlayCallback(vec_env, update_freq=16, add_to_pool_freq=10**9, verbose=0)
    model.learn(128, callback=callback)

    assert model.num_timesteps >= 128
    assert all(d["source"] == "latest" for d in vec_env.env_method("describe_opponent"))
    assert sum(s["total_games"] for s in vec_env.env_method("get_self_play_stats")) >= 2


# ==============================================================================
# train_self_play.py (rltrain-2, consolidate-4)
# ==============================================================================


@pytest.fixture(scope="module")
def train_script():
    path = REPO_ROOT / "scripts" / "train" / "train_self_play.py"
    spec = importlib.util.spec_from_file_location("train_self_play_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestTrainSelfPlayScript:
    def test_config_env_section_is_honoured(self, train_script, tmp_path):
        cfg = tmp_path / "sp.yaml"
        cfg.write_text(
            "algorithm: self_play\n"
            "env:\n"
            f"  map_file: {MAP}\n"
            "  action_space_type: flat_discrete\n"
            "  max_flat_actions: 256\n"
            "  max_turns: 30\n"
            "  pad_to_size: [8, 8]\n"
            "  reward_config: {win: 500.0, draw: -50.0}\n"
            "  use_subprocess: false\n"
            "ppo:\n"
            "  gamma: 0.97\n"
            "self_play:\n"
            "  swap_players: false\n"
            "  mixed_training: true\n"
            "  bot_ratio: 0.5\n"
        )
        args = train_script.parse_args(["--config", str(cfg)])
        env_kwargs = train_script.build_env_kwargs(args)

        assert env_kwargs["map_file"] == MAP
        assert env_kwargs["action_space_type"] == "flat_discrete"
        assert env_kwargs["max_flat_actions"] == 256
        assert env_kwargs["max_turns"] == 30
        assert env_kwargs["pad_to_size"] == (8, 8)
        assert env_kwargs["reward_config"] == {"win": 500.0, "draw": -50.0}
        assert env_kwargs["gamma"] == 0.97
        assert args.subprocess is False and args.swap_players is False
        assert args.mode == "mixed" and args.bot_ratio == 0.5

        # Command-line flags still win over the file.
        args = train_script.parse_args(
            ["--config", str(cfg), "--action-space", "multi_discrete", "--swap-players", "--mode", "self-play"]
        )
        assert args.action_space_type == "multi_discrete"
        assert args.swap_players is True and args.mode == "self-play"

    def test_swap_players_can_be_disabled_from_cli(self, train_script):
        assert train_script.parse_args([]).swap_players is True
        assert train_script.parse_args(["--no-swap-players"]).swap_players is False

    def test_mixed_mode_trains_end_to_end(self, train_script, tmp_path):
        args = train_script.parse_args(
            [
                "--mode", "mixed", "--bot-ratio", "0.5", "--n-envs", "2", "--no-subprocess",
                "--map-file", MAP, "--action-space", "flat_discrete", "--max-steps", "16",
                "--total-timesteps", "64", "--n-steps", "32", "--batch-size", "32", "--n-epochs", "1",
                "--eval-freq", "64", "--n-eval-episodes", "1", "--checkpoint-freq", "1000",
                "--use-opponent-pool", "--add-to-pool-freq", "64", "--min-win-rate-for-pool", "0",
                "--no-progress-bar", "--device", "cpu", "--log-dir", str(tmp_path),
            ]
        )  # fmt: skip
        log_dir = train_script.train_self_play(args)
        assert log_dir.name.startswith("mixed_training_")
        assert (log_dir / "final_model.zip").exists()
        assert (log_dir / "final_stats.json").exists()
        assert (log_dir / "best_model" / "best_model.zip").exists()
        row = json.loads((log_dir / "eval" / "outcomes.jsonl").read_text())
        assert row["deterministic"] and row["saved_best"]
        assert row["seats"] == [1, 2] and row["episodes"] == 2
        with np.load(log_dir / "eval" / "evaluations.npz") as archive:
            assert list(archive["timesteps"]) == [64]
            np.testing.assert_array_equal(archive["results"][0], row["rewards"])
        assert not list(log_dir.rglob("*.partial"))

    def test_best_self_play_checkpoint_prefers_wins_over_shaping(self, train_script, tmp_path, monkeypatch):
        args = train_script.parse_args(["--eval-freq", "10", "--n-eval-episodes", "1"])
        callback = train_script.SelfPlayEvalCallback(None, tmp_path, args, start_step=0)
        callback.model = Mock()
        callback.model.save.side_effect = lambda path: Path(path).write_text(str(callback.num_timesteps))
        results = iter([(2, -5.0), (0, 10.0)])

        def evaluate(**kwargs):
            wins, reward = next(results)
            return {
                "wins": wins,
                "losses": 2 - wins,
                "draws": 0,
                "win_rate": wins / 2,
                "avg_reward": reward,
                "std_reward": 0.0,
                "avg_turns": 1.0,
                "avg_length": 1.0,
                "rewards": [reward, reward],
                "lengths": [1, 1],
            }

        monkeypatch.setattr(callback, "_evaluate", evaluate)
        for step in (10, 20):
            callback.num_timesteps = step
            callback._on_step()

        assert (tmp_path / "best_model" / "best_model.zip").read_text() == "10"
        assert [row["saved_best"] for row in callback.results] == [True, False]


# ==============================================================================
# train_self_play.py: the run directory, its records, stop signals and resume
# ==============================================================================

TINY_RUN = [
    "--n-envs", "1", "--no-subprocess", "--map-file", MAP, "--action-space", "flat_discrete", "--max-flat-actions", "64",
    "--max-steps", "16", "--n-steps", "32", "--batch-size", "32", "--n-epochs", "1", "--eval-freq", "100000",
    "--n-eval-episodes", "1", "--checkpoint-freq", "100000", "--no-progress-bar", "--device", "cpu",
    "--policy-kwargs", '{"net_arch": [8]}',
]  # fmt: skip


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def finished_run(train_script, tmp_path_factory):
    """A 64-step self-play run that ran to its end."""
    log_dir = tmp_path_factory.mktemp("finished")
    args = train_script.parse_args([*TINY_RUN, "--total-timesteps", "64", "--seed", "3", "--log-dir", str(log_dir)])
    return train_script.run_self_play(args, argv=["train_self_play.py", "--seed", "3"])


@pytest.fixture
def stop_signals():
    """Put the SIGTERM / SIGINT handlers back (the tests below raise the signals for real)."""
    import signal

    saved = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    yield
    for signum, handler in saved.items():
        signal.signal(signum, handler)


class TestTrainSelfPlayRun:
    def test_a_run_records_what_it_is_and_how_it_ended(self, finished_run):
        """config.json was a bare vars(args); nothing said whether the run finished, and final_stats held the flag."""
        import re

        run_dir = finished_run.run_dir
        assert re.fullmatch(r"self_play_\d{8}T\d{6}Z_s3", run_dir.name)
        assert (finished_run.status, finished_run.exit_code) == ("completed", 0)

        record = _json(run_dir / "config.json")
        assert (record["seed"], record["total_timesteps"], record["n_envs"]) == (3, 64, 1)  # the arguments, flat
        assert record["env_kwargs"]["map_file"] == MAP and record["ignored_config_fields"] == []
        assert "resume" not in record
        provenance = record["provenance"]
        assert provenance["trainer"] == "train_self_play.py" and provenance["argv"] == ["train_self_play.py", "--seed", "3"]
        assert set(provenance) >= {"created_at", "git", "libraries", "pid", "host"}

        status = _json(run_dir / "run_status.json")
        assert status["status"] == "completed" and status["exit_code"] == 0
        assert (status["start_num_timesteps"], status["total_timesteps"]) == (0, 64)
        assert (status["trained_timesteps"], status["requested_timesteps"]) == (64, 64)
        assert status["model"] == "final_model.zip"
        stats = _json(run_dir / "final_stats.json")
        assert (stats["status"], stats["total_timesteps"], stats["trained_timesteps"]) == ("completed", 64, 64)
        assert not (run_dir / "interrupted_model.zip").exists()
        assert not list(run_dir.rglob("*.partial"))

    def test_runs_started_in_the_same_second_do_not_share_a_directory(self, train_script, tmp_path, monkeypatch):
        """Both used to write <log-dir>/self_play_<second>: one config.json, one final_model.zip, whoever came last."""
        from datetime import UTC, datetime

        from reinforcetactics.experiments import run_context

        class SameSecond(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime(2026, 12, 19, 3, 4, 30, tzinfo=UTC)

        monkeypatch.setattr(run_context, "datetime", SameSecond)
        argv = [*TINY_RUN, "--total-timesteps", "32", "--log-dir", str(tmp_path)]
        first = train_script.train_self_play(train_script.parse_args([*argv, "--seed", "1"]))
        second = train_script.train_self_play(train_script.parse_args([*argv, "--seed", "1"]))
        third = train_script.train_self_play(train_script.parse_args([*argv, "--seed", "2"]))

        assert [p.name for p in (first, second, third)] == [
            "self_play_20261219T030430Z_s1",
            "self_play_20261219T030430Z_s1_2",
            "self_play_20261219T030430Z_s2",
        ]
        assert all((p / "final_model.zip").is_file() and (p / "config.json").is_file() for p in (first, second, third))

    def test_a_run_that_dies_building_its_envs_says_what_it_was_and_that_it_failed(self, train_script, tmp_path, monkeypatch):
        """config.json was written only once the model existed, and nothing recorded the failure."""

        def no_envs(*args, **kwargs):
            raise RuntimeError("no envs today")

        monkeypatch.setattr(train_script, "make_self_play_vec_env", no_envs)
        args = train_script.parse_args([*TINY_RUN, "--total-timesteps", "64", "--log-dir", str(tmp_path)])
        with pytest.raises(RuntimeError, match="no envs today"):
            train_script.train_self_play(args)

        (run_dir,) = tmp_path.iterdir()
        assert _json(run_dir / "config.json")["provenance"]["trainer"] == "train_self_play.py"
        status = _json(run_dir / "run_status.json")
        assert (status["status"], status["exit_code"]) == ("failed", 1)
        assert status["error"] == {"type": "RuntimeError", "message": "no envs today"}

    def test_a_crash_while_training_saves_no_final_model(self, train_script, tmp_path, monkeypatch):
        monkeypatch.setattr(MaskablePPO, "learn", Mock(side_effect=RuntimeError("boom")))
        args = train_script.parse_args([*TINY_RUN, "--total-timesteps", "64", "--log-dir", str(tmp_path)])
        with pytest.raises(RuntimeError, match="boom"):
            train_script.train_self_play(args)

        (run_dir,) = tmp_path.iterdir()
        status = _json(run_dir / "run_status.json")
        assert status["status"] == "failed" and status["error"]["type"] == "RuntimeError"
        assert (status["start_num_timesteps"], status["total_timesteps"], status["trained_timesteps"]) == (0, 0, 0)
        assert not list(run_dir.glob("*_model.zip")) and not list(run_dir.glob("*_stats.json"))

    def test_sigterm_saves_the_model_and_exits_143(self, train_script, tmp_path, monkeypatch, stop_signals, caplog):
        """SIGTERM used to kill the run: exit 143 with only config.json and a tensorboard file left."""
        import signal

        class TermAtStep40(train_script.StopTrainingCallback):
            def _on_step(self) -> bool:
                if self.num_timesteps == 40:
                    signal.raise_signal(signal.SIGTERM)
                return super()._on_step()

        monkeypatch.setattr(train_script, "StopTrainingCallback", TermAtStep40)
        config = tmp_path / "run.yaml"
        config.write_text("algorithm: self_play\n", encoding="utf-8")
        logs = tmp_path / "logs"
        with caplog.at_level("WARNING"):
            code = train_script.main(
                ["--config", str(config), *TINY_RUN, "--total-timesteps", "100000", "--log-dir", str(logs)]
            )

        assert code == 143
        (run_dir,) = logs.iterdir()
        status = _json(run_dir / "run_status.json")
        assert (status["status"], status["exit_code"]) == ("interrupted", 143)
        assert status["signal"] == {"number": 15, "name": "SIGTERM"} and status["forced"] is False
        assert (status["model"], status["total_timesteps"]) == ("interrupted_model.zip", 40)
        assert (status["trained_timesteps"], status["requested_timesteps"]) == (40, 100000)
        assert MaskablePPO.load(run_dir / "interrupted_model.zip", device="cpu").num_timesteps == 40
        assert _json(run_dir / "interrupted_stats.json")["status"] == "interrupted"
        # The budget is this run's own, so the message gives the steps it had left. Its settings are not the
        # checkpoint's, so the message names the config too.
        assert f"--config {config} --resume-from {run_dir / 'interrupted_model.zip'} --total-timesteps 99960" in caplog.text
        # Nothing that says "finished".
        assert not (run_dir / "final_model.zip").exists() and not (run_dir / "final_stats.json").exists()

    def test_ctrl_c_whose_workers_died_still_saves(self, train_script, tmp_path, monkeypatch, stop_signals):
        """A terminal's Ctrl-C reaches the env workers too: the next env step then fails on a broken pipe."""
        import signal

        learn = MaskablePPO.learn

        def learn_then_lose_the_workers(self, *args, **kwargs):
            signal.raise_signal(signal.SIGINT)
            learn(self, *args, **kwargs)  # stops at its first step
            raise BrokenPipeError("worker gone")

        monkeypatch.setattr(MaskablePPO, "learn", learn_then_lose_the_workers)
        monkeypatch.setattr(
            train_script.SelfPlayCallback, "_get_average_win_rate", Mock(side_effect=BrokenPipeError("worker gone"))
        )
        args = train_script.parse_args([*TINY_RUN, "--total-timesteps", "100000", "--log-dir", str(tmp_path)])
        run = train_script.run_self_play(args)

        assert (run.status, run.exit_code) == ("interrupted", 130)
        assert (run.run_dir / "interrupted_model.zip").is_file()
        assert _json(run.run_dir / "interrupted_stats.json")["final_win_rate"] is None

    def test_a_broken_pipe_without_a_stop_request_is_a_failure(self, train_script, tmp_path, monkeypatch):
        monkeypatch.setattr(MaskablePPO, "learn", Mock(side_effect=BrokenPipeError("worker gone")))
        args = train_script.parse_args([*TINY_RUN, "--total-timesteps", "64", "--log-dir", str(tmp_path)])
        with pytest.raises(BrokenPipeError):
            train_script.train_self_play(args)
        (run_dir,) = tmp_path.iterdir()
        assert _json(run_dir / "run_status.json")["status"] == "failed"
        assert not (run_dir / "interrupted_model.zip").exists()

    def test_resume_trains_the_budget_on_top_of_the_checkpoint(self, train_script, finished_run, tmp_path):
        """--total-timesteps is additional steps: 32 more on a checkpoint that already has 64, twice the budget.

        The bootstrap to self-play hand-off resumes a checkpoint that
        carries the curriculum's whole step count with the config's own
        total_timesteps. Reading the budget as the total to reach refused
        that run (or cut it short); the counter and schedules still continue.
        """
        checkpoint = finished_run.run_dir / "final_model.zip"
        assert MaskablePPO.load(checkpoint, device="cpu").num_timesteps == 64
        args = train_script.parse_args(
            [*TINY_RUN, "--resume-from", str(checkpoint), "--total-timesteps", "32", "--log-dir", str(tmp_path)]
        )
        run = train_script.run_self_play(args)

        assert MaskablePPO.load(run.run_dir / "final_model.zip", device="cpu").num_timesteps == 96
        stats = _json(run.run_dir / "final_stats.json")
        assert (stats["start_num_timesteps"], stats["total_timesteps"]) == (64, 96)
        assert (stats["trained_timesteps"], stats["requested_timesteps"]) == (32, 32)
        status = _json(run.run_dir / "run_status.json")
        assert (status["status"], status["start_num_timesteps"], status["total_timesteps"]) == ("completed", 64, 96)
        assert (status["trained_timesteps"], status["requested_timesteps"]) == (32, 32)
        record = _json(run.run_dir / "config.json")
        assert record["resume"] == {"from": str(checkpoint), "start_num_timesteps": 64, "opponent_pool": None}
        assert record["provenance"]["trainer"] == "train_self_play.py" and "requested_ppo" in record
        assert run.run_dir.parent == tmp_path  # a run directory of its own, not the checkpoint's

    def test_help_says_the_resume_budget_is_additional(self, train_script, capsys):
        with pytest.raises(SystemExit):
            train_script.parse_args(["--help"])
        text = " ".join(capsys.readouterr().out.split())
        assert "With --resume-from they are ADDITIONAL steps" in text
        assert "trains --total-timesteps more steps in a new run directory" in text

    def test_an_interrupted_run_finishes_with_the_steps_it_had_left(self, train_script, tmp_path, monkeypatch, stop_signals):
        """Stop at 40 of 96, then resume with the 56 the stop message names: the model ends at the first run's 96."""
        import signal

        class TermAtStep40(train_script.StopTrainingCallback):
            def _on_step(self) -> bool:
                if self.num_timesteps == 40:
                    signal.raise_signal(signal.SIGTERM)
                return super()._on_step()

        with monkeypatch.context() as patch:
            patch.setattr(train_script, "StopTrainingCallback", TermAtStep40)
            args = train_script.parse_args([*TINY_RUN, "--total-timesteps", "96", "--log-dir", str(tmp_path / "a")])
            first = train_script.run_self_play(args)
        status = _json(first.run_dir / "run_status.json")
        assert (first.exit_code, status["trained_timesteps"], status["requested_timesteps"]) == (143, 40, 96)

        left = status["requested_timesteps"] - status["trained_timesteps"]
        args = train_script.parse_args(
            [*TINY_RUN, "--resume-from", str(first.run_dir / "interrupted_model.zip"), "--total-timesteps", str(left),
             "--log-dir", str(tmp_path / "b")]
        )  # fmt: skip
        second = train_script.run_self_play(args)
        assert (second.status, second.exit_code) == ("completed", 0)
        # 40 + 56, rounded up to the rollout boundary (n_steps 32): 40 + 64.
        assert MaskablePPO.load(second.run_dir / "final_model.zip", device="cpu").num_timesteps == 104
        assert _json(second.run_dir / "final_stats.json")["start_num_timesteps"] == 40

    def test_a_resume_with_no_pool_to_restore_starts_it_empty_and_says_so(self, train_script, finished_run, tmp_path, caplog):
        checkpoint = finished_run.run_dir / "final_model.zip"  # a run without a pool: no opponent_pool/ next to it
        args = train_script.parse_args(
            [*TINY_RUN, "--resume-from", str(checkpoint), "--total-timesteps", "32", "--use-opponent-pool",
             "--log-dir", str(tmp_path)]
        )  # fmt: skip
        with caplog.at_level("WARNING"):
            run = train_script.run_self_play(args)
        assert _json(run.run_dir / "config.json")["resume"]["opponent_pool"] == "fresh"
        assert "No opponent pool to restore" in caplog.text and "The pool starts empty" in caplog.text

    def test_env_kwargs_are_the_configs_mapping(self, train_script):
        """One mapping (EnvConfig.to_env_kwargs) instead of a hand-written dict a new field had to be added to."""
        from reinforcetactics.rl.config import TrainingConfig

        args = train_script.parse_args(
            ["--map-file", MAP, "--enabled-units", "W,M", "--pad-to-size", "8", "8", "--gamma", "0.9"]
        )
        env_kwargs = train_script.build_env_kwargs(args)
        expected = TrainingConfig().env.to_env_kwargs(exclude=("opponent", "opponent_kwargs"))
        assert set(env_kwargs) == set(expected) | {"gamma"}
        assert env_kwargs["enabled_units"] == ["W", "M"] and env_kwargs["pad_to_size"] == (8, 8)
        assert env_kwargs["gamma"] == 0.9 and env_kwargs["flat_action_version"] is not None
        assert train_script.training_config(args).env.enabled_units == ["W", "M"]
        # Arguments changed after parsing still reach the envs.
        args.max_turns = 12
        assert train_script.build_env_kwargs(args)["max_turns"] == 12


def test_stop_training_callback_ends_learn_once_asked():
    from reinforcetactics.rl.callbacks import StopTrainingCallback

    asked = [False]
    callback = StopTrainingCallback(lambda: asked[0])
    assert callback._on_step() is True
    asked[0] = True
    assert callback._on_step() is False
