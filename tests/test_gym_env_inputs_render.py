"""StrategyGameEnv: action inputs, engine exceptions and rendering (review env-4, env-10, env-verify-5)."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from reinforcetactics.rl.gym_env import StrategyGameEnv, flat_action_table
from reinforcetactics.rl.masking import make_maskable_env, make_maskable_vec_env

MAP = "maps/1v1/beginner.csv"
END_TURN = np.array([5, 0, 0, 0, 0, 0])


def _env(action_space_type: str = "multi_discrete", **kwargs) -> StrategyGameEnv:
    env = StrategyGameEnv(map_file=MAP, opponent="noop", action_space_type=action_space_type, **kwargs)
    env.reset(seed=0)
    return env


def _first_action(env: StrategyGameEnv, action_type: int) -> np.ndarray:
    table = flat_action_table(env.game_state, env.agent_player, sys.maxsize, version=env.flat_action_version)
    return np.array(next(a for a in table.actions if a[0] == action_type))


# ---------------------------------------------------------------------------
# env-10: the dead hierarchical action space is gone; action inputs are checked
# ---------------------------------------------------------------------------


class TestRemovedHierarchicalActionSpace:
    @pytest.mark.parametrize("kwargs", [{"hierarchical": True}, {"goal_space_size": 8}])
    def test_the_env_no_longer_takes_the_keywords(self, kwargs):
        with pytest.raises(TypeError, match=next(iter(kwargs))):
            StrategyGameEnv(map_file=MAP, **kwargs)

    @pytest.mark.parametrize("factory", [make_maskable_env, make_maskable_vec_env])
    def test_the_factories_reject_them_by_name(self, factory):
        with pytest.raises(TypeError, match="hierarchical"):
            factory(map_file=MAP, hierarchical=True)

    def test_an_unknown_action_space_type_is_an_error(self):
        """It used to build the multi_discrete space without a word."""
        with pytest.raises(ValueError, match="action_space_type"):
            StrategyGameEnv(map_file=MAP, action_space_type="hierarchical")


class TestActionInputs:
    @pytest.mark.parametrize("action_type", [10, 12, -1, 99])
    def test_an_unknown_action_type_is_an_invalid_action(self, action_type):
        """It fell through every branch and came back as a valid, free step."""
        env = _env()
        gold = env.game_state.player_gold[1]
        _, reward, _, _, info = env.step(np.array([action_type, 0, 0, 0, 0, 0]))
        assert info["valid_action"] is False
        assert info["reward_breakdown"]["invalid_penalty"] == env.reward_config["invalid_action"]
        assert reward == pytest.approx(sum(info["reward_breakdown"].values()))
        assert env.episode_stats["invalid_actions"] == 1
        assert env.game_state.current_player == 1 and env.game_state.player_gold[1] == gold

    def test_execute_game_action_reports_it_too(self):
        env = _env()
        action = {"action_type": 12, "unit_type": "W", "from_pos": (0, 0), "to_pos": (0, 0)}
        assert env.execute_game_action(action, 1) == ({"action_type": 12}, False)

    def test_an_engine_refusal_is_still_an_ordinary_invalid_action(self):
        """multi_discrete masks over-approximate: a move from an empty cell is sampled, refused and penalised."""
        env = _env()
        _, _, _, _, info = env.step(np.array([1, 0, 3, 3, 3, 4]))
        assert info["valid_action"] is False
        assert info["reward_breakdown"]["invalid_penalty"] == env.reward_config["invalid_action"]

    @pytest.mark.parametrize("wrap", [int, np.int64, lambda i: np.array(i), lambda i: np.array([i]), lambda i: [i]])
    def test_a_flat_index_may_be_a_scalar_or_a_one_element_array(self, wrap):
        """``int(np.array([i]))`` is a TypeError on NumPy 2; a 0-d array (what SB3 sends) always worked."""
        reference, env = _env("flat_discrete"), _env("flat_discrete")
        index = int(np.flatnonzero(env.action_masks()[0])[0])
        expected_obs, expected_reward, *_, expected_info = reference.step(index)
        obs, reward, *_, info = env.step(wrap(index))
        assert info["valid_action"] and info["action_type"] == expected_info["action_type"]
        assert reward == expected_reward
        for key in obs:
            np.testing.assert_array_equal(obs[key], expected_obs[key], err_msg=key)

    def test_a_flat_index_outside_the_table_is_invalid_not_an_error(self):
        env = _env("flat_discrete")
        _, _, _, _, info = env.step(env.max_flat_actions - 1)
        assert info["valid_action"] is False
        assert info["action_type"] == StrategyGameEnv.INVALID_FLAT_INDEX_ACTION_TYPE

    @pytest.mark.parametrize(
        ("action_space_type", "action"),
        [
            ("flat_discrete", END_TURN),  # a multi_discrete vector: element 0 used to be taken as the index
            ("flat_discrete", []),
            ("multi_discrete", 5),
            ("multi_discrete", [5, 0, 0]),
            ("multi_discrete", np.zeros((2, 6), dtype=int)),
        ],
    )
    def test_an_action_of_the_wrong_shape_is_an_error(self, action_space_type, action):
        env = _env(action_space_type)
        with pytest.raises(ValueError, match=f"{action_space_type} action must hold"):
            env.step(action)
        assert env.current_step == 0  # nothing ran


# ---------------------------------------------------------------------------
# env-verify-5: an engine exception is a bug, not an invalid action
# ---------------------------------------------------------------------------


class TestEngineExceptionsPropagate:
    """``execute_game_action`` caught ValueError / KeyError / IndexError (and, in a final clause, every other
    Exception but TypeError and AttributeError) and returned ``is_valid=False``: an engine failure was charged to
    the policy as a -10 invalid action and counted with the mask misses. The engine refuses an illegal action by
    returning (``ActionResult.accepted``), so nothing legitimate is lost by letting exceptions out.
    """

    @pytest.mark.parametrize("error", [ValueError, KeyError, IndexError, RuntimeError, ZeroDivisionError])
    @pytest.mark.parametrize("action_space_type", ["multi_discrete", "flat_discrete"])
    def test_step_raises_what_the_engine_raised(self, monkeypatch, action_space_type, error):
        env = _env(action_space_type)
        create = _first_action(env, 0)
        action = create if action_space_type == "multi_discrete" else 0
        if action_space_type == "flat_discrete":
            env.action_masks()
            assert int(env._current_actions[0][0]) != 5  # index 0 is a real action, so the engine is called

        def broken(kind, payload):
            raise error("engine bug")

        monkeypatch.setattr(env.game_state, "apply_action", broken)
        with pytest.raises(error, match="engine bug"):
            env.step(action)
        assert env.episode_stats["invalid_actions"] == 0

    def test_the_self_play_opponent_path_raises_too(self, monkeypatch):
        env = _env()
        monkeypatch.setattr(env.game_state, "apply_action", lambda kind, payload: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            env.execute_game_action(env._encode_action(_first_action(env, 0)), 1)

    def test_no_in_space_or_out_of_range_input_makes_the_engine_raise(self):
        """What the removed handler could have been for: every action type against cells on and off the board."""
        env = _env(max_steps=10_000)
        env.step(_first_action(env, 0))
        env.step(END_TURN)
        unit = next(u for u in env.game_state.units if u.player == 1)
        cells = [(unit.x, unit.y), (0, 0), (99, 99), (-1, -1), (unit.x, -7)]
        for action_type in range(12):
            for from_x, from_y in cells:
                for to_x, to_y in cells:
                    for unit_type in (0, 7):
                        _, _, terminated, truncated, info = env.step([action_type, unit_type, from_x, from_y, to_x, to_y])
                        assert not (terminated or truncated)
                        if action_type >= 10:
                            assert info["valid_action"] is False


# ---------------------------------------------------------------------------
# env-4: render()
# ---------------------------------------------------------------------------


def _colours(frame: np.ndarray) -> int:
    return len(np.unique(frame.reshape(-1, 3), axis=0))


class TestRender:
    @pytest.fixture(autouse=True)
    def _no_window(self, monkeypatch):
        monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    def test_rgb_array_draws_the_current_state(self):
        """render() returned the surface without drawing to it: one flat colour, the same after every step."""
        env = StrategyGameEnv(
            map_file=MAP, opponent="noop", max_steps=10, render_mode="rgb_array", action_space_type="multi_discrete"
        )
        try:
            env.reset(seed=3)
            before = env.render()
            assert before.dtype == np.uint8 and before.ndim == 3 and before.shape[2] == 3
            assert _colours(before) > 1
            np.testing.assert_array_equal(env.render(), before)  # same state, same frame

            _, _, _, _, info = env.step(_first_action(env, 0))
            assert info["valid_action"]
            after = env.render()
            assert after.shape == before.shape
            assert (after != before).any()

            env.reset(seed=3)
            assert env.renderer.game_state is env.game_state
            np.testing.assert_array_equal(env.render(), before)
        finally:
            env.close()

    def test_rgb_array_is_the_board_alone_and_opens_no_window(self):
        env = StrategyGameEnv(map_file=MAP, opponent="noop", render_mode="rgb_array")
        try:
            assert env.renderer.has_hud_panel is False
            height, width, _ = env.render().shape
            assert height % env.grid_height == 0 and width % env.grid_width == 0
            assert height // env.grid_height == width // env.grid_width  # square tiles, nothing but the board
        finally:
            env.close()

    def test_human_mode_presents_the_frame(self, monkeypatch):
        """Renderer.render() leaves the flip to its caller, and the env never flipped: the window stayed black."""
        import pygame

        env = StrategyGameEnv(map_file=MAP, opponent="noop", render_mode="human")
        try:
            env.reset(seed=3)
            assert env.renderer.has_hud_panel is True
            calls: list[str] = []
            monkeypatch.setattr(env.renderer, "render", lambda: calls.append("draw"))
            monkeypatch.setattr(pygame.event, "pump", lambda: calls.append("pump"))
            monkeypatch.setattr(pygame.display, "flip", lambda: calls.append("flip"))
            assert env.render() is None
            assert calls == ["draw", "pump", "flip"]
        finally:
            env.close()

    def test_without_a_render_mode_nothing_is_built_or_drawn(self):
        env = StrategyGameEnv(map_file=MAP, opponent="noop")
        assert env.renderer is None and env.render() is None
        env.reset(seed=0)
        assert env.renderer is None

    def test_an_unknown_render_mode_is_an_error(self):
        with pytest.raises(ValueError, match="render_mode"):
            StrategyGameEnv(map_file=MAP, render_mode="ansi")
