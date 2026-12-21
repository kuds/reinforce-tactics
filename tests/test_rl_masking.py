"""Tests for reinforcetactics.rl.masking targeting previously uncovered paths."""

import numpy as np
import pytest

from reinforcetactics.core.unit import Unit
from reinforcetactics.rl.evaluation import ACTION_TYPE_NAMES
from reinforcetactics.rl.gym_env import UNIT_TYPE_TO_IDX, StrategyGameEnv
from reinforcetactics.rl.masking import (
    ActionMaskedEnv,
    make_maskable_env,
    make_maskable_vec_env,
    validate_action_mask,
)

MAP = "maps/1v1/beginner.csv"


class TestActionMaskedEnvBasics:
    def test_delegates_attribute_access(self):
        base = StrategyGameEnv(opponent="random", render_mode=None)
        wrapped = ActionMaskedEnv(base)
        # grid_width is on the base env; wrapper should pass through
        assert wrapped.grid_width == base.grid_width
        assert wrapped.grid_height == base.grid_height
        wrapped.close()

    def test_masking_stats_are_gone(self):
        """The wrapper's stats never counted a masked action (review env-8); the env's ``episode_stats`` do."""
        with pytest.raises(TypeError):
            ActionMaskedEnv(StrategyGameEnv(opponent="random", render_mode=None), track_stats=True)
        with pytest.raises(TypeError, match="track_stats"):
            make_maskable_env(opponent="random", track_stats=True)
        assert not hasattr(ActionMaskedEnv, "get_masking_stats")


class TestMakeMaskableEnv:
    def test_default_construction(self):
        env = make_maskable_env(opponent="random")
        env.reset()
        masks = env.action_masks()
        assert isinstance(masks, np.ndarray)
        assert masks.dtype == np.bool_
        env.close()

    def test_flat_discrete_mode(self):
        env = make_maskable_env(
            opponent="random",
            action_space_type="flat_discrete",
            max_flat_actions=128,
        )
        env.reset()
        # In flat mode, action_masks() still returns a 1D bool array
        masks = env.action_masks()
        assert masks.ndim == 1
        env.close()

    def test_max_turns_threaded_to_underlying_env(self):
        """make_maskable_env should forward max_turns to StrategyGameEnv
        and onto the underlying GameState."""
        wrapped = make_maskable_env(opponent="random", max_turns=11)
        # ActionMaskedEnv delegates attr access to the wrapped StrategyGameEnv
        assert wrapped.max_turns == 11
        assert wrapped.game_state.max_turns == 11
        wrapped.close()

    def test_max_turns_default_none(self):
        wrapped = make_maskable_env(opponent="random")
        assert wrapped.max_turns is None
        assert wrapped.game_state.max_turns is None
        wrapped.close()


class TestMakeMaskableVecEnv:
    def test_dummy_vec_env_single(self):
        vec = make_maskable_vec_env(n_envs=1, opponent="random", use_subprocess=False)
        obs = vec.reset()
        assert obs is not None
        vec.close()

    def test_dummy_vec_env_multiple(self):
        vec = make_maskable_vec_env(n_envs=2, opponent="random", use_subprocess=False)
        obs = vec.reset()
        assert obs is not None
        vec.close()

    def test_max_turns_threaded_to_each_subenv(self):
        """make_maskable_vec_env should forward max_turns to every sub-env."""
        vec = make_maskable_vec_env(
            n_envs=2,
            opponent="random",
            use_subprocess=False,
            max_turns=9,
        )
        # Sub-envs are Monitor(ActionMaskedEnv(StrategyGameEnv)); gymnasium
        # 1.x wrappers don't implicitly forward attributes, so go through
        # the VecEnv API (get_attr uses get_wrapper_attr, which walks the
        # wrapper stack) and .unwrapped for the base env.
        assert vec.get_attr("max_turns") == [9, 9]
        for sub in vec.envs:
            assert sub.unwrapped.game_state.max_turns == 9
        vec.close()


def _masked_action(env, rng):
    """A random action the env's current mask allows."""
    mask = env.get_wrapper_attr("action_masks")()
    if env.unwrapped.action_space_type == "flat_discrete":
        return int(rng.choice(np.flatnonzero(mask)))
    action, offset = [], 0
    for size in env.unwrapped.action_space.nvec:
        action.append(int(rng.choice(np.flatnonzero(mask[offset : offset + size]))))
        offset += size
    return np.array(action)


class TestValidateActionMask:
    """``validate_action_mask`` on what the factories return (review env-8).

    It used to index the wrapper's concatenated mask as if it were the base
    env's tuple, so it raised IndexError on every env ``make_maskable_env``
    built, and it looked purchases up under ``create`` (the engine's key is
    ``create_unit``), so they were never checked.
    """

    MODES = ("multi_discrete", "flat_discrete")

    @pytest.mark.parametrize("mode", MODES)
    @pytest.mark.parametrize("seat", [1, 2])
    def test_factory_envs_validate(self, mode, seat):
        env = make_maskable_env(map_file=MAP, opponent="simple", action_space_type=mode, agent_seat=seat, seed=0)
        result = validate_action_mask(env)
        assert result["valid"] is True, result["errors"]
        assert result["errors"] == []
        # The opening position: purchases and end_turn, nothing else.
        summary = result["mask_summary"]
        assert set(summary) == set(ACTION_TYPE_NAMES)
        assert summary["create_unit"] == {
            "mask_enabled": True,
            "has_legal_actions": True,
            "n_legal": len(env.unwrapped.game_state.get_legal_actions(player=seat)["create_unit"]),
        }
        assert summary["end_turn"] == {"mask_enabled": True, "has_legal_actions": True, "n_legal": 1}
        assert summary["move"] == {"mask_enabled": False, "has_legal_actions": False, "n_legal": 0}
        env.close()

    @pytest.mark.parametrize("mode", MODES)
    def test_every_wrapper_depth(self, mode):
        from reinforcetactics.rl.self_play import make_self_play_env

        kwargs = {"map_file": MAP, "action_space_type": mode}
        vec = make_maskable_vec_env(n_envs=1, opponent="simple", use_subprocess=False, **kwargs)
        for env in (
            StrategyGameEnv(opponent="simple", **kwargs),
            make_maskable_env(opponent="simple", **kwargs),
            vec.envs[0],  # Monitor(ActionMaskedEnv(StrategyGameEnv))
            make_self_play_env(**kwargs),
        ):
            env.reset(seed=0)
            assert validate_action_mask(env)["valid"] is True

    @pytest.mark.parametrize("mode", MODES)
    def test_stays_valid_through_play(self, mode):
        """Moves, attacks and seizes come up as the game goes on; the mask keeps matching the engine."""
        env = make_maskable_env(map_file=MAP, opponent="simple", action_space_type=mode, agent_seat="random", seed=3)
        rng = np.random.default_rng(3)
        seen = set()
        for _ in range(150):
            _, _, terminated, truncated, _ = env.step(_masked_action(env, rng))
            if terminated or truncated:
                env.reset()
            result = validate_action_mask(env)
            assert result["valid"] is True, result["errors"]
            seen |= {name for name, entry in result["mask_summary"].items() if entry["has_legal_actions"]}
        assert {"create_unit", "move", "end_turn"} <= seen

    def test_multi_discrete_reports_the_over_approximation(self):
        env = make_maskable_env(map_file=MAP, opponent="simple", seed=0, action_space_type="multi_discrete")
        result = validate_action_mask(env)
        assert result["valid"] is True
        assert len(result["warnings"]) == 1 and "over-approximate" in result["warnings"][0]
        flat = make_maskable_env(map_file=MAP, opponent="simple", action_space_type="flat_discrete", seed=0)
        assert validate_action_mask(flat)["warnings"] == []

    def test_multi_discrete_detects_a_masked_out_purchase(self, monkeypatch):
        """The check the ``create`` key used to skip."""
        env = make_maskable_env(map_file=MAP, opponent="simple", seed=0, action_space_type="multi_discrete")
        base = env.unwrapped
        real = base.action_masks

        def without_purchases():
            masks = real()
            masks[0][0] = False
            return masks

        monkeypatch.setattr(base, "action_masks", without_purchases)
        result = validate_action_mask(env)
        assert result["valid"] is False
        assert any("masked out in dimension(s) ['action_type']" in error for error in result["errors"])
        assert result["mask_summary"]["create_unit"]["mask_enabled"] is False

    def test_multi_discrete_detects_a_masked_out_cell(self, monkeypatch):
        """Action types alone were all it looked at; a legal target column masked out went unseen."""
        env = make_maskable_env(map_file=MAP, opponent="simple", seed=0, action_space_type="multi_discrete")
        base = env.unwrapped
        target_x = base.game_state.get_legal_actions(player=1)["create_unit"][0]["x"]
        real = base.action_masks

        def without_column():
            masks = real()
            masks[4][target_x] = False
            return masks

        monkeypatch.setattr(base, "action_masks", without_column)
        result = validate_action_mask(env)
        assert result["valid"] is False
        assert any("'to_x'" in error for error in result["errors"])

    def test_multi_discrete_detects_an_enabled_type_without_actions(self, monkeypatch):
        env = make_maskable_env(map_file=MAP, opponent="simple", seed=0, action_space_type="multi_discrete")
        base = env.unwrapped
        real = base.action_masks

        def with_attack():
            masks = real()
            masks[0][2] = True
            return masks

        monkeypatch.setattr(base, "action_masks", with_attack)
        result = validate_action_mask(env)
        assert result["valid"] is False
        assert "action type 'attack' is enabled in the mask but has no legal action" in result["errors"]

    def test_flat_detects_missing_and_illegal_table_entries(self, monkeypatch):
        env = make_maskable_env(map_file=MAP, opponent="simple", action_space_type="flat_discrete", seed=0)
        base = env.unwrapped
        real = base._build_flat_actions

        def drop_first():
            real()
            base._current_actions = base._current_actions[1:]

        monkeypatch.setattr(base, "_build_flat_actions", drop_first)
        result = validate_action_mask(env)
        assert result["valid"] is False
        assert any("1 legal action(s) are not offered" in error for error in result["errors"])

        def add_illegal():
            real()
            base._current_actions = [np.array([2, 0, 0, 0, 1, 1], dtype=np.int32), *base._current_actions]

        monkeypatch.setattr(base, "_build_flat_actions", add_illegal)
        result = validate_action_mask(env)
        assert result["valid"] is False
        assert any("1 offered action(s) are not legal, e.g. (2, 0, 0, 0, 1, 1)" in error for error in result["errors"])

    def test_flat_truncation_is_a_warning(self):
        """A table cut to ``max_flat_actions`` drops legal actions by design."""
        env = make_maskable_env(map_file=MAP, opponent="simple", action_space_type="flat_discrete", max_flat_actions=4, seed=0)
        result = validate_action_mask(env)
        assert result["valid"] is True, result["errors"]
        assert len(result["warnings"]) == 1 and "truncated to max_flat_actions=4" in result["warnings"][0]

    @pytest.mark.parametrize("mode", MODES)
    def test_spent_action_budget_leaves_end_turn_only(self, mode):
        env = make_maskable_env(map_file=MAP, opponent="simple", action_space_type=mode, max_actions_per_turn=1, seed=0)
        purchase = env.unwrapped.game_state.get_legal_actions(player=1)["create_unit"][0]
        encoded = [0, UNIT_TYPE_TO_IDX[purchase["unit_type"]], purchase["x"], purchase["y"], purchase["x"], purchase["y"]]
        if mode == "flat_discrete":
            env.action_masks()
            table = [tuple(int(v) for v in entry) for entry in env.unwrapped._current_actions]
            env.step(table.index(tuple(encoded)))
        else:
            env.step(np.array(encoded))
        result = validate_action_mask(env)
        assert result["valid"] is True, result["errors"]
        legal = {name for name, entry in result["mask_summary"].items() if entry["has_legal_actions"]}
        assert legal == {"end_turn"}

    def test_wrapper_mask_must_match_the_base_env(self, monkeypatch):
        env = make_maskable_env(map_file=MAP, opponent="simple", seed=0)
        monkeypatch.setattr(ActionMaskedEnv, "action_masks", lambda self: np.ones(3, dtype=bool))
        result = validate_action_mask(env)
        assert result["errors"] == ["the wrapper's action_masks() is not the base env's masks concatenated"]

    def test_needs_a_strategy_env(self):
        import gymnasium as gym

        with pytest.raises(TypeError, match="StrategyGameEnv"):
            validate_action_mask(gym.make("CartPole-v1"))


class TestMaskCacheAndCure:
    """Mask correctness against direct game-state mutation.

    Ported from tests/verify_mask.py, which pytest never collected because
    the filename did not match the ``test_*.py`` pattern.
    """

    @pytest.fixture
    def env(self):
        env = StrategyGameEnv(map_file=None, opponent="bot", render_mode=None, action_space_type="multi_discrete")
        yield env
        env.close()

    def test_cache_invalidation(self, env):
        """Executing an action invalidates the cached action mask."""
        env.reset()
        env.game_state.units = []
        env.game_state._invalidate_cache()

        # Unit at 0,0
        unit = Unit("W", 0, 0, player=1)
        unit.can_move = True
        env.game_state.units.append(unit)
        env.game_state.grid.get_tile(0, 0).type = "p"
        env.game_state.grid.get_tile(1, 0).type = "p"
        env.game_state.current_player = 1

        # 1. Check initial mask (Move to 1,0 is valid)
        mask1 = env._get_action_mask()
        area = env.grid_width * env.grid_height
        idx_move_1_0 = (1 * area) + (0 * env.grid_width + 1)
        assert mask1[idx_move_1_0] == 1.0

        # 2. Execute move to 1,0 (directly via game state to simulate action)
        env.game_state.move_unit(unit, 1, 0)

        # 3. The mask must change: the unit exhausted its movement, and it is
        # the only unit, so the entire move layer should now be invalid.
        mask2 = env._get_action_mask()
        assert not np.array_equal(mask1, mask2), "Mask should change after action"

        move_layer_start = 1 * area
        move_layer_end = 2 * area
        assert np.all(mask2[move_layer_start:move_layer_end] == 0.0), "No moves should be valid after unit moves"

    def test_cure_masking_and_execution(self, env):
        """Cure action is correctly masked and executed."""
        env.reset()
        env.game_state.units = []
        env.game_state._invalidate_cache()

        # Setup: Cleric (Player 1) and Paralyzed Ally (Player 1)
        cleric = Unit("C", 5, 5, player=1)
        cleric.can_attack = True  # Enable unit to act
        ally = Unit("W", 5, 6, player=1)
        ally.paralyzed_turns = 2  # Paralyzed

        env.game_state.units.append(cleric)
        env.game_state.units.append(ally)
        env.game_state._invalidate_cache()

        # 1. Check mask: index for Heal/Cure action (type 4) at ally position (5,6)
        mask = env._get_action_mask()
        area = env.grid_width * env.grid_height
        heal_idx = (4 * area) + (6 * env.grid_width + 5)
        assert mask[heal_idx] == 1.0, "Cure action should be masked as valid"

        # 2. Execute Cure: Type 4 (Heal/Cure), Cleric, From(5,5), To(5,6)
        action_dict = {"action_type": 4, "unit_type": "C", "from_pos": (5, 5), "to_pos": (5, 6)}
        reward, is_valid = env._execute_action(action_dict)

        assert is_valid, "Cure action should be valid"
        assert not ally.is_paralyzed(), "Ally should be cured (paralyzed_turns=0)"
        assert reward > 0, "Should receive reward for curing"
