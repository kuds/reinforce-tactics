"""The single env-construction path: ``EnvConfig.to_env_kwargs`` and ``masking.build_env``.

Env keywords used to be forwarded through about nineteen hand-written lists
(review cfg-3, env-1, arch-10) that had drifted: ``map_seed`` reached only
one factory, wrapper stacks and seeding differed per site. These tests pin
the one mapping and the one factory, and guard both against a new
``StrategyGameEnv`` parameter or ``EnvConfig`` field that nothing decides
what to do with.
"""

from __future__ import annotations

import dataclasses
import inspect

import numpy as np
import pytest
from stable_baselines3.common.monitor import Monitor

from reinforcetactics.rl.config import ENV_CONFIG_VEC_FIELDS, ENV_KWARGS_NOT_IN_CONFIG, EnvConfig, load_config
from reinforcetactics.rl.gym_env import FLAT_ACTION_VERSION_LATEST, StrategyGameEnv
from reinforcetactics.rl.masking import (
    ENV_KWARG_NAMES,
    ActionMaskedEnv,
    build_env,
    build_vec_env,
    check_env_kwargs,
    make_env_fn,
    make_maskable_env,
    make_maskable_vec_env,
)
from reinforcetactics.rl.self_play import SelfPlayEnv, make_self_play_env, make_self_play_vec_env

MAP = "maps/1v1/beginner.csv"
ENV_PARAMETERS = set(inspect.signature(StrategyGameEnv.__init__).parameters) - {"self"}


def _stack(env) -> list[type]:
    """Wrapper classes from the outside in, ending with the base env."""
    classes = [type(env)]
    while env is not env.unwrapped:
        env = env.env
        classes.append(type(env))
    return classes


def _assert_same_obs(a, b) -> None:
    assert a.keys() == b.keys()
    for key in a:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


# ---------------------------------------------------------------------------
# EnvConfig.to_env_kwargs
# ---------------------------------------------------------------------------


class TestEnvConfigMapping:
    def test_every_env_parameter_and_config_field_is_decided(self):
        """A new StrategyGameEnv parameter or EnvConfig field fails here until the mapping covers it.

        Add an env parameter: give EnvConfig a field of the same name (it is
        then forwarded everywhere) or list it in ENV_KWARGS_NOT_IN_CONFIG.
        Add an EnvConfig field: make it a StrategyGameEnv parameter or list
        it in ENV_CONFIG_VEC_FIELDS.
        """
        mapped = set(EnvConfig().to_env_kwargs())
        config_fields = {f.name for f in dataclasses.fields(EnvConfig)}

        assert mapped | ENV_KWARGS_NOT_IN_CONFIG == ENV_PARAMETERS
        assert not mapped & ENV_KWARGS_NOT_IN_CONFIG
        assert mapped | ENV_CONFIG_VEC_FIELDS == config_fields
        assert not mapped & ENV_CONFIG_VEC_FIELDS
        assert ENV_KWARG_NAMES == ENV_PARAMETERS

    def test_values_are_the_config_values(self):
        cfg = EnvConfig(
            map_file=MAP,
            opponent="medium",
            max_steps=321,
            fog_of_war=True,
            reward_config={"win": 7.0},
            engine_overrides={"starting_gold": 300},
            agent_seat="random",
            per_turn_potential=True,
            pad_to_size=(10, 12),
        )
        kwargs = cfg.to_env_kwargs()
        for name, value in kwargs.items():
            assert value == getattr(cfg, name), name
        assert kwargs["reward_config"] is cfg.reward_config  # by reference, as the stage mapping always was
        assert "gamma" not in kwargs and "n_envs" not in kwargs and "use_subprocess" not in kwargs

    def test_gamma_exclude_and_overrides(self):
        cfg = EnvConfig(map_file=MAP, opponent="medium", opponent_kwargs={"x": 1}, per_turn_potential=True)

        assert cfg.to_env_kwargs(gamma=0.97)["gamma"] == 0.97

        kwargs = cfg.to_env_kwargs(exclude=("opponent", "opponent_kwargs", "per_turn_potential"))
        assert not {"opponent", "opponent_kwargs", "per_turn_potential"} & set(kwargs)

        kwargs = cfg.to_env_kwargs(exclude=("opponent",), opponent="simple", map_seed=3, max_steps=50)
        assert (kwargs["opponent"], kwargs["map_seed"], kwargs["max_steps"]) == ("simple", 3, 50)

    @pytest.mark.parametrize("name", ["n_envs", "gamma", "per_turn_potental"])
    def test_excluding_an_unmapped_name_is_an_error(self, name):
        """A typo in ``exclude`` must not leave the field forwarded without a word."""
        with pytest.raises(ValueError, match="cannot exclude"):
            EnvConfig().to_env_kwargs(exclude=(name,))

    def test_unresolved_flat_action_version_builds_the_default_table(self):
        """``flat_action_version: null`` stays in the mapping (recorded configs carry it); the factory reads it as the default."""
        kwargs = EnvConfig(map_file=MAP, action_space_type="flat_discrete").to_env_kwargs(gamma=0.99)
        assert kwargs["flat_action_version"] is None
        env = make_maskable_env(seed=0, **kwargs)
        assert env.unwrapped.flat_action_version == FLAT_ACTION_VERSION_LATEST

    def test_default_config_builds_through_every_factory(self):
        kwargs = EnvConfig(map_file=MAP).to_env_kwargs(gamma=0.99)
        make_maskable_env(seed=0, **kwargs).close()
        make_maskable_vec_env(n_envs=1, **kwargs).close()
        self_play_kwargs = EnvConfig(map_file=MAP).to_env_kwargs(gamma=0.99, exclude=("opponent", "opponent_kwargs"))
        make_self_play_env(seed=0, **self_play_kwargs).close()
        make_self_play_vec_env(n_envs=1, **self_play_kwargs).close()


# ---------------------------------------------------------------------------
# masking.build_env and the factories over it
# ---------------------------------------------------------------------------


class TestEnvKwargChecks:
    @pytest.mark.parametrize(
        "factory",
        [build_env, make_maskable_env, make_maskable_vec_env, make_self_play_env, make_self_play_vec_env],
    )
    def test_unknown_keyword_is_rejected_by_name(self, factory):
        with pytest.raises(TypeError, match="max_step"):
            factory(map_file=MAP, max_step=10)

    def test_env_fn_checks_in_the_callers_process(self):
        """Not inside a SubprocVecEnv worker, where the error is only a broken pipe."""
        with pytest.raises(TypeError, match="max_step"):
            make_env_fn(0, 0, map_file=MAP, max_step=10)

    @pytest.mark.parametrize("factory", [make_maskable_vec_env, make_self_play_vec_env])
    def test_vec_factories_do_not_render(self, factory):
        with pytest.raises(TypeError, match="render_mode"):
            factory(n_envs=1, map_file=MAP, render_mode="rgb_array")

    @pytest.mark.parametrize("factory", [make_self_play_env, make_self_play_vec_env])
    @pytest.mark.parametrize("name", ["opponent", "opponent_kwargs"])
    def test_self_play_sets_the_opponent_itself(self, factory, name):
        with pytest.raises(TypeError, match=name):
            factory(map_file=MAP, **{name: None})

    def test_none_keeps_the_env_default_only_where_none_is_not_a_value(self):
        checked = check_env_kwargs(
            {"gold_scale": None, "turn_scale": None, "unit_count_scale": None, "flat_action_version": None, "max_turns": None},
            where="t",
        )
        assert checked == {"max_turns": None}

        env = make_maskable_env(map_file=MAP, gold_scale=None, turn_scale=30.0, flat_action_version=None)
        base = env.unwrapped
        assert (base.gold_scale, base.turn_scale, base.unit_count_scale) == (1000.0, 30.0, 20.0)
        assert base.flat_action_version == FLAT_ACTION_VERSION_LATEST

    def test_signature_lists_the_env_parameters(self):
        """``saved_policy.make_saved_policy_env`` filters recorded settings by this signature."""
        for factory in (make_maskable_env, make_maskable_vec_env):
            parameters = inspect.signature(factory).parameters
            assert ENV_PARAMETERS <= set(parameters)
            assert all(p.kind is not inspect.Parameter.VAR_KEYWORD for p in parameters.values())
            assert parameters["gold_scale"].default == 1000.0  # the env's default: what omitting it gives


class TestBuildEnv:
    def test_wrapper_order(self):
        assert _stack(build_env(map_file=MAP)) == [ActionMaskedEnv, StrategyGameEnv]
        assert _stack(build_env(map_file=MAP, mask=False)) == [StrategyGameEnv]
        assert _stack(build_env(map_file=MAP, monitor=True)) == [Monitor, ActionMaskedEnv, StrategyGameEnv]
        assert _stack(build_env(map_file=MAP, mask=False, monitor=True)) == [Monitor, StrategyGameEnv]
        self_play = build_env(map_file=MAP, opponent="self", wrapper=SelfPlayEnv, monitor=True)
        assert _stack(self_play) == [Monitor, SelfPlayEnv, ActionMaskedEnv, StrategyGameEnv]

    def test_factories_use_it(self):
        assert _stack(make_maskable_env(map_file=MAP)) == [ActionMaskedEnv, StrategyGameEnv]
        assert _stack(make_self_play_env(map_file=MAP)) == [SelfPlayEnv, ActionMaskedEnv, StrategyGameEnv]
        vec = make_maskable_vec_env(n_envs=2, map_file=MAP, use_subprocess=False)
        assert [_stack(env) for env in vec.envs] == [[Monitor, ActionMaskedEnv, StrategyGameEnv]] * 2
        # Self-play workers carry no Monitor: the trainer wraps the VecEnv in VecMonitor.
        mixed = make_self_play_vec_env(n_envs=2, map_file=MAP, use_subprocess=False, bot_ratio=0.5, bot_opponent="simple")
        assert [_stack(env) for env in mixed.envs] == [
            [SelfPlayEnv, ActionMaskedEnv, StrategyGameEnv],
            [ActionMaskedEnv, StrategyGameEnv],
        ]
        assert [env.unwrapped.opponent_type for env in mixed.envs] == ["self", "simple"]

    def test_seed_resets_the_env_at_construction(self):
        """The same seed gives the same seat draw and the same random opponent; no seed leaves the env unreset."""
        kwargs = {"map_file": MAP, "opponent": "random", "agent_seat": "random"}
        seats = set()
        for seed in range(8):
            a, b = build_env(seed=seed, **kwargs), build_env(seed=seed, **kwargs)
            assert a.unwrapped.agent_player == b.unwrapped.agent_player
            _assert_same_obs(a.unwrapped._get_obs(), b.unwrapped._get_obs())
            seats.add(a.unwrapped.agent_player)
        assert seats == {1, 2}

    def test_seed_goes_through_the_wrapper(self):
        """SelfPlayEnv draws the seat in its own reset, so the construction reset must reach it."""
        seats = [make_self_play_env(map_file=MAP, seed=seed).agent_player for seed in range(8)]
        assert seats == [make_self_play_env(map_file=MAP, seed=seed).agent_player for seed in range(8)]
        assert set(seats) == {1, 2}

    def test_vec_workers_are_seeded_seed_plus_rank(self):
        kwargs = {"map_file": MAP, "opponent": "random", "agent_seat": "random"}
        vec = make_maskable_vec_env(n_envs=3, seed=11, use_subprocess=False, **kwargs)
        for rank, worker in enumerate(vec.envs):
            single = make_maskable_env(seed=11 + rank, **kwargs)
            assert worker.unwrapped.agent_player == single.unwrapped.agent_player
            _assert_same_obs(worker.unwrapped._get_obs(), single.unwrapped._get_obs())

        self_play = make_self_play_vec_env(n_envs=3, seed=11, use_subprocess=False, map_file=MAP)
        expected = [make_self_play_env(map_file=MAP, seed=11 + rank).agent_player for rank in range(3)]
        assert [env.agent_player for env in self_play.envs] == expected

    def test_monitor_reports_episodes(self):
        vec = make_maskable_vec_env(n_envs=1, map_file=MAP, opponent="noop", max_steps=3)
        vec.reset()
        infos = [vec.step(np.array([[5, 0, 0, 0, 0, 0]]))[3][0] for _ in range(3)]
        assert "episode" in infos[-1] and infos[-1]["episode"]["l"] == 3

    def test_build_vec_env_picks_the_class(self):
        from stable_baselines3.common.vec_env import DummyVecEnv

        fns = [make_env_fn(rank, 0, map_file=MAP) for rank in range(2)]
        assert isinstance(build_vec_env(fns, use_subprocess=False), DummyVecEnv)
        # One worker never needs a subprocess.
        assert isinstance(build_vec_env(fns[:1], use_subprocess=True), DummyVecEnv)

    def test_self_play_default_step_limit(self):
        """500, not the env's 200: self-play games run longer (kept deliberately)."""
        assert make_self_play_env(map_file=MAP).unwrapped.max_steps == 500
        assert make_self_play_env(map_file=MAP, max_steps=40).unwrapped.max_steps == 40
        vec = make_self_play_vec_env(n_envs=2, map_file=MAP, use_subprocess=False, bot_ratio=0.5)
        assert vec.get_attr("max_steps") == [500, 500]


def _map(env) -> list:
    return env.unwrapped.initial_map_data.values.tolist()


class TestMapSeedReachesEveryFactory:
    """``map_seed`` existed on the env and on make_maskable_env only; the vec and self-play factories raised TypeError."""

    _map = staticmethod(_map)

    def test_same_map_seed_same_map_everywhere(self):
        reference = self._map(StrategyGameEnv(map_file=None, map_seed=5))
        assert self._map(StrategyGameEnv(map_file=None, map_seed=6)) != reference

        assert self._map(make_maskable_env(map_seed=5)) == reference
        vec = make_maskable_vec_env(n_envs=2, map_seed=5, use_subprocess=False)
        assert [self._map(env) for env in vec.envs] == [reference, reference]
        assert self._map(make_self_play_env(map_seed=5)) == reference
        mixed = make_self_play_vec_env(n_envs=2, map_seed=5, use_subprocess=False, bot_ratio=0.5)
        assert [self._map(env) for env in mixed.envs] == [reference, reference]


class TestGeneratedMapFollowsTheRunSeed:
    """``map_file=None`` (review env-2): the run seed decides the one map, for every worker and on every launch.

    Before, each DummyVecEnv worker drew a different map from the global
    RNG, a SubprocVecEnv pool's shared map changed from launch to launch
    with the same seed, and the eval env got yet another map.
    """

    def test_pool_workers_share_the_map_of_the_run_seed(self):
        reference = _map(StrategyGameEnv(map_file=None, map_seed=3))
        np.random.seed(123)  # the global RNG the map used to come from must not matter
        vec = make_maskable_vec_env(n_envs=3, seed=3, use_subprocess=False)
        try:
            assert [_map(env) for env in vec.envs] == [reference] * 3
            assert vec.get_attr("map_seed") == [3, 3, 3]
        finally:
            vec.close()
        assert _map(make_maskable_env(map_file=None, map_seed=3, seed=10_003)) == reference

    def test_a_different_run_seed_is_a_different_map(self):
        maps = []
        for seed in (3, 4):
            vec = make_maskable_vec_env(n_envs=1, seed=seed)
            maps.append(_map(vec.envs[0]))
            vec.close()
        assert maps[0] != maps[1]

    def test_self_play_and_bot_workers_share_it_too(self):
        reference = _map(StrategyGameEnv(map_file=None, map_seed=3))
        mixed = make_self_play_vec_env(n_envs=2, seed=3, use_subprocess=False, bot_ratio=0.5)
        try:
            assert [_map(env) for env in mixed.envs] == [reference, reference]
        finally:
            mixed.close()

    def test_two_subprocess_launches_with_one_seed_build_one_map(self):
        reference = StrategyGameEnv(map_file=None, map_seed=3).initial_map_data.values.tolist()
        for _ in range(2):
            vec = make_maskable_vec_env(n_envs=2, seed=3, use_subprocess=True)
            try:
                maps = [data.values.tolist() for data in vec.get_attr("initial_map_data")]
            finally:
                vec.close()
            assert maps == [reference, reference]

    def test_an_explicit_map_seed_or_map_file_wins(self):
        assert make_env_fn(0, 3, map_seed=8)().unwrapped.map_seed == 8
        pinned = make_env_fn(0, 3, map_file=MAP)().unwrapped
        assert pinned.map_seed is None
        assert "map_seed" not in pinned.action_space.policy_env_settings

    def test_the_map_seed_is_saved_with_the_policy(self):
        """Nothing else records which generated map a policy trained on."""
        env = make_env_fn(0, 3)().unwrapped
        assert env.action_space.policy_env_settings["map_seed"] == 3
        # A map file, or a map drawn from the global RNG, has no seed to record.
        assert "map_seed" not in StrategyGameEnv(map_file=None).action_space.policy_env_settings
        assert "map_seed" not in StrategyGameEnv(map_file=MAP, map_seed=3).action_space.policy_env_settings

    def test_the_map_does_not_change_across_resets(self):
        env = make_maskable_env(map_file=None, map_seed=3, seed=0)
        first = _map(env)
        tiles = env.unwrapped.game_state.grid.to_numpy().tolist()
        env.reset(seed=99)
        assert _map(env) == first
        assert env.unwrapped.game_state.grid.to_numpy().tolist() == tiles


# ---------------------------------------------------------------------------
# The production path: bootstrap.make_stage_env / the default train factory
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def first_stage():
    from reinforcetactics.rl import bootstrap

    cfg = bootstrap.resolve_config(load_config("configs/ppo/bootstrap.yaml"))
    return cfg, cfg.curriculum.stages[0]


class TestBootstrapStageEnv:
    """The curriculum's envs are exactly ``StrategyGameEnv(**stage kwargs)``, seeded and wrapped as before.

    Compared with a hand-built reference rather than stored digests, so the
    test follows deliberate observation changes but not a factory that drops
    a keyword, seeds differently or reorders the wrappers.
    """

    def test_stage_mapping_is_the_config_mapping_with_the_stage_overlaid(self, first_stage):
        """``bootstrap._stage_env_kwargs`` is ``to_env_kwargs`` with the stage's six values over the config's, nothing else."""
        from reinforcetactics.rl import bootstrap

        cfg, _ = first_stage
        for stage in cfg.curriculum.stages:
            from_config = cfg.env.to_env_kwargs(
                map_file=stage.map_file,
                opponent=stage.opponent,
                opponent_kwargs=stage.opponent_kwargs,
                max_steps=stage.resolve_max_steps(cfg.env),
                max_turns=stage.resolve_max_turns(cfg.env),
                reward_config=stage.resolve_reward_config(cfg.env),
            )
            assert from_config == bootstrap._stage_env_kwargs(stage, cfg.env), stage.name

    @staticmethod
    def _reference(kwargs, seed):
        env = StrategyGameEnv(**kwargs)
        env.reset(seed=seed)
        return env

    def test_make_stage_env_matches_a_hand_built_env(self, first_stage):
        from reinforcetactics.rl import bootstrap

        cfg, stage = first_stage
        kwargs = {**bootstrap._stage_env_kwargs(stage, cfg.env), "gamma": cfg.ppo.gamma}
        for seed in (cfg.seed, cfg.seed + 1, cfg.seed + 9999):
            env = bootstrap.make_stage_env(stage, cfg.env, seed=seed, gamma=cfg.ppo.gamma)
            reference = self._reference(kwargs, seed)

            assert _stack(env) == [ActionMaskedEnv, StrategyGameEnv]
            assert env.observation_space == reference.observation_space
            assert env.action_space == reference.action_space
            assert env.action_space.policy_env_settings == reference.action_space.policy_env_settings
            assert env.unwrapped.agent_player == reference.agent_player
            _assert_same_obs(env.unwrapped._get_obs(), reference._get_obs())
            np.testing.assert_array_equal(env.action_masks(), np.concatenate(reference.action_masks()))
            for name in ("max_steps", "max_flat_actions", "max_actions_per_turn", "flat_action_version", "gamma"):
                assert getattr(env.unwrapped, name) == kwargs[name], name

            rng = np.random.default_rng(0)
            for _ in range(25):
                action = int(rng.choice(np.flatnonzero(env.action_masks())))
                obs, reward, terminated, truncated, _ = env.step(action)
                ref_obs, ref_reward, ref_terminated, ref_truncated, _ = reference.step(action)
                _assert_same_obs(obs, ref_obs)
                assert (reward, terminated, truncated) == (ref_reward, ref_terminated, ref_truncated)
                if terminated or truncated:
                    break

    def test_train_factory_workers_match_hand_built_envs(self, first_stage):
        from reinforcetactics.rl import bootstrap

        cfg, stage = first_stage
        cfg = dataclasses.replace(cfg, env=dataclasses.replace(cfg.env, n_envs=3, use_subprocess=False))
        kwargs = {**bootstrap._stage_env_kwargs(stage, cfg.env), "gamma": cfg.ppo.gamma}
        vec = bootstrap._default_train_env_factory(stage, cfg)

        assert vec.num_envs == 3
        for rank, worker in enumerate(vec.envs):
            reference = self._reference(kwargs, cfg.seed + rank)
            assert _stack(worker) == [Monitor, ActionMaskedEnv, StrategyGameEnv]
            assert worker.observation_space == reference.observation_space
            assert worker.action_space == reference.action_space
            assert worker.unwrapped.agent_player == reference.agent_player
            _assert_same_obs(worker.unwrapped._get_obs(), reference._get_obs())
            np.testing.assert_array_equal(worker.get_wrapper_attr("action_masks")(), np.concatenate(reference.action_masks()))
