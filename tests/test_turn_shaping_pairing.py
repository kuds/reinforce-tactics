"""``env.per_turn_potential`` and ``ppo.turn_discounting`` are only correct together (review env-3).

The env pays the potential-based shaping delta per step or per game turn;
the learner discounts per step (MaskablePPO) or per game turn
(TurnDiscountedMaskablePPO). Config validation accepted either flag without
the other, which adds a policy-dependent shaping return.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from reinforcetactics.rl.config import TrainingConfig, config_from_dict, load_config, save_config
from reinforcetactics.rl.gym_env import DEFAULT_REWARD_CONFIG, POTENTIAL_REWARD_KEYS, StrategyGameEnv

MAP = "maps/1v1/beginner.csv"
STAGE = {"name": "s1", "map_file": MAP, "opponent": "random", "max_timesteps": 10_000}
NO_POTENTIAL = dict.fromkeys(POTENTIAL_REWARD_KEYS, 0.0)
UNPAIRED = [
    pytest.param(True, False, id="per-turn-potential-only"),
    pytest.param(False, True, id="turn-discounting-only"),
]


def _cfg(per_turn_potential: bool, turn_discounting: bool, *, reward_config=None, stages=None, algorithm=None):
    data: dict = {
        "env": {"per_turn_potential": per_turn_potential, "reward_config": reward_config},
        "ppo": {"turn_discounting": turn_discounting},
    }
    if stages is not None:
        data["curriculum"] = {"stages": stages}
    if algorithm is not None:
        data["algorithm"] = algorithm
    return config_from_dict(data)


class TestPairingIsValidated:
    @pytest.mark.parametrize(("per_turn_potential", "turn_discounting"), UNPAIRED)
    def test_one_without_the_other_is_rejected(self, per_turn_potential, turn_discounting):
        with pytest.raises(ValueError, match="must be set together") as excinfo:
            _cfg(per_turn_potential, turn_discounting)
        message = str(excinfo.value)
        assert f"env.per_turn_potential={per_turn_potential}" in message
        assert f"ppo.turn_discounting={turn_discounting}" in message

    @pytest.mark.parametrize("both", [False, True])
    def test_the_pair_is_accepted(self, both):
        cfg = _cfg(both, both, stages=[STAGE])
        assert cfg.env.per_turn_potential is both and cfg.ppo.turn_discounting is both

    @pytest.mark.parametrize("algorithm", ["maskable_ppo", "ppo", "self_play", "mixed"])
    def test_every_algorithm_that_reads_both_settings_is_checked(self, algorithm):
        with pytest.raises(ValueError, match="must be set together"):
            _cfg(True, False, algorithm=algorithm)

    @pytest.mark.parametrize("algorithm", TrainingConfig.TURN_SHAPING_IGNORED_BY)
    @pytest.mark.parametrize(("per_turn_potential", "turn_discounting"), UNPAIRED)
    def test_a_trainer_that_reads_neither_only_gets_a_warning(self, algorithm, per_turn_potential, turn_discounting):
        """The feudal and AlphaZero trainers forward neither flag: an error would reject a config for a no-op."""
        with pytest.warns(UserWarning, match="must be set together.*reads neither setting"):
            cfg = _cfg(per_turn_potential, turn_discounting, algorithm=algorithm)
        assert cfg.algorithm == algorithm

    def test_validating_twice_gives_the_same_answer(self):
        cfg = _cfg(True, True)
        cfg.ppo.turn_discounting = False
        for _ in range(2):
            with pytest.raises(ValueError, match="must be set together"):
                cfg.validate()


def _trainer_script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_pairing_test", Path("scripts/train") / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestTrainersThatReadNeitherSetting:
    """train_feudal_rl.py and train_alphazero.py report an unpaired flag as a field they ignore (review cfgrun-5).

    They train one thing whatever ``algorithm`` says, yet the rule was
    decided on that label: a file without one was validated as
    ``maskable_ppo`` and ended in a ValueError traceback.
    """

    FILES = [
        pytest.param({"env": {"per_turn_potential": True}}, "env.per_turn_potential", id="per-turn-potential-only"),
        pytest.param({"ppo": {"turn_discounting": True}}, "ppo.turn_discounting", id="turn-discounting-only"),
    ]

    @pytest.mark.parametrize("script", ["train_feudal_rl", "train_alphazero"])
    @pytest.mark.parametrize(("data", "path"), FILES)
    def test_a_config_without_a_label_loads_and_the_flag_is_reported(self, tmp_path, script, data, path):
        from reinforcetactics.rl.config import IgnoredConfigFieldError, IgnoredConfigFieldWarning

        config = tmp_path / "unpaired.json"
        config.write_text(json.dumps(data), encoding="utf-8")  # only the unpaired flag: no algorithm label
        module = _trainer_script(script)
        with pytest.warns(
            IgnoredConfigFieldWarning, match=rf"{script}\.py does not read 1 field.*\n  {re.escape(path)} = True"
        ):
            args = module.parse_args(["--config", str(config)])
        assert args._cfg.algorithm == module.CONSUMED_ALGORITHMS[0]
        with pytest.raises(IgnoredConfigFieldError, match=re.escape(path)):
            module.parse_args(["--config", str(config), "--strict"])


class TestNoPotentialNoRule:
    """With every potential weight at 0 there is no shaping for the flags to disagree about."""

    @pytest.mark.parametrize(("per_turn_potential", "turn_discounting"), UNPAIRED)
    def test_all_weights_zero_is_exempt(self, per_turn_potential, turn_discounting):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _cfg(per_turn_potential, turn_discounting, reward_config=NO_POTENTIAL, stages=[STAGE])

    def test_an_empty_overlay_is_not_zero_potential(self):
        """The defaults carry non-zero weights, so "nothing set" still shapes."""
        assert any(DEFAULT_REWARD_CONFIG[key] != 0 for key in POTENTIAL_REWARD_KEYS)
        with pytest.raises(ValueError, match=r"non-zero in: env\.reward_config"):
            _cfg(False, True, reward_config={})

    @pytest.mark.parametrize("key", POTENTIAL_REWARD_KEYS)
    def test_one_remaining_weight_is_enough(self, key):
        with pytest.raises(ValueError, match="must be set together"):
            _cfg(False, True, reward_config={**NO_POTENTIAL, key: -0.25})

    def test_a_stage_overlay_that_turns_shaping_back_on_is_named(self):
        stages = [STAGE, {**STAGE, "name": "s2", "reward_config": {"unit_diff": 0.3}}]
        with pytest.raises(ValueError, match=r"non-zero in: stage 's2'\)"):
            _cfg(True, False, reward_config=NO_POTENTIAL, stages=stages)

    @pytest.mark.parametrize(("per_turn_potential", "turn_discounting"), UNPAIRED)
    def test_with_stages_the_env_level_overlay_alone_is_not_counted(self, per_turn_potential, turn_discounting):
        """Every stage zeroes the weights: no curriculum env runs on env.reward_config alone (review cfgrun-5).

        The rule named ``env.reward_config`` (the defaults, non-zero) and
        rejected a curriculum in which nothing pays a potential.
        """
        stages = [{**STAGE, "reward_config": NO_POTENTIAL}, {**STAGE, "name": "s2", "reward_config": NO_POTENTIAL}]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cfg = _cfg(per_turn_potential, turn_discounting, stages=stages)
        assert [stage.name for stage in cfg.curriculum.stages] == ["s1", "s2"]

    def test_a_stage_that_runs_on_the_env_level_overlay_is_still_held_to_it(self):
        """The rule stays strict for what runs: a stage without an overlay of its own runs env.reward_config."""
        stages = [{**STAGE, "reward_config": NO_POTENTIAL}, {**STAGE, "name": "s2"}]
        with pytest.raises(ValueError, match=r"non-zero in: stage 's2'\)"):
            _cfg(True, False, stages=stages)
        with pytest.raises(ValueError, match=r"non-zero in: stage 's1', stage 's2'\)"):
            _cfg(True, False, reward_config={"income_diff": 0.05}, stages=[STAGE, {**STAGE, "name": "s2"}])

    def test_without_stages_the_env_level_overlay_is_what_runs(self):
        with pytest.raises(ValueError, match=r"non-zero in: env\.reward_config\)"):
            _cfg(True, False)

    @pytest.mark.parametrize("algorithm", ["ppo", "self_play", "mixed"])
    def test_a_trainer_that_ignores_the_stages_is_held_to_the_env_level_overlay(self, algorithm):
        """Only the curriculum runs the stages; train_self_play.py runs env.reward_config whatever stages a file has."""
        stages = [{**STAGE, "reward_config": NO_POTENTIAL}]
        with pytest.raises(ValueError, match=r"non-zero in: env\.reward_config\)"):
            _cfg(True, False, stages=stages, algorithm=algorithm)

    def test_the_curriculum_label_is_the_curriculum_runners(self):
        from reinforcetactics.rl import bootstrap

        assert TrainingConfig.CURRICULUM_ALGORITHMS == bootstrap.CONSUMED_ALGORITHMS

    def test_the_weight_list_is_what_the_potential_reads(self):
        """A potential term added to the env without its weight in POTENTIAL_REWARD_KEYS would escape the exemption."""
        source = inspect.getsource(StrategyGameEnv._compute_potential)
        assert set(re.findall(r'reward_config\["(\w+)"\]', source)) == set(POTENTIAL_REWARD_KEYS)

    def test_zero_weights_pay_no_shaping(self):
        env = StrategyGameEnv(map_file=MAP, opponent="bot", action_space_type="flat_discrete", reward_config=NO_POTENTIAL)
        rng = np.random.default_rng(0)
        env.reset(seed=0)
        for _ in range(60):
            _, _, terminated, truncated, info = env.step(int(rng.choice(np.flatnonzero(env.action_masks()[0]))))
            assert info["reward_breakdown"]["shaping_delta"] == 0.0
            if terminated or truncated:
                break


class TestExistingRecordsStillLoad:
    """Every shipped config is loaded by tests/test_shipped_configs.py; these are the run records."""

    @pytest.mark.parametrize("name", ["bootstrap.yaml", "bootstrap_phase_b.yaml"])
    def test_a_run_record_of_a_shipped_config_loads_back(self, tmp_path, name):
        """``resolved_config.yaml`` is a full dump, re-read by resume, evaluation and saved-policy loading."""
        cfg = load_config(Path("configs/ppo") / name)
        record = tmp_path / "resolved_config.yaml"
        save_config(cfg, record)
        loaded = load_config(record)
        assert loaded.env.per_turn_potential == cfg.env.per_turn_potential == cfg.ppo.turn_discounting
        assert loaded.to_dict() == cfg.to_dict()

    def test_a_record_written_before_either_field_existed_loads(self):
        cfg = config_from_dict({"env": {"map_file": MAP}, "ppo": {"gamma": 0.98}, "curriculum": {"stages": [STAGE]}})
        assert cfg.env.per_turn_potential is False and cfg.ppo.turn_discounting is False


class TestWhyThePairingMatters:
    """Potential-based shaping telescopes to ``-Phi(s0)`` only under the discounting it was paid for."""

    GAMMA = 0.99

    def _shaping_returns(self, per_turn_potential: bool) -> tuple[float, float, float]:
        """``(Phi(s0), return under per-step discounting, return under per-turn discounting)`` of one finished game."""
        env = StrategyGameEnv(
            map_file=MAP,
            opponent="bot",
            action_space_type="flat_discrete",
            max_steps=5000,
            max_turns=30,
            max_actions_per_turn=30,
            gamma=self.GAMMA,
            per_turn_potential=per_turn_potential,
        )
        rng = np.random.default_rng(3)
        env.reset(seed=3)
        phi0 = env._prev_potential
        per_step = per_turn = 0.0
        step_discount = turn_discount = 1.0
        while True:
            _, _, terminated, truncated, info = env.step(int(rng.choice(np.flatnonzero(env.action_masks()[0]))))
            delta = info["reward_breakdown"]["shaping_delta"]
            per_step += step_discount * delta
            per_turn += turn_discount * delta
            step_discount *= self.GAMMA
            if info["is_turn_end"]:
                turn_discount *= self.GAMMA
            if terminated or truncated:
                assert terminated  # Phi(terminal) = 0 is what makes the sum close
                return phi0, per_step, per_turn

    def test_matched_settings_telescope_and_mismatched_ones_do_not(self):
        phi0, per_step, per_turn = self._shaping_returns(per_turn_potential=False)
        assert per_step == pytest.approx(-phi0, abs=1e-6)
        assert abs(per_turn + phi0) > 1.0

        phi0, per_step, per_turn = self._shaping_returns(per_turn_potential=True)
        assert per_turn == pytest.approx(-phi0, abs=1e-6)
        assert abs(per_step + phi0) > 1.0
