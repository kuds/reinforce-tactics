"""``reinforcetactics.rl.runtime``: device, torch threads, seeding and the PPO model, one implementation each.

Review arch-4 / arch-9 / arch-11: the trainers each had their own copy, and
the flat MaskablePPO trainer's copy never seeded the model, so ``--seed``
gave different initial weights on every run.
"""

from __future__ import annotations

import builtins
import inspect
import random
import sys

import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

from reinforcetactics.rl.config import PPOConfig, TrainingConfig
from reinforcetactics.rl.masking import make_maskable_vec_env
from reinforcetactics.rl.ppo_extensions import TurnDiscountedMaskablePPO
from reinforcetactics.rl.runtime import (
    build_ppo,
    check_device,
    limit_torch_threads,
    ppo_class,
    resolve_device,
    resolve_policy_kwargs,
    seed_everything,
)

MAP = "maps/1v1/beginner.csv"
SMALL_PPO = {"n_steps": 16, "batch_size": 16, "n_epochs": 1, "device": "cpu", "policy_kwargs": {"net_arch": [16]}}


def _ppo(**changes) -> PPOConfig:
    return PPOConfig(**{**SMALL_PPO, **changes})


@pytest.fixture(autouse=True, scope="module")
def _one_torch_thread():
    """Tiny models: more threads only add contention on a shared CI box."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _vec_env(**kwargs):
    return make_maskable_vec_env(n_envs=1, map_file=MAP, opponent="noop", action_space_type="flat_discrete", **kwargs)


def _weights(model) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in model.policy.parameters()])


# ---------------------------------------------------------------------------
# resolve_device
# ---------------------------------------------------------------------------


class TestResolveDevice:
    @pytest.mark.parametrize("requested", ["auto", None])
    @pytest.mark.parametrize("cuda, expected", [(True, "cuda"), (False, "cpu")])
    def test_auto_follows_cuda(self, monkeypatch, requested, cuda, expected):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        assert resolve_device(requested) == expected

    @pytest.mark.parametrize("requested", ["cpu", "cuda", "cuda:1", "mps"])
    def test_explicit_device_is_kept(self, monkeypatch, requested):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert resolve_device(requested) == requested

    def test_auto_never_picks_mps(self, monkeypatch):
        """An Apple GPU changes results, so it has to be asked for by name."""
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        assert resolve_device("auto") == "cpu"

    def test_auto_without_torch_is_cpu(self, monkeypatch):
        real_import = builtins.__import__

        def no_torch(name, *args, **kwargs):
            if name == "torch":
                raise ImportError("no torch here")
            return real_import(name, *args, **kwargs)

        monkeypatch.delitem(sys.modules, "torch")
        monkeypatch.setattr(builtins, "__import__", no_torch)
        assert resolve_device("auto") == "cpu"
        assert resolve_device("cuda") == "cuda"


class TestCheckDevice:
    """One check for train_bootstrap.py's preflight and the other trainers' (cli_config.check_run_inputs)."""

    @pytest.mark.parametrize("requested", [None, "auto", "cpu", "cuda", "cuda:1", "mps"])
    def test_a_device_torch_parses_passes(self, monkeypatch, requested):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # only the spelling is checked
        check_device(requested)

    @pytest.mark.parametrize("requested", ["gpu", "tpu", "cuda:x", ""])
    def test_one_it_cannot_parse_is_refused(self, requested):
        with pytest.raises(ValueError, match=rf"^ppo\.device {requested!r} is not a torch device \(expected auto, cpu,"):
            check_device(requested)


# ---------------------------------------------------------------------------
# limit_torch_threads
# ---------------------------------------------------------------------------


class TestLimitTorchThreads:
    @pytest.fixture(autouse=True)
    def _restore_threads(self):
        before = torch.get_num_threads()
        yield
        torch.set_num_threads(before)

    def test_sets_and_returns_the_count(self):
        assert limit_torch_threads(1) == 1
        assert torch.get_num_threads() == 1
        assert limit_torch_threads(2) == 2
        assert torch.get_num_threads() == 2
        assert limit_torch_threads(np.int64(1)) == 1

    def test_none_leaves_torch_alone(self):
        torch.set_num_threads(2)
        assert limit_torch_threads(None) == 2
        assert torch.get_num_threads() == 2

    @pytest.mark.parametrize("bad", [0, -1, 1.5, "2", True])
    def test_rejects_anything_but_a_positive_integer(self, bad):
        before = torch.get_num_threads()
        with pytest.raises(ValueError, match="torch threads"):
            limit_torch_threads(bad)
        assert torch.get_num_threads() == before


# ---------------------------------------------------------------------------
# seed_everything
# ---------------------------------------------------------------------------


def _draws():
    return random.random(), float(np.random.rand()), float(torch.rand(1))


class TestSeedEverything:
    @pytest.fixture(autouse=True)
    def _restore_rngs(self):
        states = random.getstate(), np.random.get_state(), torch.get_rng_state()
        yield
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])

    def test_same_seed_same_draws_from_all_three(self):
        seed_everything(7)
        first = _draws()
        seed_everything(7)
        assert _draws() == first
        seed_everything(8)
        other = _draws()
        assert all(a != b for a, b in zip(other, first, strict=True))

    def test_matches_sb3_set_random_seed(self):
        """train_self_play.py seeds with SB3's helper today; switching to this one must not move its runs."""
        set_random_seed(11)
        expected = _draws()
        seed_everything(11)
        assert _draws() == expected

    def test_none_seeds_nothing(self):
        seed_everything(3)
        _draws()
        expected_next = (random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state().clone())
        seed_everything(None)
        assert random.getstate() == expected_next[0]
        np.testing.assert_array_equal(np.random.get_state()[1], expected_next[1])
        assert torch.equal(torch.get_rng_state(), expected_next[2])


# ---------------------------------------------------------------------------
# resolve_policy_kwargs / ppo_class / build_ppo
# ---------------------------------------------------------------------------


class TestResolvePolicyKwargs:
    def test_dotted_feature_extractor_becomes_the_class(self):
        from reinforcetactics.rl.extractors import SpatialFeatureExtractor

        given = {"features_extractor_class": "reinforcetactics.rl.extractors.SpatialFeatureExtractor", "net_arch": [8]}
        resolved = resolve_policy_kwargs(given)
        assert resolved == {"features_extractor_class": SpatialFeatureExtractor, "net_arch": [8]}
        assert isinstance(given["features_extractor_class"], str)  # the config's dict is not rewritten

    def test_passes_through_what_needs_no_resolving(self):
        assert resolve_policy_kwargs(None) is None
        assert resolve_policy_kwargs({}) == {}
        assert resolve_policy_kwargs({"net_arch": [64, 64]}) == {"net_arch": [64, 64]}
        assert resolve_policy_kwargs({"features_extractor_class": dict}) == {"features_extractor_class": dict}

    def test_undotted_or_missing_reference_fails(self):
        with pytest.raises(ValueError, match="not dotted"):
            resolve_policy_kwargs({"features_extractor_class": "SpatialFeatureExtractor"})
        with pytest.raises(AttributeError):
            resolve_policy_kwargs({"features_extractor_class": "reinforcetactics.rl.extractors.NoSuchClass"})

    def test_activation_and_optimizer_strings_become_classes(self):
        """They passed through as strings, and the model build failed with "'str' object is not callable"."""
        given = {"activation_fn": "torch.nn.Tanh", "optimizer_class": "torch.optim.AdamW", "net_arch": [8]}
        assert resolve_policy_kwargs(given) == {
            "activation_fn": torch.nn.Tanh,
            "optimizer_class": torch.optim.AdamW,
            "net_arch": [8],
        }
        policy = build_ppo(_ppo(policy_kwargs=given), _vec_env(), seed=0).policy
        assert isinstance(policy.optimizer, torch.optim.AdamW)
        assert isinstance(policy.mlp_extractor.policy_net[1], torch.nn.Tanh)

    @pytest.mark.parametrize(
        ("key", "value", "error", "message"),
        [
            ("activation_fn", "Tanh", ValueError, "activation_fn string 'Tanh' is not dotted"),
            ("activation_fn", "..torch.nn.Tanh", ValueError, "activation_fn string '..torch.nn.Tanh' is not dotted"),
            ("activation_fn", "torch.nn.NoSuch", AttributeError, "activation_fn cannot be imported"),
            ("activation_fn", "torch.nn.functional.relu", ValueError, "activation_fn must name a class"),
            ("optimizer_class", "no_such_module.Adam", ImportError, "optimizer_class cannot be imported"),
        ],
    )
    def test_a_bad_reference_names_its_key(self, key, value, error, message):
        with pytest.raises(error, match=message):
            resolve_policy_kwargs({key: value})


class TestPPOClass:
    def test_class_per_config(self):
        assert ppo_class(PPOConfig()) is MaskablePPO
        assert ppo_class(PPOConfig(turn_discounting=True)) is TurnDiscountedMaskablePPO
        assert ppo_class(PPOConfig(), masked=False) is PPO

    def test_plain_ppo_cannot_turn_discount(self):
        with pytest.raises(ValueError, match="turn_discounting"):
            ppo_class(PPOConfig(turn_discounting=True), masked=False)


class TestBuildPPO:
    def test_same_seed_gives_identical_initial_weights(self):
        """The flat MaskablePPO trainer built its model without ``seed=``: two ``--seed 3`` runs started from different weights."""
        ppo = _ppo()
        first = _weights(build_ppo(ppo, _vec_env(), seed=3))
        torch.rand(5)  # whatever happened to the global RNG in between must not matter
        second = _weights(build_ppo(ppo, _vec_env(), seed=3))
        other = _weights(build_ppo(ppo, _vec_env(), seed=4))

        assert torch.equal(first, second)
        assert not torch.equal(first, other)

    def test_same_seed_gives_identical_training(self):
        ppo = _ppo()
        trained = []
        for _ in range(2):
            model = build_ppo(ppo, _vec_env(seed=3), seed=3)
            model.learn(total_timesteps=32)
            trained.append(_weights(model))
        assert torch.equal(trained[0], trained[1])

    def test_the_curriculum_runners_factory_builds_with_the_run_seed_and_tensorboard_dir(self, tmp_path):
        """bootstrap._default_model_factory is this helper called with cfg.seed, verbose 0 and <run>/tensorboard."""
        from reinforcetactics.rl import bootstrap

        cfg = TrainingConfig(seed=5, ppo=_ppo(ent_coef=0.02, gamma=0.97))
        reference = bootstrap._default_model_factory(_vec_env(), cfg, tmp_path)
        model = build_ppo(cfg.ppo, _vec_env(), seed=cfg.seed, tensorboard_log=str(tmp_path / "tensorboard"))

        assert type(model) is type(reference)
        assert torch.equal(_weights(model), _weights(reference))
        for name in ("n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "ent_coef", "vf_coef", "max_grad_norm"):
            assert getattr(model, name) == getattr(reference, name), name
        assert (model.seed, model.verbose, model.tensorboard_log) == (
            reference.seed,
            reference.verbose,
            reference.tensorboard_log,
        )
        assert model.policy_kwargs == reference.policy_kwargs
        assert model.device == reference.device

    def test_takes_its_hyperparameters_from_the_config(self):
        """The hand-written copies fell back to SB3's defaults (ent_coef 0.0) for what they did not list."""
        ppo = _ppo(learning_rate=1e-3, ent_coef=0.05, clip_range=0.1, policy_kwargs={"net_arch": [8]})
        model = build_ppo(ppo, _vec_env(), seed=None, verbose=0)

        assert isinstance(model, MaskablePPO)
        assert (model.ent_coef, model.learning_rate, model.clip_range(1.0)) == (0.05, 1e-3, 0.1)
        assert model.policy_kwargs == {"net_arch": [8]}
        assert model.seed is None and model.tensorboard_log is None

    def test_stability_settings_reach_the_model_and_default_to_sb3s_own(self):
        """ppo.target_kl, clip_range_vf and normalize_advantage could not be configured."""
        model = build_ppo(_ppo(target_kl=0.03, clip_range_vf=5.0, normalize_advantage=False), _vec_env(), seed=0)
        assert (model.target_kl, model.clip_range_vf(1.0), model.normalize_advantage) == (0.03, 5.0, False)

        signature = inspect.signature(MaskablePPO.__init__).parameters
        for name in ("target_kl", "clip_range_vf", "normalize_advantage"):
            assert getattr(PPOConfig(), name) == signature[name].default, name

    def test_policy_class_and_turn_discounting(self):
        from reinforcetactics.rl.pointer_policy import SpatialPointerPolicy

        env = make_maskable_vec_env(
            n_envs=1, map_file=MAP, opponent="noop", action_space_type="flat_discrete", include_action_descriptors=True
        )
        ppo = _ppo(policy="SpatialPointerPolicy", turn_discounting=True, policy_kwargs=None)
        model = build_ppo(ppo, env, seed=0)
        assert isinstance(model, TurnDiscountedMaskablePPO)
        assert isinstance(model.policy, SpatialPointerPolicy)

    def test_device_and_policy_kwargs_overrides(self, monkeypatch):
        """Overrides replace the config's entries (``as_sb3_kwargs`` already carries both names)."""
        from reinforcetactics.rl import runtime
        from reinforcetactics.rl.extractors import SpatialFeatureExtractor

        seen: dict = {}

        class Recorder:
            def __init__(self, policy, env, **kwargs):
                seen.clear()
                seen.update(kwargs, policy=policy, env=env)

        monkeypatch.setattr(runtime, "ppo_class", lambda ppo, masked=True: Recorder)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        ppo = _ppo(device="auto")

        build_ppo(ppo, "env", seed=9)
        assert seen["device"] == "cuda"  # auto, resolved here rather than left to SB3
        assert (seen["policy"], seen["env"], seen["seed"], seen["verbose"]) == ("MultiInputPolicy", "env", 9, 0)
        assert seen["policy_kwargs"] == {"net_arch": [16]} and seen["tensorboard_log"] is None

        build_ppo(
            ppo,
            "env",
            seed=9,
            device="cpu",
            policy_kwargs={"features_extractor_class": "reinforcetactics.rl.extractors.SpatialFeatureExtractor"},
            verbose=1,
            tensorboard_log="tb",
        )
        assert seen["device"] == "cpu"
        assert seen["policy_kwargs"] == {"features_extractor_class": SpatialFeatureExtractor}
        assert (seen["verbose"], seen["tensorboard_log"]) == (1, "tb")
        assert ppo.device == "auto" and ppo.policy_kwargs == {"net_arch": [16]}  # the config is not rewritten

    def test_unmasked_builds_plain_ppo(self):
        from reinforcetactics.rl.masking import build_vec_env, make_env_fn

        env = build_vec_env([make_env_fn(0, 0, mask=False, map_file=MAP, opponent="noop")])
        model = build_ppo(_ppo(), env, seed=1, masked=False)
        assert type(model) is PPO
        model.learn(total_timesteps=16)
