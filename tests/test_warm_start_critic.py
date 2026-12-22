"""The critic-only first phase of a warm-started curriculum run (``warm_start_critic_steps``).

Behaviour cloning trains a policy's encoder and actor and leaves its critic
at random. PPO went straight on from there, and the first value losses,
through the shared encoder, overwrote the clone within a few updates (review
bc-2). The phase trains only the value head until the critic has something to
say, then gives the whole policy back to PPO.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import torch
from stable_baselines3.common.callbacks import BaseCallback

from reinforcetactics.rl import bootstrap, callbacks
from reinforcetactics.rl.bootstrap import run_curriculum
from reinforcetactics.rl.config import PPOConfig, TrainingConfig, config_from_dict
from reinforcetactics.rl.gym_env import sync_policy_env_settings
from reinforcetactics.rl.masking import make_maskable_vec_env
from reinforcetactics.rl.ppo_extensions import CriticWarmupCallback
from reinforcetactics.rl.runtime import build_ppo
from tests.test_curriculum_recovery import MAP

CRITIC = ("value_net", "value_mlp", "mlp_extractor.value_net", "vf_features_extractor")
SMALL_POINTER = {"channels": 8, "num_res_blocks": 1, "global_hidden_dim": 16, "action_hidden_dim": 8}
POLICIES: dict[str, dict[str, Any]] = {
    "default": {
        "policy_kwargs": {
            "net_arch": [16],
            "features_extractor_class": "reinforcetactics.rl.extractors.SpatialFeatureExtractor",
            "features_extractor_kwargs": {"features_dim": 16},
        }
    },
    "pointer": {"policy": "SpatialPointerPolicy", "policy_kwargs": SMALL_POINTER},
    "pointer_two_encoders": {
        "policy": "SpatialPointerPolicy",
        "policy_kwargs": {**SMALL_POINTER, "share_features_extractor": False},
    },
}
N_STEPS = 32


def _build(name: str, **ppo: Any) -> Any:
    # Two short turns that end in a draw worth -50: every return is large, as in the shipped configs, and alike.
    env = make_maskable_vec_env(
        n_envs=1,
        map_file=MAP,
        opponent="random",
        action_space_type="flat_discrete",
        max_flat_actions=64,
        include_action_descriptors=name != "default",
        max_turns=2,
        max_actions_per_turn=4,
        enabled_units=["W"],
        reward_config={"draw": -50.0},
    )
    small = {"n_steps": N_STEPS, "batch_size": 16, "n_epochs": 2, "device": "cpu"}
    return build_ppo(PPOConfig(**{**small, **POLICIES[name], **ppo}), env, seed=0)


def _split(policy: Any) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """``(critic, everything else)``: copies of the parameters by name."""
    named = {name: param.detach().clone() for name, param in policy.named_parameters()}
    critic = {name: value for name, value in named.items() if name.startswith(CRITIC)}
    return critic, {name: value for name, value in named.items() if name not in critic}


def _same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return all(torch.equal(a[name], b[name]) for name in a)


class _AtRolloutStart(BaseCallback):
    """Copies of the weights, and the last update's value loss and KL, at the start of every rollout and at the end."""

    def __init__(self) -> None:
        super().__init__()
        self.rest: list[dict[str, torch.Tensor]] = []
        self.critic: list[dict[str, torch.Tensor]] = []
        self.value_loss: list[float] = []
        self.kl: list[float] = []

    def _snapshot(self) -> None:
        critic, rest = _split(self.model.policy)
        self.critic.append(critic)
        self.rest.append(rest)
        logged = self.model.logger.name_to_value
        if "train/value_loss" in logged:
            self.value_loss.append(float(logged["train/value_loss"]))
            self.kl.append(float(logged["train/approx_kl"]))

    def _on_rollout_start(self) -> None:
        self._snapshot()

    def _on_training_end(self) -> None:
        self._snapshot()

    def _on_step(self) -> bool:
        return True


@pytest.mark.parametrize("name", POLICIES)
def test_only_the_critic_moves_until_the_phase_ends(name):
    model = _build(name)
    parameters = dict(model.policy.named_parameters())
    # One the caller froze itself: the phase must not hand it back trainable.
    own = next(name for name in parameters if name.startswith("features_extractor"))
    parameters[own].requires_grad_(False)
    seen = _AtRolloutStart()

    model.learn(4 * N_STEPS, callback=[seen, CriticWarmupCallback(2 * N_STEPS)])

    start, first, second, third, _ = seen.rest
    assert _same(start, first) and _same(start, second)
    assert not _same(second, third)
    # Every part of the critic trains, its own encoder included when it has one.
    for before, after in zip(seen.critic[:2], seen.critic[1:3], strict=True):
        assert {name for name in before if not torch.equal(before[name], after[name])} == set(before)
    # Encoder and actor both moved afterwards.
    moved = {name.split(".")[0] for name in second if not torch.equal(second[name], third[name])}
    assert "features_extractor" in moved and moved & {"action_net", "pointer_head"}
    assert {name for name, p in parameters.items() if not p.requires_grad} == {own}


def test_the_value_loss_falls_and_target_kl_does_not_cut_the_phase_short():
    """The frozen policy has KL 0, so a target_kl that would stop almost any update leaves the critic its epochs."""
    model = _build("pointer", target_kl=1e-9, n_epochs=4, learning_rate=3e-3)
    seen = _AtRolloutStart()
    model.learn(8 * N_STEPS, callback=[seen, CriticWarmupCallback(8 * N_STEPS)])
    assert _same(seen.rest[0], seen.rest[-1])
    assert seen.kl == pytest.approx([0.0] * 8, abs=1e-6)
    assert model._n_updates == 8 * 4
    # The run ended after the last rollout's update: nothing is left for a later learn() to replace.
    assert model.critic_only_rollout is False
    assert sum(seen.value_loss[-2:]) < 0.5 * sum(seen.value_loss[:2])


def test_a_policy_without_a_value_head_of_a_known_name_is_refused(monkeypatch):
    monkeypatch.setattr("reinforcetactics.rl.ppo_extensions._CRITIC_MODULES", ("no_such_module",))
    with pytest.raises(ValueError, match="would train nothing"):
        _build("default").learn(N_STEPS, callback=CriticWarmupCallback(N_STEPS))


# ---------------------------------------------------------------------------
# In the curriculum runner
# ---------------------------------------------------------------------------


def _config(warm_start: Path | None, critic_steps: int, **stage: Any) -> TrainingConfig:
    """Two stages of the small pointer policy; every eval passes, so a stage promotes at its window's first eval."""
    base = {"map_file": MAP, "opponent": "random", "promotion_win_rate": 0.0, "patience": 1, "max_timesteps": 256}
    return config_from_dict(
        {
            "seed": 3,
            "warm_start_path": str(warm_start) if warm_start else None,
            "warm_start_critic_steps": critic_steps,
            "env": {
                "n_envs": 1,
                "use_subprocess": False,
                "action_space_type": "flat_discrete",
                "include_action_descriptors": True,
                "max_flat_actions": 64,
                "max_steps": 20,
                "max_turns": 4,
                "enabled_units": ["W"],
            },
            "ppo": {"n_steps": N_STEPS, "batch_size": 16, "n_epochs": 1, "device": "cpu", **POLICIES["pointer"]},
            "eval": {"eval_freq": 32, "n_eval_episodes": 1, "checkpoint_freq": 1000, "eval_both_modes": False},
            "curriculum": {
                "stages": [
                    {**base, "name": "s1", "min_timesteps_before_promotion": 128, **stage},
                    {**base, "name": "s2", "min_timesteps_before_promotion": 64},
                ]
            },
        }
    )


@pytest.fixture(scope="module")
def clone(tmp_path_factory) -> Path:
    """A checkpoint of an untrained policy, standing in for a behaviour-cloned one."""
    path = tmp_path_factory.mktemp("clone") / "bc.zip"
    cfg = bootstrap.resolve_config(_config(None, 0))
    env = bootstrap._default_train_env_factory(cfg.curriculum.stages[0], cfg)
    model = build_ppo(cfg.ppo, env, seed=11)
    sync_policy_env_settings(model, env)
    model.save(path)
    env.close()
    return path


class _Watch:
    """The weights outside the critic, and whether they are trainable, at every rollout start of a run."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.rest: dict[int, dict[str, torch.Tensor]] = {}
        self.trainable: dict[int, bool] = {}
        self.stop_at: int | None = None
        original_end = callbacks.TrainingMetricsCallback._on_rollout_end
        original_step = callbacks.RollingCheckpointCallback._on_step
        watch = self

        def on_rollout_end(self) -> None:
            # Just before train(): what the update is about to do.
            step = int(self.model.num_timesteps)
            watch.rest[step] = _split(self.model.policy)[1]
            watch.trainable[step] = all(p.requires_grad for p in self.model.policy.parameters())
            original_end(self)

        def on_step(self) -> bool:
            if watch.stop_at is not None and self.num_timesteps >= watch.stop_at:
                raise KeyboardInterrupt
            return original_step(self)

        monkeypatch.setattr(callbacks.TrainingMetricsCallback, "_on_rollout_end", on_rollout_end)
        monkeypatch.setattr(callbacks.RollingCheckpointCallback, "_on_step", on_step)


def test_an_interrupted_phase_finishes_after_a_resume(clone, tmp_path, monkeypatch):
    watch = _Watch(monkeypatch)
    watch.stop_at = 40  # inside the phase, between two rollouts' ends
    cfg = _config(clone, 96, min_timesteps_before_promotion=160)
    models: list[Any] = []

    def factory(vec_env: Any, cfg: TrainingConfig, output_dir: Path) -> Any:
        models.append(build_ppo(cfg.ppo, vec_env, seed=cfg.seed))
        return models[-1]

    with pytest.raises(KeyboardInterrupt):
        run_curriculum(cfg, tmp_path / "run", model_factory=factory)
    assert watch.trainable == {32: False}
    assert all(p.requires_grad for p in models[0].policy.parameters())  # also after a learn() that raised
    loaded = copy.deepcopy(watch.rest[32])

    watch.stop_at = None
    result = run_curriculum(cfg, tmp_path / "run", resume=True)

    # The resumed rollouts begin at 40 and 72, both inside the phase, and at 104, after it.
    in_phase = {step: trainable for step, trainable in watch.trainable.items() if step <= 104}
    assert in_phase == {32: False, 72: False, 104: False}
    assert _same(loaded, watch.rest[72]) and _same(loaded, watch.rest[104]) and _same(loaded, watch.rest[136])
    after = [step for step in watch.trainable if step > 104]
    assert after and all(watch.trainable[step] for step in after)
    assert not _same(loaded, _split(result["model"].policy)[1])


def test_an_interrupted_last_rollout_of_the_phase_is_replaced_by_a_critic_only_one(clone, tmp_path, monkeypatch):
    """It passes the phase's last step before its update: resumed there, the clone met an untrained critic."""
    watch = _Watch(monkeypatch)
    watch.stop_at = 20  # past step 16, inside the first rollout, before any update
    cfg = _config(clone, 16)
    with pytest.raises(KeyboardInterrupt):
        run_curriculum(cfg, tmp_path / "run")
    assert watch.trainable == {}

    watch.stop_at = None
    result = run_curriculum(cfg, tmp_path / "run", resume=True)
    first, *later = watch.trainable.values()
    assert first is False and later and all(later)
    assert result["model"].critic_only_rollout is False


def test_the_phase_ends_with_the_first_stage(clone, tmp_path, monkeypatch):
    """The first stage promotes inside a phase longer than its budget; the second trains the whole policy."""
    watch = _Watch(monkeypatch)
    run_curriculum(_config(clone, 10_000, min_timesteps_before_promotion=64), tmp_path / "run")
    first, *later = watch.trainable.values()
    assert first is False and later and all(later)


@pytest.mark.parametrize("critic_steps", [0, 64])
def test_without_a_warm_start_or_a_setting_nothing_is_frozen(clone, tmp_path, monkeypatch, caplog, critic_steps):
    """Off by default; and with no warm start loaded the phase is skipped, with a warning."""
    watch = _Watch(monkeypatch)
    with caplog.at_level("WARNING", logger="reinforcetactics.rl.bootstrap"):
        run_curriculum(_config(None if critic_steps else clone, critic_steps), tmp_path / "run")
    assert all(watch.trainable.values()) and watch.trainable
    assert ("this run loaded no warm start" in caplog.text) is bool(critic_steps)
