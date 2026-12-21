"""``TrainingMetricsCallback`` logs the gradient norm SB3 computes, clips by and discards (review ops-8)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch
from stable_baselines3.common.logger import configure

from reinforcetactics.experiments.artifacts import TRAIN_METRICS_COLUMNS
from reinforcetactics.rl.callbacks import TrainingMetricsCallback
from reinforcetactics.rl.config import PPOConfig
from reinforcetactics.rl.masking import make_maskable_vec_env
from reinforcetactics.rl.ppo_extensions import CriticWarmupCallback
from reinforcetactics.rl.runtime import build_ppo

MAP = "maps/1v1/beginner.csv"
NEW_KEYS = {"train/grad_norm", "train/grad_clipped_fraction"}


def _model(**ppo):
    env = make_maskable_vec_env(n_envs=1, map_file=MAP, opponent="noop", action_space_type="flat_discrete", max_steps=20)
    small = {"n_steps": 32, "batch_size": 8, "n_epochs": 2, "device": "cpu", "policy_kwargs": {"net_arch": [16]}}
    return build_ppo(PPOConfig(**{**small, **ppo}), env, seed=0)


@pytest.fixture
def clipped(monkeypatch) -> list[float]:
    """The pre-clip norms SB3's own ``clip_grad_norm_`` calls return."""
    norms: list[float] = []
    original = torch.nn.utils.clip_grad_norm_

    def recording(*args, **kwargs):
        norm = original(*args, **kwargs)
        norms.append(float(norm))
        return norm

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", recording)
    return norms


@pytest.mark.parametrize("critic_only", [False, True])
def test_it_logs_the_norm_before_clipping(clipped, critic_only):
    """One update of 8 minibatches; also when only the critic's parameters have a gradient."""
    model = _model()
    callback = TrainingMetricsCallback()
    model.learn(32, callback=[CriticWarmupCallback(32), callback] if critic_only else [callback])

    logged = model.logger.name_to_value
    assert len(clipped) == 8
    assert logged["train/grad_norm"] == pytest.approx(sum(clipped) / 8, rel=1e-5)
    assert logged["train/grad_clipped_fraction"] == sum(norm > model.max_grad_norm for norm in clipped) / 8


def test_the_clipped_fraction_follows_max_grad_norm(clipped):
    model = _model()
    model.learn(32, callback=TrainingMetricsCallback())
    middle = sorted(clipped)[4]
    clipped.clear()
    model = _model(max_grad_norm=middle)
    model.learn(32, callback=TrainingMetricsCallback())
    expected = sum(norm > middle for norm in clipped) / 8
    assert 0 < expected < 1 and model.logger.name_to_value["train/grad_clipped_fraction"] == expected


def test_training_is_unchanged_and_no_hook_is_left():
    weights = []
    for callback in (None, TrainingMetricsCallback()):
        model = _model()
        model.learn(96, callback=callback)
        weights.append(torch.cat([p.detach().flatten() for p in model.policy.parameters()]))
        assert not any(p._backward_hooks for p in model.policy.parameters())
    assert torch.equal(*weights)


def test_it_reaches_tensorboard_and_leaves_the_csv_as_it_was(tmp_path: Path):
    """The CSV has no new column: a file an earlier version began would get rows wider than its header."""
    pytest.importorskip("tensorboard")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    model = _model()
    model.set_logger(configure(str(tmp_path / "tb"), ["tensorboard"]))
    callback = TrainingMetricsCallback(csv_path=tmp_path / "train_metrics.csv")
    model.learn(96, callback=callback)
    model.logger.close()

    events = EventAccumulator(str(tmp_path / "tb"))
    events.Reload()
    assert set(events.Tags()["scalars"]) >= NEW_KEYS
    # Dumped with the other metrics of the same update.
    assert [e.step for e in events.Scalars("train/grad_norm")] == [e.step for e in events.Scalars("train/value_loss")]
    with (tmp_path / "train_metrics.csv").open(encoding="utf-8") as fh:
        assert next(csv.reader(fh)) == list(TRAIN_METRICS_COLUMNS)
    assert not NEW_KEYS & set(TRAIN_METRICS_COLUMNS)
    assert not any(NEW_KEYS & set(record) for record in callback.records)
