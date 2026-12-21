"""Where an evaluation's sampled actions come from: multi_discrete policies, rejected greedy actions, replay writes.

* A seeded stochastic eval of a masked multi_discrete policy samples from the
  episode's own stream (sb3-contrib keeps that distribution's parts in
  ``distributions``, which the evaluator used to miss, falling back to
  ``model.predict`` and the global stream).
* A greedy eval does not repeat an action the env rejected: the state is
  unchanged, so the argmax would be rejected again until ``max_steps``.
* A replay that cannot be written is a warning; the evaluation goes on.
"""

from __future__ import annotations

import functools
import json
import logging
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from reinforcetactics.experiments.artifacts import END_REASONS
from reinforcetactics.rl.evaluation import EvalEnvPool, _predict_step, evaluate_model, evaluate_model_vec
from reinforcetactics.rl.masking import make_maskable_env

REPO_ROOT = Path(__file__).resolve().parents[1]
STARTER = str(REPO_ROOT / "maps/1v1/starter.csv")
BEGINNER = str(REPO_ROOT / "maps/1v1/beginner.csv")
MD_KWARGS = {"map_file": STARTER, "opponent": "noop", "action_space_type": "multi_discrete", "max_steps": 30, "max_turns": 6}
# A fresh multi_discrete policy on this board takes a rejected per-dimension
# argmax from the first state on (every greedy step was rejected before).
DEADLOCK_KWARGS = {"map_file": BEGINNER, "opponent": "noop", "action_space_type": "multi_discrete", "max_steps": 60}

END_TURN = np.array([5, 0, 0, 0, 0, 0])
# Moving the unit at (0, 0): there is none, so the env always rejects it.
REJECTED = np.array([1, 0, 0, 0, 0, 1])


def _env(**kwargs):
    return make_maskable_env(**kwargs)


def _md_model(env, seed: int = 0) -> MaskablePPO:
    return MaskablePPO(
        "MultiInputPolicy", env, n_steps=8, batch_size=8, n_epochs=1, policy_kwargs={"net_arch": [16]}, seed=seed, device="cpu"
    )


@pytest.fixture(scope="module")
def md_model():
    env = _env(**MD_KWARGS)
    try:
        yield _md_model(env)
    finally:
        env.close()


def _played(result):
    return result["rewards"], result["lengths"], result["outcomes"], result["invalid_actions"], result["resampled_actions"]


class TestMultiDiscreteStochasticEval:
    KW = {"n_episodes": 3, "seed": 11, "deterministic": False, "seats": [1, 2]}

    def test_the_masked_multi_categorical_is_read_not_model_predict(self, md_model, monkeypatch):
        """model.predict samples from torch's global stream; a seeded eval must not reach it."""
        env = _env(**MD_KWARGS)
        try:

            def predict(*args, **kwargs):
                raise AssertionError("a seeded stochastic eval fell back to model.predict")

            monkeypatch.setattr(md_model, "predict", predict)
            result = evaluate_model(md_model, env, **self.KW)
        finally:
            env.close()
        assert result["episodes"] == 6

    def test_serial_and_every_pool_size_play_the_same_episodes(self, md_model):
        env = _env(**MD_KWARGS)
        try:
            serial = evaluate_model(md_model, env, **self.KW)
        finally:
            env.close()
        for size in (1, 2, 3):
            with closing(EvalEnvPool([functools.partial(_env, **MD_KWARGS)] * size)) as pool:
                assert _played(evaluate_model_vec(md_model, pool, **self.KW)) == _played(serial), size

    def test_the_eval_seed_alone_decides_and_the_global_stream_is_left_alone(self, md_model):
        env = _env(**MD_KWARGS)
        try:
            results = []
            for global_seed in (0, 12345):
                torch.manual_seed(global_seed)
                before = torch.get_rng_state()
                results.append(_played(evaluate_model(md_model, env, **self.KW)))
                assert torch.equal(torch.get_rng_state(), before)
        finally:
            env.close()
        assert results[0] == results[1]

    def test_the_episodes_do_sample(self, md_model):
        """Not the argmax: a sampled eval of a fresh policy differs from the greedy one."""
        env = _env(**MD_KWARGS)
        try:
            sampled = evaluate_model(md_model, env, **self.KW)
            greedy = evaluate_model(md_model, env, **{**self.KW, "deterministic": True})
        finally:
            env.close()
        assert _played(sampled) != _played(greedy)


@pytest.fixture(scope="module")
def deadlocked():
    env = _env(**DEADLOCK_KWARGS)
    try:
        yield _md_model(env), env
    finally:
        env.close()


class TestGreedyEvalAfterARejectedAction:
    def test_the_next_step_is_sampled_and_the_episode_moves_on(self, deadlocked, tmp_path):
        model, env = deadlocked
        result = evaluate_model(
            model, env, n_episodes=3, seed=0, deterministic=True, trace_dir=tmp_path, trace_end_reasons=END_REASONS
        )
        # Before: 60 rejected greedy actions in every episode, all truncated at max_steps.
        assert all(invalid < length for invalid, length in zip(result["invalid_actions"], result["lengths"]))
        assert sum(result["resampled_actions"]) > 0
        for trace in result["traces"]:
            steps = [json.loads(line) for line in Path(trace).read_text().splitlines()[1:]]
            for previous, step in zip(steps, steps[1:]):
                assert step["resampled"] is (not previous["valid_action"])
            assert sum(s["resampled"] for s in steps) <= sum(not s["valid_action"] for s in steps)

    def test_a_valid_greedy_step_stays_greedy(self, md_model):
        """The fallback only follows a rejection: a policy whose argmax is accepted plays its argmax."""
        env = _env(**{**MD_KWARGS, "action_space_type": "flat_discrete", "max_flat_actions": 64})
        try:
            flat = MaskablePPO("MultiInputPolicy", env, n_steps=8, batch_size=8, policy_kwargs={"net_arch": [16]}, seed=0)
            result = evaluate_model(flat, env, n_episodes=2, seed=3, deterministic=True)
        finally:
            env.close()
        assert result["invalid_actions"] == [0, 0] and result["resampled_actions"] == [0, 0]

    def test_seeded_fallback_draws_are_the_same_in_every_pool(self, deadlocked):
        model, env = deadlocked
        kw = {"n_episodes": 2, "seed": 5, "deterministic": True, "seats": [1, 2]}
        serial = _played(evaluate_model(model, env, **kw))
        assert sum(serial[4]) > 0
        for size in (1, 3):
            with closing(EvalEnvPool([functools.partial(_env, **DEADLOCK_KWARGS)] * size)) as pool:
                assert _played(evaluate_model_vec(model, pool, **kw)) == serial, size

    def test_the_count_survives_a_screened_merge(self, deadlocked):
        from reinforcetactics.rl.evaluation import merge_eval_results

        model, env = deadlocked
        first = evaluate_model(model, env, n_episodes=1, seed=0)
        second = evaluate_model(model, env, n_episodes=1, seed=1)
        merged = merge_eval_results(first, second)
        assert merged["resampled_actions"] == first["resampled_actions"] + second["resampled_actions"]


class _ScriptedModel:
    """A model with only ``predict``: greedy it proposes ``greedy``, sampled it proposes ``sampled``."""

    def __init__(self, greedy, sampled):
        self.greedy, self.sampled = np.asarray(greedy), np.asarray(sampled)
        self.calls: list[bool] = []

    def predict(self, obs, deterministic=True, action_masks=None):
        self.calls.append(bool(deterministic))
        action = self.greedy if deterministic else self.sampled
        batch = obs["grid"].shape[0] if np.ndim(obs["grid"]) == 4 else None
        return (np.stack([action] * batch) if batch else action.copy()), None


class TestFallbackWithoutADistribution:
    def test_a_rejected_greedy_action_is_followed_by_a_sampled_one(self):
        env = _env(**DEADLOCK_KWARGS)
        model = _ScriptedModel(greedy=REJECTED, sampled=END_TURN)
        try:
            result = evaluate_model(model, env, n_episodes=1, seed=0, deterministic=True)
        finally:
            env.close()
        # Greedy, rejected; sampled end_turn; greedy again, rejected; ...
        assert model.calls == [True, False] * (len(model.calls) // 2) + [True] * (len(model.calls) % 2)
        assert result["resampled_actions"][0] == model.calls.count(False) > 0
        assert result["invalid_actions"][0] == model.calls.count(True)

    def test_rows_of_a_batch_are_resampled_alone(self):
        model = _ScriptedModel(greedy=REJECTED, sampled=END_TURN)
        obs = {"grid": np.zeros((3, 2, 2, 1))}
        actions, _ = _predict_step(
            model,
            obs,
            action_masks=None,
            has_action_masks=False,
            deterministic=True,
            batched=True,
            resample=[False, True, False],
        )
        assert [list(a) for a in actions] == [list(REJECTED), list(END_TURN), list(REJECTED)]

    def test_an_episode_that_is_always_rejected_still_ends_at_max_steps(self):
        env = _env(**{**DEADLOCK_KWARGS, "max_steps": 15})
        try:
            result = evaluate_model(_ScriptedModel(REJECTED, REJECTED), env, n_episodes=1, seed=0, deterministic=True)
        finally:
            env.close()
        assert result["lengths"] == [15] and result["end_reasons"]["max_steps_truncate"] == 1
        assert result["invalid_actions"] == [15] and result["resampled_actions"] == [14]


class TestReplayWriteFailure:
    """``save_replay_to_file`` raises OSError; a replay is a diagnostic, so the evaluation goes on."""

    def _blocked_dir(self, tmp_path):
        blocker = tmp_path / "replays"
        blocker.write_text("a file where the replay directory should be")
        return blocker / "deeper"

    @pytest.mark.parametrize("where", ["serial", "local pool", "subprocess pool"])
    def test_a_failed_write_is_a_warning(self, md_model, tmp_path, caplog, where):
        replay_dir = self._blocked_dir(tmp_path)
        kw = {"n_episodes": 2, "seed": 1, "replay_dir": replay_dir}
        with caplog.at_level(logging.WARNING, logger="reinforcetactics.rl.evaluation"):
            if where == "serial":
                env = _env(**MD_KWARGS)
                try:
                    result = evaluate_model(md_model, env, **kw)
                finally:
                    env.close()
            else:
                fns = [functools.partial(_env, **MD_KWARGS)] * 2
                with closing(EvalEnvPool(fns, use_subprocess=where == "subprocess pool")) as pool:
                    result = evaluate_model_vec(md_model, pool, **kw)
                    # The pool is still usable: its worker survived the failed write.
                    assert evaluate_model_vec(md_model, pool, n_episodes=1, seed=1)["episodes"] == 1
        assert result["episodes"] == 2 and result["replays"] == []
        warnings = [r.getMessage() for r in caplog.records if "Could not save evaluation replay" in r.getMessage()]
        assert len(warnings) == 2 and all("the evaluation goes on without it" in w for w in warnings)

    def test_a_written_replay_is_listed(self, md_model, tmp_path):
        env = _env(**MD_KWARGS)
        try:
            result = evaluate_model(md_model, env, n_episodes=1, seed=1, replay_dir=tmp_path / "replays")
        finally:
            env.close()
        assert len(result["replays"]) == 1 and Path(result["replays"][0]).is_file()
