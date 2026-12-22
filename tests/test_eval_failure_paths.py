"""Evaluation failure paths: a failing eval worker, a bare-policy confirmation eval, screened traces,
the value-calibration target, saved-policy settings drift and the persisted sanity eval."""

from __future__ import annotations

import copy
import functools
import importlib.util
import json
import logging
import os
import signal
import sys
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sb3_contrib import MaskablePPO

from reinforcetactics.experiments.stats import wilson_interval
from reinforcetactics.rl import evaluation
from reinforcetactics.rl.bootstrap import make_stage_env, run_final_sanity_eval
from reinforcetactics.rl.callbacks import PeriodicEvalCallback
from reinforcetactics.rl.checkpoint_eval import SANITY_EVAL_NAME, score_from_result
from reinforcetactics.rl.config import config_from_dict
from reinforcetactics.rl.evaluation import (
    EvalEnvPool,
    EvalWorkerError,
    FirstActionPolicy,
    _aggregate,
    _EpisodeTracker,
    _value_discounting,
    evaluate_model,
    evaluate_model_vec,
)
from reinforcetactics.rl.masking import make_maskable_env
from reinforcetactics.rl.ppo_extensions import TurnDiscountedMaskablePPO
from reinforcetactics.rl.saved_policy import (
    evaluate_saved_policy,
    recorded_env_kwargs,
    resolve_saved_policy_env,
    settings_warnings,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MAP = str(REPO_ROOT / "maps/1v1/starter.csv")
ENV_KWARGS = {
    "map_file": MAP,
    "opponent": "noop",
    "action_space_type": "flat_discrete",
    "max_flat_actions": 64,
    "max_steps": 12,
    "max_turns": 6,
}


def _env(**overrides):
    return make_maskable_env(**{**ENV_KWARGS, **overrides})


def _faulty_env(mode: str, after: int = 3):
    """An eval env whose ``step`` fails after ``after`` healthy steps: it raises, kills its process, or hangs.

    ``"hang_ignoring_sigterm"`` hangs in a process that ignores SIGTERM.
    """
    env = _env()
    base = env.unwrapped
    real_step = base.step
    calls = {"n": 0}

    def step(action):
        calls["n"] += 1
        if calls["n"] > after:
            if mode == "raise":
                raise KeyError("injected eval env failure")
            if mode == "die":
                os._exit(41)
            if mode == "hang_ignoring_sigterm":
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
            time.sleep(600)
        return real_step(action)

    base.step = step
    return env


def _tiny_model(env, *, cls=MaskablePPO, seed: int = 0):
    return cls(
        "MultiInputPolicy",
        env,
        n_steps=8,
        batch_size=8,
        n_epochs=1,
        policy_kwargs={"net_arch": [16]},
        seed=seed,
        device="cpu",
    )


@pytest.fixture(scope="module")
def model():
    env = _env()
    try:
        yield _tiny_model(env)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# eval-r02: a worker that raises, dies or hangs
# ---------------------------------------------------------------------------


class TestEvalWorkerFailures:
    def _pool(self, mode: str) -> EvalEnvPool:
        # Worker 0 is healthy; worker 1 fails a few steps into its first episode.
        return EvalEnvPool([functools.partial(_env), functools.partial(_faulty_env, mode)], use_subprocess=True)

    def test_a_worker_exception_surfaces_with_its_traceback(self, model):
        with closing(self._pool("raise")) as pool:
            with pytest.raises(EvalWorkerError, match="Eval worker 1 failed") as excinfo:
                evaluate_model_vec(model, pool, n_episodes=2, seed=5, seats=[1, 2])
            message = str(excinfo.value)
            # The worker's own traceback, not the BrokenPipeError the seat restore used to raise over it.
            assert "KeyError" in message and "injected eval env failure" in message and "Traceback" in message
            notes = "\n".join(getattr(excinfo.value, "__notes__", []))
            assert "Episodes in play" in notes and "seed 5" in notes and "seat 1" in notes
            # The pool is out of step with its workers: it says so instead of returning stale replies.
            with pytest.raises(EvalWorkerError, match="unusable after an earlier failure"):
                evaluate_model_vec(model, pool, n_episodes=1, seed=5)

    def test_a_dead_worker_is_named_with_its_exit_code(self, model):
        with closing(self._pool("die")) as pool:
            with pytest.raises(EvalWorkerError) as excinfo:
                evaluate_model_vec(model, pool, n_episodes=2, seed=5, seats=[1, 2])
        message = str(excinfo.value)
        assert "Eval worker 1 failed" in message and "exit code 41" in message and "'step'" in message

    @staticmethod
    def _time_only_the_hanging_step(pool: EvalEnvPool, monkeypatch, timeout: float) -> None:
        """Give the pool ``timeout`` for the step worker 1 hangs in, and every other command a generous limit.

        The limit is the whole command's. With 2 s for every command, a
        healthy reset or step that took that long on a loaded machine (or
        worker 0's share of the hanging step) failed the test instead.
        """
        inner = pool._pool
        call, generous, steps = inner._call, 600.0, [0]
        inner.worker_timeout = generous

        def call_timing_the_hang(commands):
            if commands.get(1, ("",))[0] != "step":
                return call(commands)
            steps[0] += 1
            if steps[0] <= 3:  # _faulty_env's healthy steps
                return call(commands)
            replies = call({j: command for j, command in commands.items() if j != 1})
            inner.worker_timeout = timeout
            try:
                return {**replies, **call({1: commands[1]})}
            finally:
                inner.worker_timeout = generous

        monkeypatch.setattr(inner, "_call", call_timing_the_hang)

    @staticmethod
    def _wait_until_ended(processes, within: float = 60.0) -> bool:
        deadline = time.monotonic() + within
        while any(p.is_alive() for p in processes) and time.monotonic() < deadline:
            time.sleep(0.05)
        return not any(p.is_alive() for p in processes)

    @pytest.mark.parametrize("mode", ["hang", "hang_ignoring_sigterm"])
    def test_a_stuck_worker_times_out(self, model, monkeypatch, mode):
        pool = self._pool(mode)
        self._time_only_the_hanging_step(pool, monkeypatch, timeout=2.0)
        try:
            with pytest.raises(EvalWorkerError, match="did not answer 'step' within 2s") as excinfo:
                evaluate_model_vec(model, pool, n_episodes=2, seed=5, seats=[1, 2])
            assert "Eval worker 1 failed" in str(excinfo.value)
        finally:
            closing_started = time.monotonic()
            pool.close()
            closed_in = time.monotonic() - closing_started
        # close() does not wait for the stuck worker (it sleeps 600 s), and ends it.
        assert closed_in < 60
        assert self._wait_until_ended(pool._pool.processes)

    def test_timeout_is_a_pool_argument_with_a_generous_default(self):
        assert evaluation.DEFAULT_EVAL_WORKER_TIMEOUT_S >= 600
        with pytest.raises(ValueError, match="worker_timeout"):
            EvalEnvPool([functools.partial(_env)], use_subprocess=True, worker_timeout=0)
        with closing(EvalEnvPool([functools.partial(_env)], use_subprocess=True, worker_timeout=None)) as pool:
            assert pool._pool.worker_timeout is None

    def test_a_failing_local_env_keeps_its_own_error_and_restores_seats(self, model):
        healthy, faulty = _env(), _faulty_env("raise")
        with closing(EvalEnvPool.from_envs([healthy, faulty])) as pool:
            with pytest.raises(KeyError, match="injected eval env failure") as excinfo:
                evaluate_model_vec(model, pool, n_episodes=2, seed=5, seats=[2, 1])
            assert "Episodes in play" in "\n".join(excinfo.value.__notes__)
            assert healthy.agent_seat == 1 and faulty.agent_seat == 1


# ---------------------------------------------------------------------------
# eval-r04: the confirmation eval passes a bare policy
# ---------------------------------------------------------------------------


class TestBarePolicyEvaluation:
    def test_policy_copy_samples_like_the_model_at_every_pool_size(self, model):
        kwargs = {"n_episodes": 3, "seed": 4_295_970_718, "deterministic": False, "seats": [1, 2]}
        reference = None
        for size in (1, 2, 3):
            with closing(EvalEnvPool([functools.partial(_env)] * size)) as pool:
                from_model = evaluate_model_vec(model, pool, **kwargs)
                from_policy = evaluate_model_vec(copy.deepcopy(model.policy), pool, **kwargs)
            assert from_policy["rewards"] == from_model["rewards"], size
            assert from_policy["outcomes"] == from_model["outcomes"] and from_policy["lengths"] == from_model["lengths"]
            reference = reference or from_model["rewards"]
            assert from_model["rewards"] == reference, "a seeded stochastic eval does not depend on the pool size"
        with closing(_env()) as env:
            assert evaluate_model(copy.deepcopy(model.policy), env, **kwargs)["rewards"] == reference

    def test_confirmation_of_best_model_is_reproducible_from_checkpoint_and_seed(self, model, tmp_path):
        model.save(tmp_path / "best_model.zip")
        with closing(EvalEnvPool([functools.partial(_env)] * 2)) as pool:
            cb = PeriodicEvalCallback(
                pool, eval_freq=100, n_eval_episodes=2, save_dir=tmp_path, deterministic=False, seats=[1, 2], verbose=0
            )
            cb.model = model
            row = {"timesteps": 100, "saved_best": False}
            confirmed = cb.confirm_candidate(row, seed=31, episodes=3, prefer_best=True, rejected=set())
            assert confirmed["checkpoint"] == "best_model"
        with closing(_env()) as env:
            again = evaluate_model(
                MaskablePPO.load(tmp_path / "best_model.zip", device="cpu"),
                env,
                n_episodes=3,
                seed=31,
                deterministic=False,
                seats=[1, 2],
            )
        assert {k: confirmed[k] for k in ("wins", "losses", "draws", "by_seat")} == {
            k: again[k] for k in ("wins", "losses", "draws", "by_seat")
        }


# ---------------------------------------------------------------------------
# eval-r05: the screen block and the rest block share one trace / replay directory
# ---------------------------------------------------------------------------


class TestScreenedEvalArtifacts:
    @pytest.mark.parametrize("pair_seat_seeds", [True, False])
    @pytest.mark.parametrize("pooled", [False, True])
    def test_rest_block_does_not_overwrite_the_screen_blocks_files(self, model, tmp_path, pair_seat_seeds, pooled):
        # max_steps=5: every episode truncates, so every episode leaves a trace and a replay.
        make = functools.partial(_env, max_steps=5, max_turns=None)
        eval_env = EvalEnvPool([make] * 2) if pooled else make()
        try:
            cb = PeriodicEvalCallback(
                eval_env,
                eval_freq=100,
                n_eval_episodes=4,
                eval_seed_base=7000,
                trace_dir=tmp_path / "traces",
                replay_dir=tmp_path / "replays",
                replay_end_reasons=("max_steps_truncate",),
                seats=[1, 2],
                pair_seat_seeds=pair_seat_seeds,
                screen_episodes=2,
                screen_threshold=0.0,
                track_breakdown=False,
                verbose=0,
            )
            cb.model = model
            cb.num_timesteps = 100
            cb._do_eval(block=1)
        finally:
            eval_env.close()
        row = cb.results[0]
        assert row["episodes"] == 8 and row["screened_out"] is False
        assert row["end_reasons"]["max_steps_truncate"] == 8
        for key in ("traces", "replays"):
            assert len(row[key]) == len(set(row[key])) == 8, key
            assert all(Path(p).is_file() for p in row[key])
            assert len(list((tmp_path / key).rglob("episode_*"))) == 8
        # Every trace is still the episode the row says it is.
        headers = [json.loads(Path(p).read_text().splitlines()[0])["_header"] for p in row["traces"]]
        assert sorted(h["episode_index"] for h in headers) == list(range(8))
        expected_seeds = [7000, 7001] * 2 + [7002, 7003] * 2 if pair_seat_seeds else list(range(7000, 7008))
        assert [h["seed"] for h in headers] == expected_seeds
        assert [h["seat"] for h in headers] == [1, 1, 2, 2, 1, 1, 2, 2]

    def test_replay_cap_covers_both_blocks(self, model, tmp_path):
        eval_env = _env(max_steps=5, max_turns=None)
        try:
            cb = PeriodicEvalCallback(
                eval_env,
                eval_freq=100,
                n_eval_episodes=4,
                replay_dir=tmp_path / "replays",
                replay_end_reasons=("max_steps_truncate",),
                max_replays=3,
                screen_episodes=2,
                screen_threshold=0.0,
                track_breakdown=False,
                verbose=0,
            )
            cb.model = model
            cb.num_timesteps = 100
            cb._do_eval(block=1)
        finally:
            eval_env.close()
        replays = cb.results[0]["replays"]
        assert len(replays) == len(set(replays)) == 3 and all(Path(p).is_file() for p in replays)

    def test_index_offset_numbers_files_and_records(self, model, tmp_path):
        with closing(_env(max_steps=5, max_turns=None)) as env:
            first = evaluate_model(model, env, n_episodes=2, seed=1, trace_dir=tmp_path)
            second = evaluate_model(model, env, n_episodes=2, seed=3, trace_dir=tmp_path, index_offset=2)
        names = sorted(Path(p).name for p in first["traces"] + second["traces"])
        assert names == [f"episode_{i:04d}_max_steps_truncate.jsonl" for i in range(4)]


# ---------------------------------------------------------------------------
# eval-r07: value_mae / value_bias compare V(s0) with the return the critic is trained on
# ---------------------------------------------------------------------------


def _played(rewards, turn_ends, *, gamma, turn_discounting=False, value=2.0):
    tracker = _EpisodeTracker(
        0,
        seed=0,
        seat=1,
        agent_player=1,
        track_breakdown=False,
        keep_trace=False,
        track_policy_health=True,
        gamma=gamma,
        turn_discounting=turn_discounting,
    )
    for i, (reward, turn_end) in enumerate(zip(rewards, turn_ends, strict=True)):
        info = {"is_turn_end": turn_end}
        diag = {"value_pred": value, "norm_entropy": None, "greedy_disagreed": False}
        tracker.on_step(0, reward, i == len(rewards) - 1, False, info, diag=diag)
    return tracker.finish({"end_reason": "elimination", "winner": 1}, trace_dir=None, trace_triggers=set(), seat_tag=False)


class TestValueCalibrationTarget:
    REWARDS = [1.0, 2.0, 4.0, 8.0]
    TURN_ENDS = [False, True, False, True]

    def test_discounted_per_step(self):
        record = _played(self.REWARDS, self.TURN_ENDS, gamma=0.5)
        # 1 + 0.5*2 + 0.25*4 + 0.125*8
        assert record["policy_health"]["discounted_return"] == pytest.approx(4.0)
        health = _aggregate([record], track_breakdown=False, traced=False, track_policy_health=True)["policy_health"]
        assert health["value_target"] == "discounted"
        assert health["value_mae"] == pytest.approx(2.0) and health["value_bias"] == pytest.approx(-2.0)

    def test_discounted_per_turn_end(self):
        record = _played(self.REWARDS, self.TURN_ENDS, gamma=0.5, turn_discounting=True)
        # The discount only advances after a step that ended a turn: 1 + 2 + 0.5*4 + 0.5*8
        assert record["policy_health"]["discounted_return"] == pytest.approx(9.0)
        health = _aggregate([record], track_breakdown=False, traced=False, track_policy_health=True)["policy_health"]
        assert health["value_bias"] == pytest.approx(2.0 - 9.0)

    def test_unknown_gamma_falls_back_to_the_reward_sum_and_says_so(self):
        record = _played(self.REWARDS, self.TURN_ENDS, gamma=None)
        assert record["policy_health"]["discounted_return"] is None
        health = _aggregate([record], track_breakdown=False, traced=False, track_policy_health=True)["policy_health"]
        assert health["value_target"] == "undiscounted" and health["value_bias"] == pytest.approx(2.0 - 15.0)

    def test_the_models_gamma_and_turn_discounting_are_used(self, model):
        assert _value_discounting(model) == (model.gamma, False)
        assert _value_discounting(model.policy) == (None, False)
        assert _value_discounting(MagicMock()) == (None, False)
        with closing(_env()) as env:
            turn_model = _tiny_model(env, cls=TurnDiscountedMaskablePPO)
            assert _value_discounting(turn_model) == (turn_model.gamma, True)
            plain = evaluate_model(model, env, n_episodes=2, seed=3, track_policy_health=True)
            pooled = evaluate_model_vec(model, EvalEnvPool.from_envs([env]), n_episodes=2, seed=3, track_policy_health=True)
        assert plain["policy_health"]["value_target"] == "discounted"
        assert pooled["policy_health"]["value_bias"] == pytest.approx(plain["policy_health"]["value_bias"], abs=1e-6)
        # A 12-step episode of small shaping rewards: the discounted target differs from the reward sum.
        mean_v0 = plain["policy_health"]["mean_initial_value_pred"]
        assert plain["policy_health"]["value_bias"] != pytest.approx(mean_v0 - plain["avg_reward"], abs=1e-9)


# ---------------------------------------------------------------------------
# eval-r03: a saved policy evaluated away from (or against) its training record
# ---------------------------------------------------------------------------


@pytest.fixture
def saved(model, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "model.zip"
    model.save(path)
    return path


class TestSavedPolicySettings:
    def test_no_training_record_is_reported_and_warned_about(self, saved, caplog):
        with caplog.at_level(logging.WARNING, logger="reinforcetactics.rl.saved_policy"):
            result = evaluate_saved_policy(saved, 1, map_file=MAP, seed=3)
        settings = result["settings"]
        assert settings["source"] is None
        assert settings["defaulted_keys"] == ["opponent", "max_steps", "max_turns", "agent_seat"]
        assert settings["effective_kwargs"]["max_steps"] == 200 and settings["effective_kwargs"]["opponent"] == "bot"
        (warning,) = [r for r in caplog.records if r.levelno == logging.WARNING]
        text = warning.getMessage()
        assert "no training record" in text and "max_steps=200" in text

    def test_a_record_that_cannot_be_applied_as_written_is_reported(self, saved, caplog):
        record = {"env_config": {**ENV_KWARGS, "opponent": "self", "max_stepz": 300, "n_envs": 4, "agent_seat": 1}}
        (saved.parent / "config.json").write_text(json.dumps(record))
        with caplog.at_level(logging.WARNING, logger="reinforcetactics.rl.saved_policy"):
            result = evaluate_saved_policy(saved, 1, seed=3)
        settings = result["settings"]
        assert settings["source"] == str(saved.parent / "config.json")
        assert settings["dropped_keys"] == ["max_stepz", "n_envs"] and settings["unknown_keys"] == ["max_stepz"]
        assert settings["substitutions"] == [
            {
                "key": "opponent",
                "recorded": "self",
                "used": "bot",
                "reason": "standalone evaluation needs a scripted opponent",
            }
        ]
        assert settings["defaulted_keys"] == [] and result["opponent"] == "bot"
        text = "\n".join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
        assert "max_stepz" in text and "'self' was replaced by 'bot'" in text and "n_envs" not in text

    def test_a_complete_record_evaluates_quietly_in_the_requested_mode_and_seats(self, saved, caplog):
        (saved.parent / "config.json").write_text(json.dumps({"env_config": {**ENV_KWARGS, "agent_seat": 1, "n_envs": 2}}))
        with caplog.at_level(logging.WARNING, logger="reinforcetactics.rl.saved_policy"):
            result = evaluate_saved_policy(saved, 2, seed=3, deterministic=False, seats=[1, 2])
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert settings_warnings(result["settings"]) == []
        assert result["seats"] == [1, 1, 2, 2] and result["episodes"] == 4 and result["deterministic"] is False
        assert result["settings"]["effective_kwargs"]["max_steps"] == ENV_KWARGS["max_steps"]
        # Sampled and seeded: the same call gives the same games.
        assert evaluate_saved_policy(saved, 2, seed=3, deterministic=False, seats=[1, 2])["rewards"] == result["rewards"]

    def test_explicit_arguments_are_not_defaults(self, model):
        _, report = resolve_saved_policy_env(model, env_kwargs={}, map_file=MAP, opponent="noop")
        assert report["defaulted_keys"] == ["max_steps", "max_turns", "agent_seat"]
        assert report["effective_kwargs"]["opponent"] == "noop" and report["substitutions"] == []

    def test_removed_flat_baseline_record_is_refused(self, saved):
        record = {"mode": "flat", "map_file": MAP, "opponent": "noop", "max_steps": 10, "config": {"env": {}}}
        (saved.parent / "config.json").write_text(json.dumps(record))
        with pytest.raises(ValueError, match="flat-PPO baseline mode of train_feudal_rl.py, which has been removed"):
            recorded_env_kwargs(saved)
        with pytest.raises(ValueError, match="has been removed"):
            evaluate_saved_policy(saved, 1, seed=3)


def _eval_agent():
    spec = importlib.util.spec_from_file_location("eval_agent_cli_under_test", REPO_ROOT / "scripts/eval_agent.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TestEvalAgentCli:
    def test_compare_precheck_failures_exit_nonzero(self, saved, tmp_path, capsys):
        cli = _eval_agent()
        assert cli.main(["--model", str(saved), "--compare"]) == 2
        empty = tmp_path / "empty"
        empty.mkdir()
        assert cli.main(["--model", str(empty), "--compare"]) == 2
        assert "is not a directory" in capsys.readouterr().out

    def test_flags_reach_the_evaluation_and_the_result_is_written(self, saved, tmp_path, capsys):
        (saved.parent / "config.json").write_text(json.dumps({"env_config": {**ENV_KWARGS, "agent_seat": 1}}))
        out = tmp_path / "results" / "eval.jsonl"
        argv = ["--model", str(saved), "--n-episodes", "1", "--stochastic", "--seats", "1", "2", "--output", str(out)]
        cli = _eval_agent()
        assert cli.main(argv) == 0 and cli.main(argv) == 0
        first, second = (json.loads(line) for line in out.read_text().splitlines())
        assert first["deterministic"] is False and first["seats"] == [1, 2] and first["seed"] == 0
        assert first["settings"]["source"].endswith("config.json")
        # --seed defaults to 0, so two runs play the same games.
        assert first["rewards"] == second["rewards"]
        assert "Episodes: 2" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# eval-r09: the final sanity eval is written down
# ---------------------------------------------------------------------------


def _old_score_checkpoint_interval(by_seat):
    """The pooled interval as checkpoint_eval computed it before the shared helper."""
    bounds = [wilson_interval(c["wins"], c["episodes"], 0.975) for c in by_seat.values()]
    return [sum(b[i] for b in bounds) / len(bounds) for i in (0, 1)]


class TestSanityEvalRecord:
    def _cfg(self, **eval_overrides):
        return config_from_dict(
            {
                "seed": 3,
                "env": {
                    "n_envs": 1,
                    "action_space_type": "flat_discrete",
                    "max_flat_actions": 64,
                    "max_steps": 12,
                    "max_turns": 6,
                },
                "ppo": {"device": "cpu"},
                "eval": {"eval_seats": [1, 2], "eval_deterministic": False, "eval_both_modes": True, **eval_overrides},
                "curriculum": {
                    "stages": [
                        {
                            "name": "only",
                            "map_file": MAP,
                            "opponent": "noop",
                            "promotion_win_rate": 0.9,
                            "patience": 1,
                            "max_timesteps": 100,
                        }
                    ]
                },
            }
        )

    @pytest.mark.parametrize("pair_seat_seeds", [True, False])
    def test_sanity_eval_is_persisted_in_the_held_out_shape(self, tmp_path, capsys, caplog, pair_seat_seeds):
        cfg = self._cfg(pair_seat_seeds=pair_seat_seeds)
        stage = cfg.curriculum.stages[0]
        with closing(make_stage_env(stage.for_evaluation(), cfg.env, seed=0, gamma=cfg.ppo.gamma)) as env:
            _tiny_model(env).save(tmp_path / "final_model.zip")
        result = {"final_model_path": str(tmp_path / "final_model.zip"), "history": [{"stage": "only"}]}
        with caplog.at_level(logging.INFO, logger="reinforcetactics.rl.bootstrap"):
            outputs = run_final_sanity_eval(result, cfg, episodes=3, output_dir=tmp_path)

        assert [o["deterministic"] for o in outputs] == [False, True]
        assert outputs[0]["below_threshold"] is True and "gate_score" in outputs[0] and "gate_score" not in outputs[1]
        printed = capsys.readouterr().out
        assert "WARNING: Sanity block score" in printed
        report = tmp_path / SANITY_EVAL_NAME
        assert str(report) in caplog.text
        # Not where the seed report looks for held-out evaluations.
        assert report.parent == tmp_path and not (tmp_path / "evals").exists()
        record = json.loads(report.read_text())
        assert record["kind"] == "sanity" and record["schema_version"] == 1
        assert record["checkpoint"] == str((tmp_path / "final_model.zip").resolve()) and len(record["checkpoint_sha256"]) == 64
        assert (record["seed"], record["episodes_per_seat"], record["seats"]) == (cfg.seed + 9999, 3, [1, 2])
        assert record["pair_seat_seeds"] is pair_seat_seeds and record["algorithm"] == "MaskablePPO"
        (entry,) = record["stages"]
        assert entry["stage"] == "only" and entry["env"]["opponent"] == "noop" and len(entry["map_sha256"]) == 64
        gate = entry["gate"]
        assert gate["mode"] == "stochastic" and gate["below_threshold"] is True and gate["threshold"] == 0.9
        assert gate["statistic"] == pytest.approx(outputs[0]["gate_score"])
        assert set(entry["scores"]) == {"stochastic", "greedy"}
        for mode, output in zip(("stochastic", "greedy"), outputs, strict=True):
            score = entry["scores"][mode]
            metrics = output["metrics"]
            assert score["pooled"]["wins"] == metrics["wins"] and score["pooled"]["episodes"] == 6
            assert set(score["by_seat"]) == {"1", "2"} and "win_rate_ci95" in score["by_seat"]["1"]
            seeds = [e["seed"] for e in score["episode_outcomes"]]
            first = cfg.seed + 9999
            assert seeds == ([first, first + 1, first + 2] * 2 if pair_seat_seeds else list(range(first, first + 6)))
            assert [e["outcome"] for e in score["episode_outcomes"]] == metrics["outcomes"]

        # The first-legal-action rule played the same episodes, and stands next to every win rate.
        with closing(make_stage_env(stage.for_evaluation(), cfg.env, seed=0, gamma=cfg.ppo.gamma)) as env:
            rule = evaluate_model(
                FirstActionPolicy(), env, n_episodes=3, seed=cfg.seed + 9999, seats=(1, 2), pair_seat_seeds=pair_seat_seeds
            )
        assert entry["first_action_baseline"] == json.loads(
            json.dumps(score_from_result(rule, n_episodes=3, seed=cfg.seed + 9999, pair_seat_seeds=pair_seat_seeds))
        )
        assert [o["first_action_win_rate"] for o in outputs] == [rule["win_rate"]] * 2
        assert printed.count(f"(first-legal-action baseline WR={rule['win_rate']:.1%})") == 2

    def test_multi_discrete_has_no_first_action_baseline(self, tmp_path, capsys):
        cfg = self._cfg(eval_both_modes=False)
        cfg.env.action_space_type = "multi_discrete"
        stage = cfg.curriculum.stages[0]
        with closing(make_stage_env(stage.for_evaluation(), cfg.env, seed=0, gamma=cfg.ppo.gamma)) as env:
            _tiny_model(env).save(tmp_path / "final_model.zip")
        result = {"final_model_path": str(tmp_path / "final_model.zip"), "history": [{"stage": "only"}]}
        (output,) = run_final_sanity_eval(result, cfg, episodes=1, output_dir=tmp_path)
        assert "first_action_win_rate" not in output and "baseline" not in capsys.readouterr().out
        assert "first_action_baseline" not in json.loads((tmp_path / SANITY_EVAL_NAME).read_text())["stages"][0]

    def test_no_output_dir_writes_nothing(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        cfg = self._cfg(eval_both_modes=False)
        stage = cfg.curriculum.stages[0]
        with closing(make_stage_env(stage.for_evaluation(), cfg.env, seed=0, gamma=cfg.ppo.gamma)) as env:
            _tiny_model(env).save(tmp_path / "final_model.zip")
        result = {"final_model_path": str(tmp_path / "final_model.zip"), "history": [{"stage": "only"}]}
        assert len(run_final_sanity_eval(result, cfg, episodes=1)) == 1
        assert sorted(p.name for p in tmp_path.iterdir()) == ["final_model.zip"]

    def test_pooled_interval_matches_the_old_formula_for_paired_seats(self):
        for n in (1, 5, 10, 60, 100):
            for w1 in range(0, n + 1, max(1, n // 5)):
                for w2 in range(0, n + 1, max(1, n // 4)):
                    by_seat = {
                        "1": {"wins": w1, "losses": n - w1, "draws": 0, "episodes": n},
                        "2": {"wins": w2, "losses": n - w2, "draws": 0, "episodes": n},
                    }
                    result = {"wins": w1 + w2, "episodes": 2 * n, "by_seat": by_seat, "seats": [], "outcomes": []}
                    score = score_from_result(result, n_episodes=n, seed=0)
                    assert score["pooled"]["win_rate_ci95"] == _old_score_checkpoint_interval(by_seat)

    def test_unpaired_seats_and_a_single_seat_use_the_pooled_wilson_interval(self):
        by_seat = {"1": {"wins": 8, "episodes": 10}, "2": {"wins": 4, "episodes": 10}}
        result = {"wins": 12, "episodes": 20, "by_seat": by_seat, "seats": [1] * 10 + [2] * 10, "outcomes": ["wins"] * 20}
        unpaired = score_from_result(result, n_episodes=10, seed=100, pair_seat_seeds=False)
        assert unpaired["pooled"]["win_rate_ci95"] == list(wilson_interval(12, 20))
        assert [e["seed"] for e in unpaired["episode_outcomes"]] == list(range(100, 120))
        single = {"wins": 8, "episodes": 10, "by_seat": {"1": by_seat["1"]}, "seats": [1] * 10, "outcomes": ["wins"] * 10}
        assert score_from_result(single, n_episodes=10, seed=0)["pooled"]["win_rate_ci95"] == list(wilson_interval(8, 10))
        # The source result is left as evaluate_model returned it.
        assert "win_rate_ci95" not in by_seat["1"]
