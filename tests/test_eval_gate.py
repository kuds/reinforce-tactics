"""The curriculum's promotion gate: what it measures and how it decides.

Review findings covered here:

* rltrain-4 / prior-5: the gate scored the greedy argmax policy
  (``evaluate_model`` defaults to ``deterministic=True`` and
  ``PeriodicEvalCallback`` passed nothing). It now measures
  ``eval.eval_deterministic`` (default False: the stochastic policy PPO
  trains), can evaluate the other mode on the same seeds, and records
  ``win_rate_stochastic`` / ``win_rate_greedy`` plus draws apart from losses.
* rltrain-12 / prior-5: promotion counted consecutive raw point estimates.
  ``PromotionCallback`` now takes ``criterion`` point | wilson | rolling and
  ``score`` win_rate | win_plus_half_draw.
* rltrain-6 / prior-16: ``best_win_rate`` started at -1.0 and only moved when
  a save_dir was set; a stage could promote with best_win_rate -1.0.
* rltrain-19: the promoting eval never reached TensorBoard.
"""

from __future__ import annotations

import inspect
import math
from statistics import NormalDist
from typing import Any

import pytest

from reinforcetactics.experiments import stats
from reinforcetactics.rl.callbacks import PeriodicEvalCallback, PromotionCallback, gate_statistic, gate_upper_bound
from reinforcetactics.rl.evaluation import evaluate_model, wilson_lower_bound, wilson_upper_bound, z_for_confidence

# ---------------------------------------------------------------------------
# Wilson score bound
# ---------------------------------------------------------------------------


class TestWilsonLowerBound:
    @pytest.mark.parametrize(
        ("successes", "n", "expected"),
        [
            # Published 95% (two-sided, z = 1.96) Wilson intervals.
            (8, 10, 0.4902),
            (80, 100, 0.7112),
            (10, 10, 0.7225),
            (0, 10, 0.0),
            (1, 2, 0.0945),
        ],
    )
    def test_known_values_at_z_196(self, successes, n, expected):
        assert wilson_lower_bound(successes, n, 1.959964) == pytest.approx(expected, abs=5e-4)

    def test_one_sided_quantiles(self):
        assert z_for_confidence(0.95) == pytest.approx(1.6449, abs=1e-4)
        assert z_for_confidence(0.975) == pytest.approx(1.95996, abs=1e-4)
        assert z_for_confidence(0.5) == pytest.approx(0.0)
        with pytest.raises(ValueError):
            z_for_confidence(1.0)

    def test_z_zero_is_the_point_estimate_and_bound_grows_with_n(self):
        assert wilson_lower_bound(72, 80, 0.0) == pytest.approx(0.9)
        z = z_for_confidence(0.95)
        assert wilson_lower_bound(18, 20, z) < wilson_lower_bound(72, 80, z) < wilson_lower_bound(720, 800, z) < 0.9

    def test_fractional_successes_and_empty_eval(self):
        # A draw scored as half a win.
        assert wilson_lower_bound(7.5, 10, 0.0) == pytest.approx(0.75)
        assert wilson_lower_bound(0, 0, 1.96) == 0.0


def _reference_wilson_lower(successes: float, n: int, z: float) -> float:
    """``evaluation.wilson_lower_bound`` as it was before the formula moved to ``experiments.stats``."""
    if n <= 0:
        return 0.0
    p = min(max(float(successes) / n, 0.0), 1.0)
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = p + z2 / (2.0 * n)
    margin = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return max(0.0, (centre - margin) / denom)


def _reference_wilson_upper(successes: float, n: int, z: float) -> float:
    """``evaluation.wilson_upper_bound`` as it was before the formula moved to ``experiments.stats``."""
    if n <= 0:
        return 1.0
    p = min(max(float(successes) / n, 0.0), 1.0)
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = p + z2 / (2.0 * n)
    margin = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return min(1.0, (centre + margin) / denom)


class TestOneWilsonImplementation:
    """The gate's bound is ``experiments.stats.wilson_bounds``; its numbers are the old function's, bit for bit."""

    CONFIDENCES = (0.5, 0.8, 0.9, 0.95, 0.975, 0.99, 0.999)

    def test_quantile_is_the_old_expression(self):
        for confidence in self.CONFIDENCES:
            old = float(NormalDist().inv_cdf(confidence))
            assert z_for_confidence(confidence) == old == stats.z_one_sided(confidence)

    def test_bounds_are_bit_identical_over_a_grid(self):
        zs = [0.0, 1.0, 1.645, 1.959964, 1.6448536269514722, 2.3263478740408408]
        zs += [z_for_confidence(c) for c in self.CONFIDENCES] + [stats.z_two_sided(0.95), stats.z_two_sided(0.975)]
        compared = 0
        for n in [*range(0, 61), 80, 100, 120, 160, 200, 240, 400, 1000]:
            # Whole wins, wins plus half-draws, and counts outside [0, n] (clamped).
            for successes in [k / 2 for k in range(-2, 2 * n + 5)]:
                for z in zs:
                    lower, upper = stats.wilson_bounds(successes, n, z)
                    assert lower == _reference_wilson_lower(successes, n, z) == wilson_lower_bound(successes, n, z)
                    assert upper == _reference_wilson_upper(successes, n, z) == wilson_upper_bound(successes, n, z)
                    compared += 1
        assert compared > 50_000

    def test_two_sided_interval_is_the_same_bound(self):
        for wins, n in [(0, 10), (7, 10), (10, 10), (45, 120), (0, 0)]:
            z = stats.z_two_sided(0.95)
            assert stats.wilson_interval(wins, n) == (_reference_wilson_lower(wins, n, z), _reference_wilson_upper(wins, n, z))

    def test_gate_statistics_with_an_explicit_z_are_unchanged(self):
        for confidence in (0.9, 0.95, 0.99):
            z = z_for_confidence(confidence)
            for wins, draws, n in [(96, 10, 120), (60, 0, 80), (31, 9, 40), (0, 0, 20), (20, 0, 20)]:
                row = {"wins": wins, "draws": draws, "episodes": n, "win_rate": wins / n}
                assert gate_statistic(row, criterion="wilson", z=z) == _reference_wilson_lower(wins, n, z)
                half = gate_statistic(row, criterion="wilson", score="win_plus_half_draw", z=z)
                assert half == _reference_wilson_lower(wins + 0.5 * draws, n, z)
                assert gate_upper_bound(row, z=z) == _reference_wilson_upper(wins, n, z)

    def test_default_quantiles_come_from_the_shared_function(self):
        # The literals they replace differed from it in the last bit (1.6448536269514722).
        assert inspect.signature(gate_statistic).parameters["z"].default == z_for_confidence(0.95)
        assert inspect.signature(gate_upper_bound).parameters["z"].default == z_for_confidence(0.99)
        assert z_for_confidence(0.95) == pytest.approx(1.6448536269514722, abs=1e-14)


# ---------------------------------------------------------------------------
# Promotion criteria
# ---------------------------------------------------------------------------


def _row(wins: int, episodes: int = 80, draws: int = 0, **extra: Any) -> dict[str, Any]:
    return {
        "win_rate": wins / episodes,
        "wins": wins,
        "draws": draws,
        "losses": episodes - wins - draws,
        "episodes": episodes,
        "avg_reward": 0.0,
        **extra,
    }


def _eval_stub() -> PeriodicEvalCallback:
    stub = PeriodicEvalCallback.__new__(PeriodicEvalCallback)
    stub.results = []  # type: ignore[attr-defined]
    return stub


def _feed(cb: PromotionCallback, rows: list[dict[str, Any]]) -> list[bool]:
    """Append each row and step the callback; the list of 'continue training' returns."""
    out = []
    for i, row in enumerate(rows):
        cb.eval_callback.results.append(row)
        cb.num_timesteps = (i + 1) * 100  # type: ignore[attr-defined]
        out.append(cb._on_step())
        if not out[-1]:
            break
    return out


class TestPromotionCriteria:
    def test_point_is_the_default_and_the_historical_gate(self):
        cb = PromotionCallback(_eval_stub(), threshold=0.9, patience=2, verbose=0)
        assert cb.criterion == "point" and cb.score == "win_rate"
        assert _feed(cb, [_row(76), _row(60), _row(76), _row(76)]) == [True, True, True, False]
        assert cb.promoted

    def test_wilson_needs_the_lower_bound_over_the_threshold(self):
        # 76/80 = 95% clears a 0.9 point gate, but its one-sided 95% Wilson
        # lower bound is ~0.893; 79/80 has a bound of ~0.946.
        z = z_for_confidence(0.95)
        assert wilson_lower_bound(76, 80, z) == pytest.approx(0.893, abs=1e-3)
        assert wilson_lower_bound(79, 80, z) == pytest.approx(0.946, abs=1e-3)

        point = PromotionCallback(_eval_stub(), threshold=0.9, patience=1, verbose=0)
        assert _feed(point, [_row(76)]) == [False]

        wilson = PromotionCallback(_eval_stub(), threshold=0.9, patience=1, verbose=0, criterion="wilson", confidence=0.95)
        assert _feed(wilson, [_row(76), _row(76), _row(79)]) == [True, True, False]
        assert wilson.last_gate_value == pytest.approx(0.946, abs=1e-3)

    def test_rolling_gates_on_the_mean_of_the_last_k_evals(self):
        cb = PromotionCallback(_eval_stub(), threshold=0.9, patience=1, verbose=0, criterion="rolling", rolling_k=3)
        # No pass before k evals, even at 100%; then mean(0.95, 0.80, 0.95) = 0.9.
        assert _feed(cb, [_row(80), _row(64), _row(76)]) == [True, True, False]
        cb = PromotionCallback(_eval_stub(), threshold=0.9, patience=1, verbose=0, criterion="rolling", rolling_k=3)
        # A late dip keeps the mean below the bar: mean(0.95, 0.95, 0.70) = 0.867.
        assert _feed(cb, [_row(76), _row(76), _row(56)]) == [True, True, True]
        assert not cb.promoted

    def test_rolling_window_ignores_pre_window_evals(self):
        cb = PromotionCallback(
            _eval_stub(), threshold=0.9, patience=1, verbose=0, criterion="rolling", rolling_k=2, min_timesteps=250
        )
        # Evals at 100 and 200 are inside min_timesteps: the window starts at 300.
        assert _feed(cb, [_row(80), _row(80), _row(80), _row(80)]) == [True, True, True, False]

    def test_half_draw_score(self):
        row = _row(48, draws=24)  # 60% wins, 30% draws
        assert gate_statistic(row) == pytest.approx(0.6)
        assert gate_statistic(row, score="win_plus_half_draw") == pytest.approx(0.75)
        strict = PromotionCallback(_eval_stub(), threshold=0.7, patience=1, verbose=0)
        assert _feed(strict, [row]) == [True]
        lenient = PromotionCallback(_eval_stub(), threshold=0.7, patience=1, verbose=0, score="win_plus_half_draw")
        assert _feed(lenient, [row]) == [False]

    def test_seat_aggregate_min_takes_the_weaker_seat(self):
        by_seat = {"1": {"wins": 72, "draws": 0, "episodes": 80}, "2": {"wins": 48, "draws": 0, "episodes": 80}}
        row = {**_row(120, episodes=160), "by_seat": by_seat}
        assert gate_statistic(row, seat_aggregate="mean") == pytest.approx(0.75)
        assert gate_statistic(row, seat_aggregate="min") == pytest.approx(0.6)
        z = z_for_confidence(0.9)
        assert gate_statistic(row, criterion="wilson", z=z, seat_aggregate="min") == pytest.approx(
            wilson_lower_bound(48, 80, z)
        )

    def test_row_without_counts_falls_back_to_the_win_rate(self):
        assert gate_statistic({"win_rate": 0.42}, criterion="wilson", z=1.645) == pytest.approx(0.42)
        assert gate_statistic({"win_rate": 0.42, "gate_win_rate": 0.3}) == pytest.approx(0.3)

    def test_rejects_unknown_criterion_and_score(self):
        with pytest.raises(ValueError, match="criterion"):
            PromotionCallback(_eval_stub(), threshold=0.9, criterion="bayes")
        with pytest.raises(ValueError, match="score"):
            PromotionCallback(_eval_stub(), threshold=0.9, score="elo")
        with pytest.raises(ValueError, match="rolling_k"):
            PromotionCallback(_eval_stub(), threshold=0.9, rolling_k=0)

    def test_state_round_trips_for_a_resume(self):
        eval_cb = _eval_stub()
        cb = PromotionCallback(eval_cb, threshold=0.9, patience=3, verbose=0, criterion="rolling", rolling_k=2)
        _feed(cb, [_row(76), _row(76)])
        state = cb.state_dict()
        assert state["streak"] == 1 and len(state["window"]) == 2
        resumed = PromotionCallback(
            eval_cb, threshold=0.9, patience=3, verbose=0, criterion="rolling", rolling_k=2, initial_state=state
        )
        # The two rows already in results are not re-counted; one more pass
        # makes the streak 2, a second makes it 3.
        assert _feed(resumed, [_row(76)]) == [True]
        assert _feed(resumed, [_row(76)]) == [False]


class _RecordingLogger:
    def __init__(self) -> None:
        self.records: dict[str, Any] = {}
        self.dumps: list[int] = []

    def record(self, key: str, value: Any) -> None:
        self.records[key] = value

    def dump(self, step: int = 0) -> None:
        self.dumps.append(step)


class _LoggerModel:
    def __init__(self) -> None:
        self.num_timesteps = 0
        self.logger = _RecordingLogger()
        self.saved: list[str] = []

    def save(self, path: str) -> None:
        self.saved.append(path)
        from pathlib import Path

        Path(path).write_text("fake", encoding="utf-8")


class TestPromotionFlushesTensorBoard:
    def test_promoting_eval_is_dumped_before_learn_returns(self):
        # rltrain-19: SB3 dumps before train(); the step that promotes has no
        # train() after it, so the promoting eval never reached TensorBoard.
        cb = PromotionCallback(_eval_stub(), threshold=0.5, patience=1, verbose=0)
        cb.model = _LoggerModel()  # type: ignore[assignment]
        assert _feed(cb, [_row(60)]) == [False]
        assert cb.model.logger.dumps == [100]
        assert cb.model.logger.records["eval/promoted"] == 1.0

    def test_eval_callback_dumps_at_training_end(self):
        cb = PeriodicEvalCallback(eval_env=object(), eval_freq=100, verbose=0)
        cb.model = _LoggerModel()  # type: ignore[assignment]
        cb.num_timesteps = 700
        cb._on_training_end()
        assert cb.model.logger.dumps == [700]


# ---------------------------------------------------------------------------
# What PeriodicEvalCallback measures and records
# ---------------------------------------------------------------------------


def _fake_evaluate(calls: list[dict[str, Any]], outcomes: dict[bool, tuple[int, int, int]]):
    """A stand-in evaluate_model: (wins, losses, draws) per deterministic flag, per seat when seats are given."""

    def fake(model, env, **kwargs):
        calls.append(kwargs)
        wins, losses, draws = outcomes[kwargs["deterministic"]]
        n = wins + losses + draws
        seats = kwargs.get("seats") or [1]
        by_seat = {
            str(s): {
                "wins": wins,
                "losses": losses,
                "draws": draws,
                "episodes": n,
                "win_rate": wins / n,
                "draw_rate": draws / n,
                "loss_rate": losses / n,
                "avg_reward": 0.0,
            }
            for s in seats
        }
        if len(seats) > 1:  # make seat 2 weaker
            by_seat["2"] = {**by_seat["2"], "wins": 0, "losses": n - draws, "win_rate": 0.0}
        total_w = sum(v["wins"] for v in by_seat.values())
        total_d = sum(v["draws"] for v in by_seat.values())
        total_n = n * len(seats)
        return {
            "win_rate": total_w / total_n,
            "avg_reward": float(total_w),
            "std_reward": 0.0,
            "avg_length": 1.0,
            "avg_turns": 1.0,
            "wins": total_w,
            "losses": total_n - total_w - total_d,
            "draws": total_d,
            "episodes": total_n,
            "draw_rate": total_d / total_n,
            "loss_rate": (total_n - total_w - total_d) / total_n,
            "by_seat": by_seat,
        }

    return fake


class TestPeriodicEvalMeasures:
    def _cb(self, monkeypatch, calls, outcomes, *, use_class_default=False, **kwargs) -> PeriodicEvalCallback:
        monkeypatch.setattr("reinforcetactics.rl.callbacks.evaluate_model", _fake_evaluate(calls, outcomes))
        if not use_class_default:
            # The curriculum's gate (eval.eval_deterministic's default).
            kwargs.setdefault("deterministic", False)
        cb = PeriodicEvalCallback(eval_env=object(), eval_freq=100, n_eval_episodes=10, verbose=0, **kwargs)
        cb.model = _LoggerModel()  # type: ignore[assignment]
        return cb

    def _eval_at(self, cb: PeriodicEvalCallback, ts: int) -> dict[str, Any]:
        cb.num_timesteps = ts
        cb._last_eval_block = ts // cb.eval_freq
        cb._do_eval()
        return cb.results[-1]

    def test_stochastic_gate_mode(self, monkeypatch):
        calls: list[dict[str, Any]] = []
        cb = self._cb(monkeypatch, calls, {False: (6, 3, 1), True: (9, 1, 0)})
        row = self._eval_at(cb, 100)
        assert [c["deterministic"] for c in calls] == [False]
        assert row["deterministic"] is False
        assert row["win_rate"] == pytest.approx(0.6)
        assert row["win_rate_stochastic"] == pytest.approx(0.6)
        assert row["win_rate_greedy"] is None

    def test_direct_callers_keep_the_historical_greedy_default(self, monkeypatch):
        # Only the curriculum's EvalConfig.eval_deterministic defaults to the
        # stochastic policy (and bootstrap passes it explicitly); a caller that
        # builds the callback itself (ppo_training.ipynb) still gets what
        # evaluate_model's default always measured.
        calls: list[dict[str, Any]] = []
        cb = self._cb(monkeypatch, calls, {False: (6, 3, 1), True: (9, 1, 0)}, use_class_default=True)
        row = self._eval_at(cb, 100)
        assert [c["deterministic"] for c in calls] == [True]
        assert row["deterministic"] is True and row["win_rate_greedy"] == pytest.approx(0.9)

    def test_both_modes_on_the_same_seeds(self, monkeypatch):
        calls: list[dict[str, Any]] = []
        cb = self._cb(monkeypatch, calls, {False: (6, 3, 1), True: (9, 1, 0)}, eval_both_modes=True, eval_seed_base=7)
        row = self._eval_at(cb, 100)
        assert [(c["deterministic"], c["seed"]) for c in calls] == [(False, 7), (True, 7)]
        # The row itself describes the gate mode; the other mode is alongside.
        assert (row["win_rate"], row["wins"], row["draws"]) == (pytest.approx(0.6), 6, 1)
        assert row["win_rate_stochastic"] == pytest.approx(0.6)
        assert row["win_rate_greedy"] == pytest.approx(0.9)
        assert row["other_mode"]["deterministic"] is True and row["other_mode"]["wins"] == 9
        # Its per-seat counts too: the seed report's paired-seat interval is computed from them.
        assert row["other_mode"]["by_seat"] == {"1": {"wins": 9, "losses": 1, "draws": 0, "episodes": 10}}
        # Draws are reported on their own, not folded into losses.
        assert row["draw_rate"] == pytest.approx(0.1) and row["loss_rate"] == pytest.approx(0.3)
        records = cb.model.logger.records
        assert records["eval/win_rate_stochastic"] == pytest.approx(0.6)
        assert records["eval/win_rate_greedy"] == pytest.approx(0.9)
        assert records["eval/draw_rate"] == pytest.approx(0.1)

    def test_greedy_gate_when_asked(self, monkeypatch):
        calls: list[dict[str, Any]] = []
        cb = self._cb(monkeypatch, calls, {False: (6, 3, 1), True: (9, 1, 0)}, deterministic=True, eval_both_modes=True)
        row = self._eval_at(cb, 100)
        assert [c["deterministic"] for c in calls] == [True, False]
        assert row["win_rate"] == pytest.approx(0.9)
        assert (row["win_rate_greedy"], row["win_rate_stochastic"]) == (pytest.approx(0.9), pytest.approx(0.6))

    def test_per_seat_rates_and_min_gate(self, monkeypatch):
        calls: list[dict[str, Any]] = []
        cb = self._cb(monkeypatch, calls, {False: (8, 2, 0)}, seats=[1, 2], seat_aggregate="min")
        row = self._eval_at(cb, 100)
        assert calls[0]["seats"] == [1, 2]
        assert row["win_rate_by_seat"] == {"1": pytest.approx(0.8), "2": 0.0}
        assert row["win_rate"] == pytest.approx(0.4)  # pooled
        assert row["gate_win_rate"] == 0.0  # the weaker seat
        assert cb.model.logger.records["eval/win_rate_seat1"] == pytest.approx(0.8)
        assert cb.model.logger.records["eval/win_rate_seat2"] == 0.0

    def test_best_is_none_until_an_eligible_eval_and_tracked_without_save_dir(self, monkeypatch):
        calls: list[dict[str, Any]] = []
        cb = self._cb(monkeypatch, calls, {False: (5, 5, 0)}, best_eligible_after=150)
        assert cb.best_win_rate is None
        cb.num_timesteps = 0
        cb._on_training_start()
        first = self._eval_at(cb, 100)  # carry-in: not eligible
        assert first["best_eligible"] is False
        assert cb.best_win_rate is None
        # ...but the stage's peak counts every eval.
        assert cb.peak_win_rate == pytest.approx(0.5) and cb.peak_timestep == 100
        self._eval_at(cb, 200)
        # No save_dir, and the best is tracked anyway (it used to stay -1.0).
        assert cb.best_win_rate == pytest.approx(0.5) and cb.best_timestep == 200
        assert cb.best_state()["best_win_rate"] == pytest.approx(0.5)

    def test_best_state_carries_across_attempts(self, monkeypatch, tmp_path):
        calls: list[dict[str, Any]] = []
        best = {"best_win_rate": 0.8, "best_reward": 1.0, "best_timestep": 50, "peak_win_rate": 0.9, "peak_timestep": 40}
        cb = self._cb(monkeypatch, calls, {False: (5, 5, 0)}, best_state=best, save_dir=tmp_path)
        row = self._eval_at(cb, 100)
        # A worse eval neither replaces the carried best nor its file.
        assert row["saved_best"] is False and not (tmp_path / "best_model.zip").exists()
        assert (cb.best_win_rate, cb.best_timestep, cb.peak_win_rate) == (0.8, 50, 0.9)

    def test_row_extra_and_hooks(self, monkeypatch):
        calls: list[dict[str, Any]] = []
        cb = self._cb(monkeypatch, calls, {False: (5, 5, 0)}, row_extra={"attempt": 2})
        promote = PromotionCallback(cb, threshold=0.9, verbose=0, criterion="wilson")
        row = self._eval_at(cb, 100)
        assert row["attempt"] == 2
        # The promotion gate stamps its statistic on the row before it is persisted.
        assert row["gate_criterion"] == "wilson"
        assert row["gate_statistic"] == pytest.approx(promote.statistic(row))


# ---------------------------------------------------------------------------
# evaluate_model: draws apart from losses
# ---------------------------------------------------------------------------


class _ScriptedEnv:
    def __init__(self, winners):
        self._winners = list(winners)
        self._idx = -1
        self.agent_player = 1

    def reset(self, seed=None):
        self._idx += 1
        return {"obs": 0}, {}

    def step(self, action):
        return {"obs": 0}, 1.0, True, False, {"episode_stats": {"winner": self._winners[self._idx]}}


class _Model:
    def predict(self, obs, **kwargs):
        return 0, None


def test_evaluate_model_reports_draws_losses_and_outcomes():
    result = evaluate_model(_Model(), _ScriptedEnv([1, None, 2, None]), n_episodes=4)
    assert (result["wins"], result["losses"], result["draws"]) == (1, 1, 2)
    assert (result["draw_rate"], result["loss_rate"]) == (0.5, 0.25)
    assert result["outcomes"] == ["wins", "draws", "losses", "draws"]
    assert result["by_seat"] == {
        "1": {
            "wins": 1,
            "losses": 1,
            "draws": 2,
            "episodes": 4,
            "win_rate": 0.25,
            "loss_rate": 0.25,
            "draw_rate": 0.5,
            "avg_reward": 1.0,
        }
    }


def test_confirmation_failure_resume_and_fresh_success(monkeypatch, tmp_path):
    """A failed independent batch resets patience; a persisted success resumes once."""
    seeds = range(2**32, 2**32 + 80, 4)
    calls = []

    def outcomes(model, env, **kwargs):
        seed = kwargs["seed"]
        n = kwargs["n_episodes"]
        wins = 0 if seed == seeds[2] else n
        return _fake_evaluate(calls, {True: (wins, n - wins, 0)})(model, env, **kwargs)

    monkeypatch.setattr("reinforcetactics.rl.callbacks.evaluate_model", outcomes)
    paired = PeriodicEvalCallback(object(), 100, n_eval_episodes=2, eval_seed_base=55, verbose=0)
    paired.model = _LoggerModel()
    options = dict(threshold=0.5, patience=2, confirmation_seeds=seeds, confirmation_episodes=4, verbose=0)
    monkeypatch.setattr("reinforcetactics.rl.callbacks._policy_fingerprint", lambda model: str(paired.num_timesteps))
    promote = PromotionCallback(paired, **options)
    for step in (100, 200):
        paired.num_timesteps = promote.num_timesteps = step
        paired._do_eval()
        assert promote._on_step()
    assert [c["seed"] for c in calls] == [55, 55, seeds[2]]
    assert not paired.results[-1]["confirmation"]["passed"]
    assert promote.state_dict()["streak"] == 0
    assert promote.record()["confirmations_failed"] == 1

    state = promote.state_dict()
    paired.row_hooks.clear()
    promote = PromotionCallback(paired, **options, initial_state=state)
    for step in (300, 400):
        paired.num_timesteps = promote.num_timesteps = step
        paired._do_eval()
        if step == 300:
            assert promote._on_step()
    # Interrupt between a committed eval and consumption of its row.
    state = promote.state_dict()
    resumed = PromotionCallback(paired, **options, initial_state=state)
    resumed.num_timesteps = 400
    assert not resumed._on_step() and resumed.promoted
    assert paired.results[-1]["confirmation"]["seed"] == seeds[4]
    assert paired.results[-1]["confirmation"]["passed"]
    again = PromotionCallback(paired, **options, initial_state=resumed.state_dict())
    assert again.promoted and not again._on_step()
    assert [c["seed"] for c in calls] == [55, 55, seeds[2], 55, 55, seeds[4]]


def test_confirmation_evaluates_the_selected_checkpoint(monkeypatch, tmp_path):
    import torch
    from sb3_contrib import MaskablePPO

    from reinforcetactics.rl import make_maskable_env

    env = make_maskable_env(map_file="maps/1v1/beginner.csv", opponent="noop")
    try:
        model = MaskablePPO("MultiInputPolicy", env, seed=1, n_steps=2, batch_size=2)
        callback = PeriodicEvalCallback(env, 10, save_dir=tmp_path)
        callback.model = model
        callback.best_timestep = 40
        model.save(tmp_path / "best_model.zip")
        old = next(model.policy.parameters()).detach().clone()
        with torch.no_grad():
            next(model.policy.parameters()).add_(1.0)
        checked = []

        def measure(candidate, env, **kwargs):
            policy = getattr(candidate, "policy", candidate)
            checked.append(next(policy.parameters()).detach().clone())
            return {"win_rate": 1.0, "wins": 2, "losses": 0, "draws": 0, "episodes": 2}

        monkeypatch.setattr("reinforcetactics.rl.callbacks.evaluate_model", measure)
        for saved_best, prefer_best, expected_step in [(False, True, 40), (True, True, 80), (False, False, 80)]:
            row = {"timesteps": 80, "saved_best": saved_best}
            result = callback.confirm_candidate(row, seed=2**32, episodes=2, prefer_best=prefer_best, rejected=set())
            if expected_step == 40:
                rejected_best = result["policy_sha256"]
            assert result["checkpoint_timesteps"] == expected_step
            assert result["checkpoint"] == ("best_model" if prefer_best else "stage_final")
        assert torch.equal(checked[0], old)
        assert torch.equal(checked[1], old + 1) and torch.equal(checked[2], old + 1)
        assert torch.equal(next(model.policy.parameters()), old + 1)
        # The frozen screening leader A failed. A lower-ranked live policy B
        # qualifies on the screen, so confirm B and name its actual handoff.
        row = {"timesteps": 90, "saved_best": False}
        live = callback.confirm_candidate(row, seed=2**32 + 2, episodes=2, prefer_best=True, rejected={rejected_best})
        assert live["checkpoint"] == "stage_final" and live["checkpoint_timesteps"] == 90
        assert torch.equal(checked[-1], old + 1)
        assert live["policy_sha256"] != rejected_best
        # If both were previously rejected, no new episodes can rescue either policy.
        count = len(checked)
        skipped = callback.confirm_candidate(
            row, seed=2**32 + 4, episodes=2, prefer_best=True, rejected={rejected_best, live["policy_sha256"]}
        )
        assert len(checked) == count and skipped["skipped"] == "previously_rejected"
    finally:
        env.close()


def test_rejected_screening_leader_hands_off_confirmed_live_weights_after_resume(monkeypatch, tmp_path):
    from sb3_contrib import MaskablePPO

    from reinforcetactics.rl.bootstrap import run_curriculum
    from reinforcetactics.rl.callbacks import _policy_fingerprint
    from reinforcetactics.rl.config import config_from_dict

    cfg = config_from_dict(
        {
            "env": {"n_envs": 1, "use_subprocess": False, "max_steps": 2, "action_space_type": "flat_discrete"},
            "ppo": {"n_steps": 8, "batch_size": 4, "n_epochs": 1, "device": "cpu", "policy_kwargs": {"net_arch": [8]}},
            "eval": {
                "eval_freq": 8,
                "n_eval_episodes": 10,
                "eval_both_modes": False,
                "best_eligible_after": 0,
                "confirmation_episodes": 10,
            },
            "curriculum": {
                "max_retries": 0,
                "stages": [
                    {
                        "name": "test",
                        "map_file": "maps/1v1/beginner.csv",
                        "opponent": "noop",
                        "patience": 1,
                        "promotion_win_rate": 0.7,
                        "max_timesteps": 32,
                    }
                ],
            },
        }
    )
    measured = []
    screen = cfg.seed + cfg.eval.seed_offset

    def measure(model, env, **kwargs):
        if kwargs["seed"] == screen:
            # The first applicant remains the screening leader.
            wins = 10 if not measured else 8
        else:
            measured.append(_policy_fingerprint(model))
            wins = 0 if len(measured) == 1 else 8
        return _fake_evaluate([], {False: (wins, 10 - wins, 0)})(model, env, **kwargs)

    monkeypatch.setattr("reinforcetactics.rl.callbacks.evaluate_model", measure)
    result = run_curriculum(cfg, tmp_path)
    gate = result["history"][0]["gate"]
    assert len(measured) == len(set(measured)) == 2
    assert gate["rejected_policies"] == [measured[0]]
    assert gate["confirmed_checkpoint"] == "stage_final"
    rows = result["history"][0]["results"]
    assert [r["confirmation"].get("skipped") for r in rows[:3]] == [None, "previously_rejected", None]
    assert _policy_fingerprint(MaskablePPO.load(tmp_path / "test" / "best_model.zip")) == measured[0]
    final = tmp_path / "final_model.zip"
    assert _policy_fingerprint(MaskablePPO.load(final)) == measured[1]
    # Simulate a kill after stage completion but before final_model.zip is written.
    final.unlink()
    run_curriculum(cfg, tmp_path, resume=True)
    assert _policy_fingerprint(MaskablePPO.load(final)) == measured[1]
    assert len(measured) == 2
