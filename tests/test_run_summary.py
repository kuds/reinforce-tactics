"""The seed aggregator (reinforcetactics/experiments/run_summary.py, scripts/eval/summarize_seeds.py).

Synthetic run directories (tests/helpers/run_dirs.py) in the layout the
curriculum runner writes today and in the 2026-06 archive's legacy layout;
the report is checked against a golden file (regenerate with
``UPDATE_GOLDEN=1``).
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from reinforcetactics.experiments import artifacts, run_state
from reinforcetactics.experiments import run_summary as rs
from reinforcetactics.experiments.stats import (
    describe,
    paired_seat_interval,
    t_quantile_975,
    wilson_interval,
)
from tests.helpers.run_dirs import MAP, PER_EPISODE, eval_row, make_config, stage, write_run

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN = Path(__file__).resolve().parent / "data" / "seed_report_golden.md"
T0 = 1_800_000_000.0


@pytest.fixture
def summarize_seeds(monkeypatch):
    monkeypatch.setattr(sys, "path", [*sys.path])
    spec = importlib.util.spec_from_file_location(
        "summarize_seeds_under_test", REPO_ROOT / "scripts" / "eval" / "summarize_seeds.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rows(start: int, results, *, other=None, wall0: float | None = T0, **kwargs):
    """Rows every 100 steps after ``start``; ``results`` / ``other`` are (W, D, L) per row."""
    out = []
    for i, wdl in enumerate(results):
        ts = start + 100 * (i + 1)
        extra = dict(kwargs)
        if wall0 is not None and extra.get("mode", "stochastic") != "legacy":
            extra.update(wall_time=wall0 + ts * 0.6, eval_seconds=12.0)
        out.append(eval_row(ts, *wdl, other=other[i] if other else None, **extra))
    return out


def _group_stages(seed: int) -> tuple[list[dict], str]:
    """Stages A-D of one seed: all clear A and B; 42 and 1042 clear C (2042 stalls); 42 clears D (1042 is in it)."""
    a = stage(
        "A",
        _rows(0, [(5, 4, 1), (8, 1, 1), (9, 1, 0)], other=[(7, 2, 1), (9, 1, 0), (10, 0, 0)]),
        promoted=True,
        start=0,
        end=300,
        created_at="2026-09-28T01:00:00+00:00",
    )
    b = stage("B", _rows(300, [(8, 2, 0), (9, 1, 0)], other=[(8, 2, 0), (8, 2, 0)]), promoted=True, start=300, end=500)
    if seed == 2042:
        c_rows = _rows(500, [(2, 7, 1)] * 10 + [(3, 6, 1)] * 10, other=[(1, 8, 1)] * 20, truncated=2)
        c = stage("C", c_rows, promoted=False, start=500, end=2500, retries=1)
        return [a, b, c, stage("D", [], promoted=None)], "stalled"
    c_rows = _rows(500, [(4, 5, 1), (6, 3, 1), (7, 2, 1), (8, 1, 1), (8, 2, 0), (9, 1, 0)], other=[(6, 3, 1)] * 6)
    c = stage("C", c_rows, promoted=True, start=500, end=1100 if seed == 42 else 1300)
    if seed == 42:
        d = stage("D", _rows(1100, [(7, 3, 0), (8, 2, 0)], other=[(9, 1, 0), (9, 1, 0)]), promoted=True, start=1100, end=1300)
        return [a, b, c, d], "completed"
    d = stage("D", _rows(1300, [(3, 7, 0)], other=[(2, 8, 0)]), promoted=None)
    return [a, b, c, d], "interrupted"


def _write_group(root: Path) -> list[Path]:
    runs = []
    for seed in (42, 1042, 2042):
        stages, status = _group_stages(seed)
        runs.append(
            write_run(
                root, f"20260928_120000_val_s{seed}", stages, seed=seed, status=status, resume_count=1 if seed == 1042 else 0
            )
        )
    return runs


def _write_legacy(root: Path) -> Path:
    """A v52a-like archive run: greedy rows, resampled eval seeds, 'mixed' on stage A, killed in D."""
    legacy_rows = lambda start, results: [  # noqa: E731
        eval_row(start + 100 * (i + 1), *wdl, mode="legacy", eval_seed=1_000_042 + 1000 * (start // 100 + i + 1))
        for i, wdl in enumerate(results)
    ]
    stages = [
        stage(
            "A",
            legacy_rows(0, [(6, 3, 1), (10, 0, 0), (10, 0, 0)]),
            promoted=True,
            opponent="mixed",
            created_at="2026-06-01T18:00:00+00:00",
        ),
        stage("B", legacy_rows(300, [(9, 1, 0), (10, 0, 0)]), promoted=True, created_at="2026-06-01T19:00:00+00:00"),
        stage(
            "C",
            legacy_rows(500, [(1, 9, 0), (10, 0, 0), (10, 0, 0)]),
            promoted=True,
            created_at="2026-06-01T21:00:00+00:00",
        ),
        stage("D", legacy_rows(800, [(2, 8, 0)]), promoted=None),
    ]
    return write_run(root, "20260601_172412", stages, seed=42, legacy=True)


# ---------------------------------------------------------------------------
# Readers and per-stage metrics
# ---------------------------------------------------------------------------


class TestNewLayout:
    def test_stochastic_gate_row_and_greedy_other_mode(self, tmp_path):
        run = rs.read_run(_write_group(tmp_path)[0])
        assert (run.layout, run.status, run.seed, run.group) == ("new", "completed", 42, "20260928_120000_val")
        metrics = rs.run_metrics(run)
        a = metrics["stages"][0]
        # The final row is the promoting eval (9/1/0 stochastic, greedy 10/0/0 from other_mode).
        assert (a["stoch_wins"], a["stoch_draws"], a["stoch_losses"], a["stoch_episodes"]) == (9, 1, 0, 10)
        assert (a["greedy_wins"], a["greedy_draws"], a["greedy_losses"]) == (10, 0, 0)
        assert a["gate_mode"] == "stochastic" and a["label"] == "at gate"
        lo, hi = wilson_interval(9, 10, 0.95)
        assert (a["stoch_wr_lo"], a["stoch_wr_hi"]) == (pytest.approx(lo), pytest.approx(hi))
        # Exact steps from the stage record, and the patience window of the last attempt.
        assert (a["steps_to_promotion"], a["steps_exact"], a["censored"], a["cum_steps_end"]) == (300, True, False, 300)
        assert a["window_stoch_win_rate"] == pytest.approx(17 / 20)
        assert a["retries"] == 0 and "retries_note" not in a
        assert a["eval_resampled"] is False
        assert a["steps_per_hour"] == pytest.approx(100 / 60 * 3600)
        assert a["eval_share"] == pytest.approx(12 / 60)

    def test_greedy_gate_takes_stochastic_from_other_mode(self, tmp_path):
        rows = [eval_row(100, 9, 1, 0, mode="greedy", other=(6, 3, 1))]
        path = write_run(tmp_path, "run_g", [stage("A", rows, promoted=True, start=0, end=100)], seed=1)
        a = rs.run_metrics(rs.read_run(path))["stages"][0]
        assert a["gate_mode"] == "greedy"
        assert (a["greedy_wins"], a["greedy_draws"]) == (9, 1)
        assert (a["stoch_wins"], a["stoch_draws"], a["stoch_losses"]) == (6, 3, 1)

    def test_stall_is_censored_with_retries_and_run_level_fields(self, tmp_path):
        run = rs.run_metrics(rs.read_run(_write_group(tmp_path)[2]))
        c = run["stages"][2]
        assert c["outcome"] == "stalled" and c["censored"] is True
        assert c["steps_to_promotion"] is None and c["trained_steps"] == 2000
        assert c["retries"] == 1
        assert c["end_reason_rate_max_steps_truncate"] == pytest.approx(0.2)
        assert run["stages"][3]["outcome"] == "not_reached"
        assert (run["status"], run["stages_cleared"], run["stalled_stage"], run["deepest_stage"]) == ("stalled", 2, "C", "C")
        assert run["retries_used"] == 1 and run["metadata_write_failures"] == 0

    def test_resigned_games_have_a_rate_of_their_own(self, tmp_path):
        """The evaluator records ``resign``; the report's own list of end reasons lacked it."""
        row = eval_row(100, 6, 2, 2)
        row["end_reasons"] = {**row["end_reasons"], "elimination": 6, "resign": 2}
        path = write_run(tmp_path, "run_r", [stage("A", [row], promoted=True, start=0, end=100)], seed=1)
        a = rs.run_metrics(rs.read_run(path))["stages"][0]
        assert a["end_reason_rate_resign"] == pytest.approx(0.2)
        rates = [a[f"end_reason_rate_{reason}"] for reason in artifacts.END_REASONS]
        assert sum(rates) == pytest.approx(1.0)
        assert "end_reason_rate_resign" in rs.AGG_METRICS

    def test_interrupted_run_reads_the_stage_in_progress_from_its_jsonl(self, tmp_path):
        run = rs.run_metrics(rs.read_run(_write_group(tmp_path)[1]))
        d = run["stages"][3]
        assert (run["status"], d["outcome"], d["rows_source"], d["n_evals"]) == (
            "interrupted",
            "interrupted",
            "eval_results.jsonl",
            1,
        )
        assert run["resume_count"] == 1

    def test_reward_shares_by_outcome_and_captures(self, tmp_path):
        a = rs.run_metrics(rs.read_run(_write_group(tmp_path)[0]))["stages"][0]
        # 9 wins (10, -2, 0, 50) and 1 draw (6, -1, -0.5, -10) per episode.
        a_sum, s_sum, i_sum, t_sum = 9 * 10 + 6, 9 * -2 - 1, -0.5, 9 * 50 - 10
        nt_abs = abs(a_sum) + abs(s_sum) + abs(i_sum)
        assert a["shaping_share_abs"] == pytest.approx(nt_abs / (nt_abs + abs(t_sum)))
        assert a["shaping_share_signed"] == pytest.approx((a_sum + s_sum + i_sum) / (a_sum + s_sum + i_sum + t_sum))
        ep_abs = 9 * 12 + 7.5
        assert a["episode_abs_share"] == pytest.approx(ep_abs / (ep_abs + 9 * 50 + 10))
        assert a["by_outcome"]["draws"] == {
            "episodes": 1,
            "non_terminal_per_ep": 4.5,
            "terminal_per_ep": -10.0,
            "return_per_ep": -5.5,
        }
        # Without the potential term (6 - 0.5 - 10), and with it (-1 more).
        assert a["draw_return_per_ep"] == pytest.approx(-4.5) and a["draw_breakeven"] is False
        assert a["draw_return_raw_per_ep"] == pytest.approx(-5.5) and a["draw_return_has_potential"] is False
        assert a["reward_per_ep_terminal"] == pytest.approx(t_sum / 10) and a["reward_sum_mismatch"] is False
        assert (a["captures_per_ep_tower"], a["captures_per_ep_building"], a["captures_per_ep_hq"]) == (1.0, 0.5, 0.0)
        assert a["opponent_captures_per_ep_neutral"] == 1.0 and a["opponent_captures_per_ep_owned"] == 0.0

    def test_dense_share_takes_the_turn_penalty_out_of_the_action_stream(self, tmp_path):
        a = rs.run_metrics(rs.read_run(_write_group(tmp_path)[0]))["stages"][0]
        # 20 end_turns per episode at the config's turn_penalty -0.5: -10 per episode inside `action`.
        assert a["reward_per_ep_turn_penalty"] == pytest.approx(-10.0)
        dense, t_sum = abs(9 * 10 + 6 - 10 * -10.0), 9 * 50 - 10
        assert a["dense_share_abs"] == pytest.approx(dense / (dense + abs(t_sum)))
        # A stage's own reward_config wins over env.reward_config.
        rows = [eval_row(100, 9, 1, 0, end_turns=4)]
        path = write_run(
            tmp_path, "run_tp", [stage("A", rows, promoted=True, start=0, end=100, reward_config={"turn_penalty": -2.0})]
        )
        a = rs.run_metrics(rs.read_run(path))["stages"][0]
        assert a["reward_per_ep_turn_penalty"] == pytest.approx(-8.0)
        # An archive row without action_counts has no dense share.
        legacy = rs.run_metrics(rs.read_run(_write_legacy(tmp_path)))["stages"][0]
        assert legacy["dense_share_abs"] is None and legacy["reward_per_ep_turn_penalty"] is None
        assert rs._dense_share({"action": -30.0, "terminal": 50.0}, -40.0) == pytest.approx(10 / 60)
        assert rs._dense_share({"action": 1.0, "terminal": 1.0}, None) is None

    def test_per_seat_gate_win_rates(self, tmp_path):
        a = rs.run_metrics(rs.read_run(_write_group(tmp_path)[0]))["stages"][0]
        assert (a["seat1_win_rate"], a["seat2_win_rate"]) == (pytest.approx(0.9), None)
        row = eval_row(100, 6, 2, 2)
        row["by_seat"] = {"1": {"win_rate": 0.9, "episodes": 5}, "2": {"win_rate": 0.3, "episodes": 5}}
        path = write_run(tmp_path, "run_seats", [stage("A", [row], promoted=True, start=0, end=100)])
        a = rs.run_metrics(rs.read_run(path))["stages"][0]
        assert (a["seat1_win_rate"], a["seat2_win_rate"]) == (0.9, 0.3)
        assert rs.run_metrics(rs.read_run(_write_legacy(tmp_path)))["stages"][0]["seat1_win_rate"] is None

    def test_a_row_whose_components_do_not_add_up_is_flagged(self, tmp_path):
        rows = [eval_row(100, 9, 1, 0), eval_row(200, 9, 1, 0)]
        rows[0]["avg_reward"] += 5.0
        path = write_run(tmp_path, "run_m", [stage("A", rows, promoted=True, start=0, end=200)], seed=5)
        summary = rs.build_summary([rs.read_run(path)])
        a = summary["runs"][0]["stages"][0]
        assert a["reward_sum_mismatch"] is True and a["reward_sum_mismatch_at"] == [100]
        assert any(f["kind"] == "reward_sum_mismatch" and f["stage"] == "A" for f in summary["flags"])

    def test_a_stage_record_without_rows(self, tmp_path):
        path = write_run(tmp_path, "run_n", [stage("A", [], promoted=True, start=0, end=100)], seed=6)
        a = rs.run_metrics(rs.read_run(path))["stages"][0]
        assert (a["outcome"], a["gate_mode"], a["stoch_win_rate"], a["steps_to_promotion"]) == ("cleared", None, None, 100)

    def test_signed_share_is_none_when_the_return_nearly_cancels(self):
        comps = {"action": 5.0, "shaping_delta": 0.0, "invalid_penalty": 0.0, "terminal": -5.5}
        assert rs._share_signed(comps, episodes=1) is None
        assert rs._share_signed(comps, episodes=0) is None
        assert rs._share_abs(comps) == pytest.approx(5 / 10.5)
        assert rs._share_abs({c: 0.0 for c in rs.REWARD_COMPONENTS}) is None

    def test_draw_breakeven_counts_every_row(self, tmp_path):
        farming = {"draws": {"action": 12.0, "shaping_delta": 0.0, "invalid_penalty": 0.0, "terminal": -10.0}}
        per = {**PER_EPISODE, **farming}
        rows = [eval_row(100, 2, 8, 0, per_episode=per), eval_row(200, 9, 1, 0)]
        path = write_run(tmp_path, "run_d", [stage("A", rows, promoted=True, start=0, end=200)], seed=3)
        a = rs.run_metrics(rs.read_run(path))["stages"][0]
        assert a["draw_breakeven_evals"] == 1 and a["draw_breakeven_at"] == [100]
        assert a["draw_breakeven"] is False  # the final row's draws lose

    def test_draw_breakeven_leaves_the_potential_term_out(self, tmp_path):
        """The smoke test's corner_points draws: -258 action, -50 terminal, +393 potential term per draw.

        With the potential term a draw 'returns' +85 and was flagged break-even; its undiscounted eval sum
        is drift, not reward the policy can farm, so the flag reads the -308 without it.
        """
        drift = {"draws": {"action": -258.0, "shaping_delta": 393.0, "invalid_penalty": 0.0, "terminal": -50.0}}
        rows = [eval_row(100, 0, 7, 0, per_episode={**PER_EPISODE, **drift})]
        path = write_run(tmp_path, "run_phi", [stage("A", rows, promoted=True, start=0, end=100)], seed=8)
        summary = rs.build_summary([rs.read_run(path)])
        a = summary["runs"][0]["stages"][0]
        assert a["draw_return_per_ep"] == pytest.approx(-308.0) and a["draw_return_raw_per_ep"] == pytest.approx(85.0)
        assert a["draw_breakeven"] is False and a["draw_breakeven_evals"] == 0
        assert not any(f["kind"] == "draw_breakeven" for f in summary["flags"])
        # The other way round: a potential drain must not hide a draw that pays.
        drain = {"draws": {"action": 60.0, "shaping_delta": -1580.0, "invalid_penalty": 0.0, "terminal": -50.0}}
        rows = [eval_row(100, 0, 5, 0, per_episode={**PER_EPISODE, **drain})]
        path = write_run(tmp_path, "run_drain", [stage("A", rows, promoted=True, start=0, end=100)], seed=9)
        a = rs.run_metrics(rs.read_run(path))["stages"][0]
        assert a["draw_return_per_ep"] == pytest.approx(10.0) and a["draw_breakeven"] is True
        # A row with whole-episode returns only cannot take it out, and says so.
        row = {"draws": 2, "wins": 0, "losses": 0, "rewards": [3.0, 5.0], "outcomes": ["draws", "draws"]}
        assert rs.draw_return(row) == (4.0, True) and rs.draw_return_has_potential(row) is True

    def test_eval_and_training_throughput(self, tmp_path):
        """Eval: agent steps / eval seconds; training: steps between rows / (wall time - the later row's eval)."""
        rows = [
            eval_row(1000, 9, 1, 0, wall_time=T0, eval_seconds=10.0),
            eval_row(2000, 9, 1, 0, wall_time=T0 + 30.0, eval_seconds=10.0),  # 1000 steps in 20 s of training
            eval_row(3000, 9, 1, 0, wall_time=T0 + 55.0, eval_seconds=5.0),  # 1000 steps in 20 s
            eval_row(4000, 9, 1, 0, wall_time=T0 + 9000.0, eval_seconds=5.0),  # across a pause: skipped
        ]
        path = write_run(tmp_path, "run_tp", [stage("A", rows, promoted=True, start=0, end=4000)], seed=4)
        run = rs.run_metrics(rs.read_run(path))
        a = run["stages"][0]
        # 10 episodes of 100 agent steps per row: 4000 steps over 30 s of eval.
        assert a["eval_agent_steps_per_s"] == pytest.approx(4000 / 30.0)
        assert a["train_steps_per_s"] == pytest.approx(2000 / 40.0)
        assert run["throughput_by_map"][MAP] == {
            "eval_agent_steps_per_s": pytest.approx(4000 / 30.0),
            "train_steps_per_s": pytest.approx(50.0),
        }
        # A both-modes row's lengths cover one mode only: left out of the eval rate.
        both = eval_row(100, 9, 1, 0, other=(9, 1, 0), wall_time=T0, eval_seconds=10.0)
        assert rs._eval_throughput([both]) is None


class TestLegacyLayout:
    def test_greedy_only_approximate_steps_aborted(self, tmp_path):
        run = rs.read_run(_write_legacy(tmp_path))
        assert (run.layout, run.status, run.seed, run.config_source) == (
            "legacy",
            "aborted",
            42,
            "v52a_maxturn_scaled_draw.yaml",
        )
        metrics = rs.run_metrics(run)
        a, b, c, d = metrics["stages"]
        assert a["gate_mode"] == "greedy"
        assert a["greedy_win_rate"] == 1.0 and a["stoch_win_rate"] is None and a["stoch_wins"] is None
        # No step bounds in a legacy record: from the previous stage's last row (the first stage: one
        # eval_freq before its first row) to its own last row, marked approximate. Rows at 100-300,
        # 400-500, 600-800 and 900.
        assert (a["steps_to_promotion"], a["steps_exact"]) == (300, False)
        assert [(s["steps_to_promotion"], s["trained_steps"], s["steps_exact"]) for s in (b, c, d)] == [
            (200, 200, False),
            (300, 300, False),
            (None, 100, False),
        ]
        assert a["retries"] == 0 and a["retries_note"] == "no retry feature"
        assert a["eval_resampled"] is True
        assert d["outcome"] == "interrupted" and d["rows_source"] == "eval_results.jsonl"
        assert metrics["git"] == "078313e" and metrics["wall_clock_source"].startswith("stage records")
        assert c["draw_breakeven_evals"] == 0

    def test_legacy_draw_return_lower_bound(self):
        # The archive row at 5.75M: 11/0/69 with a positive average; which
        # episodes drew is not recorded, so the lowest possible draw total is used.
        row = {
            "wins": 11,
            "losses": 0,
            "draws": 69,
            "episodes": 80,
            "avg_reward": 97.0,
            "rewards": [200.0] * 11 + [80.0] * 69,
        }
        value, exact = rs.draw_return(row)
        assert exact is False and value == pytest.approx(80.0)
        all_draw = {"wins": 0, "losses": 0, "draws": 10, "episodes": 10, "avg_reward": 3.0}
        assert rs.draw_return(all_draw) == (3.0, True)

    def test_csv_only_input(self, tmp_path):
        run = rs.read_run(_write_legacy(tmp_path) / "bootstrap_results.csv")
        assert run.layout == "csv" and run.status == "unknown"
        metrics = rs.run_metrics(run)
        assert [s["outcome"] for s in metrics["stages"]] == ["cleared", "cleared", "unknown"]
        assert metrics["stages"][0]["greedy_win_rate"] == 1.0
        # No config, so no eval_freq: the first stage is counted from step 0; the others from the stage before.
        assert [s["trained_steps"] for s in metrics["stages"]] == [300, 200, 300]
        assert [s["steps_to_promotion"] for s in metrics["stages"]] == [300, 200, None]

    def test_steps_without_bounds_match_the_same_run_with_them(self, tmp_path):
        """One trajectory in both layouts: the legacy estimate is the stage's real length, on every input route.

        "Last row - first row" was one eval interval short (100, 100, 200 here), which doubled steps_ratio
        against a legacy baseline and raised a false skip_ahead on C (3 evals at patience 2).
        """
        spans = {"A": (0, 200), "B": (200, 400), "C": (400, 700)}

        def stages(mode: str, bounds: bool) -> list[dict]:
            return [
                stage(
                    name,
                    [eval_row(ts, 9, 1, 0, mode=mode) for ts in range(start + 100, end + 1, 100)],
                    promoted=True,
                    start=start if bounds else None,
                    end=end if bounds else None,
                )
                for name, (start, end) in spans.items()
            ]

        new = write_run(tmp_path, "new_s42", stages("stochastic", True))
        legacy = write_run(tmp_path, "20260601_101010", stages("legacy", False), legacy=True)
        key = lambda path: [  # noqa: E731
            (s["steps_to_promotion"], s["skip_ahead"]) for s in rs.run_metrics(rs.read_run(path))["stages"]
        ]
        expected = [(200, True), (200, True), (300, False)]
        assert key(new) == expected and key(legacy) == expected
        assert [s["steps_exact"] for s in rs.run_metrics(rs.read_run(legacy))["stages"]] == [False] * 3
        summary = rs.build_summary([rs.read_run(legacy)])
        assert [f["stage"] for f in summary["flags"] if f["kind"] == "skip_ahead"] == ["A", "B"]
        # The notebook's table reports one number, and reading its export back gives it again.
        _, per_stage, _ = rs.summarize_run_dirs([legacy])
        assert [(r["steps_in_stage"], r["steps_to_promotion"]) for r in per_stage] == [(200, 200), (200, 200), (300, 300)]
        export = tmp_path / "runs_per_stage.csv"
        with export.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(per_stage[0]))
            writer.writeheader()
            writer.writerows(per_stage)
        back = rs.run_metrics(rs.read_run(f"{export}:20260601_101010"))
        assert [s["steps_to_promotion"] for s in back["stages"]] == [200, 200, 300]
        # A new and a legacy copy of the same run compare at a ratio of 1, not 2.
        base = rs.baseline_side("old", str(legacy))
        comp = rs.build_summary([rs.read_run(new)], baselines=[base])["comparisons"][0]
        assert [r["steps_ratio"] for r in comp["stages"]] == [1.0, 1.0, 1.0]
        assert "the previous stage's last eval row" in " ".join(comp["caveats"])

    def test_a_first_stage_without_bounds_need_not_start_at_step_zero(self, tmp_path):
        """A warm-started run's counter starts above 0: the first stage began one eval_freq before its first row."""
        rows = [eval_row(ts, 9, 1, 0, mode="legacy") for ts in (5100, 5200)]
        legacy = write_run(tmp_path, "20260601_111111", [stage("A", rows, promoted=True)], legacy=True)
        a = rs.run_metrics(rs.read_run(legacy))["stages"][0]
        assert (a["steps_to_promotion"], a["steps_exact"], a["cum_steps_end"]) == (200, False, 5200)
        # A stage cut short before its record was written (new layout): from the stage before.
        new = [
            stage("A", _rows(0, [(9, 1, 0)] * 2), promoted=True, start=0, end=200),
            stage("B", _rows(200, [(3, 7, 0)]), promoted=None),
        ]
        b = rs.run_metrics(rs.read_run(write_run(tmp_path, "cut_s42", new, status="interrupted")))["stages"][1]
        assert (b["outcome"], b["trained_steps"], b["steps_exact"]) == ("interrupted", 100, False)

    def test_csv_stage_identifiers_preserve_leading_zeros(self, tmp_path):
        path = tmp_path / "bootstrap_results.csv"
        path.write_text("stage,timesteps,win_rate\n001,10,0.5\n1,20,0.8\n")
        run = rs.read_results_csv(path)
        assert [stage.name for stage in run.stages] == ["001", "1"]
        assert run.stages[0].rows[0]["win_rate"] == 0.5

    def test_runs_per_stage_rows(self, tmp_path):
        path = tmp_path / "runs_per_stage.csv"
        with path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
                    "run_id",
                    "stage_name",
                    "map_file",
                    "opponent",
                    "opponent_max_actions",
                    "promotion_win_rate",
                    "patience",
                    "max_turns",
                    "steps_in_stage",
                    "final_win_rate",
                    "peak_win_rate",
                    "outcome",
                ]
            )
            w.writerow(["r1", "A", MAP, "random", 10, 0.7, 2, 30, 250, 0.9, 0.95, "cleared"])
            w.writerow(["r1", "B", MAP, "simple", "", 0.7, 2, 30, "", "", "", "not_started"])
            w.writerow(["r2", "A", MAP, "random", 10, 0.7, 2, 30, 900, 0.5, 0.6, "stalled"])
        run = rs.read_run(f"{path}:r1")
        metrics = rs.run_metrics(run)
        a, b = metrics["stages"]
        assert (a["outcome"], a["greedy_win_rate"], a["steps_to_promotion"], a["peak_gate_wr"]) == ("cleared", 0.9, 250, 0.95)
        assert run.stages[0].settings["opponent_kwargs"] == {"max_actions": 10}
        assert b["outcome"] == "not_reached"


# ---------------------------------------------------------------------------
# Across seeds, replicates, comparison
# ---------------------------------------------------------------------------


class TestAggregation:
    def test_three_seeds_and_censoring(self, tmp_path):
        runs = [rs.run_metrics(rs.read_run(p)) for p in _write_group(tmp_path)]
        agg = rs.aggregate(runs)
        assert agg["stage_order"] == ["A", "B", "C", "D"]
        by = {s["stage"]: s for s in agg["stages"]}
        assert (by["C"]["n_reached"], by["C"]["n_cleared"], by["C"]["n_stalled"]) == (3, 2, 1)
        assert by["C"]["seed_sensitive"] is True and by["A"]["seed_sensitive"] is False
        steps = by["C"]["metrics"]["steps_to_promotion"]
        # Only the seeds that cleared it: 600 and 800 env steps.
        assert (steps["n"], steps["median"], steps["min"], steps["max"]) == (2, 700, 600, 800)
        assert by["C"]["metrics"]["trained_steps"]["values"] == {"s42": 600, "s1042": 800, "s2042": 2000}
        wr = by["A"]["metrics"]["stoch_win_rate"]
        assert wr["n"] == 3 and wr["sd"] == 0.0 and wr["ci95_lo"] == wr["ci95_hi"] == pytest.approx(0.9)
        assert by["D"]["n_reached"] == 2 and by["D"]["outcomes"]["s2042"] == "not_reached"

    def test_runs_of_the_same_seed_are_kept_apart(self, tmp_path):
        """Two different runs of seed 42 (the whole archive is seed 42): neither overwrites the other."""
        done_rows = _rows(0, [(9, 1, 0), (9, 1, 0)])
        stalled_rows = _rows(0, [(1, 9, 0)] * 3)
        done = write_run(tmp_path, "repa_s42", [stage("s2", done_rows, promoted=True, start=0, end=200)], seed=42)
        stalled = write_run(
            tmp_path, "stl_s42", [stage("s2", stalled_rows, promoted=False, start=0, end=300)], seed=42, status="stalled"
        )
        other = write_run(tmp_path, "repa_s1042", [stage("s2", done_rows, promoted=True, start=0, end=200)], seed=1042)
        summary = rs.build_summary([rs.read_run(p) for p in (done, stalled, other)], allow_mixed=True)
        labels = [r["label"] for r in summary["runs"]]
        assert labels == ["s42@repa_s42", "s42@stl_s42", "s1042"]
        (s2,) = summary["stages"]
        assert (s2["n_reached"], s2["n_cleared"], s2["n_stalled"]) == (3, 2, 1)
        assert s2["outcomes"] == {"s42@repa_s42": "cleared", "s42@stl_s42": "stalled", "s1042": "cleared"}
        wr = s2["metrics"]["stoch_win_rate"]
        assert wr["n"] == 3 and wr["values"] == {"s42@repa_s42": 0.9, "s42@stl_s42": 0.1, "s1042": 0.9}
        assert rs.render_report(summary).count("s42@stl_s42") >= 2
        assert rs.unique_labels(["s1", "s1", "s2"], ["a", "a", "b"]) == ["s1@a", "s1@a#2", "s2"]

    def test_active_hours_leave_out_the_time_between_sessions(self, tmp_path):
        # Rows every 60 s, then a 50-minute outage, then rows every 60 s again.
        walls = [T0 + 60.0 * i for i in range(5)] + [T0 + 240.0 + 3000.0 + 60.0 * i for i in range(5)]
        rows = [eval_row(100 * (i + 1), 9, 1, 0, wall_time=w, eval_seconds=5.0) for i, w in enumerate(walls)]
        path = write_run(tmp_path, "20260928_120000_val_s42", [stage("A", rows, promoted=True, start=0, end=1000)])
        record = rs.read_run(path)
        run = rs.run_metrics(record)
        assert run["wall_clock_h"] == pytest.approx((240.0 + 3000.0 + 240.0) / 3600.0)
        # The outage counts as 3x the median gap (180 s), not 3000 s.
        assert run["active_h"] == pytest.approx((8 * 60.0 + 180.0) / 3600.0) and run["active_source"].startswith("eval")
        # The launcher's sessions, when given, are the process time itself.
        stamp = lambda t: datetime.fromtimestamp(t, UTC).isoformat()  # noqa: E731
        sessions = [
            {"started_at": stamp(T0 - 20.0), "ended_at": stamp(T0 + 250.0)},
            {"started_at": stamp(T0 + 3400.0), "ended_at": None},  # its launcher died: to its last row
        ]
        run = rs.run_metrics(record, sessions=sessions)
        assert run["active_h"] == pytest.approx((270.0 + (walls[-1] - (T0 + 3400.0))) / 3600.0)
        assert run["active_source"] == "launcher sessions"
        summary = rs.build_summary([record], sessions={record.run_id: sessions})
        assert summary["runs"][0]["active_h"] == pytest.approx(run["active_h"])
        assert "| active h |" in rs.render_report(summary)

    def test_an_open_session_ends_before_the_next_session(self, tmp_path):
        """A session whose launcher or VM died (no ended_at) does not count the later sessions' rows."""
        hour = 3600.0
        # Session 1: T0 to T0+5h, rows every half hour, never closed (a Colab recycle).
        # Session 2: T0+10h to T0+15h, rows every half hour, closed.
        walls = [T0 + 0.5 * hour * i for i in range(1, 11)] + [T0 + 10 * hour + 0.5 * hour * i for i in range(1, 11)]
        rows = [eval_row(100 * (i + 1), 9, 1, 0, wall_time=w, eval_seconds=5.0) for i, w in enumerate(walls)]
        path = write_run(tmp_path, "20260928_120000_val_s42", [stage("A", rows, promoted=True, start=0, end=2000)])
        record = rs.read_run(path)
        stamp = lambda t: datetime.fromtimestamp(t, UTC).isoformat()  # noqa: E731
        second = {"started_at": stamp(T0 + 10 * hour), "ended_at": stamp(T0 + 15 * hour)}
        sessions = [{"started_at": stamp(T0), "ended_at": None}, second]
        run = rs.run_metrics(record, sessions=sessions)
        assert run["active_h"] == pytest.approx(10.0) and run["active_source"] == "launcher sessions"
        # The order in the manifest does not matter; several open sessions each stop at the next start.
        third = {"started_at": stamp(T0 + 20 * hour), "ended_at": None}
        walls3 = [*walls, T0 + 20 * hour + 0.5 * hour, T0 + 21 * hour]
        rows3 = [eval_row(100 * (i + 1), 9, 1, 0, wall_time=w, eval_seconds=5.0) for i, w in enumerate(walls3)]
        path3 = write_run(tmp_path, "20260928_120000_val_s1042", [stage("A", rows3, promoted=True, start=0, end=2200)])
        run3 = rs.run_metrics(rs.read_run(path3), sessions=[third, second, {**sessions[0]}])
        assert run3["active_h"] == pytest.approx(5.0 + 5.0 + 1.0)
        # An open session with no row of its own (it died before its first eval) adds nothing.
        run4 = rs.run_metrics(record, sessions=[{"started_at": stamp(T0 + 5.5 * hour), "ended_at": None}, second])
        assert run4["active_h"] == pytest.approx(5.0)

    def test_wall_clock_comes_from_the_eval_rows_when_every_stage_has_a_created_at(self, tmp_path):
        """Stage records' created_at are only the fallback: they leave out the last stage's time."""
        hour = 3600.0
        rows_a = [eval_row(100 * (i + 1), 9, 1, 0, wall_time=T0 + hour * i, eval_seconds=5.0) for i in range(3)]
        rows_b = [eval_row(300 + 100 * (i + 1), 9, 1, 0, wall_time=T0 + 3 * hour + hour * i) for i in range(6)]
        stages = [
            stage("A", rows_a, promoted=True, start=0, end=300, created_at=datetime.fromtimestamp(T0, UTC).isoformat()),
            stage(
                "B",
                rows_b,
                promoted=True,
                start=300,
                end=900,
                created_at=datetime.fromtimestamp(T0 + 2.5 * hour, UTC).isoformat(),
            ),
        ]
        record = rs.read_run(write_run(tmp_path, "20260928_120000_val_s42", stages))
        vertex = [{"submitted_at": "2026-09-28T12:00:00+00:00", "job": "projects/p/locations/r/customJobs/1"}]
        for sessions in (None, [], vertex):
            run = rs.run_metrics(record, sessions=sessions)
            assert run["wall_clock_source"] == "eval rows", sessions
            assert run["wall_clock_h"] == pytest.approx(8.0), sessions
            assert run["active_source"] == "eval rows (gaps capped)", sessions
        # With no eval rows at all, the stage records are the fallback.
        bare = [stage(s["name"], [], promoted=True, start=0, end=300, created_at=s["created_at"]) for s in stages]
        run = rs.run_metrics(rs.read_run(write_run(tmp_path, "bare_s42", bare)))
        assert run["wall_clock_source"].startswith("stage records") and run["wall_clock_h"] == pytest.approx(2.5)

    def test_single_run(self, tmp_path):
        run = rs.run_metrics(rs.read_run(_write_group(tmp_path)[0]))
        agg = rs.aggregate([run])
        stats = agg["stages"][0]["metrics"]["stoch_win_rate"]
        assert (stats["n"], stats["mean"], stats["sd"], stats["ci95_lo"]) == (1, 0.9, None, None)

    def test_t_table_and_describe(self):
        assert t_quantile_975(2) == pytest.approx(4.3027)
        assert t_quantile_975(31) == pytest.approx(1.95996, abs=1e-4)
        d = describe([1.0, 2.0, 3.0, None, float("nan")])
        assert (d["n"], d["mean"], d["sd"], d["median"]) == (3, 2.0, 1.0, 2.0)
        assert d["ci95_hi"] - d["mean"] == pytest.approx(4.3027 / 3**0.5)


class TestReplicateCheck:
    def test_only_seed_or_device_differs(self, tmp_path):
        paths = _write_group(tmp_path)
        records = [rs.read_run(p) for p in paths]
        records[1].config["ppo"]["device"] = "cuda"  # type: ignore[index]
        diffs, notes = rs.replicate_differences(records)
        assert diffs == [] and notes == []

    def test_a_different_curriculum_fails_the_check(self, tmp_path, summarize_seeds, capsys):
        paths = _write_group(tmp_path / "g")
        cfg = make_config([stage("A", [], promoted=True), stage("B", [], promoted=True, patience=3)], seed=1042)
        import yaml

        raw = yaml.safe_load((paths[1] / "resolved_config.yaml").read_text())
        raw["curriculum"]["stages"][1]["patience"] = cfg["curriculum"]["stages"][1]["patience"]
        (paths[1] / "resolved_config.yaml").write_text(yaml.safe_dump(raw))
        diffs, _ = rs.replicate_differences([rs.read_run(p) for p in paths])
        assert diffs == ["s42 vs s1042: curriculum.stages[1].patience"]
        argv = [str(p) for p in paths] + ["--out-dir", str(tmp_path / "out"), "--quiet"]
        assert summarize_seeds.main(argv) == 1
        assert summarize_seeds.main([*argv, "--allow-mixed"]) == 0
        assert "FAILED" in (tmp_path / "out" / "report.md").read_text()


class TestComparison:
    def test_bridge_gate_identity_survives_csv_and_archived_summary(self, tmp_path):
        settings = {"easy": "medium", "hard": "difficulty_advanced", "p_hard": 0.25}
        stages = [stage("A", _rows(0, [(8, 1, 1)]), opponent="mixed", opponent_kwargs=settings, promoted=True)]
        run_dir = write_run(tmp_path, "bridge", stages, seed=42, status="completed")
        historical = rs.build_summary([rs.read_run(run_dir)])
        # Historical schema 1 summaries stored the training opponent and only the global seat rule.
        for key in ("eval_opponent", "eval_opponent_kwargs", "seat_aggregate"):
            historical["group"]["stage_settings"]["A"].pop(key)
        baseline = rs.side_from_summary("historical", historical, "summary.json")
        record_path = run_dir / "A" / "config.json"
        record = json.loads(record_path.read_text())
        record["extra"].update(eval_opponent="difficulty_advanced", eval_opponent_kwargs={}, seat_aggregate="min")
        record_path.write_text(json.dumps(record))

        summary = rs.build_summary([rs.read_run(run_dir)], baselines=[baseline])
        metrics = summary["runs"][0]["stages"][0]
        assert (metrics["opponent"], metrics["opponent_kwargs"]) == ("mixed", settings)
        assert (metrics["eval_opponent"], metrics["eval_opponent_kwargs"], metrics["seat_aggregate"]) == (
            "difficulty_advanced",
            {},
            "min",
        )
        comparison = summary["comparisons"][0]["stages"][0]
        assert not comparison["comparable"]
        assert ("mixed", "difficulty_advanced") == (comparison["baseline_eval_opponent"], comparison["group_eval_opponent"])
        assert any("eval_opponent:" in s for s in comparison["differing"])
        assert any("seat_aggregate:" in s for s in comparison["differing"])
        paths = rs.write_outputs(summary, tmp_path / "out")
        assert "difficulty_advanced | min |" in paths["report.md"].read_text()
        for name in ("per_seed_stage.csv", "per_stage.csv"):
            with paths[name].open() as fh:
                row = next(csv.DictReader(fh))
            assert (row["opponent"], row["eval_opponent"], json.loads(row["opponent_kwargs"])) == (
                "mixed",
                "difficulty_advanced",
                settings,
            )

        # A portable results CSV and an interrupted run's JSONL carry the same measured identity.
        row = _rows(0, [(8, 1, 1)])[0]
        identity = {
            "opponent": "mixed",
            "opponent_kwargs": settings,
            "eval_opponent": "difficulty_advanced",
            "eval_opponent_kwargs": {},
            "seat_aggregate": "min",
        }
        (run_dir / "A" / "eval_results.json").unlink()
        record_path.unlink()
        (run_dir / "A" / "eval_results.jsonl").write_text(json.dumps({**row, **identity}) + "\n")
        with (run_dir / "bootstrap_results.csv").open("w") as fh:
            cells = {k: json.dumps(v) if isinstance(v, dict) else v for k, v in identity.items()}
            writer = csv.DictWriter(fh, fieldnames=["stage", "map_file", "timesteps", *identity])
            writer.writeheader()
            writer.writerow({"stage": "A", "map_file": MAP, "timesteps": 100, **cells})
        for source in (run_dir, run_dir / "bootstrap_results.csv"):
            loaded = rs.read_run(source)
            assert {k: loaded.stages[0].settings[k] for k in identity} == identity

    def test_mixed_vs_random_and_reward_deltas(self, tmp_path):
        group = [rs.read_run(p) for p in _write_group(tmp_path / "g")]
        summary = rs.build_summary(group, baselines=[rs.baseline_side("v52a", str(_write_legacy(tmp_path / "b")))])
        comp = summary["comparisons"][0]
        rows = {r["stage"]: r for r in comp["stages"]}
        assert rows["A"]["comparable"] is False and rows["A"]["differing"] == ["opponent: 'mixed' vs 'random'"]
        assert rows["B"]["comparable"] is True and rows["B"]["unverified"] == []
        assert rows["B"]["baseline_greedy_wr"] == 1.0 and rows["B"]["group_greedy_wr"] == pytest.approx(0.8)
        assert rows["B"]["delta_greedy_wr"] == pytest.approx(-0.2)
        # The baseline's C: rows at 600-800 after B's last row at 500, so 300 steps (approximate).
        assert rows["C"]["steps_ratio"] == pytest.approx(700 / 300)
        deltas = {d["field"]: (d["baseline"], d["group"]) for d in comp["config_deltas"]}
        assert deltas["env.reward_config.turn_penalty"] == (0.0, -0.5)
        assert deltas["env.max_actions_per_turn"] == (None, 40)
        assert deltas["gate mode"] == ("greedy", "stochastic")
        assert deltas["eval.resample_eval_seeds"] == (True, False)
        assert comp["deepest_shared_stage_reached"] == "D"
        assert comp["cleared_among_shared"]["baseline"] == {"s42": 3}
        assert comp["cleared_among_shared"]["group"] == {"s42": 4, "s1042": 3, "s2042": 2}
        text = " ".join(comp["caveats"])
        assert "078313e" in text and "opponent-freeze" in text and "resampled" in text and "greedy" in text

    def test_group_against_a_summary_json(self, tmp_path):
        group = [rs.read_run(p) for p in _write_group(tmp_path / "g")]
        first = rs.build_summary(group, group_id="20260928_120000_val")
        out = tmp_path / "first"
        rs.write_outputs(first, out)
        side = rs.baseline_side("prev", str(out / "summary.json"))
        comp = rs.compare(side, rs.side_from_runs("g", group, first["runs"], source="x"))
        assert all(r["comparable"] for r in comp["stages"])
        assert all(r["delta_greedy_wr"] in (None, pytest.approx(0.0)) for r in comp["stages"])
        assert comp["config_deltas"] == []


# ---------------------------------------------------------------------------
# Win-rate intervals, non-finite values, train_metrics.csv
# ---------------------------------------------------------------------------


def _seats(*wdl: tuple[int, int, int]) -> dict[str, dict]:
    """by_seat counts as the trainer writes them: (W, D, L) for seat 1, 2, ..."""
    out = {}
    for seat, (w, d, lo) in enumerate(wdl, start=1):
        n = w + d + lo
        out[str(seat)] = {"wins": w, "draws": d, "losses": lo, "episodes": n, "win_rate": w / n, "draw_rate": d / n}
    return out


def _paired_row(gate: tuple, other: tuple, *, other_counts: bool = True) -> dict:
    """A two-seat, paired-seed, both-modes eval row; ``other_counts`` False: an other_mode from before it had by_seat."""

    def totals(seats: tuple) -> tuple[int, int, int]:
        wins, draws, losses = (sum(seat[i] for seat in seats) for i in range(3))
        return wins, draws, losses

    row = eval_row(100, *totals(gate), other=totals(other))
    row.update(by_seat=_seats(*gate), pair_seat_seeds=True)
    other_seats = _seats(*other)
    row["other_mode"]["win_rate_by_seat"] = {seat: v["win_rate"] for seat, v in other_seats.items()}
    row["other_mode"]["by_seat"] = {
        seat: {k: v[k] for k in ("wins", "losses", "draws", "episodes")} for seat, v in other_seats.items()
    }
    if not other_counts:
        del row["other_mode"]["by_seat"]
    return row


class TestWinRateIntervals:
    def _stage(self, tmp_path, name: str, row: dict) -> dict:
        path = write_run(tmp_path, name, [stage("A", [row], promoted=True, start=0, end=100)])
        return rs.run_metrics(rs.read_run(path))["stages"][0]

    def test_paired_seat_interval(self):
        lo, hi = paired_seat_interval([(7, 10), (4, 10)])
        (lo1, hi1), (lo2, hi2) = wilson_interval(7, 10, 0.975), wilson_interval(4, 10, 0.975)
        assert (lo, hi) == (pytest.approx((lo1 + lo2) / 2), pytest.approx((hi1 + hi2) / 2))
        # Wider than pooling the 20 correlated games into one interval.
        pooled = wilson_interval(11, 20)
        assert lo < pooled[0] and hi > pooled[1]
        # Weighted by episodes; a seat that did not play is not a seat.
        lo, hi = paired_seat_interval([(3, 5), (10, 15), (0, 0)])
        assert lo == pytest.approx(0.25 * wilson_interval(3, 5, 0.975)[0] + 0.75 * wilson_interval(10, 15, 0.975)[0])
        assert paired_seat_interval([(7, 10)]) is None and paired_seat_interval([(7, 10), (0, 0)]) is None

    def test_both_modes_of_a_paired_row_use_the_same_method(self, tmp_path):
        """0 wins of 12 in both modes read [0%-46%] and [0%-24%] in one row: the other mode fell back to pooling."""
        both_zero = ((0, 6, 0), (0, 6, 0))
        a = self._stage(tmp_path, "new_writer", _paired_row(both_zero, ((0, 5, 1), (0, 5, 1))))
        assert a["stoch_ci_method"] == a["greedy_ci_method"] == "paired_seat_bonferroni_wilson"
        assert (a["greedy_wr_lo"], a["greedy_wr_hi"]) == (pytest.approx(a["stoch_wr_lo"]), pytest.approx(a["stoch_wr_hi"]))
        assert a["stoch_wr_hi"] == pytest.approx(wilson_interval(0, 6, 0.975)[1])
        assert a["stoch_wr_hi"] > wilson_interval(0, 12)[1]

    def test_an_other_mode_without_seat_counts_is_rebuilt_from_its_seat_rates(self, tmp_path):
        """Run dirs written before other_mode recorded by_seat: rates x the gate row's episodes per seat."""
        gate, other = ((5, 1, 0), (2, 2, 2)), ((4, 2, 0), (1, 3, 2))
        new = self._stage(tmp_path, "with_counts", _paired_row(gate, other))
        old = self._stage(tmp_path, "rates_only", _paired_row(gate, other, other_counts=False))
        expected = paired_seat_interval([(4, 6), (1, 6)])
        for a in (new, old):
            assert a["greedy_ci_method"] == "paired_seat_bonferroni_wilson"
            assert (a["greedy_wr_lo"], a["greedy_wr_hi"]) == (pytest.approx(expected[0]), pytest.approx(expected[1]))
        assert rs._seat_counts(_paired_row(gate, other, other_counts=False)["other_mode"], None) == [(4, 6), (1, 6)]

    def test_seat_counts_that_cannot_be_rebuilt_fall_back_to_pooled_wilson_and_the_report_says_so(self, tmp_path):
        row = _paired_row(((5, 1, 0), (2, 2, 2)), ((4, 2, 0), (1, 3, 2)), other_counts=False)
        assert rs._seat_counts({**row["other_mode"], "win_rate_by_seat": {"1": 0.7, "2": 0.1}}, row) is None  # 4.2 wins
        assert rs._seat_counts({**row["other_mode"], "win_rate_by_seat": {"1": 0.5, "2": 0.5}}, row) is None  # 6 != 5 wins
        assert rs._seat_counts({**row["other_mode"], "episodes": 7}, row) is None  # a screened-out eval: 3.5 per seat
        assert rs._seat_counts({"episodes": 12, "wins": 5}, row) is None and rs._seat_counts(None, row) is None
        row["other_mode"]["win_rate_by_seat"] = {"1": 0.7, "2": 0.1}
        path = write_run(tmp_path, "mixed_s42", [stage("A", [row], promoted=True, start=0, end=100)])
        summary = rs.build_summary([rs.read_run(path)])
        a = summary["runs"][0]["stages"][0]
        assert (a["stoch_ci_method"], a["greedy_ci_method"]) == ("paired_seat_bonferroni_wilson", "wilson")
        numbers = next(line for line in rs.render_report(summary).splitlines() if line.startswith("| numbers |"))
        assert "95% intervals: per-seat Wilson with a Bonferroni adjustment" in numbers
        assert "Wilson on the pooled counts (which one, per stage and mode" in numbers
        # One seat, or unpaired seeds: plain Wilson, and the report names only that.
        plain = rs.build_summary([rs.read_run(_write_group(tmp_path / "g")[0])])
        numbers = next(line for line in rs.render_report(plain).splitlines() if line.startswith("| numbers |"))
        assert numbers.endswith("rates with two-sided 95% intervals: Wilson on the pooled counts |")
        row = _paired_row(((5, 1, 0), (2, 2, 2)), ((4, 2, 0), (1, 3, 2)))
        row["pair_seat_seeds"] = False
        a = self._stage(tmp_path, "unpaired", row)
        assert (a["stoch_ci_method"], a["greedy_ci_method"]) == ("wilson", "wilson")


class TestValueTarget:
    """value_mae / value_bias once compared V(s0) with the undiscounted return and now use the discounted one."""

    @staticmethod
    def _stage_rows(start: int, target: str | None) -> list[dict]:
        rows = _rows(start, [(8, 1, 1), (9, 1, 0)])
        health: dict[str, float | str] = {
            "mean_norm_entropy": 0.4,
            "greedy_disagreement_rate": 0.1,
            "value_mae": 3.0,
            "value_bias": -1.0,
        }
        if target is not None:
            health["value_target"] = target
        rows[-1]["policy_health"] = health
        return rows

    def _run(self, root: Path, seed: int, targets: tuple[str | None, str | None]) -> Path:
        stages = [
            stage("A", self._stage_rows(0, targets[0]), promoted=True, start=0, end=200),
            stage("B", self._stage_rows(200, targets[1]), promoted=True, start=200, end=400),
        ]
        return write_run(root, f"20260928_120000_vt_s{seed}", stages, seed=seed)

    def test_a_row_from_before_the_label_is_undiscounted(self):
        assert rs._value_target({"value_mae": 3.0}) == "undiscounted"
        assert rs._value_target({"value_mae": 3.0, "value_target": "discounted"}) == "discounted"
        assert rs._value_target({"mean_norm_entropy": 0.4, "value_mae": None, "value_bias": None}) is None

    def test_one_target_everywhere_is_not_flagged(self, tmp_path):
        runs = [rs.read_run(self._run(tmp_path, seed, ("discounted", "discounted"))) for seed in (42, 1042)]
        summary = rs.build_summary(runs)
        assert [s["policy_value_target"] for s in summary["runs"][0]["stages"]] == ["discounted", "discounted"]
        assert not [f for f in summary["flags"] if f["kind"] == "value_target_mixed"]

    def test_a_run_resumed_across_the_change_is_flagged(self, tmp_path, summarize_seeds):
        run = self._run(tmp_path, 42, (None, "discounted"))
        out = tmp_path / "out"
        assert summarize_seeds.main([str(run), "--out-dir", str(out), "--quiet"]) == 0
        summary = json.loads((out / "summary.json").read_text())
        assert [s["policy_value_target"] for s in summary["runs"][0]["stages"]] == ["undiscounted", "discounted"]
        (flag,) = [f for f in summary["flags"] if f["kind"] == "value_target_mixed"]
        assert (flag["run"], flag["stage"]) == ("s42", None)
        assert "discounted: B; undiscounted: A" in flag["detail"]
        assert "- **value_target_mixed** s42:" in (out / "report.md").read_text()
        with (out / "per_seed_stage.csv").open() as fh:
            assert [r["policy_value_target"] for r in csv.DictReader(fh)] == ["undiscounted", "discounted"]

    def test_runs_of_both_kinds_in_one_stage_are_flagged(self, tmp_path):
        old = rs.read_run(self._run(tmp_path, 42, (None, None)))
        new = rs.read_run(self._run(tmp_path, 1042, ("discounted", "discounted")))
        flags = [f for f in rs.build_summary([old, new])["flags"] if f["kind"] == "value_target_mixed"]
        assert [(f["run"], f["stage"]) for f in flags] == [(None, "A"), (None, "B")]
        assert "discounted: s1042; undiscounted: s42" in flags[0]["detail"]


class TestNonFiniteValues:
    def _diverged_run(self, root: Path) -> Path:
        """A run whose value head went non-finite: the trainer's json.dumps wrote NaN into policy_health."""
        rows = _rows(0, [(8, 1, 1), (9, 1, 0)])
        rows[-1]["policy_health"] = {
            "mean_norm_entropy": 0.4,
            "greedy_disagreement_rate": 0.1,
            "value_mae": float("nan"),
            "value_bias": float("-inf"),
        }
        path = write_run(root, "20260928_120000_nan_s42", [stage("A", rows, promoted=True, start=0, end=200)])
        assert "NaN" in (path / "A" / "eval_results.json").read_text()
        return path

    def test_a_nan_in_an_eval_row_is_reported_as_missing_and_flagged(self, summarize_seeds, tmp_path):
        run = self._diverged_run(tmp_path)
        out = tmp_path / "out"
        assert summarize_seeds.main([str(run), "--out-dir", str(out), "--quiet"]) == 0
        assert sorted(p.name for p in out.iterdir()) == sorted(
            ["report.md", "runs.csv", "per_seed_stage.csv", "per_stage.csv", "comparison.csv", "summary.json"]
        )

        def no_constant(name: str):
            raise AssertionError(f"summary.json holds {name}")

        summary = json.loads((out / "summary.json").read_text(), parse_constant=no_constant)
        a = summary["runs"][0]["stages"][0]
        assert a["policy_value_mae"] is None and a["policy_health"]["value_bias"] is None
        assert a["policy_norm_entropy"] == 0.4  # the finite ones are untouched
        assert set(a["nonfinite_values"]) == {
            "policy_health.value_mae",
            "policy_health.value_bias",
            "policy_value_mae",
            "policy_value_bias",
        }
        (flag,) = [f for f in summary["flags"] if f["kind"] == "nonfinite_value"]
        assert (flag["run"], flag["stage"]) == ("s42", "A") and "policy_health.value_mae" in flag["detail"]
        report = (out / "report.md").read_text()
        assert "| nan |" not in report and "| inf |" not in report and "- **nonfinite_value** s42 / A:" in report
        with (out / "per_seed_stage.csv").open() as fh:
            (row,) = list(csv.DictReader(fh))
        assert row["policy_value_mae"] == "" and row["policy_norm_entropy"] == "0.4"
        with (out / "per_stage.csv").open() as fh:
            stats = {r["metric"]: r for r in csv.DictReader(fh)}
        assert stats["policy_value_mae"]["n"] == "0" and "nan" not in stats["policy_value_mae"]["values"].lower()

    def test_json_safe_names_what_it_replaced(self):
        found: list[str] = []
        data = {"a": 1.5, "b": {"c": float("nan"), "d": [1, float("inf"), "x"]}, "e": True, "f": None}
        assert rs._json_safe(data, "", found) == {"a": 1.5, "b": {"c": None, "d": [1, None, "x"]}, "e": True, "f": None}
        assert found == ["b.c", "b.d[1]"]
        assert rs._pct(float("nan")) == "—" and rs._num_fmt(float("inf")) == "—" and rs._csv_value(float("nan")) == ""

    def test_a_non_finite_recorded_win_rate_is_recomputed_from_the_counts(self):
        row = {"wins": 3, "losses": 1, "draws": 2, "episodes": 6, "win_rate": float("nan"), "deterministic": False}
        assert rs.row_counts(row, stochastic=True)["win_rate"] == 0.5

    def test_a_summary_that_cannot_be_written_leaves_the_earlier_report_whole(self, tmp_path):
        """summary.json was written last: a failure there left a new report.md beside the old summary.json."""
        records = [rs.read_run(p) for p in _write_group(tmp_path / "g")]
        out = tmp_path / "out"
        rs.write_outputs(rs.build_summary(records, group_id="first"), out)
        before = {p.name: p.read_bytes() for p in out.iterdir()}
        broken = rs.build_summary(records, group_id="second")
        broken["runs"][0]["wall_clock_h"] = float("nan")  # past build_summary's own clean-up
        with pytest.raises(ValueError, match="not JSON compliant"):
            rs.write_outputs(broken, out)
        assert {p.name: p.read_bytes() for p in out.iterdir()} == before
        # A value build_summary did not get from a run (a baseline, a raw config) is cleaned and flagged too.
        records[0].config["ppo"]["gamma"] = float("nan")  # type: ignore[index]
        summary = rs.build_summary(records, allow_mixed=True)
        assert summary["group"]["config"]["ppo"]["gamma"] is None
        assert any(f["kind"] == "nonfinite_value" and "group.config.ppo.gamma" in f["detail"] for f in summary["flags"])
        rs.write_outputs(summary, out)


TRAIN_CSV = """stage,attempt,timesteps,train/approx_kl,train/value_loss,train/explained_variance,note
A,0,2048,0.010,1.5,0.40,warmup
A,0,4096,0.012,1.2,0.45,
A,0,,0.011,1.1,0.50,
A,0,1e4,0.013,0.9,0.50,
A,0,12288,nan,nan,nan,
A,1,14336,inf,nan,nan,
"""


def _same_rows(a: list[dict], b: list[dict]) -> bool:
    return [{k: repr(v) for k, v in r.items()} for r in a] == [{k: repr(v) for k, v in r.items()} for r in b]


class TestTrainMetrics:
    def test_one_reader_for_the_report_and_the_plots(self, tmp_path):
        from reinforcetactics.rl.viz import load_train_metrics_csv

        path = tmp_path / "train_metrics.csv"
        path.write_text(TRAIN_CSV)
        issues: list[artifacts.ReadIssue] = []
        rows = artifacts.read_train_metrics_csv(path, issues=issues)
        assert _same_rows(rows, load_train_metrics_csv(path))
        # The row without timesteps is dropped (and said so); "1e4" is the int 10000; NaN / inf are kept.
        assert [(r["timesteps"], r["attempt"], r["stage"]) for r in rows] == [
            (2048, 0, "A"),
            (4096, 0, "A"),
            (10000, 0, "A"),
            (12288, 0, "A"),
            (14336, 1, "A"),
        ]
        assert all(type(r["timesteps"]) is int for r in rows) and "note" not in rows[0]
        assert math.isnan(rows[3]["train/value_loss"]) and math.isinf(rows[4]["train/approx_kl"])
        # "warmup" is in a column the writer does not write: left out, and not an issue.
        assert issues == [artifacts.ReadIssue(str(path), 4, "bad_line", "1 row(s) without a timesteps value were dropped")]
        assert artifacts.read_train_metrics_csv(tmp_path / "none.csv") == [] == load_train_metrics_csv(tmp_path / "none.csv")

    def test_a_damaged_file_gives_the_rows_before_the_damage(self, tmp_path, caplog):
        from reinforcetactics.rl.viz import load_train_metrics_csv

        path = tmp_path / "train_metrics.csv"
        lines = TRAIN_CSV.splitlines()[:3] + ["A,0,6144," + "9" * (csv.field_size_limit() + 10) + ",1.0,0.5,"]
        path.write_text("\n".join(lines) + "\n")
        issues: list[artifacts.ReadIssue] = []
        rows = artifacts.read_train_metrics_csv(path, issues=issues)
        assert [r["timesteps"] for r in rows] == [2048, 4096]
        assert [i.kind for i in issues] == ["unreadable"] and "could not be read past its first 2 row(s)" in issues[0].message
        # Without an issues list (the plots) the same rows, and the problem is logged rather than raised.
        with caplog.at_level("WARNING", logger="reinforcetactics.experiments.artifacts"):
            assert _same_rows(load_train_metrics_csv(path), rows)
        assert "could not be read past its first 2 row(s)" in caplog.text

    def test_a_divergence_is_counted_and_shown(self, tmp_path):
        """The last finite values (value_loss 0.9, KL max 0.013) read like a healthy run whose last rollouts were NaN."""
        stages = [
            stage("A", _rows(0, [(9, 1, 0)] * 2), promoted=True, start=0, end=200),
            stage("B", [], promoted=None),
        ]
        run = write_run(tmp_path, "20260928_120000_div_s42", stages, status="interrupted")
        (run / "train_metrics.csv").write_text(TRAIN_CSV + "B,0,16384,nan,nan,nan,\n")
        # The manifest names B as the stage in progress, so B is reached (interrupted) and its rollout is its own.
        in_b = rs.build_summary([rs.read_run(run)])
        assert [(f["stage"], f["detail"]) for f in in_b["flags"] if f["kind"] == "train_diverged"] == [
            ("A", "2 rollout(s) with NaN/inf in train/* from step 12,288"),
            ("B", "1 rollout(s) with NaN/inf in train/* from step 16,384"),
        ]
        (run / "run_manifest.json").unlink()
        record = rs.read_run(run)
        assert record.notes == ["train_metrics.csv:4: 1 row(s) without a timesteps value were dropped"]
        summary = rs.build_summary([record])
        tm = summary["runs"][0]["stages"][0]["train_metrics"]
        assert (tm["n_rollouts"], tm["nonfinite_rollouts"], tm["first_nonfinite_timesteps"]) == (5, 2, 12288)
        # Statistics stay over the finite rollouts (strict JSON); the count says they are not the whole story.
        assert (tm["value_loss_last"], tm["approx_kl_max"], tm["explained_variance_last"]) == (0.9, 0.013, 0.5)
        whole = summary["runs"][0]["train_metrics_summary"]
        assert (whole["n_rollouts"], whole["nonfinite_rollouts"], whole["first_nonfinite_timesteps"]) == (6, 3, 12288)
        flags = [(f["stage"], f["detail"]) for f in summary["flags"] if f["kind"] == "train_diverged"]
        assert flags == [
            # Without the manifest nothing shows B was reached, so its diverged rollout is in the run's total only.
            (None, "3 rollout(s) with NaN/inf in train/* from step 12,288 (the whole run)"),
            ("A", "2 rollout(s) with NaN/inf in train/* from step 12,288"),
        ]
        report = rs.render_report(summary)
        assert "| NaN/inf rollouts |" in report and "| ⚠ 2 (from 12,288) |" in report
        assert "⚠ Training diverged" in report and "- **train_diverged** s42 / A: 2 rollout(s)" in report
        json.dumps(summary, allow_nan=False)
        rows, _, detail = rs.summarize_run_dirs([run])
        assert rows[0]["train_nonfinite_rollouts"] == 3 and detail[0]["train_metrics_summary"]["nonfinite_rollouts"] == 3

    def test_a_healthy_run_shows_no_divergence(self, tmp_path):
        run = write_run(tmp_path, "ok_s42", [stage("A", _rows(0, [(9, 1, 0)] * 2), promoted=True, start=0, end=200)])
        (run / "train_metrics.csv").write_text("\n".join(TRAIN_CSV.splitlines()[:3]) + "\n")
        summary = rs.build_summary([rs.read_run(run)])
        tm = summary["runs"][0]["stages"][0]["train_metrics"]
        assert (tm["n_rollouts"], tm["nonfinite_rollouts"], tm["first_nonfinite_timesteps"]) == (2, 0, None)
        report = rs.render_report(summary)
        assert not [f for f in summary["flags"] if f["kind"] == "train_diverged"]
        assert "Training diverged" not in report and "| 0.0110 | 0.45 | — | 0 |" in report


class TestCsvFiles:
    def test_step_counts_are_written_exactly(self, tmp_path):
        """describe() makes step counts floats; '%.6g' wrote 5,849,088 as 5.84909e+06 in per_stage.csv."""
        paths = [
            write_run(
                tmp_path, f"big_s{seed}", [stage("A", _rows(0, [(9, 1, 0)]), promoted=True, start=0, end=end)], seed=seed
            )
            for seed, end in ((42, 5_849_088), (1042, 6_012_928))
        ]
        legacy = _write_legacy(tmp_path / "b")
        summary = rs.build_summary([rs.read_run(p) for p in paths], baselines=[rs.baseline_side("v52a", str(legacy))])
        out = rs.write_outputs(summary, tmp_path / "out")
        with out["per_stage.csv"].open() as fh:
            steps = next(r for r in csv.DictReader(fh) if r["metric"] == "steps_to_promotion")
        assert (steps["min"], steps["max"], steps["median"], steps["mean"]) == ("5849088", "6012928", "5931008", "5931008")
        with out["per_seed_stage.csv"].open() as fh:
            assert [r["steps_to_promotion"] for r in csv.DictReader(fh)] == ["5849088", "6012928"]
        with out["comparison.csv"].open() as fh:
            comp = next(csv.DictReader(fh))
        assert (comp["group_steps_median"], comp["group_steps_min"], comp["baseline_steps"]) == ("5931008", "5849088", "300")
        assert rs._csv_value(5849088.0) == "5849088" and rs._csv_value(-2.0) == "-2"
        assert rs._csv_value(1 / 3) == "0.333333333333" and rs._csv_value(0.9) == "0.9"
        assert rs._csv_value(1.5e300) == "1.5e+300" and rs._csv_value(None) == "" and rs._csv_value(7) == 7


# ---------------------------------------------------------------------------
# The CLI and its files
# ---------------------------------------------------------------------------


class TestCli:
    def test_no_runs_is_exit_2(self, summarize_seeds, tmp_path):
        assert summarize_seeds.main(["--out-dir", str(tmp_path / "o")]) == 2
        assert summarize_seeds.main(["--glob", str(tmp_path / "nothing*"), "--out-dir", str(tmp_path / "o")]) == 2

    def test_unreadable_input_is_exit_1(self, summarize_seeds, tmp_path, capsys):
        assert summarize_seeds.main([str(tmp_path / "missing"), "--out-dir", str(tmp_path / "o")]) == 1
        run = _write_group(tmp_path)[0]
        assert summarize_seeds.main([str(run), "--compare", "x=" + str(tmp_path / "nope"), "--quiet"]) == 1
        assert summarize_seeds.main([str(run), "--compare", "no-equals", "--quiet"]) == 2
        # A torn group manifest or summary.json is named, not read as something else.
        torn = tmp_path / "seed_group.json"
        torn.write_text('{"group": "g", "ru')
        capsys.readouterr()
        assert summarize_seeds.main(["--group-manifest", str(torn), "--quiet"]) == 1
        assert f"cannot read {torn}: {torn}: is not valid JSON" in capsys.readouterr().err
        with pytest.raises(ValueError, match="is not valid JSON"):
            rs.load_summary(torn)
        with pytest.raises(FileNotFoundError):
            rs.load_summary(tmp_path / "none.json")
        assert not rs.is_summary_json(torn) and not rs.is_summary_json(tmp_path / "none.json")

    def test_a_damaged_record_is_named_and_the_report_still_written(self, summarize_seeds, tmp_path, capsys):
        """One torn file used to be either silent (JSON) or the end of the whole report (YAML, with no file named)."""
        runs = _write_group(tmp_path)
        (runs[0] / "resolved_config.yaml").write_text("curriculum:\n  stages: [\n   - name: A\n  bad: : :\n")
        (runs[1] / "run_status.json").write_text('{"status": "comp')
        out = tmp_path / "o"
        assert summarize_seeds.main([*map(str, runs), "--out-dir", str(out), "--quiet"]) == 0
        err = capsys.readouterr().err
        assert "note: s42: resolved_config.yaml:" in err and "is not valid YAML" in err
        assert "note: s1042: run_status.json: is not valid JSON" in err
        summary = json.loads((out / "summary.json").read_text())
        flagged = {f["run"]: f["detail"] for f in summary["flags"] if f["kind"] == "unreadable_artifact"}
        assert sorted(flagged) == ["s1042", "s42"] and flagged["s1042"].startswith("run_status.json: is not valid JSON")
        # The stages are still read (the manifest lists them), and every seed is in the tables.
        assert [(r["label"], r["status"], r["stages_cleared"]) for r in summary["runs"]] == [
            ("s42", "completed", 4),
            ("s1042", "interrupted", 3),
            ("s2042", "stalled", 2),
        ]
        assert "- **unreadable_artifact** s42:" in (out / "report.md").read_text()

    def test_group_manifest_input_and_files(self, summarize_seeds, tmp_path, monkeypatch, capsys):
        # report.md names its generation time to the second, and two reports
        # of this test are compared byte for byte: pin the clock the report
        # reads, or they differ whenever the runs straddle a second.
        monkeypatch.setenv("SOURCE_DATE_EPOCH", "1790000000")
        root = tmp_path / "root"
        _write_group(root)
        manifest = root / "_groups" / "20260928_120000_val" / "seed_group.json"
        manifest.parent.mkdir(parents=True)
        runs = {
            str(s): {"run_dir": f"20260928_120000_val_s{s}", "sessions": [], "last_state": "pending"}
            for s in (42, 1042, 2042, 3042)
        }
        manifest.write_text(
            json.dumps(
                {
                    "version": 1,
                    "group": "20260928_120000_val",
                    "seeds": [42, 1042, 2042, 3042],
                    "runs": runs,
                    "config": "configs/ppo/bootstrap.yaml",
                    "config_digest": "d" * 64,
                }
            )
        )
        monkeypatch.chdir(tmp_path)
        assert summarize_seeds.main(["--group-manifest", str(manifest), "--quiet"]) == 0
        captured = capsys.readouterr()
        assert "note: s3042 (20260928_120000_val_s3042) has no run records" in captured.err
        assert "note:" not in captured.out
        out = manifest.parent / "report"
        assert sorted(p.name for p in out.iterdir()) == sorted(
            ["report.md", "runs.csv", "per_seed_stage.csv", "per_stage.csv", "comparison.csv", "summary.json"]
        )
        summary = json.loads((out / "summary.json").read_text())
        assert summary["schema_version"] == 1
        assert set(summary) == {
            "schema_version",
            "generated_at",
            "inputs",
            "group",
            "definitions",
            "runs",
            "stages",
            "comparisons",
            "flags",
        }
        assert [r["seed"] for r in summary["runs"]] == [42, 1042, 2042]  # 3042 was never started
        assert summary["group"]["id"] == "20260928_120000_val" and summary["group"]["config_digest"] == "d" * 64
        # The seed without a run dir is named everywhere, not dropped: 3 of 4 is not a 3-seed replicate.
        missing = "s3042 (20260928_120000_val_s3042)"
        assert (summary["group"]["n_runs"], summary["group"]["n_expected"]) == (3, 4)
        assert summary["group"]["missing_runs"] == [missing]
        assert [(f["run"], f["stage"]) for f in summary["flags"] if f["kind"] == "missing_run"] == [(missing, None)]
        report = (out / "report.md").read_text()
        assert f"(20260928_120000_val_s2042) — 3 of 4 expected; missing: {missing} |" in report
        assert f"- **missing_run** {missing}:" in report
        with (out / "per_seed_stage.csv").open() as fh:
            assert len(list(csv.DictReader(fh))) == 12
        kinds = {f["kind"] for f in summary["flags"]}
        assert {"seed_sensitive", "skip_ahead", "resumed", "max_steps_truncate"} <= kinds
        # --require-all-seeds: the same report, and exit 1.
        strict = tmp_path / "strict"
        argv = ["--group-manifest", str(manifest), "--quiet", "--out-dir", str(strict), "--require-all-seeds"]
        assert summarize_seeds.main(argv) == 1
        assert "--require-all-seeds: 1 seed(s) have no run records" in capsys.readouterr().err
        assert (strict / "report.md").read_text() == report
        # A directory the launcher made (its log) that the trainer wrote nothing to is not a run either.
        (root / "20260928_120000_val_s3042" / "logs").mkdir(parents=True)
        assert summarize_seeds.main(argv) == 1
        assert json.loads((strict / "summary.json").read_text())["group"]["missing_runs"] == [
            "s3042 (20260928_120000_val_s3042: no run records)"
        ]
        # A summary.json from before these keys still loads as a baseline, and a complete group has no such line.
        for key in ("n_expected", "missing_runs"):
            summary["group"].pop(key)
        assert rs.side_from_summary("old", summary, "summary.json").agg["n_runs"] == 3
        full = rs.build_summary([rs.read_run(p) for p in sorted(root.glob("*_s*42")) if run_state.looks_like_run_dir(p)])
        assert (full["group"]["n_expected"], full["group"]["missing_runs"]) == (3, [])
        assert "expected" not in rs.render_report(full).split("## 1.")[0]

    def test_glob_takes_only_run_directories(self, summarize_seeds, tmp_path, capsys):
        """`<root>/*` also matches _groups and a report folder: neither becomes a phantom aborted seed."""
        root = tmp_path / "root"
        _write_group(root)
        (root / "_groups" / "20260928_120000_val").mkdir(parents=True)
        (root / "_groups" / "20260928_120000_val" / "seed_group.json").write_text("{}")
        (root / ".cache").mkdir()
        (root / "seed_report").mkdir()
        (root / "seed_report" / "report.md").write_text("# an earlier report\n")
        (root / "README.txt").write_text("not a directory\n")
        out = tmp_path / "out"
        assert summarize_seeds.main(["--glob", str(root / "*"), "--out-dir", str(out), "--quiet"]) == 0
        summary = json.loads((out / "summary.json").read_text())
        assert summary["group"]["n_runs"] == 3 and [r["label"] for r in summary["runs"]] == ["s42", "s1042", "s2042"]
        assert all(st["n_runs"] == 3 for st in summary["stages"])
        err = capsys.readouterr().err
        assert f"note: --glob match {root / 'seed_report'} is not a run directory; skipped" in err
        assert "_groups" not in err and ".cache" not in err  # bookkeeping names are skipped without a word
        # Named on the command line, such a directory is an error rather than an empty run.
        assert summarize_seeds.main([str(root / "seed_report"), "--out-dir", str(tmp_path / "o2"), "--quiet"]) == 1
        assert "not a run directory" in capsys.readouterr().err and not (tmp_path / "o2").exists()

    def test_what_counts_as_a_run_directory(self, tmp_path):
        new, legacy = _write_group(tmp_path / "g")[0], _write_legacy(tmp_path / "b")
        assert run_state.looks_like_run_dir(new) and run_state.looks_like_run_dir(legacy)
        only_yaml = tmp_path / "20260601_000000"  # an archive run that died before its first eval
        only_yaml.mkdir()
        (only_yaml / "v01.yaml").write_text("seed: 42\n")
        in_progress = tmp_path / "started"  # the first stage's rows, nothing else yet
        (in_progress / "A").mkdir(parents=True)
        (in_progress / "A" / "eval_results.jsonl").write_text("{}\n")
        assert run_state.looks_like_run_dir(only_yaml) and run_state.looks_like_run_dir(in_progress)
        logs_only = tmp_path / "launched"
        (logs_only / "logs").mkdir(parents=True)
        (logs_only / "logs" / "train.log").write_text("x")
        assert not run_state.looks_like_run_dir(logs_only)
        assert not run_state.looks_like_run_dir(tmp_path / "missing") and not run_state.looks_like_run_dir(
            new / "resolved_config.yaml"
        )

    def test_golden_report(self, summarize_seeds, tmp_path, monkeypatch):
        monkeypatch.setenv("SOURCE_DATE_EPOCH", "1790000000")
        paths = _write_group(tmp_path / "g")
        legacy = _write_legacy(tmp_path / "b")
        out = tmp_path / "out"
        argv = [*map(str, paths), "--compare", f"v52a={legacy}", "--out-dir", str(out), "--quiet"]
        assert summarize_seeds.main(argv) == 0
        report = (out / "report.md").read_text()
        if os.environ.get("UPDATE_GOLDEN"):
            GOLDEN.parent.mkdir(parents=True, exist_ok=True)
            GOLDEN.write_text(report)
        assert report == GOLDEN.read_text(), "report.md changed; rerun with UPDATE_GOLDEN=1 if intended"
        # Deterministic: a second run writes the same files.
        again = tmp_path / "again"
        assert summarize_seeds.main([*argv[:-3], "--out-dir", str(again), "--quiet"]) == 0
        for name in ("report.md", "per_stage.csv", "per_seed_stage.csv", "comparison.csv", "runs.csv"):
            assert (again / name).read_text() == (out / name).read_text()


def _rollback(stage: str, attempt: int, manifest_ts: int, checkpoint_ts: int, evals: int) -> dict:
    """A ``resume_rollbacks`` entry as ``bootstrap._RunManifest.record_rollback`` writes it."""
    return {
        "at": "2026-12-20T10:00:00+00:00",
        "stage": stage,
        "attempt": attempt,
        "manifest_timesteps": manifest_ts,
        "checkpoint_timesteps": checkpoint_ts,
        "evals_dropped": evals,
    }


class TestResumeRollbacks:
    """A resume that found run_manifest.json ahead of latest.zip rolled back to the checkpoint (review infra-23).

    The report showed such a run as an ordinary resumed one.
    """

    def _group(self, root: Path, rollbacks: list | None) -> list[Path]:
        runs = []
        for seed in (42, 1042):
            stages, status = _group_stages(seed)
            runs.append(
                write_run(
                    root,
                    f"20260928_120000_val_s{seed}",
                    stages,
                    seed=seed,
                    status=status,
                    resume_count=2 if seed == 1042 else 0,
                    resume_rollbacks=rollbacks if seed == 1042 else None,
                )
            )
        return runs

    def test_the_report_and_its_files_mark_the_seed_that_rolled_back(self, tmp_path, summarize_seeds):
        rollbacks = [_rollback("C", 0, 1200, 1000, 2), _rollback("D", 1, 1500, 1400, 1)]
        out = tmp_path / "out"
        paths = self._group(tmp_path / "g", rollbacks)
        assert summarize_seeds.main([*map(str, paths), "--out-dir", str(out), "--quiet"]) == 0
        summary = json.loads((out / "summary.json").read_text())
        plain, rolled = summary["runs"]
        assert (rolled["rollback_count"], rolled["rollback_steps_dropped"], rolled["rollback_evals_dropped"]) == (2, 300, 3)
        assert rolled["resume_rollbacks"][0] == {
            "at": "2026-12-20T10:00:00+00:00",
            "stage": "C",
            "attempt": 0,
            "manifest_timesteps": 1200,
            "checkpoint_timesteps": 1000,
            "steps_dropped": 200,
            "evals_dropped": 2,
        }
        assert (plain["rollback_count"], plain["rollback_steps_dropped"], plain["rollback_evals_dropped"]) == (0, 0, 0)
        assert plain["resume_rollbacks"] == [] and "resume_rollbacks" in summary["definitions"]
        with (out / "runs.csv").open(newline="") as fh:
            rows = {r["label"]: r for r in csv.DictReader(fh)}
        assert {k: rows["s1042"][k] for k in ("rollback_count", "rollback_steps_dropped", "rollback_evals_dropped")} == {
            "rollback_count": "2",
            "rollback_steps_dropped": "300",
            "rollback_evals_dropped": "3",
        }
        assert rows["s42"]["rollback_count"] == "0"
        report = (out / "report.md").read_text()
        (row_42,) = [line for line in report.splitlines() if line.startswith("| s42 |")][:1]
        (row_1042,) = [line for line in report.splitlines() if line.startswith("| s1042 |")][:1]
        assert "| 2 (2 rolled back) |" in row_1042 and "rolled back" not in row_42
        assert (
            "- **resume_rollback** s1042: 2 resume(s) found run_manifest.json ahead of latest.zip and rolled back to it, "
            "dropping 300 env step(s) and 3 eval row(s) recorded after it (trained and measured again) "
            "('C' attempt 0: step 1,200 -> 1,000, 2 eval(s); 'D' attempt 1: step 1,500 -> 1,400, 1 eval(s))"
        ) in report
        assert "- **resumed** s1042: 2 resume(s); not bit-reproducible" in report
        # The notebook tables carry it too.
        rows_nb, _, detail = rs.summarize_run_dirs(paths)
        assert [r["rollback_count"] for r in rows_nb] == [0, 2] and rows_nb[1]["rollback_steps_dropped"] == 300
        assert len(detail[1]["resume_rollbacks"]) == 2

    def test_a_run_without_rollbacks_reports_as_before(self, tmp_path):
        """A manifest written before the trainer recorded rollbacks has no key; nothing about the run changes."""
        (path,) = self._group(tmp_path, None)[1:]
        assert "resume_rollbacks" not in json.loads((path / "run_manifest.json").read_text())
        summary = rs.build_summary([rs.read_run(path)])
        (run,) = summary["runs"]
        assert (run["rollback_count"], run["rollback_steps_dropped"], run["resume_rollbacks"]) == (0, 0, [])
        assert {f["kind"] for f in summary["flags"]} >= {"resumed"} and "resume_rollback" not in {
            f["kind"] for f in summary["flags"]
        }
        assert "| s1042 | interrupted | 3/4 |" in rs.render_report(summary)
        assert "rolled back" not in rs.render_report(summary)

    @pytest.mark.parametrize(
        ("recorded", "count", "steps", "evals"),
        [
            ("not a list", 0, 0, 0),
            ({"stage": "C"}, 0, 0, 0),
            ([None], 1, None, None),
            (["torn"], 1, None, None),
            # A step count that is not a count, a step that went backwards, a bool for evals: unknown.
            (
                [{"stage": 5, "attempt": "x", "manifest_timesteps": "1200", "checkpoint_timesteps": 1, "evals_dropped": True}],
                1,
                None,
                None,
            ),
            ([{"manifest_timesteps": 1000, "checkpoint_timesteps": 1200, "evals_dropped": 1.5}], 1, None, None),
            # What is known is added up.
            ([_rollback("C", 0, 1200, 1000, 2), {"stage": "C"}], 2, 200, 2),
        ],
    )
    def test_an_odd_record_is_read_leniently(self, tmp_path, recorded, count, steps, evals):
        (path,) = self._group(tmp_path, recorded)[1:]
        summary = rs.build_summary([rs.read_run(path)])
        (run,) = summary["runs"]
        assert (run["rollback_count"], run["rollback_steps_dropped"], run["rollback_evals_dropped"]) == (count, steps, evals)
        report = rs.render_report(summary)
        assert ("- **resume_rollback** s1042:" in report) is bool(count)
        assert ("(1 rolled back)" in report or "(2 rolled back)" in report) is bool(count)
        json.dumps(summary, allow_nan=False)

    def test_a_torn_manifest_is_named_and_counts_no_rollback(self, tmp_path):
        (path,) = self._group(tmp_path, [_rollback("C", 0, 1200, 1000, 2)])[1:]
        (path / "run_manifest.json").write_text('{"resume_rollbacks": [{"stage": "C", "manifest_ti')
        summary = rs.build_summary([rs.read_run(path)])
        (run,) = summary["runs"]
        assert run["rollback_count"] == 0
        assert "unreadable_artifact" in {f["kind"] for f in summary["flags"]}

    def test_it_reads_what_the_trainer_writes(self, tmp_path):
        """The manifest entry comes from bootstrap's own writer, not a copy of its layout."""
        from reinforcetactics.rl import bootstrap
        from reinforcetactics.rl.config import CurriculumStage, TrainingConfig

        (path,) = self._group(tmp_path, None)[1:]
        cfg = TrainingConfig()
        cfg.curriculum.stages = [CurriculumStage(name=n, map_file=MAP) for n in "ABCD"]
        previous = json.loads((path / "run_manifest.json").read_text())
        manifest = bootstrap._RunManifest(path, cfg, bootstrap._MetadataFailures(), previous, resumed=True)
        rollback = {"stage": "D", "attempt": 0, "manifest_timesteps": 1500, "checkpoint_timesteps": 1400, "evals_dropped": 1}
        manifest.record_rollback(rollback, {"stage": "D", "attempt": 0, "latest_timesteps": 1400})
        (run,) = rs.build_summary([rs.read_run(path)])["runs"]
        assert (run["rollback_count"], run["rollback_steps_dropped"], run["rollback_evals_dropped"]) == (1, 100, 1)
        entry = run["resume_rollbacks"][0]
        assert {k: entry[k] for k in rollback} == rollback and isinstance(entry["at"], str)


def test_experiments_package_does_not_import_torch():
    code = (
        "import sys; import reinforcetactics.experiments.run_summary, reinforcetactics.experiments.seed_runs; "
        "print('torch' in sys.modules, 'stable_baselines3' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
    )
    assert out.stdout.strip() == "False False"
