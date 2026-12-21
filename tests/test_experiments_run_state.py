"""The one run / stage classifier (reinforcetactics/experiments/run_state.py) and every reader that goes through it.

The launcher (``seed_runs``), the seed report (``run_summary.read_run_dir``),
the notebook tables (``summarize_run_dirs``) and the status table
(``run_progress``) used to classify a run directory and its stages with
their own rules. Each case below is one the review reproduced as a
disagreement; it now has one answer, and each reader is checked against it.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml

from reinforcetactics.experiments import run_state
from reinforcetactics.experiments import run_summary as rs
from reinforcetactics.experiments import seed_runs as sr
from reinforcetactics.experiments.artifacts import ReadIssue
from reinforcetactics.experiments.run_state import RunEvidence
from tests.helpers.run_dirs import LEGACY_CSV_COLUMNS, eval_row, make_config, stage, write_run


def _rows(start: int, results, **kwargs) -> list[dict]:
    return [eval_row(start + 100 * (i + 1), *wdl, **kwargs) for i, wdl in enumerate(results)]


def _two_stage_run(root: Path, name: str, status: str = "completed") -> Path:
    a = stage("A", _rows(0, [(5, 4, 1), (9, 1, 0), (9, 1, 0)]), promoted=True, start=0, end=300)
    b = stage("B", _rows(300, [(9, 1, 0), (9, 1, 0)]), promoted=True, start=300, end=500)
    return write_run(root, name, [a, b], status=status)


def _legacy_csv_only(root: Path, name: str, stages: dict[str, list[tuple[int, int, int]]]) -> Path:
    """An archive run known from its source YAML and bootstrap_results.csv alone (no stage records, no manifest)."""
    run = root / name
    run.mkdir(parents=True)
    listed = [stage(stage_name, [], promoted=None) for stage_name in stages]
    (run / "v1.yaml").write_text(yaml.safe_dump(make_config(listed, legacy=True)))
    with (run / "bootstrap_results.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(LEGACY_CSV_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        start = 0
        for stage_name, results in stages.items():
            for row in _rows(start, results, mode="legacy"):
                writer.writerow({**row, "stage": stage_name, "map_file": "maps/1v1/beginner.csv", "opponent": "random"})
            start += 100 * len(results)
    return run


# ---------------------------------------------------------------------------
# Run state
# ---------------------------------------------------------------------------


def _completed_without_final_model(root: Path) -> Path:
    run = _two_stage_run(root, "20260101_000001_t_s1")
    (run / "final_model.zip").unlink()
    return run


def _only_resolved_config(root: Path) -> Path:
    run = root / "20260101_000002_t_s2"
    run.mkdir()
    (run / "resolved_config.yaml").write_text(yaml.safe_dump(make_config([stage("A", [], promoted=None)])))
    return run


def _only_manifest(root: Path) -> Path:
    run = root / "20260101_000003_t_s3"
    run.mkdir()
    manifest = {"version": 1, "stages": ["A"], "completed": [], "current": {"stage": "A"}}
    (run / "run_manifest.json").write_text(json.dumps(manifest))
    return run


def _unknown_status(root: Path) -> Path:
    run = _two_stage_run(root, "20260101_000004_t_s4")
    (run / "run_status.json").write_text(json.dumps({"status": "failed_oom"}))
    return run


def _torn_status(root: Path) -> Path:
    run = _two_stage_run(root, "20260101_000005_t_s5")
    (run / "run_status.json").write_text('{"status": "completed_curr')
    return run


def _empty_dir(root: Path) -> Path:
    run = root / "20260101_000006_t_s6"
    run.mkdir()
    return run


def _status_is_a_list(root: Path) -> Path:
    run = _two_stage_run(root, "20260101_000007_t_s7")
    (run / "run_status.json").write_text("[]")
    return run


def _completed(root: Path) -> Path:
    return _two_stage_run(root, "20260101_000008_t_s8")


def _stalled(root: Path) -> Path:
    a = stage("A", _rows(0, [(9, 1, 0), (9, 1, 0)]), promoted=True, start=0, end=200)
    b = stage("B", _rows(200, [(2, 8, 0), (3, 7, 0)]), promoted=False, start=200, end=400)
    return write_run(root, "20260101_000009_t_s9", [a, b], status="stalled")


def _legacy_archive(root: Path) -> Path:
    return _legacy_csv_only(root, "20260601_000010", {"A": [(9, 1, 0), (9, 1, 0)]})


# (case, launcher kind, report status, notebook termination, a fragment of each problem), with the four old answers
# (seed_runs.classify_run / run_summary status / notebook termination / train_bootstrap) where they disagreed.
RUN_CASES = [
    # was: interrupted / completed / completed / resume
    (_completed_without_final_model, "interrupted", "completed", "completed", ["final_model.zip is not here"]),
    # was: interrupted / aborted / aborted / resume
    (_only_resolved_config, "interrupted", "interrupted", "aborted", []),
    # was: pending / interrupted / aborted / fresh-or-refuse
    (_only_manifest, "pending", "interrupted", "aborted", []),
    # was: interrupted / failed_oom / failed_oom / resume
    (_unknown_status, "interrupted", "failed_oom", "failed_oom", ["a status this code does not know: 'failed_oom'"]),
    # was: interrupted / interrupted / aborted / resume, with no note anywhere
    (_torn_status, "interrupted", "interrupted", "aborted", ["run_status.json is not valid JSON"]),
    # was: pending / aborted / aborted
    (_empty_dir, "pending", "pending", "aborted", []),
    # was: interrupted / interrupted / aborted, with no note anywhere
    (_status_is_a_list, "interrupted", "interrupted", "aborted", ["run_status.json holds a list, not a dict"]),
    (_completed, "completed", "completed", "completed", []),
    (_stalled, "stalled", "stalled", "stalled", []),
    (_legacy_archive, "pending", "aborted", "aborted", []),
]


class TestRunState:
    @pytest.mark.parametrize(
        ("make", "kind", "report", "termination", "problems"), RUN_CASES, ids=lambda v: getattr(v, "__name__", None)
    )
    def test_one_answer_for_every_reader(self, tmp_path, make, kind, report, termination, problems):
        run = make(tmp_path)
        state = run_state.classify_run(run)
        assert (state.kind, state.report_status, run_state.notebook_termination(state)) == (kind, report, termination)
        assert len(state.problems) == len(problems) and all(p in got for p, got in zip(problems, state.problems, strict=True))
        assert state.reason
        # The launcher: a seed with no session record is in its run dir's state.
        assert sr.seed_state(run, None) == kind
        assert sr.state_after_exit(run, 143) == (kind if kind in sr.DONE_STATES else "interrupted")
        # The report, the status table and the notebook tables read the same record.
        record = rs.read_run_dir(run)
        assert record.status == report and record.state == state
        assert all(problem in record.notes for problem in state.problems)
        assert rs.run_progress(run)["state"] == kind
        assert rs.run_progress(run)["problems"] == list(state.problems)
        (summary_row,), _, _ = rs.summarize_run_dirs([run])
        assert summary_row["termination"] == termination
        assert all(problem in (summary_row["notes"] or "") for problem in state.problems)

    def test_a_missing_directory_is_pending(self, tmp_path):
        state = run_state.classify_run(tmp_path / "missing")
        assert (state.kind, state.report_status, state.problems) == ("pending", "pending", ())
        assert not state.evidence.any and not run_state.looks_like_run_dir(tmp_path / "missing")

    def test_the_launcher_states_step_by_step(self, tmp_path):
        """The states ``--resume-if-exists`` acts on, as the run directory fills up."""
        run = tmp_path / "run"
        (run / "logs").mkdir(parents=True)
        (run / "logs" / "train.log").write_text("x")
        assert run_state.classify_run(run).kind == sr.PENDING
        (run / "resolved_config.yaml").write_text("seed: 1\n")
        assert run_state.classify_run(run).kind == sr.INTERRUPTED
        (run / "run_status.json").write_text(json.dumps({"status": "completed_curriculum"}))
        assert run_state.classify_run(run).kind == sr.INTERRUPTED  # no final_model.zip yet: --resume-if-exists rebuilds it
        (run / "final_model.zip").write_text("x")
        assert run_state.classify_run(run).kind == sr.COMPLETED
        (run / "run_status.json").write_text(json.dumps({"status": "curriculum_stalled"}))
        assert run_state.classify_run(run).kind == sr.STALLED
        (run / "run_status.json").write_text("{torn")
        assert run_state.classify_run(run).kind == sr.INTERRUPTED

    def test_an_unreadable_status_file_is_an_issue_and_a_flag(self, tmp_path):
        """A torn run_status.json left no trace: status 'interrupted', notes [] and no flag."""
        run = _torn_status(tmp_path)
        issues: list[ReadIssue] = []
        state = run_state.classify_run(run, issues=issues)
        assert [(i.path, i.kind) for i in issues] == [(str(run / "run_status.json"), "malformed")]
        assert state.evidence.status is None and state.evidence.status_problem and state.evidence.has_status_file
        record = rs.read_run_dir(run)
        assert [n for n in record.notes if "run_status.json" in n] == list(state.problems)
        summary = rs.build_summary([record])
        (flag,) = [f for f in summary["flags"] if f["kind"] == "unreadable_artifact"]
        assert (flag["run"], flag["stage"]) == ("s42", None) and flag["detail"].startswith(
            "run_status.json: is not valid JSON"
        )
        assert "- **unreadable_artifact** s42:" in rs.render_report(summary)

    def test_classify_is_pure_on_the_evidence(self):
        def evidence(status=None, problem=None, final=False, config=False, manifest=False, output=False) -> RunEvidence:
            return RunEvidence(status, problem, final, config, manifest, output)

        done = {"status": "completed_curriculum"}
        assert run_state.classify(evidence(done, final=True)).kind == "completed"
        # A bucket listing has no resolved config to see: an unfinished run there is not a finished one.
        assert run_state.classify(evidence(done)).kind == "pending"
        assert run_state.classify(evidence({"status": "curriculum_stalled"})).kind == "stalled"
        assert run_state.classify(evidence(config=True)).report_status == "interrupted"
        assert run_state.classify(evidence(output=True)).report_status == "aborted"
        # A torn status and nothing else is still a run that left a record.
        torn = run_state.classify(evidence(problem="is not valid JSON"))
        assert (torn.kind, torn.report_status, torn.problems) == ("pending", "aborted", ("run_status.json is not valid JSON",))
        assert run_state.classify(evidence({})).report_status == "pending"

    def test_the_notebook_vocabulary_is_an_output_mapping(self):
        assert [run_state.notebook_termination(s) for s in ("completed", "stalled", "interrupted", "pending", "aborted")] == [
            "completed",
            "stalled",
            "aborted",
            "aborted",
            "aborted",
        ]
        assert run_state.notebook_termination("failed_oom") == "failed_oom"
        for kind in ("cleared", "stalled", "interrupted", "not_reached", "unknown"):
            legacy = run_state.notebook_stage_outcome(kind)
            assert legacy == ("not_started" if kind == "not_reached" else kind)
            assert run_state.from_notebook_stage_outcome(legacy) == kind


# ---------------------------------------------------------------------------
# Stage names
# ---------------------------------------------------------------------------


class TestStageNames:
    def test_config_then_manifest_then_fallback(self, tmp_path):
        run = tmp_path / "run"
        run.mkdir()
        assert run_state.stage_names(run) == [] == run_state.stage_names(tmp_path / "missing")
        assert run_state.stage_names(run, fallback=["x", "y"]) == ["x", "y"]
        (run / "run_manifest.json").write_text(json.dumps({"stages": ["m1", "m2"]}))
        assert run_state.stage_names(run, fallback=["x", "y"]) == ["m1", "m2"]
        (run / "v1.yaml").write_text("curriculum:\n  stages:\n    - name: s1\n    - name: s2\n")
        assert run_state.stage_names(run) == ["s1", "s2"]
        (run / "resolved_config.yaml").write_text("curriculum:\n  stages:\n    - name: r1\n    - {}\n    - name: r2\n")
        assert run_state.stage_names(run) == ["r1", "r2"]
        # What the caller has already read is used as given (None: it read the file and there was nothing).
        assert run_state.stage_names(run, config=None) == ["m1", "m2"]
        assert run_state.stage_names(run, config=None, manifest=None, fallback=["x"]) == ["x"]
        assert run_state.stage_names(run, config={"curriculum": {"stages": [{"name": "given"}]}}) == ["given"]

    def test_stage_folders_the_config_does_not_list_go_last(self, tmp_path):
        run = tmp_path / "run"
        for name in ("zz_extra", "aa_extra", "r1", "logs"):
            (run / name).mkdir(parents=True)
        for name in ("zz_extra", "aa_extra", "r1"):
            (run / name / "config.json").write_text("{}")
        (run / "resolved_config.yaml").write_text("curriculum:\n  stages:\n    - name: r1\n    - name: r2\n")
        assert run_state.stage_names(run) == ["r1", "r2", "aa_extra", "zz_extra"]

    def test_an_unparseable_config_falls_back_and_is_named(self, tmp_path, caplog):
        """seed_runs.stage_names_of swallowed the file; read_run_dir raised a ParserError that named no file."""
        run = tmp_path / "run"
        run.mkdir()
        (run / "resolved_config.yaml").write_text("curriculum:\n  stages: [\n   - name: A\n  bad: : :\n")
        (run / "run_manifest.json").write_text(json.dumps({"stages": ["m1"]}))
        issues: list[ReadIssue] = []
        assert run_state.stage_names(run, issues=issues) == ["m1"]
        assert [(i.path, i.kind) for i in issues] == [(str(run / "resolved_config.yaml"), "malformed")]
        with caplog.at_level("WARNING", logger="reinforcetactics.experiments.artifacts"):
            assert run_state.stage_names(run) == ["m1"]
        assert "resolved_config.yaml" in caplog.text


# ---------------------------------------------------------------------------
# Stage outcome
# ---------------------------------------------------------------------------


def _outcome(**overrides) -> tuple[str, str]:
    evidence = {
        "promoted": None,
        "has_rows": True,
        "has_progress": False,
        "later_reached": False,
        "run_status": "interrupted",
        "is_stalled_stage": False,
    }
    return run_state.stage_outcome(**{**evidence, **overrides})


class TestStageOutcome:
    def test_the_rule_order(self):
        # 1. The stage's own record wins over everything.
        assert _outcome(promoted=True, hint="stalled", is_stalled_stage=True) == ("cleared", "stage_record")
        assert _outcome(promoted=False, later_reached=True, run_status="completed") == ("stalled", "stage_record")
        # 2. A results table that states the outcome.
        assert _outcome(hint="interrupted", is_stalled_stage=True, later_reached=True) == ("interrupted", "csv_hint")
        # 3. run_status.json names the stalled stage, rows or not.
        assert _outcome(is_stalled_stage=True, has_rows=False, run_status="stalled") == ("stalled", "run_status")
        # 4. Nothing shows the stage was reached.
        assert _outcome(has_rows=False, later_reached=True, run_status="completed") == ("not_reached", "no_evidence")
        # 5. The curriculum only advances past a promoted stage.
        assert _outcome(later_reached=True, legacy_tail="stalled") == ("cleared", "later_stage_reached")
        assert _outcome(run_status="completed") == ("cleared", "later_stage_reached")
        assert _outcome(has_rows=False, has_progress=True, later_reached=True) == ("cleared", "later_stage_reached")
        # 6. The legacy tail rule, when the caller passes it.
        assert _outcome(legacy_tail="stalled", run_status="aborted") == ("stalled", "legacy_tail_rule")
        assert _outcome(legacy_tail="cleared", run_status="aborted") == ("cleared", "legacy_tail_rule")
        # 7. The run stopped in this stage.
        assert _outcome() == ("interrupted", "run_interrupted")
        assert _outcome(run_status="aborted") == ("interrupted", "run_interrupted")
        assert _outcome(has_rows=False, has_progress=True) == ("interrupted", "run_interrupted")
        # 8. Nothing decides.
        assert _outcome(run_status="unknown") == ("unknown", "undetermined")
        assert _outcome(run_status="stalled") == ("unknown", "undetermined")

    def test_legacy_tail_outcome(self):
        rows = [{"win_rate": w} for w in (0.5, 0.6, 0.9)]
        assert run_state.legacy_tail_outcome(rows, 0.7, 1) == "cleared"
        assert run_state.legacy_tail_outcome(rows, 0.7, 2) == "stalled"  # 0.6 is in the window
        assert run_state.legacy_tail_outcome(rows, 0.5, "3") == "cleared"
        assert run_state.legacy_tail_outcome(rows[:1], 0.4, 2) == "stalled"  # fewer evals than the patience
        assert run_state.legacy_tail_outcome(rows, None, 2) == "unknown"
        assert run_state.legacy_tail_outcome(rows, "high", 2) == "unknown"
        assert run_state.legacy_tail_outcome([{"win_rate": None}], 0.0, 1) == "stalled"
        assert run_state.legacy_tail_outcome([{"win_rate": True}], 0.0, 1) == "stalled"
        assert run_state.legacy_tail_outcome([], 0.7, 2) is None

    def _outcomes(self, run: Path) -> tuple[list[str], list[str], list[str]]:
        """(report outcomes, notebook outcomes mapped back, the rules) of one run directory."""
        metrics = rs.run_metrics(rs.read_run_dir(run))
        _, per_stage, _ = rs.summarize_run_dirs([run])
        report = [s["outcome"] for s in metrics["stages"]]
        notebook = [run_state.from_notebook_stage_outcome(s["outcome"]) for s in per_stage]
        assert [s["outcome_source"] for s in per_stage] == [s["outcome_source"] for s in metrics["stages"]]
        # steps_to_promotion is the cleared stages' only, in both tables.
        assert [s["steps_to_promotion"] is not None for s in per_stage] == [s["outcome"] == "cleared" for s in per_stage]
        assert [s.get("steps_to_promotion") for s in metrics["stages"]] == [s["steps_to_promotion"] for s in per_stage]
        return report, notebook, [s["outcome_source"] for s in metrics["stages"]]

    def test_a_legacy_csv_only_run_reads_the_same_in_the_report_and_the_notebook_tables(self, tmp_path):
        """Was: report [cleared, interrupted, not_reached], notebook [stalled, stalled, not_started] with
        steps_to_promotion 200 on the first 'stalled' row."""
        run = _legacy_csv_only(
            tmp_path, "20260601_000001", {"A": [(5, 4, 1), (6, 3, 1), (9, 1, 0)], "B": [(6, 4, 0), (9, 1, 0)], "C": []}
        )
        report, notebook, rules = self._outcomes(run)
        assert report == notebook == ["cleared", "stalled", "not_reached"]
        assert rules == ["later_stage_reached", "legacy_tail_rule", "no_evidence"]
        _, per_stage, _ = rs.summarize_run_dirs([run])
        assert [s["outcome"] for s in per_stage] == ["cleared", "stalled", "not_started"]  # the CSV's own vocabulary
        (summary_row,), _, _ = rs.summarize_run_dirs([run])
        assert (summary_row["stages_cleared"], summary_row["stages_stalled"], summary_row["final_stage_outcome"]) == (
            1,
            1,
            "stalled",
        )

    def test_a_compare_baseline_counts_the_same_cleared_stages_by_either_route(self, tmp_path):
        """Was: [('A', 1), ('B', 0), ('C', 0)] from the run dir, [('A', 0), ...] from the notebook's runs_per_stage.csv."""
        run = _legacy_csv_only(
            tmp_path, "20260601_000002", {"A": [(5, 4, 1), (6, 3, 1), (9, 1, 0)], "B": [(6, 4, 0), (9, 1, 0)], "C": []}
        )
        _, per_stage, _ = rs.summarize_run_dirs([run])
        table = tmp_path / "runs_per_stage.csv"
        with table.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(per_stage[0]))
            writer.writeheader()
            writer.writerows(per_stage)
        cleared = {}
        for route, spec in (("run dir", str(run)), ("runs_per_stage.csv", f"{table}:{run.name}")):
            side = rs.baseline_side("base", spec)
            cleared[route] = [(s["stage"], s["n_cleared"], next(iter(s["outcomes"].values()))) for s in side.agg["stages"]]
        assert (
            cleared["run dir"]
            == cleared["runs_per_stage.csv"]
            == [("A", 1, "cleared"), ("B", 0, "stalled"), ("C", 0, "not_reached")]
        )

    def test_a_stage_record_lost_from_a_completed_run(self, tmp_path):
        """Was: report [cleared, cleared], notebook [stalled, cleared], and the status table '0/2 cleared' of a completed run."""
        run = _two_stage_run(tmp_path, "20260928_000002_t_s2")
        (run / "A" / "config.json").unlink()
        (run / "run_manifest.json").unlink()
        report, notebook, rules = self._outcomes(run)
        assert report == notebook == ["cleared", "cleared"]
        assert rules == ["later_stage_reached", "stage_record"]
        progress = rs.run_progress(run)
        assert (progress["state"], progress["stages_cleared"], progress["n_stages"], progress["stage"]) == (
            "completed",
            2,
            2,
            None,
        )

    def test_the_manifest_answers_for_a_stage_without_its_record(self, tmp_path):
        """Only the notebook tables read the manifest's completed entries; the report said 'unknown' for a stalled one."""
        a = stage("A", _rows(0, [(9, 1, 0), (9, 1, 0)]), promoted=True, start=0, end=200)
        b = stage("B", _rows(200, [(2, 8, 0), (3, 7, 0)]), promoted=False, start=200, end=400)
        run = write_run(tmp_path, "20260928_000003_t_s3", [a, b], status="stalled")
        (run / "B" / "config.json").unlink()
        (run / "run_status.json").write_text(json.dumps({"status": "curriculum_stalled"}))  # does not name the stage
        report, notebook, rules = self._outcomes(run)
        assert report == notebook == ["cleared", "stalled"] and rules == ["stage_record", "stage_record"]

    def test_a_stalled_stage_that_lost_its_eval_rows_is_still_the_stalled_stage(self, tmp_path):
        """Was: [cleared, not_reached] for a run whose run_status.json says it stalled in B."""
        a = stage("A", _rows(0, [(9, 1, 0), (9, 1, 0)]), promoted=True, start=0, end=200)
        b = stage("B", _rows(200, [(2, 8, 0), (3, 7, 0)]), promoted=False, start=200, end=400)
        run = write_run(tmp_path, "20260928_000004_t_s4", [a, b], status="stalled")
        for name in ("config.json", "eval_results.json", "eval_results.jsonl"):
            (run / "B" / name).unlink()
        (run / "run_manifest.json").unlink()
        (run / "bootstrap_results.csv").unlink()
        report, notebook, rules = self._outcomes(run)
        assert report == notebook == ["cleared", "stalled"] and rules == ["stage_record", "run_status"]
        metrics = rs.run_metrics(rs.read_run_dir(run))
        assert (metrics["stages_reached"], metrics["stalled_stage"], metrics["stages"][1]["n_evals"]) == (2, "B", 0)

    def test_a_stage_in_progress_before_its_first_eval_is_interrupted(self, tmp_path):
        """Was: 'not_reached' in the report and 'interrupted' in the notebook tables."""
        a = stage("A", _rows(0, [(9, 1, 0), (9, 1, 0)]), promoted=True, start=0, end=200)
        run = write_run(
            tmp_path,
            "20260928_000005_t_s5",
            [a, stage("B", [], promoted=None), stage("C", [], promoted=None)],
            status="interrupted",
        )
        report, notebook, rules = self._outcomes(run)
        assert report == notebook == ["cleared", "interrupted", "not_reached"]
        assert rules == ["stage_record", "run_interrupted", "no_evidence"]
        # The same without the manifest's pointer, from trace folders alone.
        (run / "run_manifest.json").unlink()
        assert self._outcomes(run)[0] == ["cleared", "not_reached", "not_reached"]
        (run / "B" / "traces" / "eval_000000300").mkdir(parents=True)
        assert self._outcomes(run)[0] == ["cleared", "interrupted", "not_reached"]

    def test_a_journal_stage_of_an_archive_run_is_interrupted_not_judged_by_its_tail(self, tmp_path):
        """A journal's stage was still running when the run stopped: its last evals passing does not make it cleared."""
        stages = [
            stage("A", _rows(0, [(9, 1, 0), (9, 1, 0)], mode="legacy"), promoted=True),
            stage("B", _rows(200, [(9, 1, 0), (9, 1, 0)], mode="legacy"), promoted=None),
        ]
        run = write_run(tmp_path, "20260601_000006", stages, legacy=True)
        report, notebook, rules = self._outcomes(run)
        assert report == notebook == ["cleared", "interrupted"] and rules == ["stage_record", "run_interrupted"]


# ---------------------------------------------------------------------------
# Unreadable records: named, never silent, and never the end of a report
# ---------------------------------------------------------------------------


class TestUnreadableRecords:
    def _interrupted_in_b(self, root: Path) -> Path:
        a = stage("A", _rows(0, [(9, 1, 0), (9, 1, 0)]), promoted=True, start=0, end=200)
        b = stage("B", _rows(200, [(2, 8, 0), (9, 1, 0), (3, 7, 0), (9, 1, 0)]), promoted=None)
        return write_run(root, "20260928_000001_x_s42", [a, b], status="interrupted")

    def test_a_torn_row_in_the_middle_of_a_journal_is_a_note_and_a_flag(self, tmp_path):
        """Was: n_evals 4 -> 3 and the window win rate 0.6 -> 0.9, with notes == [] and no flag."""
        run = self._interrupted_in_b(tmp_path)
        intact = rs.run_metrics(rs.read_run_dir(run))["stages"][1]
        assert (intact["n_evals"], intact["window_stoch_win_rate"]) == (4, pytest.approx(0.6))
        journal = run / "B" / "eval_results.jsonl"
        lines = journal.read_text().splitlines()
        lines[2] = lines[2][: len(lines[2]) // 2]
        journal.write_text("\n".join(lines) + "\n")
        record = rs.read_run_dir(run)
        damaged = rs.run_metrics(record)["stages"][1]
        assert (damaged["n_evals"], damaged["window_stoch_win_rate"]) == (3, pytest.approx(0.9))
        (note,) = record.notes
        assert note.startswith("B/eval_results.jsonl:3: not valid JSON")
        summary = rs.build_summary([record])
        (flag,) = [f for f in summary["flags"] if f["kind"] == "unreadable_artifact"]
        assert flag["run"] == "s42" and flag["detail"] == note
        assert summary["runs"][0]["unreadable_artifacts"] == [note]

    def test_a_torn_last_line_is_a_note_only(self, tmp_path):
        run = self._interrupted_in_b(tmp_path)
        with (run / "B" / "eval_results.jsonl").open("a") as fh:
            fh.write('{"timesteps":')
        record = rs.read_run_dir(run)
        assert record.notes == ["B/eval_results.jsonl:5: last line is cut short; left out"]
        assert [i.kind for i in record.issues] == ["torn_tail"]
        summary = rs.build_summary([record])
        assert summary["runs"][0]["unreadable_artifacts"] == []
        assert not [f for f in summary["flags"] if f["kind"] == "unreadable_artifact"]
        assert summary["runs"][0]["stages"][1]["n_evals"] == 4

    def test_torn_stage_files_fall_back_and_are_named(self, tmp_path):
        run = _two_stage_run(tmp_path, "20260928_000002_x_s42")
        (run / "A" / "config.json").write_text("{")
        (run / "A" / "eval_results.json").write_text('[{"timesteps": 100}, 7]')
        (run / "run_manifest.json").write_text("{")
        (run / "bootstrap_results.csv").write_bytes(b"stage,timesteps\nA,\xff\xfe\n")
        record = rs.read_run_dir(run)
        assert sorted(n.split(":")[0] for n in record.notes) == [
            "A/config.json",
            "A/eval_results.json",
            "bootstrap_results.csv",
            "run_manifest.json",
        ]
        assert record.status == "completed" and [s.rows_source for s in record.stages] == ["eval_results.json"] * 2
        assert len(record.stages[0].rows) == 1  # the row that is not an object is left out, and said so

    def test_one_unparseable_config_does_not_end_the_archive_analysis(self, tmp_path):
        """Was: ParserError 'while parsing a flow node' from summarize_run_dirs, naming neither run nor file."""
        good = _two_stage_run(tmp_path, "20260928_000003_x_s1")
        bad = _two_stage_run(tmp_path, "20260928_000004_x_s2")
        (bad / "resolved_config.yaml").write_text("curriculum:\n  stages: [\n   - name: A\n  bad: : :\n")
        record = rs.read_run_dir(bad)
        assert record.status == "completed" and record.config_source is None  # 'bootstrap.yaml' there is a comment only
        assert any(n.startswith("resolved_config.yaml:") and "is not valid YAML" in n for n in record.notes)
        rows, per_stage, _ = rs.summarize_run_dirs([good, bad])
        assert [r["error"] for r in rows] == [None, f"unreadable_config: {bad / 'resolved_config.yaml'}"]
        assert [r["termination"] for r in rows] == ["completed", "completed"]
        # The stages are still found (the manifest lists them) and classified from their own records.
        assert [(s["run_id"], s["stage_name"], s["outcome"]) for s in per_stage if s["run_id"] == bad.name] == [
            (bad.name, "A", "cleared"),
            (bad.name, "B", "cleared"),
        ]
        summary = rs.build_summary([rs.read_run_dir(good), record], allow_mixed=True)
        assert [f["run"] for f in summary["flags"] if f["kind"] == "unreadable_artifact"] == [f"s42@{bad.name}"]


# ---------------------------------------------------------------------------
# run_seeds.py status
# ---------------------------------------------------------------------------


class TestRunProgress:
    def test_an_interrupted_run(self, tmp_path):
        a = stage("A", _rows(0, [(9, 1, 0), (9, 1, 0)], wall_time=None), promoted=True, start=0, end=200)
        b_rows = [eval_row(300 + 100 * i, 2 + i, 8 - i, 0, wall_time=1.8e9 + 60.0 * i) for i in range(3)]
        run = write_run(
            tmp_path, "20260928_000001_p_s42", [a, stage("B", b_rows, promoted=None)], status="interrupted", resume_count=2
        )
        assert rs.run_progress(run) == {
            "state": "interrupted",
            "stage": "B",
            "stage_index": 2,
            "n_stages": 2,
            "timesteps": 500,
            "last_gate_wr": pytest.approx(0.4),
            "stages_cleared": 1,
            "resume_count": 2,
            "rollback_count": 0,
            "steps_per_hour": pytest.approx(100 / 60 * 3600),
            "problems": [],
        }

    def test_a_resume_that_rolled_back_is_counted(self, tmp_path):
        """The status table showed a seed whose resume rolled back as an ordinary resumed one; the report marks it."""
        a = stage("A", _rows(0, [(9, 1, 0), (9, 1, 0)]), promoted=True, start=0, end=200)
        b = stage("B", _rows(200, [(2, 8, 0)]), promoted=None)
        rollback = {"stage": "B", "attempt": 0, "manifest_timesteps": 400, "checkpoint_timesteps": 300, "evals_dropped": 1}
        run = write_run(
            tmp_path, "20260928_000001_p_s42", [a, b], status="interrupted", resume_count=2, resume_rollbacks=[rollback]
        )
        progress = rs.run_progress(run)
        assert (progress["resume_count"], progress["rollback_count"]) == (2, 1)
        assert rs.resumes_cell(progress) == "2 (1 rolled back)"
        assert rs.resumes_cell(rs.run_progress(_stalled(tmp_path))) == 0

    def test_a_stalled_and_a_completed_run(self, tmp_path):
        """The status table read only the journals, which the fixture's finished stages lack: every cell was a dash."""
        progress = rs.run_progress(_stalled(tmp_path))
        assert (progress["state"], progress["stage"], progress["stage_index"]) == ("stalled", "B", 2)
        assert (progress["timesteps"], progress["last_gate_wr"], progress["stages_cleared"]) == (400, pytest.approx(0.3), 1)
        done = rs.run_progress(_completed(tmp_path))
        assert (done["state"], done["stage"], done["stage_index"], done["last_gate_wr"]) == ("completed", None, None, None)
        assert (done["timesteps"], done["stages_cleared"], done["n_stages"]) == (500, 2, 2)

    def test_a_directory_with_nothing_in_it(self, tmp_path):
        assert rs.run_progress(_empty_dir(tmp_path)) == {
            "state": "pending",
            "stage": None,
            "stage_index": None,
            "n_stages": 0,
            "timesteps": None,
            "last_gate_wr": None,
            "stages_cleared": 0,
            "resume_count": 0,
            "rollback_count": 0,
            "steps_per_hour": None,
            "problems": [],
        }
