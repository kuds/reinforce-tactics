"""The shared run-artifact readers and atomic writers (reinforcetactics/experiments/artifacts.py)."""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path

import pytest

from reinforcetactics.experiments import artifacts
from reinforcetactics.experiments.artifacts import ArtifactError, ReadIssue

GOOD = {"timesteps": 100, "win_rate": 0.5}
LAST = {"timesteps": 300, "win_rate": 0.9}
# Two cut lines (one mid-file, one at the end), a list row and a number row around two good rows.
MIXED = "\n".join(
    [json.dumps(GOOD), '{"timesteps": 200, "win_ra', "[1, 2]", "42", "", json.dumps(LAST), '{"timesteps": 400, "win']
)


def _kinds(issues: list[ReadIssue]) -> list[tuple[int | None, str]]:
    return [(i.line_no, i.kind) for i in issues]


class TestPolicy:
    def test_the_policy_is_named_on_every_call(self, tmp_path):
        with pytest.raises(TypeError):
            artifacts.read_json(tmp_path / "x.json")  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            artifacts.read_jsonl(tmp_path / "x.jsonl")  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            artifacts.read_yaml(tmp_path / "x.yaml")  # type: ignore[call-arg]
        with pytest.raises(ValueError, match="on_error must be one of"):
            artifacts.read_json(tmp_path / "x.json", on_error="ignore")  # type: ignore[arg-type]
        # "record" without somewhere to record would be a silent drop.
        with pytest.raises(ValueError, match="needs an issues list"):
            artifacts.read_jsonl(tmp_path / "x.jsonl", on_error="record")

    def test_an_issue_reads_as_path_line_and_detail(self):
        assert str(ReadIssue("run/a.jsonl", 3, "bad_line", "not valid JSON")) == "run/a.jsonl:3: not valid JSON"
        assert str(ReadIssue("run/a.json", None, "malformed", "is empty")) == "run/a.json: is empty"


class TestReadJson:
    def test_a_missing_file_is_the_default_under_every_policy(self, tmp_path):
        issues: list[ReadIssue] = []
        assert artifacts.read_json(tmp_path / "none.json", on_error="raise") is None
        assert artifacts.read_json(tmp_path / "none.json", on_error="record", default={}, issues=issues) == {}
        assert artifacts.read_json(tmp_path / "none.json", on_error="warn", default=[]) == []
        assert issues == []

    @pytest.mark.parametrize(
        ("content", "expect", "kind", "detail"),
        [
            (b'{"status": "completed_curr', None, "malformed", "is not valid JSON"),
            (b"", None, "malformed", "is empty"),
            (b"  \n", None, "malformed", "is empty"),
            (b"[]", dict, "wrong_type", "holds a list, not a dict"),
            (b'{"a": 1}', list, "wrong_type", "holds a dict, not a list"),
            (b'{"a": "\xff\xfe"}', None, "unreadable", "is not valid JSON"),
        ],
    )
    def test_a_file_that_cannot_be_used(self, tmp_path, caplog, content, expect, kind, detail):
        path = tmp_path / "run_status.json"
        path.write_bytes(content)
        issues: list[ReadIssue] = []
        assert artifacts.read_json(path, on_error="record", expect=expect, default="DEFAULT", issues=issues) == "DEFAULT"
        assert [(i.path, i.line_no, i.kind) for i in issues] == [(str(path), None, kind)] and detail in issues[0].message
        # The same file read strictly: the error starts with the path (json.JSONDecodeError names no file).
        with pytest.raises(ArtifactError) as raised:
            artifacts.read_json(path, on_error="raise", expect=expect)
        assert str(raised.value).startswith(f"{path}: ") and raised.value.issue == issues[0]
        assert isinstance(raised.value, ValueError)
        # And leniently without a list: the default, and a warning that names the file.
        with caplog.at_level(logging.WARNING, logger="reinforcetactics.experiments.artifacts"):
            assert artifacts.read_json(path, on_error="warn", expect=expect) is None
        assert str(path) in caplog.text and detail in caplog.text

    def test_a_directory_is_an_issue_not_an_exception(self, tmp_path):
        path = tmp_path / "config.json"
        path.mkdir()
        issues: list[ReadIssue] = []
        assert artifacts.read_json(path, on_error="record", issues=issues) is None
        assert _kinds(issues) == [(None, "unreadable")] and "IsADirectoryError" in issues[0].message
        with pytest.raises(ArtifactError, match="cannot be read"):
            artifacts.read_json(path, on_error="raise")

    def test_nan_and_infinity_are_data(self, tmp_path):
        path = tmp_path / "row.json"
        path.write_text('{"value_loss": NaN, "kl": Infinity, "ok": 1.5}')
        data = artifacts.read_json(path, on_error="raise", expect=dict)
        assert math.isnan(data["value_loss"]) and math.isinf(data["kl"]) and data["ok"] == 1.5

    def test_expect_takes_several_types(self, tmp_path):
        path = tmp_path / "x.json"
        path.write_text("3")
        with pytest.raises(ArtifactError, match="holds a int, not a dict or list"):
            artifacts.read_json(path, on_error="raise", expect=(dict, list))


class TestReadJsonl:
    def test_every_left_out_line_is_named(self, tmp_path):
        """The three old readers gave [dict, list, int, dict] with two unnumbered warnings, or two dicts and no trace."""
        path = tmp_path / "eval_results.jsonl"
        path.write_text(MIXED)
        issues: list[ReadIssue] = []
        assert artifacts.read_jsonl(path, on_error="record", issues=issues) == [GOOD, LAST]
        assert _kinds(issues) == [(2, "bad_line"), (3, "wrong_type"), (4, "wrong_type"), (7, "torn_tail")]
        assert all(i.path == str(path) for i in issues)

    def test_a_torn_tail_is_reported_but_never_raised(self, tmp_path, caplog):
        """A last line cut short is what a kill leaves: a strict reader must still resume from the rows before it."""
        path = tmp_path / "eval_results.jsonl"
        path.write_text(json.dumps(GOOD) + "\n" + '{"timesteps":')
        issues: list[ReadIssue] = []
        assert artifacts.read_jsonl(path, on_error="raise", issues=issues) == [GOOD]
        assert _kinds(issues) == [(2, "torn_tail")]
        with caplog.at_level(logging.WARNING, logger="reinforcetactics.experiments.artifacts"):
            assert artifacts.read_jsonl(path, on_error="raise") == [GOOD]
        assert f"{path}:2: last line is cut short" in caplog.text

    def test_a_bad_line_before_the_end_raises_when_strict(self, tmp_path):
        path = tmp_path / "eval_results.jsonl"
        path.write_text(MIXED)
        with pytest.raises(ArtifactError) as raised:
            artifacts.read_jsonl(path, on_error="raise")
        assert str(raised.value).startswith(f"{path}:2: ") and raised.value.issue.kind == "bad_line"
        # A complete last line that is not JSON was written whole: damage, not a tear.
        path.write_text(json.dumps(GOOD) + "\nnot json\n")
        with pytest.raises(ArtifactError, match=":2: not valid JSON"):
            artifacts.read_jsonl(path, on_error="raise")
        path.write_text(json.dumps(GOOD) + "\n[1]\n")
        with pytest.raises(ArtifactError, match=":2: row is a list, not an object"):
            artifacts.read_jsonl(path, on_error="raise")

    def test_missing_empty_blank_and_directory(self, tmp_path):
        issues: list[ReadIssue] = []
        assert artifacts.read_jsonl(tmp_path / "none.jsonl", on_error="record", issues=issues) == []
        (tmp_path / "empty.jsonl").write_text("")
        (tmp_path / "blank.jsonl").write_text("\n\n  \n")
        assert artifacts.read_jsonl(tmp_path / "empty.jsonl", on_error="raise") == []
        assert artifacts.read_jsonl(tmp_path / "blank.jsonl", on_error="raise") == []
        assert issues == []
        # One old reader raised IsADirectoryError here and another returned [] without a word.
        (tmp_path / "adir.jsonl").mkdir()
        assert artifacts.read_jsonl(tmp_path / "adir.jsonl", on_error="record", issues=issues) == []
        assert _kinds(issues) == [(None, "unreadable")]
        with pytest.raises(ArtifactError):
            artifacts.read_jsonl(tmp_path / "adir.jsonl", on_error="raise")

    def test_bytes_that_are_not_utf8_cost_one_line_not_the_file(self, tmp_path):
        """All three old readers raised UnicodeDecodeError for the whole file."""
        path = tmp_path / "latin.jsonl"
        path.write_bytes(b'{"a": 1}\n\xff\xfe\n{"b": 2}\n')
        issues: list[ReadIssue] = []
        assert artifacts.read_jsonl(path, on_error="record", issues=issues) == [{"a": 1}, {"b": 2}]
        assert _kinds(issues) == [(2, "bad_line")]

    def test_nan_rows_are_kept(self, tmp_path):
        path = tmp_path / "eval_results.jsonl"
        path.write_text('{"timesteps": 1, "avg_reward": NaN}\n')
        (row,) = artifacts.read_jsonl(path, on_error="raise")
        assert math.isnan(row["avg_reward"])


class TestReadYaml:
    def test_a_mapping_and_a_missing_file(self, tmp_path):
        path = tmp_path / "resolved_config.yaml"
        path.write_text("seed: 3\ncurriculum:\n  stages:\n    - name: A\n")
        assert artifacts.read_yaml(path, on_error="raise") == {"seed": 3, "curriculum": {"stages": [{"name": "A"}]}}
        assert artifacts.read_yaml(tmp_path / "none.yaml", on_error="raise") is None

    def test_an_unparseable_file_names_itself_and_the_line(self, tmp_path):
        """yaml's ParserError ('while parsing a flow node') named neither the run nor the file."""
        path = tmp_path / "resolved_config.yaml"
        path.write_text("curriculum:\n  stages: [\n   - name: A\n  bad: : :\n")
        issues: list[ReadIssue] = []
        assert artifacts.read_yaml(path, on_error="record", issues=issues) is None
        (issue,) = issues
        assert (issue.path, issue.kind) == (str(path), "malformed") and issue.line_no is not None
        assert "is not valid YAML" in issue.message and "\n" not in issue.message
        with pytest.raises(ArtifactError) as raised:
            artifacts.read_yaml(path, on_error="raise")
        assert str(raised.value).startswith(f"{path}:{issue.line_no}: is not valid YAML")

    @pytest.mark.parametrize(
        ("content", "kind", "detail"),
        [
            (b"", "malformed", "is empty"),
            (b"- a\n- b\n", "wrong_type", "holds a list, not a mapping"),
            (b"just text\n", "wrong_type", "holds a str, not a mapping"),
            (b"seed: \xff\xfe\n", "unreadable", "is not UTF-8 text"),
        ],
    )
    def test_anything_but_a_mapping(self, tmp_path, content, kind, detail):
        path = tmp_path / "resolved_config.yaml"
        path.write_bytes(content)
        issues: list[ReadIssue] = []
        assert artifacts.read_yaml(path, on_error="record", issues=issues) is None
        assert [i.kind for i in issues] == [kind] and detail in issues[0].message
        with pytest.raises(ArtifactError):
            artifacts.read_yaml(path, on_error="raise")

    def test_a_directory(self, tmp_path):
        (tmp_path / "resolved_config.yaml").mkdir()
        issues: list[ReadIssue] = []
        assert artifacts.read_yaml(tmp_path / "resolved_config.yaml", on_error="record", issues=issues) is None
        assert [i.kind for i in issues] == ["unreadable"]


class TestTrainMetricsCsv:
    def test_every_value_the_writer_collects_has_a_column(self):
        """The callback writes ``TRAIN_METRICS_COLUMNS``; a train/* key it collects but the schema lacks would be dropped."""
        from reinforcetactics.rl.callbacks import TrainingMetricsCallback

        assert set(TrainingMetricsCallback.TRAIN_KEYS) < set(artifacts.TRAIN_METRICS_COLUMNS)
        assert set(artifacts.TRAIN_METRICS_TEXT_COLUMNS + artifacts.TRAIN_METRICS_INT_COLUMNS) < set(
            artifacts.TRAIN_METRICS_COLUMNS
        )

    def test_a_non_numeric_cell_of_a_writer_column_is_reported(self, tmp_path):
        path = tmp_path / "train_metrics.csv"
        path.write_text("timesteps,stage,attempt,train/loss,train/value_loss\n2048,A,0,oops,1.5\n4096,A,x,0.1,nan\n")
        issues: list[ReadIssue] = []
        rows = artifacts.read_train_metrics_csv(path, issues=issues)
        assert rows[0] == {"timesteps": 2048, "stage": "A", "attempt": 0, "train/value_loss": 1.5}
        assert rows[1]["timesteps"] == 4096 and "attempt" not in rows[1] and math.isnan(rows[1]["train/value_loss"])
        assert issues == [ReadIssue(str(path), 2, "bad_line", "2 cell(s) that are not numbers were left out")]

    def test_empty_file_header_only_and_directory(self, tmp_path):
        issues: list[ReadIssue] = []
        (tmp_path / "empty.csv").write_text("")
        (tmp_path / "header.csv").write_text(",".join(artifacts.TRAIN_METRICS_COLUMNS) + "\n")
        (tmp_path / "adir.csv").mkdir()
        for name in ("empty.csv", "header.csv", "adir.csv", "none.csv"):
            assert artifacts.read_train_metrics_csv(tmp_path / name, issues=issues) == []
        assert issues == []


class TestAtomicWriters:
    def test_atomic_path_replaces_on_success_and_creates_the_parent(self, tmp_path):
        target = tmp_path / "deep" / "er" / "out.txt"
        with artifacts.atomic_path(target) as partial:
            assert partial == target.with_name("out.txt" + artifacts.PARTIAL_SUFFIX) and not target.exists()
            partial.write_text("new")
        assert target.read_text() == "new" and not partial.exists()

    @pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
    def test_a_failure_keeps_the_old_file_and_leaves_no_partial(self, tmp_path, error):
        target = tmp_path / "out.txt"
        target.write_text("old")
        with pytest.raises(error), artifacts.atomic_path(target) as partial:
            partial.write_text("half")
            raise error
        assert target.read_text() == "old" and os.listdir(tmp_path) == ["out.txt"]

    def test_a_block_that_writes_nothing_fails_and_keeps_the_old_file(self, tmp_path):
        target = tmp_path / "out.txt"
        target.write_text("old")
        with pytest.raises(FileNotFoundError), artifacts.atomic_path(target):
            pass
        assert target.read_text() == "old"

    def test_write_text_keeps_newlines_as_given(self, tmp_path):
        artifacts.write_text_atomic(tmp_path / "a.csv", "x,y\r\n1,2\n")
        assert (tmp_path / "a.csv").read_bytes() == b"x,y\r\n1,2\n"

    def test_write_json(self, tmp_path):
        path = tmp_path / "sub" / "seed_group.json"
        artifacts.write_json_atomic(path, {"b": 1, "a": [1, 2]})
        assert path.read_text() == '{\n  "b": 1,\n  "a": [\n    1,\n    2\n  ]\n}\n'
        artifacts.write_json_atomic(path, {"p": tmp_path}, indent=None, default=str)
        assert json.loads(path.read_text()) == {"p": str(tmp_path)}
        # A value JSON cannot hold fails before the file is touched.
        with pytest.raises(TypeError):
            artifacts.write_json_atomic(path, {"p": tmp_path})
        assert json.loads(path.read_text()) == {"p": str(tmp_path)} and os.listdir(path.parent) == ["seed_group.json"]
        assert artifacts.read_json(path, on_error="raise", expect=dict) == {"p": str(tmp_path)}

    def test_copy(self, tmp_path):
        src = tmp_path / "model.zip"
        src.write_bytes(b"\x00\x01zip")
        os.utime(src, (1_700_000_000, 1_700_000_000))
        dst = tmp_path / "stage" / "stage_final.zip"
        artifacts.copy_atomic(src, dst)
        assert dst.read_bytes() == b"\x00\x01zip" and dst.stat().st_mtime == 1_700_000_000
        assert os.listdir(dst.parent) == ["stage_final.zip"]
        dst.write_bytes(b"old")
        with pytest.raises(FileNotFoundError):
            artifacts.copy_atomic(tmp_path / "missing.zip", dst)
        assert dst.read_bytes() == b"old" and os.listdir(dst.parent) == ["stage_final.zip"]


class TestSchemaAndAccessors:
    def test_the_schema_names(self):
        """run_summary's own END_REASONS had drifted: it lacked ``resign``, so those games were in no rate."""
        from reinforcetactics.cloud import storage

        assert "resign" in artifacts.END_REASONS
        # The suffix cloud.storage's sync skips is this one (it imports it rather than keeping a copy).
        assert storage.PARTIAL_SUFFIX is artifacts.PARTIAL_SUFFIX
        assert "PARTIAL_SUFFIX =" not in Path(storage.__file__).read_text(encoding="utf-8")

    def test_diff_paths(self):
        a = {"x": 1, "l": [{"a": 1}, {"a": 2}], "same": {"k": [1, 2]}, "gone": 0, "n": [{"a": 1}]}
        b = {"x": 2, "l": [{"a": 1}, {"a": 3}], "same": {"k": [1, 2]}, "new": 0, "n": [{"a": 1}, {"a": 2}]}
        assert artifacts.diff_paths(a, b) == ["gone", "l[1].a", "n (1 -> 2 entries)", "new", "x"]
        assert artifacts.diff_paths(a, a) == [] and artifacts.diff_paths(1, 2, "leaf") == ["leaf"]
        out = ["before"]
        assert artifacts.diff_paths({"k": 1}, {"k": 2}, "cfg", out) is out and out == ["before", "cfg.k"]

    def test_gate_win_rate_and_episodes(self):
        assert artifacts.gate_win_rate({"gate_win_rate": 0.4, "win_rate": 0.9}) == 0.4
        assert artifacts.gate_win_rate({"win_rate": 0.9}) == 0.9  # a row from before seat aggregates
        assert artifacts.gate_win_rate({}) is None and artifacts.gate_win_rate(None) is None
        assert artifacts.episodes_of({"episodes": 12, "wins": 1, "draws": 1, "losses": 1}) == 12
        assert artifacts.episodes_of({"wins": 5, "draws": 2, "losses": 3}) == 10
        assert artifacts.episodes_of({"wins": 5}) == 0 and artifacts.episodes_of(None, default=1) == 1
        assert artifacts.episodes_of({"episodes": 0}, default=1) == 1 and artifacts.episodes_of({"episodes": "x"}) == 0
