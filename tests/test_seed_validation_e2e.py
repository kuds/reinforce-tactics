"""End to end: run_seeds.py launches two real seeds of a tiny curriculum in parallel, summarize_seeds.py reports them.

The §2.1 pipeline in miniature: the launcher's group manifest, one
train_bootstrap.py per seed (``--resume-if-exists``), per-session logs, a
re-launch that finds both seeds done, and the report over the group.

It is also the writer-to-reader round trip of the analytics: the status
table, the seed report and the notebook tables read run directories the
trainer really wrote (a completed pair and a stalled seed), and have to
agree on them. The other reader tests use hand-written fixtures.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from reinforcetactics.experiments import run_state
from reinforcetactics.experiments import run_summary as rs
from tests.test_curriculum_recovery import _tiny_config

REPO_ROOT = Path(__file__).resolve().parents[1]
GROUP = "20260928_120000_e2e"
STALL_GROUP = "20260928_130000_stall"
RUN_SEEDS = str(REPO_ROOT / "scripts" / "train" / "run_seeds.py")
SUMMARIZE_SEEDS = str(REPO_ROOT / "scripts" / "eval" / "summarize_seeds.py")
TRAINER_ARGS = ["--", "--strict", "--skip-videos", "--skip-plots", "--sanity-episodes", "0", "--no-gcs"]


def _env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("GCS_OUTPUT_URI", "AIP_MODEL_DIR", "GCS_WRAPPER_SYNC")}
    env.update(PYTHONPATH=str(REPO_ROOT), SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", MPLBACKEND="Agg")
    return env


def _status_table(root: Path, group: str, cwd: Path) -> dict[str, dict[str, str]]:
    """``run_seeds.py status`` of a group as {seed: {column: cell}}."""
    result = subprocess.run(
        [sys.executable, RUN_SEEDS, "status", "--group", group, "--root", str(root)],
        cwd=cwd,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    lines = [line.strip() for line in result.stdout.splitlines()]
    start = next(i for i, line in enumerate(lines) if line.startswith("seed "))
    header = re.split(r"\s{2,}", lines[start])
    rows = [re.split(r"\s{2,}", line) for line in lines[start + 2 :] if line and line[0].isdigit()]
    assert all(len(row) == len(header) for row in rows), result.stdout
    return {row[0]: dict(zip(header, row, strict=True)) for row in rows}


def _assert_readers_agree(run_dir: Path, reported: dict) -> None:
    """The report's run (from summary.json), the notebook tables and the status table on one real run directory."""
    state = run_state.classify_run(run_dir)
    assert state.problems == () and reported["notes"] == [] and reported["unreadable_artifacts"] == []
    assert reported["status"] == state.report_status
    (summary_row,), per_stage, _ = rs.summarize_run_dirs([run_dir])
    assert summary_row["error"] is None and summary_row["termination"] == run_state.notebook_termination(state)
    assert [run_state.from_notebook_stage_outcome(s["outcome"]) for s in per_stage] == [
        s["outcome"] for s in reported["stages"]
    ]
    assert [s["outcome_source"] for s in per_stage] == [s["outcome_source"] for s in reported["stages"]]
    assert summary_row["stages_cleared"] == reported["stages_cleared"]
    progress = rs.run_progress(run_dir)
    assert (progress["state"], progress["stages_cleared"]) == (state.kind, reported["stages_cleared"])
    assert progress["timesteps"] == reported["total_steps"] == summary_row["total_env_steps"]


@pytest.mark.slow
def test_two_seeds_launched_in_parallel_then_summarized(tmp_path):
    config = _tiny_config(tmp_path, 256)
    root = tmp_path / "root"
    env = _env()
    launch = [
        sys.executable,
        RUN_SEEDS,
        "--config",
        str(config),
        "--seeds",
        "0,1000",
        "--group",
        GROUP,
        "--root",
        str(root),
        "--parallel",
        "2",
        "--device",
        "cpu",
        *TRAINER_ARGS,
    ]
    first = subprocess.run(launch, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=900, check=False)
    assert first.returncode == 0, first.stdout[-4000:] + first.stderr[-4000:]
    manifest_path = root / "_groups" / GROUP / "seed_group.json"
    manifest = json.loads(manifest_path.read_text())
    for seed in ("0", "1000"):
        run = manifest["runs"][seed]
        assert run["last_state"] == "completed" and [s["exit_code"] for s in run["sessions"]] == [0]
        run_dir = root / run["run_dir"]
        assert (run_dir / "final_model.zip").is_file()
        (log,) = (run_dir / "logs").glob("train.*.log")
        assert "Bootstrap run" in log.read_text()
        assert json.loads((run_dir / "s1" / "config.json").read_text())["seed"] == int(seed)

    # The identical command again: both seeds are done, nothing is relaunched.
    again = subprocess.run(launch, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300, check=False)
    assert again.returncode == 0, again.stdout[-4000:] + again.stderr[-4000:]
    assert [len(r["sessions"]) for r in json.loads(manifest_path.read_text())["runs"].values()] == [1, 1]

    summarize = [
        sys.executable,
        SUMMARIZE_SEEDS,
        "--group-manifest",
        str(manifest_path),
        "--quiet",
    ]
    report = subprocess.run(summarize, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300, check=False)
    assert report.returncode == 0, report.stdout[-4000:] + report.stderr[-4000:]
    summary = json.loads((manifest_path.parent / "report" / "summary.json").read_text())
    assert [r["seed"] for r in summary["runs"]] == [0, 1000]
    assert [[s["stage"] for s in r["stages"]] for r in summary["runs"]] == [["s1", "s2"], ["s1", "s2"]]
    assert all(r["status"] == "completed" and r["stages_cleared"] == 2 for r in summary["runs"])
    assert summary["group"]["replicate_check"]["passed"] is True
    assert summary["group"]["config_digest"] == manifest["config_digest"]
    text = (manifest_path.parent / "report" / "report.md").read_text()
    assert (
        f"# Seed validation report: {GROUP}" in text
        and "| s0 | completed | 2/2 |" in text
        and "| s1000 | completed | 2/2 |" in text
    )

    # The status table reads the real run dirs: steps and a rate for every seed, both stages cleared.
    table = _status_table(root, GROUP, tmp_path)
    assert sorted(table) == ["0", "1000"]
    for seed, row in table.items():
        assert (row["state"], row["cleared"], row["sessions"], row["last exit"]) == ("completed", "2/2", "1", "0"), row
        assert row["steps"] != "—" and row["steps/h"] != "—", row
        _assert_readers_agree(root / manifest["runs"][seed]["run_dir"], summary["runs"][["0", "1000"].index(seed)])


@pytest.mark.slow
def test_a_stalled_seed_reads_the_same_in_the_status_table_the_report_and_the_notebook_tables(tmp_path):
    """The gate of s2 cannot be met (a win in every eval, no retry): the trainer writes a stalled run."""
    config = _tiny_config(tmp_path, 256, curriculum={"max_retries": 0})
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    # ``noop`` never attacks and a game ends at turn 5, so the agent cannot win: every eval is a draw.
    data["curriculum"]["stages"][1].update(promotion_win_rate=1.0)
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    root = tmp_path / "root"
    launch = [
        sys.executable,
        RUN_SEEDS,
        "--config",
        str(config),
        "--seeds",
        "0",
        "--group",
        STALL_GROUP,
        "--root",
        str(root),
        "--device",
        "cpu",
        *TRAINER_ARGS,
    ]
    done = subprocess.run(launch, cwd=tmp_path, env=_env(), capture_output=True, text=True, timeout=900, check=False)
    assert done.returncode == 3, done.stdout[-4000:] + done.stderr[-4000:]  # EXIT_STALLED
    manifest_path = root / "_groups" / STALL_GROUP / "seed_group.json"
    run_dir = root / json.loads(manifest_path.read_text())["runs"]["0"]["run_dir"]
    assert json.loads((run_dir / "run_status.json").read_text())["stalled_stage"] == "s2"
    # What the hand-written fixtures lacked: a finished stage keeps its journal next to eval_results.json.
    assert (run_dir / "s1" / "eval_results.jsonl").is_file() and (run_dir / "s1" / "eval_results.json").is_file()

    (row,) = _status_table(root, STALL_GROUP, tmp_path).values()
    assert (row["state"], row["stage"], row["cleared"], row["last exit"]) == ("stalled", "s2 (2/2)", "1/2", "3"), row
    assert row["last gate WR"] == "0%" and row["steps"] != "—" and row["steps/h"] != "—", row

    summarize = [sys.executable, SUMMARIZE_SEEDS, "--group-manifest", str(manifest_path), "--quiet"]
    report = subprocess.run(summarize, cwd=tmp_path, env=_env(), capture_output=True, text=True, timeout=300, check=False)
    assert report.returncode == 0, report.stdout[-4000:] + report.stderr[-4000:]
    summary = json.loads((manifest_path.parent / "report" / "summary.json").read_text())
    (reported,) = summary["runs"]
    assert (reported["status"], reported["stages_cleared"], reported["stalled_stage"]) == ("stalled", 1, "s2")
    assert [(s["outcome"], s["outcome_source"]) for s in reported["stages"]] == [
        ("cleared", "stage_record"),
        ("stalled", "stage_record"),
    ]
    assert not [f for f in summary["flags"] if f["kind"] == "unreadable_artifact"]
    _assert_readers_agree(run_dir, reported)
