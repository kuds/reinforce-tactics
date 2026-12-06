"""Run the standalone analysis notebook on the same on-disk fixtures as the seed CLI."""

import json
from pathlib import Path

from reinforcetactics.experiments.run_summary import read_runs_per_stage
from tests.helpers.run_dirs import eval_row, stage, write_run


def run_notebook(root):
    notebook = Path(__file__).resolve().parents[1] / "notebooks/bootstrap_run_analysis.ipynb"
    namespace = {}
    for cell in json.loads(notebook.read_text())["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        # Keep I/O on the fixture and stop before optional plotting / Colab disconnect.
        if "import matplotlib.pyplot" in source:
            break
        exec(compile(source, str(notebook), "exec"), namespace)
        if "DRIVE_BOOTSTRAP_ROOT =" in source:
            namespace.update(DRIVE_BOOTSTRAP_ROOT=str(root), OUTPUT_DIR=str(root))
    return json.loads((root / "runs_detail.json").read_text())


def test_interrupted_first_stage_with_torn_journal(tmp_path):
    run = write_run(
        tmp_path,
        "20261128_100000",
        [stage("first", [eval_row(100_000, 4, 2, 4)], promoted=None)],
        status="interrupted",
    )
    (run / "bootstrap_results.csv").unlink()
    with (run / "first/eval_results.jsonl").open("a") as out:
        out.write('{"timesteps":')
    [summary] = run_notebook(tmp_path)
    assert summary["error"] is None
    assert summary["total_env_steps"] == 100_000
    assert summary["total_evals_logged"] == 1
    assert summary["final_stage_outcome"] == "interrupted"
    assert summary["stages"][0]["steps_in_stage"] == 100_000
    assert summary["final_stage_final_wr"] == 0.4


def test_csv_export_preserves_gate_opponent_when_training_on_a_mix(tmp_path):
    mix = {"easy": "medium", "hard": "difficulty_advanced", "p_hard": 0.25}
    identity = {
        "opponent": "mixed",
        "opponent_kwargs": mix,
        "eval_opponent": "difficulty_advanced",
        "eval_opponent_kwargs": {},
        "seat_aggregate": "min",
    }
    row = {**eval_row(100, 5, 2, 3), **identity}
    run = write_run(
        tmp_path, "20261128_100003", [stage("bridge", [row], promoted=False, opponent="mixed", opponent_kwargs=mix)]
    )
    run_notebook(tmp_path)
    [exported] = read_runs_per_stage(tmp_path / "runs_per_stage.csv", run.name).stages
    for key, value in identity.items():
        assert exported.settings[key] == value


def test_mixed_stage_sources_and_legacy_csv(tmp_path):
    current = write_run(
        tmp_path,
        "20261128_100001",
        [
            stage("a", [eval_row(100, 9, 0, 1)], promoted=True, start=0, end=120),
            stage("b", [eval_row(200, 3, 2, 5)], promoted=None),
        ],
        status="interrupted",
    )
    # A completed stage has a finalized CSV and a journal containing the same evals.
    (current / "a/eval_results.jsonl").write_text(json.dumps(eval_row(100, 9, 0, 1)) + "\n")
    manifest = current / "run_manifest.json"
    data = json.loads(manifest.read_text())
    data["current"].update(stage_start_timesteps=120, latest_timesteps=250)
    manifest.write_text(json.dumps(data))
    legacy = write_run(
        tmp_path,
        "20261128_100002",
        [stage("early", [eval_row(100, 6, 2, 2, mode="legacy"), eval_row(200, 8, 0, 2, mode="legacy")], promoted=False)],
        legacy=True,
    )
    # Historical CSV-only runs have no JSONL, manifest, or promotion flag.
    (legacy / "early/eval_results.json").unlink()
    (legacy / "early/config.json").unlink()

    new, old = run_notebook(tmp_path)
    assert (new["total_evals_logged"], new["total_env_steps"], new["stages_cleared"]) == (2, 250, 1)
    assert [(s["outcome"], s["steps_in_stage"]) for s in new["stages"]] == [("cleared", 120), ("interrupted", 130)]
    assert (old["total_evals_logged"], old["total_env_steps"], old["final_stage_outcome"]) == (2, 200, "stalled")


def test_checkpoint_before_first_eval(tmp_path):
    run = write_run(tmp_path, "20261128_100003", [stage("opening", [], promoted=None)], status="interrupted")
    # No evaluation yet, but the runner checkpointed real work.
    (run / "bootstrap_results.csv").write_text("")
    manifest = run / "run_manifest.json"
    data = json.loads(manifest.read_text())
    data["current"].update(stage_start_timesteps=0, latest_timesteps=3500)
    manifest.write_text(json.dumps(data))
    [record] = run_notebook(tmp_path)
    assert (record["final_stage_outcome"], record["total_env_steps"], record["total_evals_logged"]) == ("interrupted", 3500, 0)
    assert record["stages"][0]["last_step"] is None


def test_legacy_trace_only_stage_records_progress_without_inventing_results(tmp_path):
    run = write_run(
        tmp_path,
        "20260601_172412",
        [
            stage("skirmish_random_15", [eval_row(5_850_000, 80, 0, 0, mode="legacy")], promoted=True),
            stage("skirmish_random_20", [], promoted=None),
            stage("later", [], promoted=None),
        ],
        legacy=True,
    )
    interrupted = run / "skirmish_random_20"
    (interrupted / "eval_results.jsonl").unlink()
    (interrupted / "best_model.zip").write_bytes(b"checkpoint")
    traces = interrupted / "traces"
    for name in ("eval_005850008", "eval_008100000", "eval_008200000_partial"):
        (traces / name).mkdir(parents=True)
    (traces / "eval_009000000").touch()  # only directories are evidence of a trace
    [record] = run_notebook(tmp_path)

    completed, cut_short, later = record["stages"]
    assert completed["outcome"] == "cleared" and later["outcome"] == "not_started"
    assert (record["total_env_steps"], record["total_evals_logged"]) == (8_100_000, 1)
    assert (record["final_stage"], record["final_stage_outcome"]) == ("skirmish_random_20", "interrupted")
    assert (record["stages_cleared"], record["stages_stalled"], record["completed_curriculum"]) == (1, 0, False)
    assert (cut_short["steps_in_stage"], cut_short["evals_run"]) == (2_250_000, 0)
    assert (cut_short["first_trace_step"], cut_short["last_trace_step"]) == (5_850_008, 8_100_000)
    assert cut_short["first_step"] is None and cut_short["last_step"] is None
    assert record["final_stage_final_wr"] is None and record["final_stage_peak_wr"] is None


def test_analysis_recovers_other_sources_after_torn_stage_snapshot(tmp_path):
    first = eval_row(100, 9, 1, 0)
    second = eval_row(200, 8, 2, 0)
    last = eval_row(300, 2, 2, 6)
    run = write_run(
        tmp_path,
        "20261128_100004",
        [stage("a", [first], promoted=True), stage("b", [last], promoted=False, start=200, end=300)],
        status="stalled",
    )
    (run / "run_manifest.json").write_text("{")
    (run / "a/config.json").write_text("{")
    (run / "a/eval_results.json").write_text("[{")
    (run / "a/eval_results.jsonl").write_text("\n".join(map(json.dumps, (first, second))) + "\n")
    (run / "b/eval_results.json").write_text("[{")
    [record] = run_notebook(tmp_path)

    assert record["meta_source_stage"] == "b"
    assert record["total_evals_logged"] == 3
    assert [s["last_step"] for s in record["stages"]] == [200, 300]
    assert [s["final_win_rate"] for s in record["stages"]] == [0.8, 0.2]
