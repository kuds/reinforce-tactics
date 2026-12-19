"""The replicate check of a --build-bc group (reinforcetactics/experiments/run_summary.py, review bcv-m1).

``train_bootstrap.py --build-bc`` builds the warm start in the run's own
directory and records that path, so every seed of a group records a
different ``warm_start_path``. The replicate check reported that as a config
difference, and ``summarize_seeds.py`` exited 1, for every --build-bc group.
A warm start in the run's own directory is now compared by its path there; a
warm start from elsewhere that differs between seeds is still a difference.

That path no longer tells two builds apart, so the settings the build
recorded under charts/bc are compared instead (review removal-1).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from reinforcetactics.experiments import run_summary as rs
from tests.helpers.run_dirs import make_config, stage, write_run

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(root: Path, seed: int, warm_start: str | None, *, build: bool = True) -> Path:
    """A finished one-stage run whose record names ``warm_start`` (``{run}``: the run directory, ``{name}``: its name)."""
    stages = [stage("A", [], promoted=True)]
    run = write_run(root, f"20261201_120000_bc_s{seed}", stages, seed=seed)
    if build:
        (run / "bc_warmstart.zip").write_bytes(b"bc %d" % seed)
    config = make_config(stages, seed=seed)
    config["warm_start_path"] = None if warm_start is None else warm_start.format(run=run, name=run.name)
    (run / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return run


def _check(paths: list[Path]) -> tuple[list[str], list[str]]:
    return rs.replicate_differences([rs.read_run(p) for p in paths])


def _summarize_seeds(monkeypatch):
    """scripts/eval/summarize_seeds.py as a module (it puts the checkout on sys.path, which is restored after)."""
    monkeypatch.setattr(sys, "path", [*sys.path])
    spec = importlib.util.spec_from_file_location("summarize_seeds_bc", REPO_ROOT / "scripts" / "eval" / "summarize_seeds.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bc_config(run: Path, **changes: Any) -> dict[str, Any]:
    """The 8 keys train_bootstrap.py --build-bc records (imitation.bc_config_record), for a run trained from ``run``."""
    return {
        "curriculum_config": f"{run.parent}/tiny.yaml",
        "scenarios": f"{run.parent}/scenarios.yaml",
        "n_epochs": 3,
        "batch_size": 128,
        "learning_rate": 0.0003,
        "seed": 42,
        "end_turn_weight": 30.0,
        "val_fraction": 0.1,
        **changes,
    }


def _scenario(**changes: Any) -> dict[str, Any]:
    """A scenario_stats.json entry: what was asked for, and what the collection gave."""
    return {
        "name": "tiny",
        "demonstrator": "medium",
        "opponent": "random",
        "map_file": "/home/user/checkout/maps/1v1/beginner.csv",
        "n_episodes": 4,
        "demo_wins": 3,
        "total_demos": 120,
        **changes,
    }


def _record_build(run: Path, bc_config: dict[str, Any], scenarios: list[dict[str, Any]] | None = None) -> None:
    """charts/bc/scenario_stats.json and bc_training_stats.json as the build writes them."""
    charts = run / "charts" / "bc"
    charts.mkdir(parents=True)
    stats = {"bc_config": bc_config, "dataset": {"rows": 120}, "scenarios": scenarios or [_scenario()]}
    (charts / "scenario_stats.json").write_text(json.dumps(stats), encoding="utf-8")
    training = {"bc_config": bc_config, "epochs": [{"epoch": 1, "loss": 1.0}]}
    (charts / "bc_training_stats.json").write_text(json.dumps(training), encoding="utf-8")


def _build_bc_group(root: Path, configs: list[dict[str, Any]], scenarios: list[list[dict[str, Any]] | None] | None = None):
    """Two --build-bc seeds (42, 1042), each with its own warm start and these recorded build settings."""
    paths = []
    for i, seed in enumerate((42, 1042)):
        run = _run(root, seed, "{run}/bc_warmstart.zip")
        _record_build(run, {**_bc_config(run, seed=seed), **configs[i]}, (scenarios or [None, None])[i])
        paths.append(run)
    return paths


@pytest.mark.parametrize(
    "recorded",
    [
        # As train_bootstrap.py records it: the --output-dir it was given, here an absolute one...
        "{run}/bc_warmstart.zip",
        # ...and a relative one, read from the directory it trained in.
        "{name}/bc_warmstart.zip",
    ],
)
def test_the_warm_starts_a_build_bc_group_built_are_one_configuration(tmp_path, monkeypatch, recorded):
    monkeypatch.chdir(tmp_path)
    paths = [_run(tmp_path, seed, recorded) for seed in (42, 1042)]
    differences, notes = _check(paths)
    assert differences == []
    assert any(n.startswith("warm_start_path of s42, s1042: a warm start in the run's own directory") for n in notes)


def test_a_group_restored_somewhere_else_is_recognised_by_its_run_directory(tmp_path):
    """Vertex records ``benchmarks/bootstrap/<run>/bc_warmstart.zip``; the report reads a downloaded copy."""
    paths = [
        _run(tmp_path / "downloads", 42, "benchmarks/bootstrap/20261201_120000_bc_s42/bc_warmstart.zip"),
        _run(tmp_path / "downloads", 1042, "/workspace/benchmarks/bootstrap/20261201_120000_bc_s1042/bc_warmstart.zip"),
    ]
    assert _check(paths)[0] == []
    # A path through the run's name to a file the run does not hold is not the run's own...
    (paths[1] / "bc_warmstart.zip").unlink()
    assert _check(paths)[0] == ["s42 vs s1042: warm_start_path"]


def test_a_group_fetched_without_its_checkpoints_is_recognised_by_its_build_record(tmp_path):
    """``run_seeds.py fetch`` leaves out ``bc_warmstart.zip``; the build's record under charts/bc stays."""
    paths = [
        _run(tmp_path / "fetched", seed, f"/workspace/benchmarks/bootstrap/20261201_120000_bc_s{seed}/bc_warmstart.zip")
        for seed in (42, 1042)
    ]
    for run in paths:
        (run / "bc_warmstart.zip").unlink()
    # No zip and no record: nothing says the run built it.
    assert _check(paths)[0] == ["s42 vs s1042: warm_start_path"]
    for run in paths:
        _record_build(run, _bc_config(run))
    differences, notes = _check(paths)
    assert differences == []
    assert any(n.startswith("warm_start_path of s42, s1042: a warm start in the run's own directory") for n in notes)


def test_an_external_warm_start_that_differs_between_seeds_is_still_a_difference(tmp_path):
    shared = tmp_path / "bc" / "bc_warmstart.zip"
    shared.parent.mkdir()
    shared.write_bytes(b"bc")
    same = [_run(tmp_path / "same", seed, str(shared), build=False) for seed in (42, 1042)]
    differences, notes = _check(same)
    assert differences == [] and not any("own directory" in n for n in notes)

    other = tmp_path / "bc2" / "bc_warmstart.zip"
    other.parent.mkdir()
    other.write_bytes(b"bc2")
    mixed = [_run(tmp_path / "mixed", 42, str(shared), build=False), _run(tmp_path / "mixed", 1042, str(other), build=False)]
    assert _check(mixed)[0] == ["s42 vs s1042: warm_start_path"]
    # One seed with its own build, the other with an external warm start: different.
    own_and_external = [_run(tmp_path / "both", 42, "{run}/bc_warmstart.zip"), _run(tmp_path / "both", 1042, str(shared))]
    assert _check(own_and_external)[0] == ["s42 vs s1042: warm_start_path"]


def test_summarize_seeds_passes_a_build_bc_group(tmp_path, monkeypatch):
    module = _summarize_seeds(monkeypatch)
    paths = [_run(tmp_path / "g", seed, "{run}/bc_warmstart.zip") for seed in (42, 1042)]
    out = tmp_path / "out"
    assert module.main([*map(str, paths), "--out-dir", str(out), "--quiet"]) == 0
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "| replicate check | ok" in report and "a warm start in the run's own directory" in report


class TestTheBuildSettings:
    """Review removal-1: builds with different BC settings passed as replicates."""

    def test_builds_that_differ_only_in_their_seed_and_paths_are_one_configuration(self, tmp_path):
        """run_seeds gives each seed --bc-seed <seed>; the paths name each machine's checkout."""
        moved = _scenario(map_file="/workspace/maps/1v1/beginner.csv")
        paths = _build_bc_group(
            tmp_path, [{}, {"scenarios": "/workspace/scenarios.yaml", "curriculum_config": "/x/c.yaml"}], [None, [moved]]
        )
        differences, notes = _check(paths)
        assert differences == []
        assert any("compared by its path in that directory and by the BC build settings it recorded" in n for n in notes)
        assert not any("not recorded" in n for n in notes)

    @pytest.mark.parametrize(
        ("change", "expected"),
        [
            ({"n_epochs": 1}, "bc_build.n_epochs"),
            ({"batch_size": 64}, "bc_build.batch_size"),
            ({"learning_rate": 0.001}, "bc_build.learning_rate"),
            ({"end_turn_weight": 5.0}, "bc_build.end_turn_weight"),
            ({"val_fraction": 0.2}, "bc_build.val_fraction"),
        ],
    )
    def test_a_build_setting_that_differs_is_a_difference(self, tmp_path, change, expected):
        assert _check(_build_bc_group(tmp_path, [{}, change]))[0] == [f"s42 vs s1042: {expected}"]

    @pytest.mark.parametrize(
        ("scenario", "expected"),
        [
            ({"n_episodes": 40}, "bc_build.scenarios[0].n_episodes"),
            ({"demonstrator": "hard"}, "bc_build.scenarios[0].demonstrator"),
            ({"opponent": "medium"}, "bc_build.scenarios[0].opponent"),
            # Two maps of one file name.
            ({"map_file": "maps/2v2/beginner.csv"}, "bc_build.scenarios[0].map_file"),
            ({"max_turns": 30}, "bc_build.scenarios[0].max_turns"),
        ],
    )
    def test_a_scenario_that_differs_is_a_difference(self, tmp_path, scenario, expected):
        ref = _scenario(max_turns=20)
        paths = _build_bc_group(tmp_path, [{}, {}], [[ref], [{**ref, **scenario}]])
        assert _check(paths)[0] == [f"s42 vs s1042: {expected}"]
        # What the collection gave is not a setting.
        paths = _build_bc_group(tmp_path / "outcome", [{}, {}], [[ref], [{**ref, "demo_wins": 0, "total_demos": 99}]])
        assert _check(paths)[0] == []

    def test_a_different_set_of_scenarios_is_a_difference(self, tmp_path):
        paths = _build_bc_group(tmp_path, [{}, {}], [None, [_scenario(), _scenario(name="second")]])
        assert _check(paths)[0] == ["s42 vs s1042: bc_build.scenarios (1 -> 2 entries)"]

    def test_a_build_that_recorded_no_settings_is_a_note_not_a_difference(self, tmp_path):
        """The base commit wrote an empty bc_config, and nothing under --skip-plots."""
        recorded = _build_bc_group(tmp_path / "one", [{}, {"n_epochs": 1}])
        unrecorded = _run(tmp_path / "one", 2042, "{run}/bc_warmstart.zip")
        differences, notes = _check([recorded[0], unrecorded])
        assert differences == []
        assert "BC build settings of s2042 not recorded (no bc_config in charts/bc/scenario_stats.json" in " ".join(notes)
        # The runs that recorded theirs are still compared.
        assert _check([*recorded, unrecorded])[0] == ["s42 vs s1042: bc_build.n_epochs"]

        base = [_run(tmp_path / "base", seed, "{run}/bc_warmstart.zip") for seed in (42, 1042)]
        _record_build(base[0], {})
        differences, notes = _check(base)
        assert differences == [] and any(n.startswith("BC build settings of s42, s1042 not recorded") for n in notes)

    def test_an_unreadable_record_is_named_and_the_rest_is_compared(self, tmp_path):
        paths = _build_bc_group(tmp_path, [{}, {"n_epochs": 1}])
        (paths[1] / "charts" / "bc" / "scenario_stats.json").write_text('{"bc_config": {', encoding="utf-8")
        differences, notes = _check(paths)
        assert differences == ["s42 vs s1042: bc_build.n_epochs"]  # from bc_training_stats.json
        assert any(n.startswith("s1042: charts/bc/scenario_stats.json") for n in notes)
        assert "bc_build.scenarios of s1042 not recorded; not compared" in notes

    def test_an_external_warm_start_is_not_compared_by_a_build_it_did_not_make(self, tmp_path):
        shared = tmp_path / "bc" / "bc_warmstart.zip"
        shared.parent.mkdir()
        shared.write_bytes(b"bc")
        paths = [_run(tmp_path / "g", seed, str(shared), build=False) for seed in (42, 1042)]
        _record_build(paths[1], _bc_config(paths[1], n_epochs=1))
        assert _check(paths) == ([], [])

    def test_summarize_seeds_fails_a_group_whose_builds_differ(self, tmp_path, monkeypatch, capsys):
        module = _summarize_seeds(monkeypatch)
        paths = _build_bc_group(tmp_path / "g", [{}, {"n_epochs": 1}])
        argv = [*map(str, paths), "--out-dir", str(tmp_path / "out"), "--quiet"]
        assert module.main(argv) == 1
        assert "s42 vs s1042: bc_build.n_epochs" in capsys.readouterr().err
        assert module.main([*argv, "--allow-mixed"]) == 0
