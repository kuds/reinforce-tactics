"""The replicate check of a --build-bc group (reinforcetactics/experiments/run_summary.py, review bcv-m1).

``train_bootstrap.py --build-bc`` builds the warm start in the run's own
directory and records that path, so every seed of a group records a
different ``warm_start_path``. The replicate check reported that as a config
difference, and ``summarize_seeds.py`` exited 1, for every --build-bc group.
A warm start in the run's own directory is now compared by its path there; a
warm start from elsewhere that differs between seeds is still a difference.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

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
    # A path through the run's name to a file the run does not hold is not the run's own.
    (paths[1] / "bc_warmstart.zip").unlink()
    assert _check(paths)[0] == ["s42 vs s1042: warm_start_path"]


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
    monkeypatch.setattr(sys, "path", [*sys.path])
    spec = importlib.util.spec_from_file_location("summarize_seeds_bc", REPO_ROOT / "scripts" / "eval" / "summarize_seeds.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    paths = [_run(tmp_path / "g", seed, "{run}/bc_warmstart.zip") for seed in (42, 1042)]
    out = tmp_path / "out"
    assert module.main([*map(str, paths), "--out-dir", str(out), "--quiet"]) == 0
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "| replicate check | ok" in report and "a warm start in the run's own directory" in report
