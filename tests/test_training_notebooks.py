"""Execute the training notebooks' setup and run-record cells without a notebook server."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from reinforcetactics.experiments.seed_runs import run_lock_held
from reinforcetactics.rl.bootstrap import load_recorded_config

ROOT = Path(__file__).resolve().parents[1]


def _cell(notebook, marker):
    cells = json.loads((ROOT / "notebooks" / f"{notebook}.ipynb").read_text())["cells"]
    (source,) = [
        "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code" and marker in "".join(cell["source"])
    ]
    return source


@pytest.mark.parametrize("notebook", ["ppo_bootstrap", "ppo_training", "feudal_rl_training"])
@pytest.mark.parametrize("start", ["checkout", "notebooks", "fresh"])
def test_setup_uses_checkout_and_assets(notebook, start, tmp_path, monkeypatch):
    repo = tmp_path / "reinforce-tactics"
    calls = []

    def make_checkout():
        (repo / "maps/1v1").mkdir(parents=True)
        (repo / "maps/1v1/starter.csv").touch()
        (repo / "pyproject.toml").touch()
        (repo / "notebooks").mkdir()

    def record_command(command, *, check):
        assert check
        calls.append(command)
        if command[:2] == ["git", "clone"]:
            assert command[-1] == str(repo)
            make_checkout()

    if start != "fresh":
        make_checkout()
    monkeypatch.chdir({"checkout": repo, "notebooks": repo / "notebooks", "fresh": tmp_path}[start])
    monkeypatch.setattr(subprocess, "run", record_command)
    monkeypatch.setattr(sys, "path", sys.path[:])

    setup = _cell(notebook, 'cwd / "reinforce-tactics"')
    for _ in range(2):
        exec(setup, {})
        assert Path.cwd() == repo
        assert Path("maps/1v1/starter.csv").is_file()
        assert calls[-1][:4] == [sys.executable, "-m", "pip", "install"]
    assert sum(c[0] == "git" for c in calls) == (start == "fresh")


@pytest.mark.parametrize("use_prior_config", [False, True])
def test_bootstrap_notebook_records_overrides_and_reopens(tmp_path, monkeypatch, use_prior_config):
    monkeypatch.chdir(ROOT)
    imports = _cell("ppo_bootstrap", "import CurriculumStalled,")
    configure = _cell("ppo_bootstrap", "RESUME_DIR = None")
    train = _cell("ppo_bootstrap", "result = run_curriculum(")
    first = {"SAVE_DIR": tmp_path, "USE_GOOGLE_DRIVE": False}
    exec(imports, first)
    if use_prior_config:
        prior_config = tmp_path / "resolved_config.yaml"
        first["save_config"](first["resolve_config"](first["load_config"]("configs/ppo/bootstrap.yaml")), prior_config)
        configure = configure.replace('Path("configs/ppo/bootstrap.yaml")', f"Path({str(prior_config)!r})")
    exec(configure, first)
    first["cfg"].ppo.gamma = 0.91
    run_dir = first["OUTPUT_DIR"]
    assert not (run_dir / "resolved_config.yaml").exists()
    if use_prior_config:
        assert (run_dir / "source_config.yaml").read_bytes() == prior_config.read_bytes()
    calls = []

    def interrupted(cfg, *, output_dir, resume):
        calls.append((cfg.ppo.gamma, output_dir, resume))
        assert run_lock_held(output_dir) is not False
        raise RuntimeError("interrupted")

    first["run_curriculum"] = interrupted
    with pytest.raises(RuntimeError, match="interrupted"):
        exec(train, first)
    assert not run_lock_held(run_dir)
    record = run_dir / "resolved_config.yaml"
    recorded = record.read_bytes()
    assert load_recorded_config(record).ppo.gamma == 0.91
    assert load_recorded_config(record).env.flat_action_version is not None

    reopened = {"SAVE_DIR": tmp_path, "USE_GOOGLE_DRIVE": False}
    exec(imports, reopened)
    exec(configure.replace("RESUME_DIR = None", f"RESUME_DIR = {str(run_dir)!r}"), reopened)
    reopened["run_curriculum"] = interrupted
    with pytest.raises(RuntimeError, match="interrupted"):
        exec(train, reopened)
    assert calls == [(0.91, run_dir, False), (0.91, run_dir, True)]
    assert record.read_bytes() == recorded
