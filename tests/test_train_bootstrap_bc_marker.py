"""A --build-bc run can be continued after a preemption (scripts/train/train_bootstrap.py).

``bc_warmstart.pending`` marks a run whose warm start is still being built.
The trainer removes it once ``resolved_config.yaml`` names the checkpoint,
but a bucket that only ever receives uploads kept it, so a resubmitted Vertex
seed restored the marker and ``--resume-if-exists`` refused the run with exit
1, on every retry. A marker beside a record that names the built warm start
is now a leftover, and a run stopped while the warm start was being built is
built again by the launcher's unchanged ``--resume-if-exists --build-bc``.
"""

import importlib.util
import signal
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "train" / "train_bootstrap.py"
MAP = str(REPO_ROOT / "maps" / "1v1" / "beginner.csv")
_CONFIG = {
    "env": {"n_envs": 1, "use_subprocess": False, "action_space_type": "multi_discrete"},
    "curriculum": {"stages": [{"name": "s", "map_file": MAP, "opponent": "noop", "max_timesteps": 100}]},
}
_COMMON = ["--device", "cpu", "--no-gcs", "--skip-plots", "--skip-videos", "--sanity-episodes", "0"]


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")  # the script setdefaults these two at import
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setattr(sys, "path", [*sys.path])
    spec = importlib.util.spec_from_file_location("train_bootstrap_bc_marker", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_bc_sanity_eval", lambda cfg, bc_model, charts_dir, bc_config: None)
    original = signal.getsignal(signal.SIGTERM)  # main() installs a process-wide handler
    yield module
    signal.signal(signal.SIGTERM, original)


@pytest.fixture
def harness(cli, monkeypatch, tmp_path):
    """The seed command of run_seeds.py, with the BC build and the curriculum replaced by stand-ins."""
    import reinforcetactics.rl.bootstrap as bootstrap

    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump(_CONFIG), encoding="utf-8")
    out = tmp_path / "benchmarks" / "bootstrap" / "run_s0"
    state: dict[str, Any] = {"builds": 0, "curriculum": [], "bc_fails": False, "training_fails": False}

    def build(cfg, output_dir, args):
        if state["bc_fails"]:
            raise RuntimeError("preempted while building the BC warm start")
        state["builds"] += 1
        checkpoint = Path(output_dir) / "bc_warmstart.zip"
        checkpoint.write_bytes(b"bc")
        cfg.warm_start_path = str(checkpoint)
        return None, None, None

    def run_curriculum(cfg, output_dir, **kwargs):
        state["curriculum"].append({"warm_start_path": cfg.warm_start_path, **kwargs})
        if state["training_fails"]:
            raise RuntimeError("preempted while training")
        return {"history": [], "final_model_path": None}

    monkeypatch.setattr(cli, "_bc_build", build)
    # The stand-in's checkpoint is not a model: the check that loads a warm start
    # stage 1 starts from (a resume without a checkpoint) has nothing to load.
    monkeypatch.setattr(cli, "_check_warm_start_loads", lambda cfg, stage, config_path: None)
    monkeypatch.setattr(bootstrap, "run_curriculum", run_curriculum)
    command = ["--config", str(config), "--output-dir", str(out), "--resume-if-exists", "--build-bc", *_COMMON]
    return cli, command, out, state


def test_the_launchers_command_continues_a_run_whose_warm_start_is_built(harness):
    """Its --config names no warm start and the record does; that is not a config change to refuse."""
    cli, command, out, state = harness
    state["training_fails"] = True
    with pytest.raises(RuntimeError, match="while training"):
        cli.main(command)
    state["training_fails"] = False
    assert cli.main(command) == 0
    assert state["builds"] == 1
    resumed = state["curriculum"][-1]
    assert resumed["resume"] is True and resumed["warm_start_path"] == str(out / "bc_warmstart.zip")


def test_a_marker_restored_beside_a_built_warm_start_does_not_refuse_the_resume(harness, capsys):
    cli, command, out, state = harness
    marker = out / cli.BC_PENDING_MARKER
    state["training_fails"] = True
    with pytest.raises(RuntimeError, match="while training"):
        cli.main(command)
    assert not marker.exists() and (out / "bc_warmstart.zip").is_file()
    # What a resubmitted job restores from a bucket that a sync during the BC
    # build wrote the marker to: the run as it stopped, and the marker again.
    marker.write_text("--build-bc started\n", encoding="utf-8")
    state["training_fails"] = False

    # The preflight neither refuses nor touches the directory.
    assert cli.main([*command, "--check-only"]) == 0
    assert marker.exists() and len(state["curriculum"]) == 1

    capsys.readouterr()
    assert cli.main(command) == 0
    printed = capsys.readouterr().out
    assert "interrupted run found; resuming it" in printed and "left over from a finished --build-bc" in printed
    assert not marker.exists()
    assert state["builds"] == 1  # the warm start is not built twice
    resumed = state["curriculum"][-1]
    assert resumed["resume"] is True and resumed["warm_start_path"] == str(out / "bc_warmstart.zip")


def test_a_run_stopped_during_the_bc_build_is_built_again_by_the_same_command(harness, capsys):
    cli, command, out, state = harness
    marker = out / cli.BC_PENDING_MARKER
    state["bc_fails"] = True
    with pytest.raises(RuntimeError, match="building the BC warm start"):
        cli.main(command)
    assert marker.exists() and state["curriculum"] == []

    # Without --build-bc nothing can build it: still refused, as a plain --resume is.
    without_bc = [arg for arg in command if arg != "--build-bc"]
    with pytest.raises(SystemExit, match="stopped before the BC warm start"):
        cli.main(without_bc)
    with pytest.raises(SystemExit, match="stopped before the BC warm start"):
        cli.main(["--resume", str(out), *_COMMON])
    assert marker.exists() and state["curriculum"] == []

    state["bc_fails"] = False
    capsys.readouterr()
    assert cli.main(command) == 0
    assert "stopped before its --build-bc warm start was built; building it again" in capsys.readouterr().out
    assert state["builds"] == 1 and not marker.exists()
    (started,) = state["curriculum"]
    assert "resume" not in started and started["warm_start_path"] == str(out / "bc_warmstart.zip")


def test_a_marker_beside_the_configs_own_warm_start_is_not_a_leftover(harness, tmp_path):
    """The record of a run stopped mid-build can name a warm start too: the config's, outside the run."""
    cli, command, out, state = harness
    marker = out / cli.BC_PENDING_MARKER
    elsewhere = tmp_path / "earlier_run" / "best_model.zip"
    elsewhere.parent.mkdir()
    elsewhere.write_bytes(b"other")
    config = Path(command[1])
    config.write_text(yaml.safe_dump({**_CONFIG, "warm_start_path": str(elsewhere)}), encoding="utf-8")
    state["bc_fails"] = True
    with pytest.raises(RuntimeError, match="building the BC warm start"):
        cli.main(command)
    assert marker.exists() and cli._built_bc_warm_start(out) is None
    with pytest.raises(SystemExit, match="stopped before the BC warm start"):
        cli.main(["--resume", str(out), *_COMMON])
    assert marker.exists()
