"""The trainers end a configuration or argument error in one line and exit 2; a failure in the run still exits 1.

Only ``train_bootstrap.py`` did. ``train_self_play.py``, ``train_feudal_rl.py``
and ``train_alphazero.py`` ended a ``--config`` file that did not load or
validate (a value out of range, an unknown or retired key, a file that is not
YAML or not there), and ``--strict``'s report of the fields the run does not
read, in an ``IgnoredConfigFieldError`` or ``ValueError`` traceback with exit
1; their own checks printed the whole usage text (dozens of lines) in front of
the error. A map file that does not exist and a device torch cannot parse
ended in a traceback (exit 1) once the run had created its directory. Now
each is ``<script>: error: <message>`` on stderr, exit 2, nothing written
(``reinforcetactics.rl.cli_config.usage_error``, ``check_run_inputs``).
``scripts/build_bc_warmstart.py`` is covered in tests/test_build_bc_warmstart.py.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINERS = ("train_self_play", "train_feudal_rl", "train_alphazero")
RUN_FUNCTION = {"train_self_play": "run_self_play", "train_feudal_rl": "run_feudal_rl", "train_alphazero": "run_alphazero"}
# Where each trainer creates its run directories.
RUN_DIR_FLAG = {"train_self_play": "--log-dir", "train_feudal_rl": "--log-dir", "train_alphazero": "--checkpoint-dir"}


def _load(name: str):
    spec = importlib.util.spec_from_file_location(
        f"{name}_usage_errors_under_test", REPO_ROOT / "scripts" / "train" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def trainers() -> dict:
    return {name: _load(name) for name in TRAINERS}


def _refused(trainers: dict, name: str, argv: list[str], capsys, monkeypatch) -> str:
    """The message of the usage error ``main(argv)`` ends in: exit 2, ``<prog>: error:`` on stderr, no traceback, no run."""
    module = trainers[name]

    def no_run(*args, **kwargs):
        raise AssertionError("the run started")

    monkeypatch.setattr(module, RUN_FUNCTION[name], no_run)
    capsys.readouterr()
    with pytest.raises(SystemExit) as stop:
        module.main(argv)
    assert stop.value.code == 2
    err = capsys.readouterr().err
    prefix = f"{module.build_parser().prog}: error: "
    assert err.startswith(prefix) and "Traceback" not in err and "usage:" not in err, err
    return err.removeprefix(prefix)


def _config(tmp_path: Path, content: dict | str) -> str:
    path = tmp_path / "config.yaml"
    path.write_text(content if isinstance(content, str) else yaml.safe_dump(content), encoding="utf-8")
    return str(path)


CONFIG_ERRORS = [
    pytest.param({"ppo": {"gamma": 1.5}}, "ppo.gamma must be in [0, 1]", id="value-out-of-range"),
    pytest.param({"bogus": 1}, "Unknown top-level keys: ['bogus']", id="unknown-top-level-key"),
    pytest.param({"env": {"no_such_field": 1}}, "Unknown keys in section 'env'", id="unknown-section-key"),
    pytest.param(
        {"ppo": {"purchase_explore_eps": 0.1}}, "ppo.purchase_explore_eps = 0.1: this option was removed", id="retired-key"
    ),
    pytest.param("env: [1\n", "while parsing a flow sequence", id="not-yaml"),
    pytest.param("- 1\n- 2\n", "must contain a mapping at the top level", id="not-a-mapping"),
]


@pytest.mark.parametrize("name", TRAINERS)
@pytest.mark.parametrize(("content", "message"), CONFIG_ERRORS)
def test_a_config_file_that_does_not_load_or_validate(trainers, name, tmp_path, capsys, monkeypatch, content, message):
    config = _config(tmp_path, content)
    error = _refused(trainers, name, ["--config", config], capsys, monkeypatch)
    assert config in error and message in error and error.count("\n") == 1, error


@pytest.mark.parametrize("name", TRAINERS)
def test_a_config_file_that_is_not_there(trainers, name, tmp_path, capsys, monkeypatch):
    missing = tmp_path / "missing.yaml"
    assert _refused(trainers, name, ["--config", str(missing)], capsys, monkeypatch) == f"Config file not found: {missing}\n"


@pytest.mark.parametrize("name", TRAINERS)
def test_strict_and_a_field_the_run_does_not_read(trainers, name, tmp_path, capsys, monkeypatch):
    config = _config(tmp_path, {"curriculum": {"max_retries": 2}})
    error = _refused(trainers, name, ["--config", config, "--strict"], capsys, monkeypatch)
    assert error.startswith(f"{config}: {name}.py") and "does not read 1 field(s)" in error
    assert "\n  curriculum.max_retries = 2  (read only by train_bootstrap.py)\n" in error
    assert error.endswith("Remove them from the config, or run without --strict to only warn.\n")


@pytest.mark.parametrize(
    ("name", "argv", "message"),
    [
        ("train_self_play", ["--gamma", "1.5"], "ppo.gamma must be in [0, 1]\n"),
        ("train_feudal_rl", ["--gamma", "1.5"], "ppo.gamma must be in [0, 1]\n"),
        ("train_alphazero", ["--lr", "-1"], "alphazero.lr must be > 0, got -1.0\n"),
        ("train_alphazero", ["--set", "alphazero.lr=-1"], "--set: alphazero.lr must be > 0, got -1.0\n"),
        ("train_alphazero", ["--set", "alphazero.lr=[1"], "--set: a value is not YAML ("),
        ("train_alphazero", ["--set", "ppo.gamma=0.9"], "--set ppo.gamma: train_alphazero.py does not read this field\n"),
        ("train_alphazero", ["--set", "alphazero.bogus=1"], "--set alphazero.bogus: not a config field\n"),
        ("train_self_play", ["--torch-threads", "0"], "--torch-threads must be >= 1\n"),
        ("train_feudal_rl", ["--torch-threads", "0"], "--torch-threads must be >= 1\n"),
        ("train_alphazero", ["--torch-threads", "0"], "--torch-threads must be >= 1\n"),
    ],
)
def test_a_value_on_the_command_line(trainers, name, argv, message, capsys, monkeypatch):
    """One line, without the usage text that used to come first (49 lines for train_self_play.py)."""
    error = _refused(trainers, name, argv, capsys, monkeypatch)
    assert error.startswith(message) and error.count("\n") == 1, error


MISSING_MAP = "maps/1v1/no_such_map.csv"


@pytest.mark.parametrize("name", TRAINERS)
@pytest.mark.parametrize("where", ["flag", "config"])
def test_a_map_file_that_does_not_exist(trainers, name, where, tmp_path, capsys, monkeypatch):
    """It ended in a traceback (exit 1) once the run had created its directory, recorded as failed."""
    given = (
        ["--map-file", MISSING_MAP] if where == "flag" else ["--config", _config(tmp_path, {"env": {"map_file": MISSING_MAP}})]
    )
    runs = tmp_path / "runs"
    error = _refused(trainers, name, [RUN_DIR_FLAG[name], str(runs), *given], capsys, monkeypatch)
    assert error.startswith(f"env.map_file: map file not found: {MISSING_MAP} (looked in ") and error.count("\n") == 1, error
    assert not runs.exists()


@pytest.mark.parametrize("name", ["train_self_play", "train_feudal_rl"])  # train_alphazero.py's --device has choices
@pytest.mark.parametrize("where", ["flag", "config"])
def test_a_device_torch_cannot_parse(trainers, name, where, tmp_path, capsys, monkeypatch):
    """A torch RuntimeError traceback (exit 1) once the run had created its directory; train_bootstrap.py's message."""
    given = (
        ["--device", "nosuchdevice"]
        if where == "flag"
        else ["--config", _config(tmp_path, {"ppo": {"device": "nosuchdevice"}})]
    )
    runs = tmp_path / "runs"
    error = _refused(trainers, name, [RUN_DIR_FLAG[name], str(runs), *given], capsys, monkeypatch)
    assert error == "ppo.device 'nosuchdevice' is not a torch device (expected auto, cpu, cuda, cuda:N or mps)\n"
    assert not runs.exists()


@pytest.mark.parametrize("strict", [[], ["--strict"]], ids=["", "strict"])
def test_feudal_refuses_another_action_space_in_one_line(trainers, tmp_path, capsys, monkeypatch, strict):
    """With --strict this was an IgnoredConfigFieldError traceback before the refusal was reached."""
    config = _config(tmp_path, {"env": {"action_space_type": "flat_discrete"}})
    error = _refused(trainers, "train_feudal_rl", ["--config", config, *strict], capsys, monkeypatch)
    assert "env.action_space_type" in error and "flat_discrete" in error


def test_alphazero_strict_on_an_unpaired_config(trainers, tmp_path, capsys, monkeypatch):
    """The report, as a usage error; it was a pairing warning twice and an IgnoredConfigFieldError traceback.

    No pairing warning at all now: AlphaZero reads neither setting, and the report names the one set.
    """
    config = _config(tmp_path, {"env": {"per_turn_potential": True}})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        error = _refused(trainers, "train_alphazero", ["--config", config, "--strict"], capsys, monkeypatch)
    assert not [w for w in caught if "must be set together" in str(w.message)]
    assert "\n  env.per_turn_potential = True" in error


@pytest.mark.parametrize("name", TRAINERS)
def test_a_failure_during_the_run_still_raises(trainers, name, tmp_path, monkeypatch):
    """A ValueError once the run has started is a failure (exit 1, recorded as failed), not a usage error."""
    module = trainers[name]

    def fail(*args, **kwargs):
        raise ValueError("failed during the run")

    # The first thing each run does inside its RunContext that is not bookkeeping.
    monkeypatch.setattr(module, "build_trainer" if name == "train_alphazero" else "_train", fail)
    runs = tmp_path / "runs"
    argv = [RUN_DIR_FLAG[name], str(runs), "--device", "cpu"]
    if name != "train_alphazero":
        argv += ["--map-file", str(REPO_ROOT / "maps" / "1v1" / "beginner.csv")]
    with pytest.raises(ValueError, match="failed during the run"):
        module.main(argv)
    (status,) = runs.glob("*/run_status.json")
    record = json.loads(status.read_text(encoding="utf-8"))
    assert record["status"] == "failed" and record["exit_code"] == 1


# Each spawn costs a couple of seconds of imports. The three trainers are run as a process once each, by
# test_the_process_writes_no_run_for_a_map_file_that_does_not_exist below, which checks the same exit
# code, prefix and single line on an error found later in the run; their missing --config is covered
# in-process (test_a_config_file_that_is_not_there).
SCRIPTS = [
    pytest.param("scripts/build_bc_warmstart.py", "--curriculum-config", id="build_bc_warmstart"),
]


@pytest.mark.parametrize(("script", "flag"), SCRIPTS)
def test_the_process_exits_2_with_one_line(tmp_path, script, flag):
    """As a process: the exit code, and the script's own name in front of the message (the trainers: below)."""
    argv = [sys.executable, script, flag, str(tmp_path / "missing.yaml")]
    if script.endswith("build_bc_warmstart.py"):
        argv += ["--scenarios", "configs/imitation/bc_skirmish_warmstart.yaml"]
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "SDL_VIDEODRIVER": "dummy", "MPLBACKEND": "Agg"}
    proc = subprocess.run(argv, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300, check=False)
    assert proc.returncode == 2, proc.stderr
    assert proc.stderr.startswith(f"{Path(script).name}: error: ") and len(proc.stderr.splitlines()) == 1, proc.stderr


@pytest.mark.parametrize("name", TRAINERS)
def test_the_process_writes_no_run_for_a_map_file_that_does_not_exist(tmp_path, name):
    """As a process, with nothing stubbed: self-play's record named a BrokenPipeError from its env workers."""
    runs = tmp_path / "runs"
    argv = [sys.executable, f"scripts/train/{name}.py", "--map-file", MISSING_MAP, RUN_DIR_FLAG[name], str(runs)]
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "SDL_VIDEODRIVER": "dummy", "MPLBACKEND": "Agg"}
    proc = subprocess.run(argv, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300, check=False)
    assert proc.returncode == 2, proc.stderr
    assert proc.stderr.startswith(f"{name}.py: error: env.map_file: map file not found: {MISSING_MAP}"), proc.stderr
    assert len(proc.stderr.splitlines()) == 1 and not runs.exists(), proc.stderr
