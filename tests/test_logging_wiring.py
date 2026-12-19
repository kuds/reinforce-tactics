"""Entry points, worker processes and child processes wired to reinforcetactics.logsetup (docs/logging.md).

tests/test_logsetup.py covers the module; this file checks how each caller
uses it (docs/REVIEW_logging_design_2026-12-18.md section 7.1): the level an
entry point defaults to, where and when it opens its log file, the context
its records carry, and what it hands to worker and child processes.
tests/test_logging_conventions.py checks the same wiring statically.

Training, SubprocVecEnv and the process pools are replaced by stand-ins, so
nothing trains and no worker process starts. Only run_local's child and
submit_vertex_job.sh run as subprocesses: they are what is being launched.
The conftest fixture sets RT_LOG_FILES=0; tests that expect a file set it to 1.
"""

from __future__ import annotations

import ast
import collections
import concurrent.futures
import functools
import importlib.util
import json
import logging
import os
import re
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import yaml

from reinforcetactics import logsetup
from tests.test_curriculum_recovery import _cfg, _Env, _fake_evaluate, _ScriptedModel, _stage
from tests.test_train_bootstrap_cli import _argv as _bootstrap_argv

ROOT = Path(__file__).resolve().parents[1]
STARTER = str(ROOT / "maps" / "1v1" / "starter.csv")
STAMP = r"\d{8}T\d{6}Z"
PID = str(os.getpid())


class _Configured(BaseException):
    """Raised just after an entry point's configure_logging() (a BaseException: ``except Exception`` lets it by)."""


class _Stop(BaseException):
    """Raised by a stand-in for the heavy step after the part a test checks."""


@pytest.fixture
def files(monkeypatch):
    """Allow log files in this test (conftest turns them off)."""
    monkeypatch.setenv("RT_LOG_FILES", "1")


@pytest.fixture
def restore_signal_handlers():
    """train_bootstrap.py and vertex_train.py install process-wide SIGTERM/SIGINT handlers."""
    saved = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    yield
    for signum, handler in saved.items():
        signal.signal(signum, handler)


def _load_script(monkeypatch, relative: str, name: str | None = None):
    """Run a script file as a module named ``name`` (default ``<stem>_under_test``).

    It is registered in sys.modules (dataclasses look their module up there),
    and the sys.path entries and environment defaults scripts set at import
    are put back afterwards, as is the registration.
    """
    monkeypatch.setattr(sys, "path", [*sys.path])
    for variable, value in (("SDL_VIDEODRIVER", "dummy"), ("MPLBACKEND", "Agg"), ("OMP_NUM_THREADS", "1")):
        monkeypatch.setenv(variable, os.environ.get(variable, value))
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # reproduce.py sets these too
        monkeypatch.setenv(variable, os.environ.get(variable, "1"))
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(name or f"{path.stem}_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _read(path: Path) -> str:
    for handler in logging.getLogger().handlers:
        if getattr(handler, "_rt_owned", False):
            handler.flush()
    return path.read_text(encoding="utf-8")


def _only_file(directory: Path, pattern: str) -> Path:
    found = sorted(directory.iterdir()) if directory.is_dir() else []
    assert len(found) == 1 and re.fullmatch(pattern, found[0].name), found
    return found[0]


def _early_buffers() -> list[logging.Handler]:
    return [h for h in logging.getLogger().handlers if isinstance(h, logsetup._EarlyBuffer)]


_LINE = re.compile(r"\S+ [A-Z]+ \S+ \[(?P<context>[^\]]*)\]: (?P<message>.*)")


def _records(text: str) -> list[tuple[dict[str, str], str]]:
    """(context, first line of the message) for each record of a text log file."""
    found = []
    for line in text.splitlines():
        match = _LINE.fullmatch(line)
        if match:  # not a message's second line or a traceback
            found.append((dict(field.split("=", 1) for field in match["context"].split()), match["message"]))
    return found


def _assert_run_log_open() -> None:
    """What a stand-in for a long step checks first: its records go to the run log as they happen.

    The early buffer would replay them into a file opened only after the
    step, so the file's content alone cannot tell.
    """
    path = logsetup.current_log_file()
    assert path is not None and path.is_file(), path


# ----------------------------------------------------------------------------- each entry point's default

# (script, its arguments, default level, opens a run log later). ``None``: the
# script takes no options of its own, so RT_LOG_LEVEL is its only knob. A
# script with subcommands has a row for each.
ENTRY_POINTS = [
    ("scripts/train/train_bootstrap.py", [], "INFO", True),
    ("scripts/train/train_self_play.py", [], "INFO", True),
    ("scripts/train/train_alphazero.py", [], "INFO", True),
    ("scripts/train/train_feudal_rl.py", [], "INFO", True),
    ("scripts/train/run_seeds.py", ["launch"], "INFO", False),
    ("scripts/train/run_seeds.py", ["status", "--group-manifest", "seed_group.json"], "INFO", False),
    ("scripts/train/run_seeds.py", ["fetch", "--group-manifest", "seed_group.json"], "INFO", False),
    ("scripts/cloud/vertex_train.py", None, "INFO", True),
    ("scripts/tournament.py", [], "INFO", True),
    ("docker/tournament/run_tournament.py", [], "INFO", True),
    ("scripts/build_bc_warmstart.py", [], "INFO", False),
    ("scripts/ab_feudal_ar.py", [], "INFO", False),
    ("scripts/eval/bot_ladder.py", [], "WARNING", False),
    ("scripts/eval/difficulty_report.py", ["ladder.json"], "WARNING", False),
    ("scripts/eval/round_robin_report.py", ["ladder.json"], "WARNING", False),
    ("scripts/eval/evaluate_checkpoint.py", ["--config", "c.yaml", "--stage", "s", "--output", "o.json"], "WARNING", False),
    ("scripts/eval/summarize_seeds.py", [], "WARNING", False),
    ("scripts/eval_agent.py", ["--model", "m.zip"], "WARNING", False),
    (
        "benchmarks/ppo_advanced_bridge/reproduce.py",
        ["train", "--arm", "control", "--seed", "1", "--checkpoint", "c.zip", "--out", "o"],
        "ERROR",
        False,
    ),
    ("benchmarks/ppo_advanced_bridge/reproduce.py", ["eval", "--checkpoint", "c.zip", "--out", "o"], "ERROR", False),
    ("benchmarks/ppo_advanced_bridge/reproduce.py", ["ablate", "--checkpoint", "c.zip", "--out", "o"], "ERROR", False),
    ("examples/llm_bot_demo.py", None, "INFO", False),
    ("examples/train_with_action_masking.py", [], "INFO", False),
    ("examples/train_with_bc_warmstart.py", [], "INFO", False),
]
_ROWS_PER_SCRIPT = collections.Counter(script for script, *_ in ENTRY_POINTS)
ENTRY_POINT_IDS = [
    f"{script} {argv[0]}" if argv and _ROWS_PER_SCRIPT[script] > 1 else script for script, argv, *_ in ENTRY_POINTS
]


def _calls_configure_logging(source: str) -> bool:
    """Whether ``source`` calls logsetup.configure_logging, under whatever name it was imported."""
    tree = ast.parse(source)
    modules: set[str] = set()  # names bound to the logsetup module
    functions: set[str] = set()  # names bound to configure_logging itself
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):  # import reinforcetactics.logsetup as ls
            modules |= {a.asname for a in node.names if a.name == "reinforcetactics.logsetup" and a.asname}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "reinforcetactics":
            modules |= {a.asname or a.name for a in node.names if a.name == "logsetup"}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "reinforcetactics.logsetup":
            functions |= {a.asname or a.name for a in node.names if a.name == "configure_logging"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id in functions:
            return True
        if isinstance(func, ast.Attribute) and func.attr == "configure_logging":
            owner = func.value
            if isinstance(owner, ast.Name) and owner.id in modules:
                return True
            if isinstance(owner, ast.Attribute) and owner.attr == "logsetup" and _is_package_name(owner.value):
                return True  # import reinforcetactics.logsetup; reinforcetactics.logsetup.configure_logging()
    return False


def _is_package_name(node: ast.expr) -> bool:
    return isinstance(node, ast.Name) and node.id == "reinforcetactics"


@pytest.mark.parametrize(
    ("source", "configures"),
    [
        ("from reinforcetactics import logsetup\nlogsetup.configure_logging()", True),
        ("from reinforcetactics import logsetup as ls\nls.configure_logging()", True),
        ("import reinforcetactics.logsetup as ls\nls.configure_logging()", True),
        ("import reinforcetactics.logsetup\nreinforcetactics.logsetup.configure_logging()", True),
        ("from reinforcetactics.logsetup import configure_logging\nconfigure_logging()", True),
        ("from reinforcetactics.logsetup import configure_logging as setup\nsetup()", True),
        ('"""Call logsetup.configure_logging( first."""\nfrom reinforcetactics import logsetup', False),
        ("from reinforcetactics import logsetup\nlogsetup.notebook()", False),
    ],
)
def test_the_configure_search_sees_every_import_form(source, configures):
    assert _calls_configure_logging(source) is configures


def test_the_table_lists_every_script_that_configures_logging():
    found = {
        path.relative_to(ROOT).as_posix()
        for top in ("scripts", "examples", "docker", "benchmarks")
        for path in (ROOT / top).rglob("*.py")
        if "__pycache__" not in path.parts and _calls_configure_logging(path.read_text(encoding="utf-8"))
    }
    assert found == {script for script, *_ in ENTRY_POINTS}


@pytest.mark.parametrize("asked", [False, True], ids=["default", "asked"])
@pytest.mark.parametrize(("script", "argv", "default", "opens_file"), ENTRY_POINTS, ids=ENTRY_POINT_IDS)
def test_entry_point_configures_logging_with_its_default(
    script, argv, default, opens_file, asked, monkeypatch, files, restore_signal_handlers
):
    """Its default level, ``--log-level`` (or RT_LOG_LEVEL) over it, the early buffer only before a run log, the hooks.

    A script's own logger is ``reinforcetactics.scripts.<stem>``, so its INFO
    records are kept: a ``__main__`` logger sat under root's WARNING.
    """
    if script in ("scripts/eval/difficulty_report.py", "scripts/eval/round_robin_report.py"):
        _load_script(monkeypatch, "scripts/eval/bot_ladder.py", "bot_ladder")
        _load_script(monkeypatch, "scripts/eval/difficulty_report.py", "difficulty_report")
    module = _load_script(monkeypatch, script)
    configure = logsetup.configure_logging

    def configure_then_stop(*args, **kwargs):
        configure(*args, **kwargs)
        raise _Configured

    monkeypatch.setattr(logsetup, "configure_logging", configure_then_stop)
    arguments = list(argv or [])
    source = "default"
    if asked and argv is None:
        monkeypatch.setenv("RT_LOG_LEVEL", "DEBUG")
        source = "env"
    elif asked:
        arguments += ["--log-level", "DEBUG"]  # after the subcommand, where run_seeds and reproduce take it
        source = "flag"
    monkeypatch.setattr(sys, "argv", [Path(script).name, *arguments])

    with pytest.raises(_Configured):
        module.main()

    described = logsetup.describe()
    assert described["levels"] == {"reinforcetactics": "DEBUG" if asked else default}
    assert described["level_source"] == source
    assert bool(_early_buffers()) == opens_file
    assert described["excepthook"] and described["warnings_hook"]
    logger = getattr(module, "logger", None)
    if logger is not None:
        assert logger.name == f"reinforcetactics.scripts.{Path(script).stem}"
        assert logger.getEffectiveLevel() == (logging.DEBUG if asked else getattr(logging, default))


# ----------------------------------------------------------------------------- train_bootstrap.py


@pytest.fixture
def train_bootstrap(monkeypatch, restore_signal_handlers):
    module = _load_script(monkeypatch, "scripts/train/train_bootstrap.py")
    monkeypatch.setattr(module, "_maybe_upload", lambda output_dir, args: None)
    return module


def _curriculum_that_logs(cfg, output_dir):
    _assert_run_log_open()
    logging.getLogger("reinforcetactics.rl.bootstrap").info("curriculum stand-in ran")
    return {"history": [], "final_model_path": None}


def test_train_bootstrap_check_only_opens_no_log_file(train_bootstrap, tmp_path, files):
    output_dir = tmp_path / "theirs"
    output_dir.mkdir()
    assert train_bootstrap.main([*_bootstrap_argv(output_dir), "--check-only"]) == 0
    assert list(output_dir.iterdir()) == []
    assert logsetup.current_log_file() is None


def test_train_bootstrap_refused_run_opens_no_log_file(train_bootstrap, tmp_path, files):
    output_dir = tmp_path / "theirs"
    output_dir.mkdir()
    with pytest.raises(SystemExit, match="both set the seed"):
        train_bootstrap.main([*_bootstrap_argv(output_dir), "--seed", "1", "--set", "seed=2"])
    assert list(output_dir.iterdir()) == []
    assert logsetup.current_log_file() is None


@pytest.mark.skipif(sys.platform == "win32", reason="fcntl")
def test_train_bootstrap_refused_by_another_trainers_lock_opens_no_log_file(train_bootstrap, monkeypatch, tmp_path, files):
    """The run dir's lock comes before the run log: a second trainer leaves the first one's directory alone."""
    import fcntl

    from reinforcetactics.experiments import seed_runs as sr

    # One attempt, not five 0.2 s apart: the holder below never lets go.
    monkeypatch.setattr(sr, "acquire_run_lock", functools.partial(sr.acquire_run_lock, attempts=1))
    output_dir = tmp_path / "theirs"
    output_dir.mkdir()
    fd = os.open(output_dir / sr.RUN_LOCK, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # another trainer, still running there
        with pytest.raises(SystemExit, match="in use by another process"):
            train_bootstrap.main(_bootstrap_argv(output_dir))
    finally:
        os.close(fd)
    assert [p.relative_to(output_dir).as_posix() for p in sorted(output_dir.rglob("*"))] == [sr.RUN_LOCK]
    assert logsetup.current_log_file() is None


def test_train_bootstrap_writes_its_run_log_with_run_and_seed(train_bootstrap, monkeypatch, tmp_path, files):
    import reinforcetactics.rl.bootstrap as bootstrap

    monkeypatch.setattr(bootstrap, "run_curriculum", _curriculum_that_logs)
    output_dir = tmp_path / "run"
    assert train_bootstrap.main([*_bootstrap_argv(output_dir), "--seed", "5"]) == 0

    log = _only_file(output_dir / "logs", rf"train\.{STAMP}\.p{PID}\.log")
    assert f"INFO reinforcetactics.rl.bootstrap [pid={PID} run=run seed=5]: curriculum stand-in ran" in _read(log)
    assert logsetup.current_context() == {"run": "run", "seed": 5}


def test_train_bootstrap_under_the_launcher_writes_json_events_named_by_run_and_seed(
    train_bootstrap, monkeypatch, tmp_path, files
):
    """run_local captures the console into the run's logs/; the trainer's own file is then JSON events.

    The run and seed the launcher passed down win over the directory name and the config's seed.
    """
    import reinforcetactics.rl.bootstrap as bootstrap

    monkeypatch.setattr(bootstrap, "run_curriculum", _curriculum_that_logs)
    monkeypatch.setenv("RT_LOG_CONTEXT", json.dumps({"run": "g_s3", "seed": 3}))
    monkeypatch.setenv("RT_LOG_CAPTURED", "1")
    output_dir = tmp_path / "local"
    assert train_bootstrap.main([*_bootstrap_argv(output_dir), "--seed", "4"]) == 0

    events = _only_file(output_dir / "logs", rf"events\.{STAMP}\.g_s3-s3\.p{PID}\.jsonl")
    records = [json.loads(line) for line in _read(events).splitlines()]
    (ran,) = [r for r in records if r["message"] == "curriculum stand-in ran"]
    assert (ran["severity"], ran["logger"], ran["run"], ran["seed"]) == ("INFO", "reinforcetactics.rl.bootstrap", "g_s3", 3)


def test_curriculum_records_carry_stage_index_and_attempt(monkeypatch, tmp_path):
    """Set before a stage's envs are built (their workers take it from there); a retry bumps the attempt."""
    monkeypatch.setattr("reinforcetactics.rl.callbacks.evaluate_model", _fake_evaluate)
    from reinforcetactics.rl.bootstrap import run_curriculum

    cfg = _cfg(_stage("a"), _stage("b"))
    programs = {"a": [[0.4, 0.95, 0.3, 0.2], [0.95, 0.95]], "b": [[0.95, 0.95]]}
    built = []  # (stage, context) per train env built
    learned = []  # context per learn()

    class Model(_ScriptedModel):
        def learn(self, *args, **kwargs):
            learned.append(logsetup.current_context())
            return super().learn(*args, **kwargs)

    def train_env(stage, cfg_arg):
        built.append((stage.name, logsetup.current_context()))
        return _Env()

    logsetup.set_context(run="r")
    run_curriculum(
        cfg,
        tmp_path,
        train_env_factory=train_env,
        eval_env_factory=lambda stage, c: _Env(),
        model_factory=lambda vec_env, c, output_dir: Model(programs, ["a", "b"]),
    )

    first_build = {name: context for name, context in reversed(built)}
    assert first_build == {
        "a": {"run": "r", "stage": "a", "stage_index": 0},
        "b": {"run": "r", "stage": "b", "stage_index": 1},
    }
    assert [(c["stage"], c["stage_index"], c["attempt"]) for c in learned] == [("a", 0, 0), ("a", 0, 1), ("b", 1, 0)]
    assert logsetup.current_context() == {"run": "r"}  # the scope ended with run_curriculum


# ----------------------------------------------------------------------------- run_seeds.py and Vertex


def test_run_local_passes_level_context_and_capture_to_the_child(tmp_path, files):
    """The child's own run log becomes JSON events tagged with the run and seed.

    What run_local sets wins over stale RT_LOG_* values in the spec's env (a
    launcher started by another launcher inherits its parent's), and the
    spec's env is left as it was.
    """
    from reinforcetactics.experiments import seed_runs as sr

    child = tmp_path / "child.py"
    child.write_text(
        "import json, logging, os, sys\n"
        "from pathlib import Path\n"
        "from reinforcetactics import logsetup\n"
        "logsetup.configure_logging()\n"
        "logsetup.add_log_file(Path(sys.argv[1]) / 'logs', 'train')\n"
        "logging.getLogger('reinforcetactics.child').debug('child started')\n"
        "env = {k: v for k, v in os.environ.items() if k.startswith('RT_LOG_')}\n"
        "Path(sys.argv[1], 'env.json').write_text(json.dumps(env))\n"
    )
    stale = {"RT_LOG_CONTEXT": json.dumps({"run": "outer", "seed": 1}), "RT_LOG_CAPTURED": "0"}
    base = {**os.environ, "PYTHONPATH": str(ROOT), **stale}
    env = sr.build_child_env(None, None, base=base)
    sent = dict(env)
    run_dir = tmp_path / "g_s7"
    logsetup.configure_logging("DEBUG", log_file=False)

    def make_spec(seed: int, slot: int) -> sr.ChildSpec:
        return sr.ChildSpec(seed=seed, run_dir=run_dir, cmd=[sys.executable, str(child), str(run_dir)], env=env, cwd=tmp_path)

    result = sr.run_local([7], make_spec, tee=False, handle_signals=False, poll_interval=0.05)

    assert result.exit_codes == {7: 0}
    assert env == sent
    seen = json.loads((run_dir / "env.json").read_text())
    assert json.loads(seen["RT_LOG_CONTEXT"]) == {"run": "g_s7", "seed": 7}
    assert (seen["RT_LOG_LEVEL"], seen["RT_LOG_CAPTURED"]) == ("DEBUG", "1")
    (events,) = (run_dir / "logs").glob("events.*")
    assert re.fullmatch(rf"events\.{STAMP}\.g_s7-s7\.p\d+\.jsonl", events.name)
    (started,) = [json.loads(line) for line in events.read_text().splitlines() if "child started" in line]
    assert (started["severity"], started["run"], started["seed"]) == ("DEBUG", "g_s7", 7)


GROUP = "20261218_120000_t"


def test_vertex_submission_names_run_seed_and_job_and_forwards_a_chosen_level():
    from reinforcetactics.experiments import seed_runs as sr

    kwargs = {"group": GROUP, "seed": 7, "config": "c.yaml", "device": "cpu", "passthrough": [], "bucket": "gs://bkt"}
    env, _ = sr.vertex_submission(**kwargs)
    assert json.loads(env["RT_LOG_CONTEXT"]) == {"job": "rt-t-20261218-120000-s7", "run": f"{GROUP}_s7", "seed": 7}
    assert "RT_LOG_LEVEL" not in env and "RT_LOG_CAPTURED" not in env
    logsetup.configure_logging("DEBUG,reinforcetactics.rl=INFO", log_file=False)
    env, _ = sr.vertex_submission(**kwargs)
    assert env["RT_LOG_LEVEL"] == "DEBUG,reinforcetactics.rl=INFO"


@pytest.mark.skipif(sys.platform == "win32", reason="bash")
def test_submit_script_puts_the_logging_variables_into_the_job(tmp_path):
    from reinforcetactics.experiments import seed_runs as sr

    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    capture = tmp_path / "job.yaml"
    gcloud = fakebin / "gcloud"
    gcloud.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == config ]]; then echo proj; exit 0; fi\n'
        'for a in "$@"; do case "$a" in --config=*) cp "${a#--config=}" "' + str(capture) + '";; esac; done\n'
        'echo "CustomJob [projects/123/locations/us-central1/customJobs/456] is submitted successfully." >&2\n'
    )
    gcloud.chmod(0o755)
    logsetup.configure_logging("DEBUG", log_file=False)
    job_env, argv = sr.vertex_submission(
        group=GROUP, seed=7, config="c.yaml", device="cpu", passthrough=[], bucket="gs://bkt", git_commit=None
    )
    inherited = {
        k: v for k, v in os.environ.items() if k not in ("PROJECT_ID", "REGION", "IMAGE_URI", "SYNC_DIRS", "SERVICE_ACCOUNT")
    }
    env = {**inherited, **job_env, "PATH": f"{fakebin}:{os.environ['PATH']}", "TAG": "abc1234"}
    subprocess.run(["bash", str(ROOT / argv[1]), *argv[2:]], env=env, capture_output=True, text=True, check=True, cwd=tmp_path)

    container = yaml.safe_load(capture.read_text())["workerPoolSpecs"][0]["containerSpec"]
    env_vars = {e["name"]: e["value"] for e in container["env"]}
    assert env_vars["RT_LOG_LEVEL"] == "DEBUG"
    assert json.loads(env_vars["RT_LOG_CONTEXT"]) == json.loads(job_env["RT_LOG_CONTEXT"])


def test_vertex_train_logs_into_logs_and_hands_level_and_context_to_the_child(
    monkeypatch, tmp_path, files, restore_signal_handlers
):
    vertex_train = _load_script(monkeypatch, "scripts/cloud/vertex_train.py")
    monkeypatch.chdir(tmp_path)
    for name in ("GCS_OUTPUT_URI", "AIP_MODEL_DIR", "GCS_RESTORE_DIRS"):
        monkeypatch.delenv(name, raising=False)
    # As Vertex starts the container: the submitter's level and context, and the job's id.
    monkeypatch.setenv("RT_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("RT_LOG_CONTEXT", json.dumps({"run": "g_s42", "seed": 42}))
    monkeypatch.setenv("CLOUD_ML_JOB_ID", "987")
    child = (
        "import json, os, pathlib; "
        "pathlib.Path('child_env.json').write_text(json.dumps({k: v for k, v in os.environ.items() if k.startswith('RT_LOG_')})); "
        "pathlib.Path('child_saw.json').write_text(json.dumps(sorted(p.name for p in pathlib.Path('logs').iterdir())))"
    )
    monkeypatch.setattr(sys, "argv", ["vertex_train.py", sys.executable, "-c", child])

    assert vertex_train.main() == 0

    seen = json.loads((tmp_path / "child_env.json").read_text())
    assert json.loads(seen["RT_LOG_CONTEXT"]) == {"job": "987", "run": "g_s42", "seed": 42}
    assert seen["RT_LOG_LEVEL"] == "DEBUG" and "RT_LOG_CAPTURED" not in seen
    log = _only_file(tmp_path / "logs", rf"vertex_train\.{STAMP}\.g_s42-s42\.p{PID}\.log")
    assert json.loads((tmp_path / "child_saw.json").read_text()) == [log.name]  # open before the child started
    expected = (
        f"INFO reinforcetactics.scripts.vertex_train [pid={PID} run=g_s42 seed=42 job=987]: Running: {sys.executable} -c"
    )
    assert expected in _read(log)


# ----------------------------------------------------------------------------- tournaments


class _IdleBot:
    """Logs its move, then returns without ending its turn, so the runner logs a warning and ends it."""

    def __init__(self, game_state, player: int) -> None:
        self.game_state = game_state
        self.player = player

    def take_turn(self) -> None:
        logging.getLogger("reinforcetactics.tests.idle_bot").info(
            "player %d plays turn %d", self.player, self.game_state.turn_number
        )


@pytest.mark.parametrize("concurrent", [1, 2], ids=["sequential", "concurrent"])
def test_tournament_records_carry_game_turn_and_player(concurrent, monkeypatch, tmp_path, files):
    """A bot's records name its game, turn and player, on whichever thread plays the game.

    The runner's own lines about a game (its start, its result) name the game
    too; its other lines are in no game.
    """
    from reinforcetactics.tournament import BotDescriptor, MapConfig, TournamentConfig, TournamentRunner
    from reinforcetactics.tournament import runner as runner_module

    monkeypatch.setattr(
        runner_module, "create_bot_instance", lambda descriptor, game_state, player, **kwargs: _IdleBot(game_state, player)
    )
    logsetup.configure_logging()
    logsetup.set_context(tournament="t1")
    path = logsetup.add_log_file(tmp_path / "logs", "tournament")
    assert path is not None
    config = TournamentConfig(
        name="t",
        maps=[MapConfig(path=STARTER, max_turns=2)],
        games_per_side=1,
        save_replays=False,
        output_dir=str(tmp_path / "out"),
        concurrent_games=concurrent,
    )
    TournamentRunner(config).run([BotDescriptor.simple_bot("A"), BotDescriptor.simple_bot("B")])

    records = _records(_read(path))
    plays = [(context, message) for context, message in records if " plays turn " in message]
    stalls = [(context, message) for context, message in records if "without ending turn" in message]
    assert plays and stalls
    for context, message in plays:  # "player P plays turn T"
        player, turn = re.findall(r"\d+", message)
        assert (context.get("player"), context.get("turn")) == (player, turn), (context, message)
    for context, message in stalls:
        assert f"(player {context.get('player')})" in message, (context, message)
    games = {context["game"] for context, _ in plays}
    assert len(games) == 2 and {context["game"] for context, _ in stalls} == games
    on_pool_threads = {context.get("thread", "MainThread").startswith("ThreadPoolExecutor") for context, _ in plays + stalls}
    assert on_pool_threads == {concurrent > 1}

    about_a_game = r"  \[\d/2\] [AB] vs [AB]: .*" if concurrent > 1 else r"  Game \d/2: [AB] vs [AB]|    Result: .*"
    lines_about_games = [context for context, message in records if re.fullmatch(about_a_game, message)]
    assert len(lines_about_games) == (2 if concurrent > 1 else 4)
    assert all("thread" not in context and context["tournament"] == "t1" for context in lines_about_games)
    assert {context.get("game") for context in lines_about_games} == games
    (schedule,) = [context for context, message in records if message.startswith("Schedule:")]
    assert schedule == {"pid": PID, "tournament": "t1"}  # the runner's own thread, in no game
    assert logsetup.current_context() == {"tournament": "t1"}


def test_a_concurrent_game_that_fails_is_named_on_its_error_line(monkeypatch, tmp_path, files):
    """The concurrent runner's 'Error in game' line carries the failed game's id, like that game's own records."""
    from reinforcetactics.tournament import BotDescriptor, MapConfig, TournamentConfig, TournamentRunner
    from reinforcetactics.tournament import runner as runner_module

    monkeypatch.setattr(
        runner_module, "create_bot_instance", lambda descriptor, game_state, player, **kwargs: _IdleBot(game_state, player)
    )
    play_game = TournamentRunner._play_game

    def first_game_fails(self, scheduled_game):
        if scheduled_game.game_id == 0:
            raise RuntimeError("board on fire")
        return play_game(self, scheduled_game)

    monkeypatch.setattr(TournamentRunner, "_play_game", first_game_fails)
    logsetup.configure_logging()
    logsetup.set_context(tournament="t1")
    path = logsetup.add_log_file(tmp_path / "logs", "tournament")
    assert path is not None
    config = TournamentConfig(
        name="t",
        maps=[MapConfig(path=STARTER, max_turns=2)],
        games_per_side=1,
        save_replays=False,
        output_dir=str(tmp_path / "out"),
        concurrent_games=2,
    )
    TournamentRunner(config).run([BotDescriptor.simple_bot("A"), BotDescriptor.simple_bot("B")])

    records = _records(_read(path))
    (error,) = [context for context, message in records if message == "  Error in game 0: board on fire"]
    assert error == {"pid": PID, "tournament": "t1", "game": "0"}
    assert {context.get("game") for context, message in records if " plays turn " in message} == {"1"}


class _RunnerStandIn:
    def __init__(self, config):
        self.config = config

    def run(self, bots):
        _assert_run_log_open()
        logging.getLogger("reinforcetactics.tournament.runner").info("stand-in played %d bots", len(bots))

    def export_results(self, *args):
        return {}


@pytest.fixture
def tournament_script(monkeypatch):
    from reinforcetactics.tournament import BotDescriptor

    module = _load_script(monkeypatch, "scripts/tournament.py")
    monkeypatch.setattr(module, "discover_all_bots", lambda **kwargs: [BotDescriptor.simple_bot("SimpleBot")])
    monkeypatch.setattr(module, "TournamentRunner", _RunnerStandIn)
    return module


def test_tournament_script_refusing_a_missing_map_opens_no_log_file(tournament_script, monkeypatch, tmp_path, files):
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["tournament.py", "--map", str(tmp_path / "nope.csv"), "--output-dir", str(out)])
    with pytest.raises(SystemExit) as exited:
        tournament_script.main()
    assert exited.value.code == 1
    assert not out.exists() and logsetup.current_log_file() is None


def test_tournament_script_logs_into_its_output_dir(tournament_script, monkeypatch, tmp_path, files):
    out = tmp_path / "out"
    argv = ["tournament.py", "--map", STARTER, "--output-dir", str(out), "--test", "--no-llm", "--no-models"]
    monkeypatch.setattr(sys, "argv", argv)
    tournament_script.main()

    text = _read(_only_file(out / "logs", rf"tournament\.{STAMP}\.p{PID}\.log"))
    # From before the file was opened (the early buffer), so without the tournament yet.
    assert f"INFO reinforcetactics.scripts.tournament [pid={PID}]: Added SimpleBot2 (test bot)" in text
    assert f"INFO reinforcetactics.tournament.runner [pid={PID} tournament=out]: stand-in played 2 bots" in text
    assert f"[pid={PID} tournament=out]: \nTournament completed successfully!" in text


def _refused_as_before(caplog, exited) -> None:
    """The runner refused the config, as it did before the script opened run logs: the same error, exit code 1."""
    assert exited.value.code == 1
    failed = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Tournament failed")]
    assert failed == ["Tournament failed: Invalid configuration: games_per_side must be at least 1"]


def test_tournament_script_with_a_config_the_runner_refuses_opens_no_log_file(
    tournament_script, monkeypatch, tmp_path, files, caplog
):
    from reinforcetactics.tournament import TournamentRunner

    monkeypatch.setattr(tournament_script, "TournamentRunner", TournamentRunner)  # the real one validates in run()
    out = tmp_path / "out"
    argv = ["tournament.py", "--map", STARTER, "--output-dir", str(out), "--test", "--no-llm", "--no-models"]
    monkeypatch.setattr(sys, "argv", [*argv, "--games-per-side", "0"])
    with pytest.raises(SystemExit) as exited:
        tournament_script.main()

    _refused_as_before(caplog, exited)
    assert not (out / "logs").exists() and logsetup.current_log_file() is None
    assert "tournament" not in logsetup.current_context()


def _docker_config(tmp_path: Path, **tournament) -> Path:
    """A docker/tournament config.json writing under ``tmp_path/output``, with ``tournament`` settings."""
    config = {
        "tournament": {"name": "d", "max_turns": 2, **tournament},
        "output": {"results_dir": str(tmp_path / "output" / "results"), "replay_dir": str(tmp_path / "output" / "replays")},
        "maps": [STARTER],
        "bots": [{"name": "A", "type": "simple"}, {"name": "B", "type": "simple"}],
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path


def test_docker_tournament_logs_into_its_results_dir(monkeypatch, tmp_path, files):
    module = _load_script(monkeypatch, "docker/tournament/run_tournament.py")
    monkeypatch.setattr(module, "TournamentRunner", _RunnerStandIn)
    monkeypatch.setattr(sys, "argv", ["run_tournament.py", "--config", str(_docker_config(tmp_path))])
    module.main()

    text = _read(_only_file(tmp_path / "output" / "results" / "logs", rf"tournament\.{STAMP}\.p{PID}\.log"))
    assert f"INFO reinforcetactics.scripts.run_tournament [pid={PID}]: Created 2 bots from config" in text
    assert f"[pid={PID} tournament=results]: stand-in played 2 bots" in text


def test_docker_tournament_with_a_config_the_runner_refuses_opens_no_log_file(monkeypatch, tmp_path, files, caplog):
    module = _load_script(monkeypatch, "docker/tournament/run_tournament.py")  # with the real TournamentRunner
    monkeypatch.setattr(sys, "argv", ["run_tournament.py", "--config", str(_docker_config(tmp_path, games_per_matchup=0))])
    with pytest.raises(SystemExit) as exited:
        module.main()

    _refused_as_before(caplog, exited)
    assert not (tmp_path / "output" / "results" / "logs").exists() and logsetup.current_log_file() is None
    assert "tournament" not in logsetup.current_context()


def test_docker_compose_passes_the_logging_variables_into_the_container():
    """Unset in the shell, they reach the container empty, so logsetup's defaults apply."""
    compose = yaml.safe_load((ROOT / "docker" / "tournament" / "docker-compose.yml").read_text(encoding="utf-8"))
    environment = compose["services"]["tournament"]["environment"]
    if isinstance(environment, list):  # ["NAME=value", ...] rather than a mapping
        environment = dict(item.split("=", 1) for item in environment)
    example = (ROOT / "docker" / "tournament" / ".env.example").read_text(encoding="utf-8")
    named = {
        line.split("=", 1)[0].strip() for line in example.splitlines() if "=" in line and not line.lstrip().startswith("#")
    }
    for name in ("RT_LOG_LEVEL", "RT_LOG_FORMAT"):
        assert environment.get(name) == f"${{{name}:-}}", name
        assert name in named, f".env.example does not name {name}"


# ----------------------------------------------------------------------------- the other trainers' run logs


def _long_step(*args, **kwargs):
    """Stands in for a trainer's first heavy step: checks the run log is open, logs, and stops the run."""
    _assert_run_log_open()
    logging.getLogger("reinforcetactics.tests").info("long step started")
    raise _Stop


def _alphazero_training():
    _assert_run_log_open()
    logging.getLogger("reinforcetactics.tests").info("long step started")
    return {"iteration": []}


# Each driver loads its trainer and returns run(log_dir, seed) -> the run's directory (the one holding logs/).


def _bootstrap_trainer(monkeypatch) -> Callable[[Path, int], Path]:
    import reinforcetactics.rl.bootstrap as bootstrap

    module = _load_script(monkeypatch, "scripts/train/train_bootstrap.py")
    monkeypatch.setattr(module, "_maybe_upload", lambda output_dir, args: None)
    monkeypatch.setattr(bootstrap, "run_curriculum", _curriculum_that_logs)

    def run(out: Path, seed: int) -> Path:
        assert module.main([*_bootstrap_argv(out), "--seed", str(seed)]) == 0
        return out

    return run


def _self_play_trainer(monkeypatch) -> Callable[[Path, int], Path]:
    module = _load_script(monkeypatch, "scripts/train/train_self_play.py")
    monkeypatch.setattr(module, "make_self_play_vec_env", _long_step)

    def run(out: Path, seed: int) -> Path:
        with pytest.raises(_Stop):
            module.main(["--log-dir", str(out), "--n-envs", "1", "--seed", str(seed), "--device", "cpu"])
        (run_dir,) = out.iterdir()
        return run_dir

    return run


def _feudal_rl_trainer(monkeypatch) -> Callable[[Path, int], Path]:
    """The flat baseline; test_train_feudal_rl_feudal_mode_logs_its_run covers --mode feudal."""
    module = _load_script(monkeypatch, "scripts/train/train_feudal_rl.py")
    monkeypatch.setattr(module, "SubprocVecEnv", _long_step)

    def run(out: Path, seed: int) -> Path:
        with pytest.raises(_Stop):
            module.main(["--mode", "flat", "--n-envs", "2", "--log-dir", str(out), "--seed", str(seed), "--device", "cpu"])
        (run_dir,) = out.iterdir()
        return run_dir

    return run


def _alphazero_trainer(monkeypatch) -> Callable[[Path, int], Path]:
    module = _load_script(monkeypatch, "scripts/train/train_alphazero.py")
    monkeypatch.setattr(module, "build_trainer", lambda args: SimpleNamespace(train=_alphazero_training))

    def run(out: Path, seed: int) -> Path:
        monkeypatch.setattr(sys, "argv", ["train_alphazero.py", "--checkpoint-dir", str(out), "--seed", str(seed)])
        module.main()
        return out

    return run


# Trainer -> (driver, whether it names the run). train_alphazero has no run
# directory yet, so it sets only the seed.
TRAINERS = {
    "train_bootstrap": (_bootstrap_trainer, True),
    "train_self_play": (_self_play_trainer, True),
    "train_feudal_rl": (_feudal_rl_trainer, True),
    "train_alphazero": (_alphazero_trainer, False),
}


def test_train_self_play_writes_its_run_log_with_what_came_before(monkeypatch, tmp_path, files):
    run_dir = _self_play_trainer(monkeypatch)(tmp_path, 3)

    text = _read(_only_file(run_dir / "logs", rf"train\.{STAMP}\.p{PID}\.log"))
    assert f"INFO reinforcetactics.scripts.train_self_play [pid={PID}]: Starting training on cpu" in text
    assert f"[pid={PID} run={run_dir.name} seed=3]: Env: " in text


def test_train_alphazero_writes_its_run_log_under_the_checkpoint_dir(monkeypatch, tmp_path, files):
    """Its configuration block lists the training options, not --log-level."""
    checkpoints = _alphazero_trainer(monkeypatch)(tmp_path / "ckpt", 5)

    text = _read(_only_file(checkpoints / "logs", rf"train\.{STAMP}\.p{PID}\.log"))
    assert f"INFO reinforcetactics.scripts.train_alphazero [pid={PID} seed=5]: AlphaZero Training Configuration:" in text
    options = [message.strip().partition(":")[0] for context, message in _records(text) if message.startswith("  ")]
    assert "seed" in options and "checkpoint_dir" in options
    assert "log_level" not in options


def test_train_feudal_rl_flat_baseline_logs_its_run_and_wraps_its_workers(monkeypatch, tmp_path, files):
    module = _load_script(monkeypatch, "scripts/train/train_feudal_rl.py")
    made = []

    def subproc_vec_env(env_fns):
        _assert_run_log_open()
        made.append(list(env_fns))
        raise _Stop

    monkeypatch.setattr(module, "SubprocVecEnv", subproc_vec_env)
    with pytest.raises(_Stop):
        module.main(["--mode", "flat", "--n-envs", "2", "--log-dir", str(tmp_path), "--seed", "9", "--device", "cpu"])

    (run_dir,) = tmp_path.iterdir()
    _only_file(run_dir / "logs", rf"train\.{STAMP}\.p{PID}\.log")
    ((first, second),) = made
    assert [(type(fn), fn.kind, fn.rank) for fn in (first, second)] == [
        (logsetup._WorkerFn, "env", 0),
        (logsetup._WorkerFn, "env", 1),
    ]
    assert first.spec["ctx"] == {"run": run_dir.name, "seed": 9}


def test_train_feudal_rl_feudal_mode_logs_its_run(monkeypatch, tmp_path, files):
    module = _load_script(monkeypatch, "scripts/train/train_feudal_rl.py")
    # Imported at the top of train_feudal_rl(), used only after the step that stops the run.
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", SimpleNamespace(SummaryWriter=None))
    seen = []

    def first_env(args, *, seed=None):  # the first thing train_feudal_rl() builds
        seen.append((logsetup.current_log_file(), logsetup.current_context()))
        raise _Stop

    monkeypatch.setattr(module, "_make_strategy_env", first_env)
    with pytest.raises(_Stop):
        module.main(["--mode", "feudal", "--n-envs", "1", "--log-dir", str(tmp_path), "--seed", "9", "--device", "cpu"])

    (run_dir,) = tmp_path.iterdir()
    assert run_dir.name.startswith("feudal_rl_")
    log = _only_file(run_dir / "logs", rf"train\.{STAMP}\.p{PID}\.log")
    assert seen == [(log, {"run": run_dir.name, "seed": 9})]


@pytest.mark.parametrize("trainer", TRAINERS)
def test_a_launchers_run_and_seed_win_over_the_trainers_own(trainer, monkeypatch, tmp_path, files, restore_signal_handlers):
    """RT_LOG_CONTEXT from run_seeds.py or Vertex names the run and seed, whatever the trainer's --seed and directory."""
    monkeypatch.setenv("RT_LOG_CONTEXT", json.dumps({"run": "g_s3", "seed": 3}))
    driver, _ = TRAINERS[trainer]
    run_dir = driver(monkeypatch)(tmp_path / "out", 4)

    assert logsetup.current_context() == {"run": "g_s3", "seed": 3}
    log = _only_file(run_dir / "logs", rf"train\.{STAMP}\.g_s3-s3\.p{PID}\.log")
    seeded = [context for context, _ in _records(_read(log)) if "seed" in context]
    assert seeded and all((context["run"], context["seed"]) == ("g_s3", "3") for context in seeded)


@pytest.mark.parametrize("trainer", TRAINERS)
def test_a_second_run_in_one_interpreter_logs_as_itself(trainer, monkeypatch, tmp_path, files, restore_signal_handlers):
    """main() twice in one process (a notebook, a test): the second run has its own run, seed and file.

    Each run logs a record after its configure_logging() and before its
    add_log_file(); the second run's must go to the second file only.
    """
    driver, names_run = TRAINERS[trainer]
    run = driver(monkeypatch)
    add_log_file = logsetup.add_log_file

    def add_log_file_after_a_record(log_dir, name):
        logging.getLogger("reinforcetactics.tests").info("opening a run log in %s", log_dir)
        return add_log_file(log_dir, name)

    monkeypatch.setattr(logsetup, "add_log_file", add_log_file_after_a_record)
    first = run(tmp_path / "a", 1)
    second = run(tmp_path / "b", 2)

    expected = {"run": second.name, "seed": 2} if names_run else {"seed": 2}
    assert logsetup.current_context() == expected
    in_first = _records(_read(_only_file(first / "logs", rf"train\.{STAMP}\.p{PID}\.log")))
    in_second = _records(_read(_only_file(second / "logs", rf"train\.{STAMP}\.p{PID}\.log")))
    assert not [(context, message) for context, message in in_first if context.get("seed") == "2" or str(second) in message], (
        "a record of the second run is in the first run's file"
    )
    (opening,) = [i for i, (_, message) in enumerate(in_second) if message == f"opening a run log in {second / 'logs'}"]
    assert in_second[opening][0] == {"pid": PID, **{key: str(value) for key, value in expected.items()}}
    # From its set_context() on (test_a_second_runs_first_records_carry_no_earlier_run covers the records before it).
    since = in_second[opening:]
    assert {context.get("seed") for context, _ in since} == {"2"}
    assert {context.get("run") for context, _ in since} == {second.name if names_run else None}


def test_a_second_runs_first_records_carry_no_earlier_run(monkeypatch, tmp_path, files):
    """What the second main() logs before its set_context() (here: its settings) carries no run or seed."""
    run = _self_play_trainer(monkeypatch)
    run(tmp_path / "a", 1)
    second = run(tmp_path / "b", 2)

    in_second = _records(_read(_only_file(second / "logs", rf"train\.{STAMP}\.p{PID}\.log")))
    (starting,) = [context for context, message in in_second if message == "Starting training on cpu"]
    assert starting == {"pid": PID}


# ----------------------------------------------------------------------------- worker processes


class _VecEnvStandIn:
    def __init__(self, env_fns, *args, **kwargs):
        self.env_fns = list(env_fns)


@pytest.mark.parametrize("factory", ["make_maskable_vec_env", "make_self_play_vec_env"])
def test_subproc_vec_env_workers_get_wrapped_env_fns(factory, monkeypatch):
    """Each worker sets up logging from the spec before building its env; the stage goes along, the attempt does not."""
    import stable_baselines3.common.vec_env as vec_env

    from reinforcetactics.rl import masking, self_play

    class Subproc(_VecEnvStandIn):
        pass

    class Dummy(_VecEnvStandIn):
        pass

    monkeypatch.setattr(vec_env, "SubprocVecEnv", Subproc)
    monkeypatch.setattr(vec_env, "DummyVecEnv", Dummy)
    make = {"make_maskable_vec_env": masking.make_maskable_vec_env, "make_self_play_vec_env": self_play.make_self_play_vec_env}
    logsetup.configure_logging(log_file=False)
    logsetup.set_context(run="r1", seed=3)
    with logsetup.log_context(stage="stage_1", attempt=2):
        workers = make[factory](n_envs=3, use_subprocess=True)
        local = make[factory](n_envs=3, use_subprocess=False)

    assert isinstance(workers, Subproc) and isinstance(local, Dummy)
    assert [(type(fn), fn.kind, fn.rank) for fn in workers.env_fns] == [(logsetup._WorkerFn, "env", rank) for rank in range(3)]
    assert workers.env_fns[0].spec["ctx"] == {"run": "r1", "seed": 3, "stage": "stage_1"}
    assert workers.env_fns[0].spec["origin_pid"] == os.getpid()
    assert not [fn for fn in local.env_fns if isinstance(fn, logsetup._WorkerFn)]  # in-process: nothing to set up


def test_eval_pool_workers_get_wrapped_env_fns(monkeypatch):
    from reinforcetactics.rl import evaluation

    started = []

    class Process:
        def __init__(self, target, args, daemon):
            self.args = args

        def start(self):
            started.append(self)

        def join(self, timeout=None):
            pass

        def is_alive(self):
            return False

    context = SimpleNamespace(Pipe=lambda: (mock.Mock(), mock.Mock()), Process=Process)
    monkeypatch.setattr(
        evaluation, "mp", SimpleNamespace(get_context=lambda method: context, get_all_start_methods=lambda: ["spawn"])
    )

    def first():
        raise AssertionError("built in the worker")

    def second():
        raise AssertionError("built in the worker")

    logsetup.configure_logging(log_file=False)
    evaluation._ProcessEvalPool([first, second]).close()

    wrapped = [process.args[2].var for process in started]
    assert [(type(fn), fn.kind, fn.rank, fn.fn) for fn in wrapped] == [
        (logsetup._WorkerFn, "eval", 0, first),
        (logsetup._WorkerFn, "eval", 1, second),
    ]


def test_bot_ladder_pool_workers_set_up_logging(monkeypatch):
    ladder = _load_script(monkeypatch, "scripts/eval/bot_ladder.py", "bot_ladder")
    pools = []

    class InlinePool:
        """Runs the initializer and each job in this process (worker_init does nothing in the origin process)."""

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            pools.append(self)

        def __enter__(self):
            self.kwargs["initializer"](*self.kwargs["initargs"])
            return self

        def __exit__(self, *exc_info):
            return False

        def submit(self, fn, *args):
            future = concurrent.futures.Future()
            future.set_result(fn(*args))
            return future

    monkeypatch.setattr(ladder, "ProcessPoolExecutor", InlinePool)
    logsetup.configure_logging(default="WARNING", log_file=False)
    logsetup.set_context(run="ladder")
    spec = ladder.OpponentSpec.parse
    result = ladder.run_ladder(ladder.boards_for([(STARTER, 3)]), [spec("noop"), spec("simple")], n_seeds=1, workers=2)

    assert not result.errors
    (pool,) = pools
    assert pool.kwargs["initializer"] is logsetup.worker_init
    (worker_spec,) = pool.kwargs["initargs"]
    assert worker_spec["origin_pid"] == os.getpid()
    assert worker_spec["ctx"] == {"run": "ladder"} and worker_spec["levels"] == {"reinforcetactics": logging.WARNING}


# ----------------------------------------------------------------------------- python main.py


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """reinforcetactics.cli.main with its settings in tmp_path (the working directory) and the modes stubbed."""
    from reinforcetactics.cli import main as cli_main
    from reinforcetactics.utils import settings as settings_module

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings_module, "_settings_instance", settings_module.Settings(str(tmp_path / "settings.json")))
    monkeypatch.setattr(cli_main, "check_dependencies", lambda: True)
    seen = {}

    def mode(args):
        logging.getLogger("reinforcetactics.cli.commands").info("mode %s ran", args.mode)
        seen.update(described=logsetup.describe(), console=logsetup.worker_spec()["console_level"])

    for name in ("train_mode", "evaluate_mode", "play_mode", "stats_mode"):
        monkeypatch.setattr(cli_main, name, mode)
    return cli_main, seen


@pytest.mark.parametrize(
    ("mode", "level", "console"),
    [("play", "INFO", "WARNING"), ("train", "INFO", None), ("evaluate", "WARNING", None), ("stats", "WARNING", None)],
)
def test_cli_mode_default_level_and_console(cli, mode, level, console, monkeypatch, files):
    cli_main, seen = cli
    monkeypatch.setattr(sys, "argv", ["main.py", "--mode", mode])
    cli_main.main()
    assert seen["described"]["levels"] == {"reinforcetactics": level}
    assert seen["console"] == console


@pytest.mark.parametrize("configured", [False, True], ids=["default", "paths.logs"])
def test_cli_play_logs_under_the_data_dir(cli, configured, monkeypatch, tmp_path, files):
    """In logs/ of the working directory, or where settings.json's paths.logs says."""
    from reinforcetactics.utils import settings as settings_module

    cli_main, seen = cli
    expected = tmp_path / "logs"
    if configured:
        expected = tmp_path / "data" / "logs"
        (tmp_path / "settings.json").write_text(json.dumps({"paths": {"logs": str(expected)}}))
        monkeypatch.setattr(settings_module, "_settings_instance", settings_module.Settings(str(tmp_path / "settings.json")))
    monkeypatch.setattr(sys, "argv", ["main.py"])
    cli_main.main()
    log = Path(seen["described"]["file"])
    assert log.resolve().parent == expected.resolve()
    assert re.fullmatch(rf"play\.{STAMP}\.p{PID}\.log", log.name)
    assert f"INFO reinforcetactics.cli.commands [pid={PID}]: mode play ran" in _read(log)
    if configured:
        assert not (tmp_path / "logs").exists()


def test_cli_modes_other_than_play_open_no_log_file(cli, monkeypatch, tmp_path, files):
    cli_main, seen = cli
    monkeypatch.setattr(sys, "argv", ["main.py", "--mode", "stats"])
    cli_main.main()
    assert seen["described"]["file"] is None and not _early_buffers()
    assert not (tmp_path / "logs").exists()
