"""scripts/train/train_bootstrap.py: exit codes, and the SIGTERM path that uploads the run.

Two bugs from the review (rltrain-3, prior-10):

* Vertex sends SIGTERM on cancel and preemption, and vertex_train.py forwards
  it to this script. Python's default SIGTERM action ends the process without
  running ``finally`` blocks, so ``main``'s ``finally: _maybe_upload(...)``
  never ran and the whole run directory was lost.
* A stalled curriculum exited 0, so schedulers recorded it as a success.

The curriculum is stubbed out, so no training happens. The in-process tests
cover the control flow; the subprocess test sends a real SIGTERM from outside
and checks the process exit status, which is what Vertex and vertex_train.py see.
"""

import importlib.util
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "train" / "train_bootstrap.py"
CONFIG = REPO_ROOT / "configs" / "ppo" / "bootstrap.yaml"


def _argv(output_dir: Path) -> list[str]:
    return [
        "--config",
        str(CONFIG),
        "--output-dir",
        str(output_dir),
        "--device",
        "cpu",
        "--no-gcs",
        "--skip-plots",
        "--skip-videos",
        "--sanity-episodes",
        "0",
    ]


class _SigtermNotHandled(Exception):
    """Raised by the test's stand-in SIGTERM handler, i.e. main() installed none."""


@pytest.fixture
def train_bootstrap(monkeypatch):
    """Import the script as a module without leaking its import-time side effects."""
    # It setdefaults these at import and prepends the repo root to sys.path;
    # monkeypatch puts all three back afterwards.
    monkeypatch.setenv("SDL_VIDEODRIVER", os.environ.get("SDL_VIDEODRIVER", "dummy"))
    monkeypatch.setenv("MPLBACKEND", os.environ.get("MPLBACKEND", "Agg"))
    monkeypatch.setattr(sys, "path", [*sys.path])
    spec = importlib.util.spec_from_file_location("train_bootstrap_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sigterm_guard():
    """main() installs a process-wide SIGTERM handler; contain it to the test.

    Without main's handler, the stand-in turns ``raise_signal(SIGTERM)`` into
    an exception, so the test fails instead of killing the pytest process.
    """

    def _stand_in(signum, frame):
        raise _SigtermNotHandled

    original = signal.signal(signal.SIGTERM, _stand_in)
    yield
    signal.signal(signal.SIGTERM, original)


@pytest.fixture
def run_main(train_bootstrap, monkeypatch, tmp_path, sigterm_guard):
    """Run main() with ``curriculum`` in place of run_curriculum; record uploads."""
    import reinforcetactics.rl.bootstrap as bootstrap

    uploads: list[Path] = []
    monkeypatch.setattr(train_bootstrap, "_maybe_upload", lambda output_dir, args: uploads.append(output_dir))
    output_dir = tmp_path / "run"

    def run(curriculum):
        monkeypatch.setattr(bootstrap, "run_curriculum", curriculum)
        return train_bootstrap.main(_argv(output_dir))

    return run, uploads, output_dir


def test_completed_curriculum_exits_0_and_uploads(run_main):
    run, uploads, output_dir = run_main
    assert run(lambda cfg, output_dir: {"history": [], "final_model_path": None}) == 0
    assert uploads == [output_dir]


def test_stalled_curriculum_exits_3_and_still_uploads(run_main):
    from reinforcetactics.rl.bootstrap import CurriculumStalled

    run, uploads, output_dir = run_main

    def stall(cfg, output_dir):
        raise CurriculumStalled("stage_1", achieved_win_rate=0.3, threshold=0.6, timesteps=1000)

    assert run(stall) == 3
    assert uploads == [output_dir]


def test_failure_propagates_after_uploading(run_main):
    """An exception exits non-zero (the interpreter's 1) with the upload done first."""
    run, uploads, output_dir = run_main

    def crash(cfg, output_dir):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        run(crash)
    assert uploads == [output_dir]


def test_sigterm_becomes_exit_143_after_the_upload(run_main, train_bootstrap, monkeypatch):
    run, uploads, output_dir = run_main

    def upload_while_signalled(output_dir, args):
        # A second SIGTERM (vertex_train forwards every one it gets) must not
        # abort the upload the first one is waiting for.
        signal.raise_signal(signal.SIGTERM)
        uploads.append(output_dir)

    monkeypatch.setattr(train_bootstrap, "_maybe_upload", upload_while_signalled)

    def preempted(cfg, output_dir):
        signal.raise_signal(signal.SIGTERM)
        pytest.fail("SIGTERM did not interrupt training")

    with pytest.raises(SystemExit) as excinfo:
        run(preempted)
    assert excinfo.value.code == 143
    assert uploads == [output_dir]


def test_sigterm_during_the_final_upload_lets_it_finish(run_main, train_bootstrap, monkeypatch):
    """A cancel that lands while a finished run uploads must not cut the upload short."""
    run, uploads, output_dir = run_main

    def upload_interrupted_by_cancel(output_dir, args):
        signal.raise_signal(signal.SIGTERM)
        uploads.append(output_dir)

    monkeypatch.setattr(train_bootstrap, "_maybe_upload", upload_interrupted_by_cancel)
    assert run(lambda cfg, output_dir: {"history": [], "final_model_path": None}) == 0
    assert uploads == [output_dir]


def test_sigterm_handler_does_not_write_through_sys_stdout(train_bootstrap, monkeypatch, sigterm_guard):
    """The signal can land inside a print; re-entering stdout then raises RuntimeError, not SystemExit."""

    class _StdoutMidWrite:
        def write(self, text):
            raise RuntimeError("reentrant call inside <_io.BufferedWriter name='<stdout>'>")

        flush = write

    monkeypatch.setattr(sys, "stdout", _StdoutMidWrite())
    with pytest.raises(SystemExit) as excinfo:
        train_bootstrap._exit_on_sigterm(signal.SIGTERM, None)
    assert excinfo.value.code == 143


@pytest.mark.parametrize("outcome", ["completed", "preempted", "check_only"])
def test_main_gives_the_callers_sigterm_handler_back(run_main, train_bootstrap, outcome):
    """An in-process caller (a notebook, a pytest worker) gets its own SIGTERM handler back.

    main() ignores SIGTERM for the final upload. That used to outlast the call,
    and every child process the caller started afterwards inherited the ignore,
    so a scheduler test that terminated its children could hang.
    """
    run, _, output_dir = run_main

    def callers_handler(signum, frame):
        raise _SigtermNotHandled

    signal.signal(signal.SIGTERM, callers_handler)  # sigterm_guard (via run_main) restores the original
    if outcome == "completed":
        assert run(lambda cfg, output_dir: {"history": [], "final_model_path": None}) == 0
    elif outcome == "preempted":

        def preempted(cfg, output_dir):
            signal.raise_signal(signal.SIGTERM)
            pytest.fail("SIGTERM did not interrupt training")

        with pytest.raises(SystemExit) as excinfo:
            run(preempted)
        assert excinfo.value.code == 143
    else:
        assert train_bootstrap.main([*_argv(output_dir), "--check-only"]) == 0
    assert signal.getsignal(signal.SIGTERM) is callers_handler


# The child replaces the curriculum with a stand-in that writes a file and then
# waits to be terminated, and replaces upload_tree (called by the real
# _maybe_upload) with one that records what it would have uploaded.
_CHILD = """
import importlib.util, sys, time
from pathlib import Path

script, workdir, argv = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
spec = importlib.util.spec_from_file_location("train_bootstrap", script)
train_bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_bootstrap)

import reinforcetactics.cloud.storage as storage
import reinforcetactics.rl.bootstrap as bootstrap

def curriculum(cfg, output_dir):
    stage = Path(output_dir) / "stage_1"
    stage.mkdir()
    (stage / "eval_results.jsonl").write_text("{}\\n")
    (workdir / "training").touch()
    time.sleep(120)
    raise RuntimeError("SIGTERM never arrived")

def upload_tree(local_dir, dest_uri, **kwargs):
    files = sorted(p.relative_to(local_dir).as_posix() for p in Path(local_dir).rglob("*") if p.is_file())
    (workdir / "uploaded").write_text("\\n".join([dest_uri, *files]))
    return len(files)

bootstrap.run_curriculum = curriculum
# The child runs in a scratch directory, where the config's relative map paths
# do not resolve; resolving pad_to_size reads them (and is part of the stubbed
# curriculum's job anyway).
bootstrap.resolve_config = lambda cfg: cfg
storage.upload_tree = upload_tree
sys.exit(train_bootstrap.main(argv))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal delivery")
def test_real_sigterm_uploads_the_run_and_exits_143(tmp_path):
    argv = _argv(tmp_path / "run")
    argv[argv.index("--no-gcs")] = "--gcs-output=gs://bucket/jobs/job1"
    env = {k: v for k, v in os.environ.items() if k not in ("GCS_OUTPUT_URI", "AIP_MODEL_DIR", "GCS_WRAPPER_SYNC")}
    env.update(PYTHONPATH=str(REPO_ROOT), SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", MPLBACKEND="Agg")
    proc = subprocess.Popen(
        [sys.executable, "-c", _CHILD, str(SCRIPT), str(tmp_path), *argv],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.monotonic() + 120
        while not (tmp_path / "training").exists():
            if proc.poll() is not None or time.monotonic() > deadline:
                proc.kill()
                pytest.fail(f"child never started training:\n{proc.communicate()[0]}")
            time.sleep(0.05)
        proc.send_signal(signal.SIGTERM)
        output = proc.communicate(timeout=60)[0]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    assert proc.returncode == 143, f"exit status {proc.returncode}; output:\n{output}"
    uploaded = (tmp_path / "uploaded").read_text().splitlines()
    assert uploaded[0] == "gs://bucket/jobs/job1/run"
    assert "stage_1/eval_results.jsonl" in uploaded[1:]


def test_help_needs_no_training_stack():
    """--help (and argument parsing) must not import torch, SB3, numpy or the rl package."""
    code = (
        "import runpy, sys\n"
        f"sys.argv = [{str(SCRIPT)!r}, '--help']\n"
        "try:\n"
        f"    runpy.run_path({str(SCRIPT)!r}, run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0, exc.code\n"
        "heavy = sorted(m for m in ('torch', 'stable_baselines3', 'sb3_contrib', 'numpy', 'matplotlib', 'yaml',"
        " 'reinforcetactics.rl') if m in sys.modules)\n"
        "assert not heavy, heavy\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=REPO_ROOT)
    assert done.returncode == 0, done.stderr
    assert "--resume-if-exists" in done.stdout


# ---------------------------------------------------------------------------
# --seed, --resume-if-exists, --check-only (the per-seed command of run_seeds.py)
# ---------------------------------------------------------------------------

_COMMON = ["--device", "cpu", "--no-gcs", "--skip-plots", "--skip-videos", "--sanity-episodes", "0"]


@pytest.fixture
def fake_curriculum(train_bootstrap, monkeypatch, tmp_path, sigterm_guard):
    """run_curriculum replaced by a recorder; a small valid config to run."""
    import yaml

    import reinforcetactics.rl.bootstrap as bootstrap

    calls: list[dict] = []

    def fake_run(cfg, output_dir, **kwargs):
        calls.append({"cfg": cfg, "output_dir": Path(output_dir), **kwargs})
        return {"history": [], "final_model_path": None}

    monkeypatch.setattr(bootstrap, "run_curriculum", fake_run)
    monkeypatch.setattr(train_bootstrap, "_maybe_upload", lambda output_dir, args: None)
    data = {
        "env": {"n_envs": 1, "use_subprocess": False},
        "curriculum": {
            "stages": [{"name": "s", "map_file": "maps/1v1/beginner.csv", "opponent": "noop", "max_timesteps": 100}]
        },
    }
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    return calls, config


def _status(run: Path, status: str, final_model: bool = False) -> None:
    import json

    payload: dict[str, object] = {"status": status}
    if status == "curriculum_stalled":
        payload.update(stalled_stage="s", peak_win_rate=0.4, threshold=0.9, retries_used=1)
    (run / "run_status.json").write_text(json.dumps(payload))
    if final_model:
        (run / "final_model.zip").write_bytes(b"zip")


def _usage(train_bootstrap, argv: list[str], capsys) -> str:
    """main(argv) ends with a usage error: exit 2 and one ``train_bootstrap.py: error:`` line on stderr."""
    capsys.readouterr()
    with pytest.raises(SystemExit) as excinfo:
        train_bootstrap.main(argv)
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("train_bootstrap.py: error: ") and len(err.splitlines()) == 1, err
    return err


class TestResumeIfExists:
    def test_decision_table(self, train_bootstrap, fake_curriculum, tmp_path, capsys):
        calls, config = fake_curriculum
        out = tmp_path / "run"
        argv = ["--config", str(config), "--output-dir", str(out), "--resume-if-exists", "--seed", "42", *_COMMON]

        # 5. Nothing there: a fresh start (and a record to resume from).
        assert train_bootstrap.main(argv) == 0
        assert "resume" not in calls[-1] and calls[-1]["cfg"].seed == 42
        assert (out / "resolved_config.yaml").is_file()
        # 3. A record but no run_status.json: interrupted, so the same command resumes it.
        assert train_bootstrap.main(argv) == 0
        assert calls[-1]["resume"] is True and calls[-1]["output_dir"] == out
        # 1. Finished: nothing is trained or post-processed.
        _status(out, "completed_curriculum", final_model=True)
        n = len(calls)
        assert train_bootstrap.main(argv) == 0 and len(calls) == n
        assert "already complete" in capsys.readouterr().out
        # ...but a finished record without final_model.zip resumes (which rebuilds it).
        (out / "final_model.zip").unlink()
        assert train_bootstrap.main(argv) == 0 and calls[-1]["resume"] is True
        # 2. Stalled: a result, reported with exit 3 and never resumed.
        _status(out, "curriculum_stalled")
        n = len(calls)
        assert train_bootstrap.main(argv) == 3 and len(calls) == n
        assert "stalled at stage 's'" in capsys.readouterr().out

    def test_foreign_output_is_refused_and_logs_are_not_output(self, train_bootstrap, fake_curriculum, tmp_path):
        calls, config = fake_curriculum
        foreign = tmp_path / "foreign"
        (foreign / "stage_a").mkdir(parents=True)
        (foreign / "stage_a" / "eval_results.jsonl").write_text("{}\n")
        argv = ["--config", str(config), "--resume-if-exists", *_COMMON]
        with pytest.raises(SystemExit, match="not a train_bootstrap.py run dir"):
            train_bootstrap.main([*argv, "--output-dir", str(foreign)])
        other = tmp_path / "csv_only"
        other.mkdir()
        (other / "bootstrap_results.csv").write_text("stage\n")
        with pytest.raises(SystemExit, match="bootstrap_results.csv"):
            train_bootstrap.main([*argv, "--output-dir", str(other)])
        assert calls == []
        launched = tmp_path / "launched"
        (launched / "logs").mkdir(parents=True)
        (launched / "logs" / "train.20260928T120000Z.log").write_text("# launcher session\n")
        assert train_bootstrap.main([*argv, "--output-dir", str(launched)]) == 0
        assert "resume" not in calls[-1]

    @pytest.mark.skipif(sys.platform == "win32", reason="flock")
    def test_a_run_dir_another_trainer_holds_is_refused(self, train_bootstrap, fake_curriculum, tmp_path, monkeypatch):
        """One trainer per run dir: a relaunch while the first still runs exits 1 and touches nothing."""
        import fcntl

        import reinforcetactics.rl.bootstrap as bootstrap
        from reinforcetactics.experiments import seed_runs as sr

        calls, config = fake_curriculum
        out = tmp_path / "run"
        argv = ["--config", str(config), "--output-dir", str(out), "--resume-if-exists", *_COMMON]
        # Held while the curriculum runs; released when main() returns (as when the process exits).
        seen = []
        recorder = bootstrap.run_curriculum

        def run_holding(cfg, output_dir, **kwargs):
            seen.append(sr.run_lock_held(output_dir))
            return recorder(cfg, output_dir, **kwargs)

        monkeypatch.setattr(bootstrap, "run_curriculum", run_holding)
        assert train_bootstrap.main(argv) == 0 and len(calls) == 1 and seen == [True]
        assert sr.run_lock_held(out) is False
        # Another process holds it (a trainer still running there): refused before anything is read or written.
        fd = os.open(out / sr.RUN_LOCK, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            before = sorted(p.name for p in out.iterdir())
            n = len(calls)
            with pytest.raises(SystemExit, match="in use by another process"):
                train_bootstrap.main(argv)
            with pytest.raises(SystemExit, match="in use by another process"):
                train_bootstrap.main(["--resume", str(out), *_COMMON])
            assert len(calls) == n and sorted(p.name for p in out.iterdir()) == before
            # --check-only writes nothing and takes no lock.
            assert train_bootstrap.main([*argv, "--check-only"]) == 0
        finally:
            os.close(fd)
        assert train_bootstrap.main(argv) == 0 and len(calls) == n + 1

    def test_usage(self, train_bootstrap, fake_curriculum, tmp_path, capsys):
        _, config = fake_curriculum
        argv = ["--config", str(config), "--resume-if-exists", *_COMMON]
        assert "needs --output-dir" in _usage(train_bootstrap, argv, capsys)
        argv = ["--resume", str(tmp_path), "--output-dir", str(tmp_path), "--resume-if-exists", *_COMMON]
        assert "drop --resume" in _usage(train_bootstrap, argv, capsys)

    def test_a_different_config_is_refused_unless_forced(self, train_bootstrap, fake_curriculum, tmp_path):
        calls, config = fake_curriculum
        out = tmp_path / "run"
        base = ["--config", str(config), "--output-dir", str(out), "--resume-if-exists", *_COMMON]
        assert train_bootstrap.main([*base, "--seed", "42"]) == 0
        with pytest.raises(SystemExit, match="seed"):
            train_bootstrap.main([*base, "--seed", "43"])
        assert train_bootstrap.main([*base, "--seed", "43", "--force"]) == 0
        assert calls[-1]["resume"] is True and calls[-1]["force"] is True and calls[-1]["cfg"].seed == 43
        # --force on a fresh start is a no-op, not an error.
        fresh = ["--config", str(config), "--output-dir", str(tmp_path / "new"), "--resume-if-exists", "--force", *_COMMON]
        assert train_bootstrap.main(fresh) == 0

    def test_build_bc_is_ignored_when_resuming(self, train_bootstrap, fake_curriculum, tmp_path, capsys):
        calls, config = fake_curriculum
        out = tmp_path / "run"
        argv = ["--config", str(config), "--output-dir", str(out), "--resume-if-exists", *_COMMON]
        assert train_bootstrap.main(argv) == 0
        assert train_bootstrap.main([*argv, "--build-bc"]) == 0
        assert calls[-1]["resume"] is True and "--build-bc ignored" in capsys.readouterr().out


class TestSeedAndCheckOnly:
    def test_seed_is_set_seed(self, train_bootstrap, fake_curriculum, tmp_path, capsys):
        calls, config = fake_curriculum
        assert (
            train_bootstrap.main(["--config", str(config), "--output-dir", str(tmp_path / "a"), "--seed", "1042", *_COMMON])
            == 0
        )
        assert (
            train_bootstrap.main(
                ["--config", str(config), "--output-dir", str(tmp_path / "b"), "--set", "seed=1042", *_COMMON]
            )
            == 0
        )
        assert calls[0]["cfg"].seed == calls[1]["cfg"].seed == 1042
        a = (tmp_path / "a" / "resolved_config.yaml").read_text()
        assert a == (tmp_path / "b" / "resolved_config.yaml").read_text() and "seed: 1042" in a
        argv = ["--config", str(config), "--seed", "1", "--set", "seed=2", *_COMMON]
        assert "--seed and --set seed" in _usage(train_bootstrap, argv, capsys)

    def test_check_only_writes_nothing(self, train_bootstrap, fake_curriculum, tmp_path, capsys):
        calls, config = fake_curriculum
        out = tmp_path / "run"
        assert (
            train_bootstrap.main(["--config", str(config), "--output-dir", str(out), "--check-only", "--strict", *_COMMON])
            == 0
        )
        assert not out.exists() and calls == []
        assert "Config OK" in capsys.readouterr().out
        # An unknown --set key is a usage error (it used to be a KeyError traceback).
        with pytest.raises(SystemExit) as excinfo:
            train_bootstrap.main(["--config", str(config), "--check-only", "--set", "curriculum.stages[s].bogus=1", *_COMMON])
        assert excinfo.value.code == 2
        assert "Unknown config key: 'curriculum.stages[s].bogus'" in capsys.readouterr().err

    def test_set_syntax(self, train_bootstrap, fake_curriculum, tmp_path, capsys):
        """--set goes through cli_config.parse_set_items: YAML values, a YAML null unsets, a bare word is refused."""
        calls, config = fake_curriculum
        argv = ["--config", str(config), "--output-dir", str(tmp_path / "r"), *_COMMON]
        sets = ["--set", "env.enabled_units=[W, M]", "--set", "ppo.gamma=0.97", "--set", "env.max_turns=null"]
        assert train_bootstrap.main([*argv, *sets]) == 0
        cfg = calls[0]["cfg"]
        assert (cfg.env.enabled_units, cfg.ppo.gamma, cfg.env.max_turns) == (["W", "M"], 0.97, None)
        err = _usage(train_bootstrap, [*argv, "--check-only", "--set", "ppo.gamma"], capsys)
        assert "--set expects KEY=VALUE, got: 'ppo.gamma'" in err

    def test_the_record_keeps_the_device_as_given(self, train_bootstrap, fake_curriculum, tmp_path, capsys):
        """cfg-13: 'auto' was resolved into resolved_config.yaml, so a resume elsewhere kept the first machine's device."""
        import torch
        import yaml

        calls, config = fake_curriculum
        common = [a for a in _COMMON if a not in ("--device", "cpu")]

        def recorded(name: str, *extra: str) -> str:
            out = tmp_path / name
            assert train_bootstrap.main(["--config", str(config), "--output-dir", str(out), *extra, *common]) == 0
            return yaml.safe_load((out / "resolved_config.yaml").read_text())["ppo"]["device"]

        assert recorded("default") == "auto"  # the config's own value, not this machine's answer to it
        assert calls[-1]["cfg"].ppo.device == "auto"
        machine = "cuda" if torch.cuda.is_available() else "cpu"
        assert f" on {machine}\nOutput dir: " in capsys.readouterr().out  # the banner names the device in use
        assert recorded("flag", "--device", "cpu") == "cpu"  # an explicit override is recorded like --set
        assert recorded("set", "--set", "ppo.device=cpu") == "cpu"
        assert recorded("explicit_auto", "--device", "auto") == "auto"

    def test_torch_threads(self, train_bootstrap, fake_curriculum, tmp_path, capsys):
        import torch

        config = str(fake_curriculum[1])
        before = torch.get_num_threads()
        try:
            assert (
                train_bootstrap.main(
                    ["--config", config, "--output-dir", str(tmp_path / "r"), "--torch-threads", "1", *_COMMON]
                )
                == 0
            )
            assert torch.get_num_threads() == 1
        finally:
            torch.set_num_threads(before)
        err = _usage(train_bootstrap, ["--config", config, "--torch-threads", "0", *_COMMON], capsys)
        assert "--torch-threads must be >= 1, got 0" in err


# ---------------------------------------------------------------------------
# What is refused before anything is written, and --check-only agreeing with the real command
# ---------------------------------------------------------------------------


def _listing(path: Path) -> list[str]:
    """Every path under ``path`` but the run lock (taken, and left, whenever an existing directory is read)."""
    return sorted(str(p.relative_to(path)) for p in path.rglob("*") if p.name != ".train_bootstrap.lock")


class TestRefusedBeforeAnyOutput:
    @pytest.mark.parametrize(
        ("override", "message"),
        [
            ("ppo.device=gpu", "ppo.device 'gpu' is not a torch device"),
            ("ppo.policy=MlpPolicy", "ppo.policy 'MlpPolicy' cannot read"),
            ("ppo.policy_kwargs={features_extractor_class: nope.X}", "features_extractor_class cannot be imported"),
            ("seed=4294967296", "seed must be at most"),
        ],
    )
    def test_a_config_that_would_crash_at_run_start(
        self, train_bootstrap, fake_curriculum, tmp_path, capsys, override, message
    ):
        """cfg-6: --check-only said "Config OK", and the real run failed after its directory existed.

        A usage error naming the config, as for any value that does not validate (it was exit 1, records-2).
        """
        calls, config = fake_curriculum
        out = tmp_path / "run"
        argv = ["--config", str(config), "--output-dir", str(out), "--set", override]
        for extra in (["--check-only"], ["--resume-if-exists", "--no-gcs"]):
            err = _usage(train_bootstrap, [*argv, *extra], capsys)
            assert f"{config}: " in err and message in err
        assert not out.exists() and calls == []

    def test_a_config_without_stages(self, train_bootstrap, fake_curriculum, tmp_path, capsys):
        calls, _ = fake_curriculum
        config = tmp_path / "flat.yaml"
        config.write_text("env: {n_envs: 1}\n", encoding="utf-8")
        out = tmp_path / "run"
        for extra in (["--check-only"], []):
            argv = ["--config", str(config), "--output-dir", str(out), *_COMMON, *extra]
            assert "curriculum.stages is empty" in _usage(train_bootstrap, argv, capsys)
        assert not out.exists() and calls == []

    def test_check_only_gives_the_real_answer_for_a_stalled_run(self, train_bootstrap, fake_curriculum, tmp_path, capsys):
        """boot-5: "Config OK" for a run whose real --resume exited 1 after creating charts/."""
        calls, config = fake_curriculum
        out = tmp_path / "run"
        assert train_bootstrap.main(["--config", str(config), "--output-dir", str(out), *_COMMON]) == 0
        shutil.rmtree(out / "charts")
        _status(out, "curriculum_stalled")
        before = _listing(out)
        for extra in (["--check-only"], []):
            with pytest.raises(SystemExit, match="stalled at stage 's'.*--resume continues interrupted runs"):
                train_bootstrap.main(["--resume", str(out), *_COMMON, *extra])
        # ...and the exit code of the real --resume-if-exists command.
        argv = ["--config", str(config), "--output-dir", str(out), "--resume-if-exists", *_COMMON]
        assert train_bootstrap.main([*argv, "--check-only"]) == 3
        assert "stalled at stage 's'" in capsys.readouterr().out
        _status(out, "completed_curriculum", final_model=True)
        assert train_bootstrap.main([*argv, "--check-only"]) == 0
        assert "already complete" in capsys.readouterr().out
        (out / "run_status.json").unlink()
        (out / "final_model.zip").unlink()
        # Nothing was written by any of them, and the curriculum ran once (the first start).
        assert _listing(out) == [name for name in before if name != "run_status.json"] and len(calls) == 1
        # An interrupted run passes the same check.
        assert train_bootstrap.main(["--resume", str(out), *_COMMON, "--check-only"]) == 0
        assert "Config OK" in capsys.readouterr().out and len(calls) == 1

    def test_a_fresh_start_inside_an_existing_run_is_refused(self, train_bootstrap, fake_curriculum, tmp_path):
        """boot-v1: it reset the manifest and appended to the old run's metrics and TensorBoard curve."""
        import reinforcetactics.rl.bootstrap as bootstrap
        from reinforcetactics.rl.config import load_config

        calls, config = fake_curriculum
        out = tmp_path / "run"
        (out / "s2").mkdir(parents=True)
        (out / "s2" / "best_model.zip").write_bytes(b"zip")
        (out / "run_manifest.json").write_text("{}")
        cfg = load_config(config)
        cfg.ppo.device = "cpu"
        bootstrap.write_run_record(bootstrap.resolve_config(cfg), out)
        before = _listing(out)
        argv = ["--config", str(config), "--output-dir", str(out), *_COMMON]
        for extra in ([], ["--check-only"]):
            with pytest.raises(SystemExit, match=r"already holds a training run \(run_manifest.json, s2/\).*--resume"):
                train_bootstrap.main([*argv, *extra])
        assert calls == [] and _listing(out) == before
        # The same directory through --resume-if-exists is a resume, as before.
        assert train_bootstrap.main([*argv, "--resume-if-exists"]) == 0 and calls[-1]["resume"] is True
        # A directory that only holds what other tools create is still a fresh start.
        launched = tmp_path / "launched"
        (launched / "logs").mkdir(parents=True)
        (launched / "logs" / "launcher.log").write_text("session\n")
        assert train_bootstrap.main(["--config", str(config), "--output-dir", str(launched), *_COMMON]) == 0
        assert "resume" not in calls[-1]

    def test_a_record_that_cannot_be_written_ends_the_run(self, train_bootstrap, fake_curriculum, tmp_path, monkeypatch):
        """boot-3: training went on without the record, and the run could then not be resumed."""
        import reinforcetactics.rl.bootstrap as bootstrap

        calls, config = fake_curriculum

        def refuse(cfg, output_dir):
            raise OSError("disk full")

        monkeypatch.setattr(bootstrap, "write_run_record", refuse)
        out = tmp_path / "run"
        with pytest.raises(SystemExit, match=r"could not write .*resolved_config\.yaml \(disk full\); not training"):
            train_bootstrap.main(["--config", str(config), "--output-dir", str(out), *_COMMON])
        assert calls == [] and not (out / "resolved_config.yaml").exists()
        # The directory holds no training output, so the same command starts it once the disk is back.
        monkeypatch.undo()
        monkeypatch.setattr(bootstrap, "run_curriculum", lambda cfg, output_dir, **kw: calls.append(kw) or {"history": []})
        monkeypatch.setattr(train_bootstrap, "_maybe_upload", lambda output_dir, args: None)
        assert train_bootstrap.main(["--config", str(config), "--output-dir", str(out), *_COMMON]) == 0
        assert calls == [{}] and (out / "resolved_config.yaml").is_file()

    def test_a_run_whose_record_was_lost_resumes_with_its_config_and_force(self, train_bootstrap, fake_curriculum, tmp_path):
        calls, config = fake_curriculum
        out = tmp_path / "run"
        assert train_bootstrap.main(["--config", str(config), "--output-dir", str(out), *_COMMON]) == 0
        (out / "resolved_config.yaml").unlink()
        for argv in (
            ["--resume", str(out)],
            ["--resume", str(out), "--config", str(config)],
            ["--resume", str(out), "--force"],
        ):
            with pytest.raises(SystemExit, match=r"no resolved_config\.yaml there.*--config and --force"):
                train_bootstrap.main([*argv, *_COMMON])
        assert len(calls) == 1
        assert train_bootstrap.main(["--resume", str(out), "--config", str(config), "--force", *_COMMON]) == 0
        assert calls[-1]["resume"] is True and calls[-1]["force"] is True

    def test_a_different_network_is_refused_even_with_force(self, train_bootstrap, fake_curriculum, tmp_path):
        """boot-1: --force used to accept it and continue the checkpoint's network under the new record."""
        calls, config = fake_curriculum
        out = tmp_path / "run"
        base = ["--config", str(config), "--output-dir", str(out), "--resume-if-exists", *_COMMON]
        assert train_bootstrap.main(base) == 0
        record = (out / "resolved_config.yaml").read_text()
        with pytest.raises(SystemExit, match=r"differs from the run's at ppo\.policy_kwargs, which .* even with --force"):
            train_bootstrap.main([*base, "--force", "--set", "ppo.policy_kwargs={net_arch: [8]}"])
        assert len(calls) == 1 and (out / "resolved_config.yaml").read_text() == record
        assert not list(out.glob("resolved_config.before_resume_*"))
        # A hyperparameter the resume can apply is still accepted with --force.
        assert train_bootstrap.main([*base, "--force", "--set", "ppo.gamma=0.9"]) == 0
        assert calls[-1]["cfg"].ppo.gamma == 0.9 and len(list(out.glob("resolved_config.before_resume_*"))) == 1


BASE_FIXTURE = REPO_ROOT / "tests" / "data" / "base_8d9b90e_group"


class TestARunTheBaseCommitRecorded:
    """A run interrupted before the config defaults of other trainers changed continues with the same command.

    The record (tests/data/base_8d9b90e_group, made by commit 8d9b90e as
    tests/test_cross_version_records.py describes) holds that commit's
    defaults for feudal.reward_scale, feudal.intrinsic_reward_scale and
    self_play.min_win_rate_for_pool, which train_bootstrap.py never reads.
    """

    @pytest.fixture
    def base_run(self, fake_curriculum, tmp_path):
        calls, _ = fake_curriculum
        run = tmp_path / "20261219_082537_val_s5"
        run.mkdir()
        shutil.copy(BASE_FIXTURE / "resolved_config.yaml", run / "resolved_config.yaml")
        return calls, run

    def _launcher_argv(self, run: Path) -> list[str]:
        """The per-seed command run_seeds.py and the Vertex launcher build."""
        source = str(BASE_FIXTURE / "source.yaml")
        return ["--config", source, "--seed", "5", "--output-dir", str(run), "--resume-if-exists", "--strict", *_COMMON]

    def test_the_launchers_command_resumes_it_without_force(self, train_bootstrap, base_run, capsys):
        """prod-1 / cfgrun-1: it was refused for "differing" at three fields of sections the runner does not read."""
        calls, run = base_run
        argv = self._launcher_argv(run)
        assert train_bootstrap.main([*argv, "--check-only"]) == 0 and calls == []
        assert train_bootstrap.main(argv) == 0
        assert calls[-1]["resume"] is True and calls[-1]["force"] is False and calls[-1]["cfg"].seed == 5
        # Not a forced resume: the record is the one the base commit wrote.
        assert (run / "resolved_config.yaml").read_bytes() == (BASE_FIXTURE / "resolved_config.yaml").read_bytes()
        assert not list(run.glob("resolved_config.before_resume_*"))

    def test_a_difference_in_what_the_runner_reads_is_still_refused(self, train_bootstrap, base_run):
        calls, run = base_run
        with pytest.raises(SystemExit, match=r"differs from the run's resolved_config.yaml at:\n  ppo\.gamma\n"):
            train_bootstrap.main([*self._launcher_argv(run), "--set", "ppo.gamma=0.9"])
        assert calls == []

    def test_resume_strict_reads_the_runs_own_record_without_complaint(self, train_bootstrap, base_run, recwarn):
        """prod-2: --resume DIR --strict raised IgnoredConfigFieldError for defaults the old code had dumped."""
        from reinforcetactics.rl.config import IgnoredConfigFieldWarning

        calls, run = base_run
        argv = ["--resume", str(run), "--strict", "--no-gcs", "--skip-plots", "--skip-videos", "--sanity-episodes", "0"]
        assert train_bootstrap.main([*argv, "--check-only"]) == 0
        assert train_bootstrap.main(argv) == 0
        assert calls[-1]["resume"] is True and calls[-1]["cfg"].seed == 5
        # Without --strict the same record used to be reported as "fields this config sets".
        assert train_bootstrap.main(argv[:2] + argv[3:]) == 0
        assert not [w for w in recwarn if issubclass(w.category, IgnoredConfigFieldWarning)]

    def test_a_set_key_the_runner_does_not_read_is_reported_on_a_resume(self, train_bootstrap, base_run, capsys):
        """--resume RUN --set <unread key> --strict was accepted: the check was skipped with the record's."""
        from reinforcetactics.rl.config import IgnoredConfigFieldWarning

        calls, run = base_run
        before = _listing(run)
        argv = ["--resume", str(run), "--set", "feudal.manager_horizon=3", "--set", "logging.log_dir=x", *_COMMON[2:]]
        for extra in (["--check-only"], []):
            err = _usage(train_bootstrap, [*argv, "--strict", *extra], capsys)
            assert "--set feudal.manager_horizon (read only by train_feudal_rl.py), logging.log_dir (" in err
            assert "does not read them, so they have no effect on this run; drop them, or run without --strict" in err
            # Only what this command sets: not the record's own (old) feudal defaults.
            assert "reward_scale" not in err
        assert calls == [] and _listing(run) == before
        # Without --strict: a warning, and the run goes on.
        with pytest.warns(IgnoredConfigFieldWarning, match=r"--set feudal\.manager_horizon .*they have no effect on this run"):
            assert train_bootstrap.main(argv) == 0
        assert calls[-1]["resume"] is True

    def test_a_set_key_at_its_default_is_judged_as_on_a_fresh_start(
        self, train_bootstrap, base_run, tmp_path, capsys, recwarn
    ):
        """The per-seed command without --config passed --strict on its first launch and was refused when it resumed.

        A fresh start reports a field only when it is set away from its default; the resume reported every
        unread --set key, whatever its value.
        """
        from reinforcetactics.rl.config import IgnoredConfigFieldWarning

        calls, run = base_run
        # Each is TrainingConfig()'s default (and the base record's value, or absent from it).
        sets = ["--set", "feudal.manager_horizon=10", "--set", "logging.log_dir=./logs", "--set", "env.opponent_kwargs=null"]
        fresh = ["--config", str(BASE_FIXTURE / "source.yaml"), "--output-dir", str(tmp_path / "fresh"), "--seed", "5"]
        assert train_bootstrap.main([*fresh, "--resume-if-exists", "--strict", *sets, *_COMMON, "--check-only"]) == 0
        per_seed = ["--output-dir", str(run), "--resume-if-exists", "--seed", "5", "--strict", *sets, *_COMMON]
        assert train_bootstrap.main([*per_seed, "--check-only"]) == 0 and calls == []
        assert train_bootstrap.main(per_seed) == 0
        assert calls[-1]["resume"] is True and calls[-1]["cfg"].feudal.manager_horizon == 10
        assert train_bootstrap.main(["--resume", str(run), "--strict", *sets, *_COMMON[2:]]) == 0
        assert not [w for w in recwarn if issubclass(w.category, IgnoredConfigFieldWarning)]
        # A key set away from its default is still reported, the default-valued one beside it is not.
        argv = ["--resume", str(run), "--strict", "--set", "feudal.manager_horizon=10", "--set", "logging.log_dir=x"]
        err = _usage(train_bootstrap, [*argv, *_COMMON[2:]], capsys)
        assert "--set logging.log_dir (" in err and "manager_horizon" not in err

    def test_a_set_key_the_runner_reads_still_works_on_a_resume(self, train_bootstrap, base_run, recwarn):
        from reinforcetactics.rl.config import IgnoredConfigFieldWarning

        calls, run = base_run
        argv = ["--resume", str(run), "--strict", "--set", "ppo.device=cpu", "--set", "algorithm=maskable_ppo", *_COMMON[2:]]
        assert train_bootstrap.main(argv) == 0
        assert calls[-1]["resume"] is True and calls[-1]["cfg"].ppo.device == "cpu"
        assert not [w for w in recwarn if issubclass(w.category, IgnoredConfigFieldWarning)]
        # A read key that changes what the run trains is the resume check's to refuse, as before.
        with pytest.raises(SystemExit, match=r"differs from the run's resolved_config.yaml at:\n  env\.reward_config\.win\n"):
            train_bootstrap.main(["--resume", str(run), "--strict", "--set", "env.reward_config.win=3.0", *_COMMON[2:]])

    def test_strict_still_judges_a_config_the_user_passes(self, train_bootstrap, base_run, tmp_path, capsys):
        """Only the run's own record is exempt: --config FILE --strict on a resume is checked as on a fresh start."""
        import yaml

        calls, run = base_run
        data = yaml.safe_load((BASE_FIXTURE / "source.yaml").read_text(encoding="utf-8"))
        config = tmp_path / "edited.yaml"
        config.write_text(yaml.safe_dump({**data, "feudal": {"manager_horizon": 3}}), encoding="utf-8")
        argv = ["--config", str(config), "--seed", "5", "--output-dir", str(run), "--resume-if-exists", "--strict", *_COMMON]
        with pytest.raises(SystemExit) as excinfo:
            train_bootstrap.main(argv)
        assert excinfo.value.code == 2 and calls == []
        assert "feudal.manager_horizon = 3" in capsys.readouterr().err


class TestConfigErrorsAreUsageErrors:
    """A config that does not load or validate ends with one line on stderr and exit 2, not a traceback."""

    def _refused(self, train_bootstrap, argv, capsys) -> str:
        with pytest.raises(SystemExit) as excinfo:
            train_bootstrap.main(argv)
        assert excinfo.value.code == 2
        err = capsys.readouterr().err
        assert err.startswith("train_bootstrap.py: error: ") and "Traceback" not in err
        return err

    @pytest.mark.parametrize("override", ["env.per_turn_potential=true", "ppo.turn_discounting=true"])
    def test_an_unpaired_shaping_setting_given_with_set(self, train_bootstrap, fake_curriculum, tmp_path, capsys, override):
        """It was a ValueError traceback from TrainingConfig.validate (env-3's pairing rule)."""
        calls, config = fake_curriculum
        out = tmp_path / "run"
        for extra in (["--check-only"], []):
            argv = ["--config", str(config), "--output-dir", str(out), "--set", override, *_COMMON, *extra]
            err = self._refused(train_bootstrap, argv, capsys)
            assert len(err.splitlines()) == 1 and "must be set together" in err and str(config) in err
        assert calls == [] and not out.exists()

    def test_an_unpaired_shaping_setting_in_the_config_file(self, train_bootstrap, fake_curriculum, tmp_path, capsys):
        calls, _ = fake_curriculum
        config = tmp_path / "unpaired.yaml"
        config.write_text("env: {per_turn_potential: true}\n", encoding="utf-8")
        err = self._refused(
            train_bootstrap, ["--config", str(config), "--output-dir", str(tmp_path / "run"), *_COMMON], capsys
        )
        assert len(err.splitlines()) == 1 and "must be set together" in err
        assert calls == [] and not (tmp_path / "run").exists()

    def test_check_only_on_a_warm_start_that_is_not_there(self, train_bootstrap, fake_curriculum, tmp_path, capsys):
        """configs/ppo/skirmish_bc_selfplay.yaml carries a placeholder path until its BC checkpoint is built."""
        calls, _ = fake_curriculum
        config = REPO_ROOT / "configs" / "ppo" / "skirmish_bc_selfplay.yaml"
        argv = ["--config", str(config), "--output-dir", str(tmp_path / "run"), "--check-only", *_COMMON]
        err = self._refused(train_bootstrap, argv, capsys)
        assert len(err.splitlines()) == 1
        assert "warm_start_path 'benchmarks/bc/YYYYMMDD_HHMMSS/bc_warmstart.zip' does not exist" in err
        # --build-bc replaces the placeholder, so the same config checks out with its 8x8 scenarios
        # (the default ones are 6x6, which --check-only now refuses as the build does: see test_train_bootstrap_bc_preflight.py).
        scenarios = REPO_ROOT / "configs" / "imitation" / "bc_skirmish_warmstart.yaml"
        assert train_bootstrap.main([*argv, "--build-bc", "--bc-scenarios", str(scenarios)]) == 0
        assert calls == [] and not (tmp_path / "run").exists()

    @pytest.mark.parametrize(
        ("argv", "message"),
        [
            (["--set", "ppo.gamma=1.5"], "ppo.gamma must be in [0, 1]"),
            (["--set", "ppo.nope=1"], "Unknown config key: 'ppo.nope'"),
            (["--set", "env.n_envs=many"], "env.n_envs"),
        ],
    )
    def test_a_bad_set_value_or_key(self, train_bootstrap, fake_curriculum, tmp_path, capsys, argv, message):
        calls, config = fake_curriculum
        err = self._refused(
            train_bootstrap, ["--config", str(config), "--output-dir", str(tmp_path / "run"), *argv, *_COMMON], capsys
        )
        assert message in err and len(err.splitlines()) == 1
        assert calls == [] and not (tmp_path / "run").exists()

    def test_a_bc_scenario_on_a_map_that_does_not_exist(self, train_bootstrap, fake_curriculum, tmp_path, capsys):
        """It ended with exit 1, as a config the run cannot start with; a missing file is a usage error."""
        import yaml

        calls, config = fake_curriculum
        scenario = {"demonstrator": "medium", "opponent": "random", "n_episodes": 2, "max_turns": 4}
        scenarios = tmp_path / "bc.yaml"
        scenarios.write_text(
            yaml.safe_dump(
                {
                    "scenarios": [
                        {"name": "here", "map_file": "maps/1v1/beginner.csv", **scenario},
                        {"name": "gone", "map_file": "maps/1v1/no_such_map.csv", **scenario},
                    ]
                }
            ),
            encoding="utf-8",
        )
        out = tmp_path / "run"
        argv = ["--config", str(config), "--output-dir", str(out), "--build-bc", "--bc-scenarios", str(scenarios), *_COMMON]
        for extra in (["--check-only"], []):
            err = self._refused(train_bootstrap, [*argv, *extra], capsys)
            assert len(err.splitlines()) == 1
            # Worded as the loader words a scenario's other errors (scenarios[i] ('name')), naming the file.
            assert f"error: {scenarios}: scenarios[1] ('gone'): map file not found: maps/1v1/no_such_map.csv" in err
        assert calls == [] and not out.exists()

    def test_a_bc_scenario_file_that_is_not_yaml_is_one_line(self, train_bootstrap, fake_curriculum, tmp_path, capsys):
        """The parser's report spread over four lines here; build_bc_warmstart.py put it on one (config_error_message)."""
        calls, config = fake_curriculum
        scenarios = tmp_path / "bc.yaml"
        scenarios.write_text("scenarios: [1\n  - x\n", encoding="utf-8")
        out = tmp_path / "run"
        argv = ["--config", str(config), "--output-dir", str(out), "--build-bc", "--bc-scenarios", str(scenarios), *_COMMON]
        err = self._refused(train_bootstrap, [*argv, "--check-only"], capsys)
        assert len(err.splitlines()) == 1 and "while parsing a flow sequence" in err and str(scenarios) in err
        assert calls == [] and not out.exists()

    @pytest.mark.parametrize("map_file", [123, ["a.csv", "b.csv"], True])
    def test_a_bc_scenario_whose_map_file_is_not_a_path(self, train_bootstrap, fake_curriculum, tmp_path, capsys, map_file):
        """A map file check outside the handler of a wrong-typed value ended in a TypeError traceback, exit 1."""
        import yaml

        calls, config = fake_curriculum
        scenario = {"name": "odd", "map_file": map_file, "demonstrator": "medium", "opponent": "random", "n_episodes": 2}
        scenarios = tmp_path / "bc.yaml"
        scenarios.write_text(yaml.safe_dump({"scenarios": [scenario]}), encoding="utf-8")
        out = tmp_path / "run"
        argv = ["--config", str(config), "--output-dir", str(out), "--build-bc", "--bc-scenarios", str(scenarios), *_COMMON]
        for extra in (["--check-only"], []):
            err = self._refused(train_bootstrap, [*argv, *extra], capsys)
            # The rest is pathlib's wording, which differs between Python versions.
            assert len(err.splitlines()) == 1 and f"--bc-scenarios {scenarios}: " in err
            assert type(map_file).__name__ in err
        assert calls == [] and not out.exists()

    def test_a_config_file_that_does_not_exist_or_parse(self, train_bootstrap, fake_curriculum, tmp_path, capsys):
        calls, _ = fake_curriculum
        missing = tmp_path / "nope.yaml"
        err = self._refused(train_bootstrap, ["--config", str(missing), *_COMMON], capsys)
        assert err == f"train_bootstrap.py: error: Config file not found: {missing}\n"
        broken = tmp_path / "broken.yaml"
        broken.write_text("env: [1, 2\n  x: {", encoding="utf-8")
        assert str(broken) in self._refused(train_bootstrap, ["--config", str(broken), *_COMMON], capsys)
        assert calls == []


class TestArgumentErrorsAreUsageErrors:
    """records-2: the script's own argument checks exited 1 next to the usage errors' 2 (``--set foo`` 1, ``--set ppo.nosuch=1`` 2).

    Every one is a usage error now, under --check-only as without it: exit 2,
    one ``train_bootstrap.py: error:`` line and nothing written. So is a
    config value the run-start checks refuse (an unknown device: it was 1
    while an unknown policy was 2).
    """

    @pytest.mark.parametrize(
        ("argv", "message"),
        [
            (["--set", "foo"], "--set expects KEY=VALUE, got: 'foo'"),
            (["--set", "=3"], "--set expects KEY=VALUE, got: '=3'"),
            (["--set", "env.enabled_units=[W,"], "--set: a value is not YAML ("),
            (["--seed", "3", "--set", "seed=4"], "--seed and --set seed=... both set the seed"),
            (["--torch-threads", "0"], "--torch-threads must be >= 1, got 0"),
            (["--force"], "--force only applies to --resume"),
            (["--resume-if-exists"], "--resume-if-exists needs --output-dir"),
            (["--resume-if-exists", "--resume", "{run}", "--output-dir", "{run}"], "drop --resume"),
            (["--resume", "{run}", "--build-bc"], "--resume continues a run; it cannot be combined with --build-bc"),
            (["--resume", "{run}", "--output-dir", "{other}"], "writes into that directory; drop --output-dir"),
            (["--set", "ppo.device=tpu"], "ppo.device 'tpu' is not a torch device"),
            (["--device", "tpu"], "ppo.device 'tpu' is not a torch device"),
            (["--set", "ppo.policy=nope.Policy"], "ppo.policy 'nope.Policy' cannot be imported"),
            (["--set", "seed=4294967296"], "seed must be at most 2**32 - 1"),
        ],
        ids=lambda value: " ".join(value) if isinstance(value, list) else None,
    )
    def test_is_exit_2_with_one_line_and_nothing_written(
        self, train_bootstrap, fake_curriculum, tmp_path, capsys, argv, message
    ):
        calls, config = fake_curriculum
        run, other = tmp_path / "run", tmp_path / "other"
        argv = [a.format(run=run, other=other) for a in argv]
        before = sorted(p.name for p in tmp_path.iterdir())
        common = [a for a in _COMMON if a not in ("--device", "cpu")]  # the device is the config's (or the case's)
        err = _usage(train_bootstrap, ["--config", str(config), *argv, "--check-only", *common], capsys)
        assert message in err and "Traceback" not in err
        assert sorted(p.name for p in tmp_path.iterdir()) == before and calls == []

    def test_a_run_record_that_does_not_load_with_config(self, train_bootstrap, fake_curriculum, tmp_path, capsys):
        """records-verify-m1: through --config (the launcher's command) a torn record was a yaml traceback, exit 1.

        Through --resume without --config the same record was already the
        one-line usage error; both name the record now.
        """
        calls, config = fake_curriculum
        out = tmp_path / "run"
        assert train_bootstrap.main(["--config", str(config), "--output-dir", str(out), *_COMMON]) == 0
        record = out / "resolved_config.yaml"
        record.write_text(record.read_text(encoding="utf-8")[:-40] + "\n  x: [", encoding="utf-8")  # cut short
        before = _listing(out)
        launcher = ["--config", str(config), "--output-dir", str(out), "--resume-if-exists", *_COMMON]
        for argv in (launcher, ["--resume", str(out), *_COMMON], ["--resume", str(out), "--config", str(config), *_COMMON]):
            for extra in (["--check-only"], []):
                err = _usage(train_bootstrap, [*argv, *extra], capsys)
                assert err.startswith(f"train_bootstrap.py: error: {record}: ") and "Traceback" not in err
        assert _listing(out) == before and len(calls) == 1


class TestStallMessageAndStageTable:
    def test_a_stalled_run_is_reported_with_its_recorded_verdict(self, train_bootstrap, fake_curriculum, tmp_path, capsys):
        """rep-10: a Wilson stall read "peak gate WR 62.0%, threshold 0.6", as if it had cleared the bar."""
        import json

        calls, config = fake_curriculum
        out = tmp_path / "run"
        out.mkdir()
        status = {
            "status": "curriculum_stalled",
            "stalled_stage": "S3",
            "peak_win_rate": 0.62,
            "threshold": 0.6,
            "patience": 2,
            "retries_used": 1,
            "gate": {"criterion": "wilson", "confidence": 0.95, "peak_gate_value": 0.48, "passes": 0, "evals_judged": 5},
        }
        argv = ["--config", str(config), "--output-dir", str(out), "--resume-if-exists", *_COMMON]
        # A record from before the verdict was written: derived from its gate record.
        (out / "run_status.json").write_text(json.dumps(status))
        assert train_bootstrap.main(argv) == 3
        printed = capsys.readouterr().out
        derived = "peak Wilson 95% lower bound of win_rate 48.0% did not reach threshold 60.0% (win_rate peaked at 62.0%)"
        assert f"stalled at stage 'S3' ({derived}; 1 retry/retries)" in printed and "peak gate WR" not in printed
        # A current record: the sentence the runner wrote.
        (out / "run_status.json").write_text(json.dumps({**status, "verdict": "the recorded verdict"}))
        assert train_bootstrap.main(argv) == 3
        assert "stalled at stage 'S3' (the recorded verdict; 1 retry/retries)" in capsys.readouterr().out
        # A record with neither still gets a line and the exit code.
        (out / "run_status.json").write_text(json.dumps({"status": "curriculum_stalled", "stalled_stage": "S3"}))
        assert train_bootstrap.main(argv) == 3
        assert "stalled at stage 'S3' (no verdict recorded; 0 retry/retries)" in capsys.readouterr().out
        assert calls == []

    def test_the_stage_table_shows_gate_evals_and_warns_without_failing(self, train_bootstrap, capsys, sigterm_guard):
        """boot-2: warn only -- the pilot is unpromotable on purpose and its documented command passes --strict."""
        pilot = REPO_ROOT / "configs" / "ppo" / "advanced_bridge_pilot.yaml"
        assert train_bootstrap.main(["--config", str(pilot), "--check-only", "--strict", "--device", "cpu"]) == 0
        printed = capsys.readouterr().out
        assert "gate_evals=0-1 (needs 2)" in printed
        assert "[warn] stage 'beginner_public_advanced_bridge_25' cannot promote: at most 1 eval(s)" in printed
        # The production config has no such stage; the finding's override gives it three.
        argv = ["--config", str(CONFIG), "--check-only", "--strict", "--device", "cpu"]
        assert train_bootstrap.main(argv) == 0
        printed = capsys.readouterr().out
        assert "[warn]" not in printed and "starter_simple" in printed and "gate_evals=4-5 (needs 2)" in printed
        assert train_bootstrap.main([*argv, "--set", "eval.eval_freq=400000"]) == 0
        printed = capsys.readouterr().out
        assert printed.count("[warn] stage") == 3 and "[warn] stage 'starter_simple' cannot promote" in printed


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal delivery")
def test_sigterm_mid_stage_then_the_identical_command_completes(tmp_path):
    """The per-seed command of run_seeds.py, killed mid-stage and re-run unchanged, finishes the run."""
    import json

    from tests.test_curriculum_recovery import _tiny_config

    config = _tiny_config(tmp_path, 3_200)
    out = tmp_path / "run"
    env = {k: v for k, v in os.environ.items() if k not in ("GCS_OUTPUT_URI", "AIP_MODEL_DIR", "GCS_WRAPPER_SYNC")}
    env.update(PYTHONPATH=str(REPO_ROOT), SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", MPLBACKEND="Agg")
    command = [
        sys.executable,
        str(SCRIPT),
        "--config",
        str(config),
        "--seed",
        "7",
        "--output-dir",
        str(out),
        "--resume-if-exists",
        "--strict",
        *_COMMON,
    ]
    proc = subprocess.Popen(command, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    jsonl = out / "s2" / "eval_results.jsonl"
    try:
        deadline = time.monotonic() + 300
        while not (jsonl.exists() and len(jsonl.read_text().splitlines()) >= 3):
            if proc.poll() is not None or time.monotonic() > deadline:
                proc.kill()
                pytest.fail(f"never reached stage 2:\n{proc.communicate()[0][-4000:]}")
            time.sleep(0.05)
        proc.send_signal(signal.SIGTERM)
        first = proc.communicate(timeout=120)[0]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == 143, first[-4000:]
    assert not (out / "run_status.json").exists()

    resumed = subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=600, check=False)
    assert resumed.returncode == 0, resumed.stdout[-4000:] + resumed.stderr[-4000:]
    assert "interrupted run found; resuming it" in resumed.stdout
    status = json.loads((out / "run_status.json").read_text())
    assert status["status"] == "completed_curriculum" and status["resume_count"] == 1
    # Once more: the run is finished, so nothing runs.
    again = subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300, check=False)
    assert again.returncode == 0 and "already complete" in again.stdout


@pytest.mark.parametrize(
    ("criterion", "seat_rule", "expected"),
    [
        ("point", "mean", None),
        ("point", "min", "WARNING: Sanity block score 50.0%"),
        ("wilson", "min", "WARNING: Sanity block score 31.2%"),
        ("rolling", "min", "rolling gate compares the mean of 3 evaluation blocks"),
    ],
)
def test_final_sanity_matches_gate_score_both_seat_rules_and_rolling_window(
    train_bootstrap, monkeypatch, capsys, criterion, seat_rule, expected
):
    from unittest.mock import Mock

    from reinforcetactics.rl import bootstrap, evaluation, saved_policy
    from reinforcetactics.rl.config import load_config

    cfg = load_config(CONFIG)
    stage = next(s for s in cfg.curriculum.stages if s.opponent == "mixed")
    stage.eval_opponent = "difficulty_advanced"
    stage.eval_seat_aggregate = seat_rule
    stage.promotion_criterion = criterion
    stage.promotion_score = "win_plus_half_draw"
    stage.promotion_confidence = 0.9
    stage.promotion_rolling_k = 3
    stage.promotion_win_rate = 0.65
    cfg.eval.eval_seats = [1, 2]
    cfg.eval.eval_deterministic = False
    cfg.eval.eval_both_modes = True
    cfg.eval.pair_seat_seeds = False
    env = Mock()
    factory = Mock(return_value=env)
    monkeypatch.setattr(bootstrap, "make_stage_env", factory)
    monkeypatch.setattr(saved_policy, "load_saved_policy", lambda path, device="cpu": object())
    row = {
        "episodes": 20,
        "win_rate": 0.6,
        "avg_reward": 0.0,
        "wins": 12,
        "losses": 3,
        "draws": 5,
        "by_seat": {
            1: {"wins": 9, "draws": 1, "episodes": 10, "win_rate": 0.9},
            2: {"wins": 3, "draws": 4, "episodes": 10, "win_rate": 0.3},
        },
    }
    evaluate = Mock(return_value=row)
    monkeypatch.setattr(evaluation, "evaluate_model", evaluate)
    train_bootstrap._final_sanity_eval({"final_model_path": "model.zip", "history": [{"stage": stage.name}]}, cfg, 10)
    out = capsys.readouterr().out
    assert factory.call_args.args[0].opponent == "difficulty_advanced"
    # The first-legal-action baseline of a flat_discrete run, then the checkpoint in both modes.
    assert [c.kwargs["deterministic"] for c in evaluate.call_args_list] == [True, False, True]
    assert [isinstance(c.args[0], evaluation.FirstActionPolicy) for c in evaluate.call_args_list] == [True, False, False]
    assert len({c.kwargs["seed"] for c in evaluate.call_args_list}) == 1
    assert all(c.kwargs["seats"] == [1, 2] and c.kwargs["pair_seat_seeds"] is False for c in evaluate.call_args_list)
    assert out.count("pooled WR=60.0%") == out.count("(first-legal-action baseline WR=60.0%)") == 2
    if expected:
        assert out.count(expected) == 1
    if expected is None or criterion == "rolling":
        assert "WARNING" not in out
    env.close.assert_called_once()
