"""reinforcetactics.experiments.run_context: a trainer's run directory, records, stop signals and exit code.

The trainers used to do each of these by hand and differently: run
directories named by the second (two launches shared one), a config record
written at the end or only on success, SIGTERM that killed the run or was
reported as exit 0, and no record of how a run ended.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest

from reinforcetactics import logsetup
from reinforcetactics.experiments import run_context
from reinforcetactics.experiments.run_context import (
    CONFIG_FILE,
    PROVENANCE_KEY,
    STATUS_FILE,
    RunContext,
    commit_info,
    json_default,
    library_versions,
    new_run_dir,
)
from reinforcetactics.experiments.seed_runs import RUN_LOCK, RunLockedError

REPO_ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 19, 3, 4, 30, tzinfo=UTC)


@pytest.fixture
def signal_handlers():
    """The SIGTERM / SIGINT handlers in place before the test, and put back after it."""
    saved = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    yield saved
    for signum, handler in saved.items():
        signal.signal(signum, handler)


def _context(run_dir: Path, **kwargs) -> RunContext:
    kwargs.setdefault("trainer", "train_test.py")
    kwargs.setdefault("log_name", None)
    return RunContext(run_dir, **kwargs)


def _status(run_dir: Path) -> dict:
    return json.loads((run_dir / STATUS_FILE).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- run directories


class TestNewRunDir:
    def test_the_name_is_prefix_utc_stamp_and_seed(self, tmp_path):
        run_dir = new_run_dir(tmp_path / "logs", "self_play", seed=3, now=NOW)
        assert run_dir == tmp_path / "logs" / "self_play_20261219T030430Z_s3"
        assert run_dir.is_dir()
        assert new_run_dir(tmp_path / "logs", "flat_ppo", now=NOW).name == "flat_ppo_20261219T030430Z"

    def test_a_local_time_is_named_in_utc(self, tmp_path):
        from datetime import timedelta, timezone

        local = NOW.astimezone(timezone(timedelta(hours=-8)))
        assert new_run_dir(tmp_path, "self_play", now=local).name == "self_play_20261219T030430Z"

    def test_runs_started_in_the_same_second_get_their_own_directories(self, tmp_path):
        """Same second, same seed: the names used to be equal, and mkdir(exist_ok=True) shared the directory."""
        made = [new_run_dir(tmp_path, "self_play", seed=1, now=NOW) for _ in range(3)]
        assert [p.name for p in made] == [
            "self_play_20261219T030430Z_s1",
            "self_play_20261219T030430Z_s1_2",
            "self_play_20261219T030430Z_s1_3",
        ]
        assert all(p.is_dir() for p in made)

    def test_a_file_in_the_way_is_skipped_too(self, tmp_path):
        (tmp_path / "self_play_20261219T030430Z").write_text("not a directory")
        assert new_run_dir(tmp_path, "self_play", now=NOW).name == "self_play_20261219T030430Z_2"

    def test_it_gives_up_when_every_name_is_taken(self, tmp_path, monkeypatch):
        monkeypatch.setattr(run_context, "_MAX_NAME_ATTEMPTS", 2)
        new_run_dir(tmp_path, "self_play", now=NOW)
        new_run_dir(tmp_path, "self_play", now=NOW)
        with pytest.raises(FileExistsError, match="2 names are taken"):
            new_run_dir(tmp_path, "self_play", now=NOW)

    def test_the_default_stamp_is_now(self, tmp_path):
        before = datetime.now(UTC).strftime("%Y%m%dT%H")
        assert new_run_dir(tmp_path, "run").name.startswith(f"run_{before[:8]}T")


# ----------------------------------------------------------------------------- the config record


class TestWriteConfig:
    def test_the_records_keys_stay_flat_and_provenance_is_added(self, tmp_path):
        run = _context(tmp_path / "run", seed=7, argv=["train_test.py", "--seed", "7"])
        with run:
            path = run.write_config({"fog_of_war": True, "env_kwargs": {"gamma": 0.99}, "policy_class": dict})
        record = json.loads(path.read_text(encoding="utf-8"))

        assert path == tmp_path / "run" / CONFIG_FILE
        assert record["fog_of_war"] is True and record["env_kwargs"] == {"gamma": 0.99}
        assert record["policy_class"] == "builtins.dict"  # a class by its dotted name
        provenance = record[PROVENANCE_KEY]
        assert provenance["trainer"] == "train_test.py"
        assert provenance["argv"] == ["train_test.py", "--seed", "7"]
        assert provenance["seed"] == 7 and provenance["pid"] == os.getpid()
        assert provenance["created_at"] == run.started_at
        assert set(provenance["git"]) >= {"commit", "short", "dirty"}
        assert set(provenance["libraries"]) == set(run_context.LIBRARIES)
        assert not list((tmp_path / "run").glob("*.partial"))

    def test_argv_defaults_to_the_process_command_line(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["prog", "--flag"])
        assert _context(tmp_path).provenance()["argv"] == ["prog", "--flag"]

    def test_a_second_write_replaces_the_record_and_keeps_the_provenance(self, tmp_path):
        with _context(tmp_path) as run:
            first = json.loads(run.write_config({"n_steps": 2048}).read_text())
            second = json.loads(run.write_config({"n_steps": 8, "resume": {"from": "c.zip"}}).read_text())
        assert second["n_steps"] == 8 and second["resume"] == {"from": "c.zip"}
        assert second[PROVENANCE_KEY] == first[PROVENANCE_KEY]

    def test_a_record_with_its_own_provenance_key_is_refused(self, tmp_path):
        with _context(tmp_path) as run, pytest.raises(ValueError, match="already has a 'provenance' key"):
            run.write_config({PROVENANCE_KEY: {}})
        assert not (tmp_path / CONFIG_FILE).exists()

    def test_another_file_name(self, tmp_path):
        with _context(tmp_path) as run:
            assert run.write_config({"a": 1}, "run_config.json") == tmp_path / "run_config.json"

    def test_json_default(self):
        assert json_default(RunContext) == "reinforcetactics.experiments.run_context.RunContext"
        assert json_default(Path("a/b")) == "a/b"

    def test_library_versions_name_each_library(self):
        versions = library_versions()
        assert list(versions) == list(run_context.LIBRARIES)
        assert versions["numpy"] and versions["reinforcetactics"]

    def test_the_launchers_commit_is_used_where_there_is_no_checkout(self, monkeypatch):
        monkeypatch.setattr(run_context, "git_info", lambda: {"commit": None, "short": None, "dirty": None})
        assert commit_info() == {"commit": None, "short": None, "dirty": None}
        monkeypatch.setenv("RT_GIT_COMMIT", "0123456789abcdef")
        assert commit_info() == {"commit": "0123456789abcdef", "short": "0123456", "dirty": None, "source": "RT_GIT_COMMIT"}

    def test_a_checkouts_own_commit_wins_over_the_variable(self, monkeypatch):
        monkeypatch.setattr(run_context, "git_info", lambda: {"commit": "f" * 40, "short": "f" * 7, "dirty": False})
        monkeypatch.setenv("RT_GIT_COMMIT", "0123456789abcdef")
        assert commit_info()["commit"] == "f" * 40


# ----------------------------------------------------------------------------- how the run ended


class TestEndStatus:
    def test_completed(self, tmp_path):
        run = _context(tmp_path)
        with run:
            assert run.status is None
            run.record(start_num_timesteps=0)
            run.finish(total_timesteps=128, model="final_model.zip")

        assert (run.status, run.exit_code) == ("completed", 0)
        status = _status(tmp_path)
        assert status["status"] == "completed" and status["exit_code"] == 0
        assert status["trainer"] == "train_test.py"
        assert status["started_at"] == run.started_at and status["written_at"] >= run.started_at
        assert (status["start_num_timesteps"], status["total_timesteps"], status["model"]) == (0, 128, "final_model.zip")
        assert "signal" not in status and "error" not in status and "forced" not in status

    def test_a_run_that_never_calls_finish_still_completes(self, tmp_path):
        with _context(tmp_path) as run:
            pass
        assert run.status == "completed" and _status(tmp_path)["status"] == "completed"

    def test_a_crash_is_recorded_as_failed_with_the_exception_type(self, tmp_path):
        """A crashed run used to leave the same files as a finished one, or no record at all."""
        run = _context(tmp_path)
        with pytest.raises(RuntimeError, match="boom"), run:
            run.record(total_timesteps=64)
            raise RuntimeError("boom")

        assert (run.status, run.exit_code) == ("failed", 1)
        status = _status(tmp_path)
        assert status["status"] == "failed" and status["exit_code"] == 1
        assert status["error"] == {"type": "RuntimeError", "message": "boom"}
        assert status["total_timesteps"] == 64  # what the trainer had recorded by then

    def test_an_exception_class_outside_builtins_is_named_with_its_module(self, tmp_path):
        with pytest.raises(RunLockedError), _context(tmp_path):
            raise RunLockedError("x" * 5000)
        error = _status(tmp_path)["error"]
        assert error["type"] == "reinforcetactics.experiments.seed_runs.RunLockedError"
        assert len(error["message"]) == 2000

    def test_exit_code_is_not_known_before_the_run_ends(self, tmp_path):
        with _context(tmp_path) as run, pytest.raises(RuntimeError, match="has not ended"):
            run.exit_code  # noqa: B018

    def test_sys_exit_zero_is_completed_and_non_zero_is_failed(self, tmp_path):
        with pytest.raises(SystemExit), _context(tmp_path / "ok") as ok:
            raise SystemExit(0)
        assert ok.status == "completed"
        with pytest.raises(SystemExit), _context(tmp_path / "bad") as bad:
            raise SystemExit(3)
        assert bad.status == "failed" and bad.exit_code == 1
        assert _status(tmp_path / "bad")["error"] == {"type": "SystemExit", "message": "3"}

    def test_a_status_that_cannot_be_written_does_not_hide_the_runs_own_error(self, tmp_path, monkeypatch, caplog):
        def refuse(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(run_context, "write_json_atomic", refuse)
        run = _context(tmp_path)
        with caplog.at_level("WARNING", logger="reinforcetactics.experiments.run_context"):
            with pytest.raises(RuntimeError, match="boom"), run:
                raise RuntimeError("boom")
        assert run.status == "failed"
        assert "could not write" in caplog.text and "disk full" in caplog.text


# ----------------------------------------------------------------------------- stop signals


class TestStopSignals:
    def test_the_first_signal_only_asks_the_trainer_to_stop(self, tmp_path, signal_handlers, capfd):
        """SIGTERM used to kill the run with nothing saved (self-play) or end it with exit 0 (feudal, AlphaZero)."""
        run = _context(tmp_path)
        with run:
            assert not run.stop_requested
            signal.raise_signal(signal.SIGTERM)
            assert run.stop_requested and run.signum == signal.SIGTERM
            run.record(total_timesteps=96, model="interrupted_model.zip")  # the trainer saved and left

        assert (run.status, run.exit_code) == ("interrupted", 143)
        status = _status(tmp_path)
        assert status["status"] == "interrupted" and status["exit_code"] == 143
        assert status["signal"] == {"number": 15, "name": "SIGTERM"}
        assert status["forced"] is False
        assert status["model"] == "interrupted_model.zip"
        assert "received SIGTERM: stopping at the next safe point" in capfd.readouterr().err

    def test_ctrl_c_is_130(self, tmp_path, signal_handlers):
        run = _context(tmp_path)
        with run:
            signal.raise_signal(signal.SIGINT)  # no KeyboardInterrupt: the trainer gets to save
        assert (run.status, run.exit_code) == ("interrupted", 130)
        assert _status(tmp_path)["signal"]["name"] == "SIGINT"

    def test_a_second_signal_exits_at_once(self, tmp_path, signal_handlers, capfd):
        """A run stuck before its safe point (a hung worker, a long eval) must not ignore SIGTERM for good."""
        run = _context(tmp_path)
        with pytest.raises(SystemExit) as exit_info, run:
            signal.raise_signal(signal.SIGINT)
            signal.raise_signal(signal.SIGTERM)
            pytest.fail("the second signal did not raise")

        assert exit_info.value.code == 143
        assert (run.status, run.exit_code) == ("interrupted", 143)
        status = _status(tmp_path)
        assert status["signal"] == {"number": 15, "name": "SIGTERM"} and status["forced"] is True
        assert "received SIGTERM: exiting now" in capfd.readouterr().err

    def test_a_signal_after_finish_does_not_make_a_completed_run_interrupted(self, tmp_path, signal_handlers):
        run = _context(tmp_path)
        with run:
            run.finish(total_timesteps=128)
            signal.raise_signal(signal.SIGTERM)
        assert (run.status, run.exit_code) == ("completed", 0)
        assert _status(tmp_path)["status"] == "completed"

    def test_a_second_signal_after_finish_cuts_off_a_completed_run(self, tmp_path, signal_handlers):
        """It used to say interrupted next to the final model; the record keeps the exit code the process ends with."""
        seen: dict = {}
        run = _context(tmp_path)
        with pytest.raises(SystemExit) as exit_info, run:
            run.finish(model="final_model.zip")
            try:
                signal.raise_signal(signal.SIGINT)
                signal.raise_signal(signal.SIGTERM)  # while the trainer's finally closes its envs
            finally:
                seen["status"] = _status(tmp_path)  # written by the handler, before anything unwinds

        assert exit_info.value.code == 143
        assert (run.status, run.exit_code) == ("completed", 143)
        for status in (seen["status"], _status(tmp_path)):
            assert (status["status"], status["forced"], status["exit_code"]) == ("completed", True, 143)
            assert status["signal"] == {"number": 15, "name": "SIGTERM"} and status["model"] == "final_model.zip"

    def test_exit_mode_after_finish_is_completed_and_forced(self, tmp_path, signal_handlers):
        run = _context(tmp_path, on_signal="exit")
        with pytest.raises(SystemExit) as exit_info, run:
            run.finish()
            signal.raise_signal(signal.SIGTERM)
        assert exit_info.value.code == 143
        assert (run.status, run.exit_code) == ("completed", 143)
        status = _status(tmp_path)
        assert (status["status"], status["forced"], status["exit_code"]) == ("completed", True, 143)

    def test_exit_mode_raises_on_the_first_signal(self, tmp_path, signal_handlers):
        """The curriculum runner's style: SystemExit unwinds the trainer's own finally blocks."""
        run = _context(tmp_path, on_signal="exit")
        with pytest.raises(SystemExit) as exit_info, run:
            signal.raise_signal(signal.SIGTERM)
        assert exit_info.value.code == 143
        assert (run.status, run.exit_code) == ("interrupted", 143)
        assert _status(tmp_path)["forced"] is True

    def test_an_unknown_signal_mode_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="on_signal must be"):
            _context(tmp_path, on_signal="ignore")

    def test_a_crash_after_a_stop_request_is_still_a_failure(self, tmp_path, signal_handlers):
        run = _context(tmp_path)
        with pytest.raises(BrokenPipeError), run:
            signal.raise_signal(signal.SIGTERM)
            raise BrokenPipeError("worker gone")
        status = _status(tmp_path)
        assert (run.status, run.exit_code) == ("failed", 1)
        assert status["error"]["type"] == "BrokenPipeError" and status["signal"]["name"] == "SIGTERM"

    def test_keyboard_interrupt_without_the_handlers_is_interrupted(self, tmp_path):
        run = _context(tmp_path, handle_signals=False)
        with pytest.raises(KeyboardInterrupt), run:
            raise KeyboardInterrupt
        assert (run.status, run.exit_code) == ("interrupted", 130)
        assert _status(tmp_path)["forced"] is True

    def test_the_handlers_are_put_back_when_the_run_ends(self, tmp_path, signal_handlers):
        with _context(tmp_path / "a"):
            assert signal.getsignal(signal.SIGTERM) != signal_handlers[signal.SIGTERM]
            assert signal.getsignal(signal.SIGINT) != signal_handlers[signal.SIGINT]
        assert {s: signal.getsignal(s) for s in signal_handlers} == signal_handlers
        with pytest.raises(RuntimeError), _context(tmp_path / "b"):
            raise RuntimeError("boom")
        assert {s: signal.getsignal(s) for s in signal_handlers} == signal_handlers

    def test_handle_signals_false_leaves_them_alone(self, tmp_path, signal_handlers):
        with _context(tmp_path, handle_signals=False):
            assert {s: signal.getsignal(s) for s in signal_handlers} == signal_handlers

    def test_off_the_main_thread_signals_are_left_alone(self, tmp_path, signal_handlers):
        """signal.signal() raises there; a notebook's worker thread can still run a trainer."""
        seen: list[object] = []

        def run_in_thread():
            with _context(tmp_path) as run:
                seen.append(signal.getsignal(signal.SIGTERM))
            seen.append(run.status)

        thread = threading.Thread(target=run_in_thread)
        thread.start()
        thread.join()
        assert seen == [signal_handlers[signal.SIGTERM], "completed"]


# ----------------------------------------------------------------------------- a forced exit


class _Worker:
    """A worker process as close_resource() sees one."""

    def __init__(self, *, dies_on_terminate: bool = True) -> None:
        self.calls: list[str] = []
        self._alive = True
        self._dies_on_terminate = dies_on_terminate

    def terminate(self) -> None:
        self.calls.append("terminate")
        if self._dies_on_terminate:
            self._alive = False

    def join(self, timeout: float | None = None) -> None:
        assert timeout is not None, "an unbounded join can wait for good"
        self.calls.append("join")

    def is_alive(self) -> bool:
        return self._alive

    def kill(self) -> None:
        self.calls.append("kill")
        self._alive = False


class _SubprocEnv:
    """A SubprocVecEnv as close_resource() sees one: its close() waits on the workers."""

    def __init__(self, workers: list[_Worker], *, waiting: bool = False) -> None:
        self.processes = workers
        self.waiting = waiting  # a step sent, its replies not all read
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _Wrapper:
    """A VecEnvWrapper: it holds the env in ``venv`` and forwards every other attribute to it."""

    def __init__(self, venv: object) -> None:
        self.venv = venv

    def __getattr__(self, name: str) -> object:
        return getattr(self.venv, name)

    def close(self) -> None:
        self.venv.close()  # type: ignore[attr-defined]


class TestForcedExit:
    """The second signal: the run is cut off where it stood, and what unwinds next must not be able to keep it alive."""

    def test_the_status_is_written_before_anything_unwinds(self, tmp_path, signal_handlers):
        """It used to be written when the context exited: a trainer stuck in its finally block left none."""
        seen: dict = {}
        run = _context(tmp_path)
        with pytest.raises(SystemExit), run:
            try:
                run.record(start_num_timesteps=0)
                signal.raise_signal(signal.SIGTERM)
                assert not (tmp_path / STATUS_FILE).exists() and not run.forced_exit
                signal.raise_signal(signal.SIGTERM)
            finally:
                seen["forced_exit"] = run.forced_exit
                seen["status"] = _status(tmp_path)
                run.record(total_timesteps=64)  # what the trainer's finally adds still reaches the record

        assert seen["forced_exit"] is True
        assert seen["status"]["status"] == "interrupted" and seen["status"]["forced"] is True
        assert seen["status"]["exit_code"] == 143 and seen["status"]["start_num_timesteps"] == 0
        assert _status(tmp_path)["total_timesteps"] == 64

    def test_a_stop_request_alone_is_not_a_forced_exit(self, tmp_path, signal_handlers):
        with _context(tmp_path) as run:
            signal.raise_signal(signal.SIGTERM)
            assert run.stop_requested and not run.forced_exit

    def test_exit_mode_is_forced_from_the_first_signal(self, tmp_path, signal_handlers):
        run = _context(tmp_path, on_signal="exit")
        with pytest.raises(SystemExit), run:
            signal.raise_signal(signal.SIGTERM)
        assert run.forced_exit

    def test_close_ends_the_workers_instead_of_waiting_on_them(self, tmp_path, signal_handlers):
        """SubprocVecEnv.close() after a SystemExit in the middle of a step waits for replies that were already read."""
        workers = [_Worker(), _Worker(dies_on_terminate=False)]
        env = _Wrapper(_SubprocEnv(workers))
        run = _context(tmp_path)
        with pytest.raises(SystemExit), run:
            try:
                signal.raise_signal(signal.SIGTERM)
                signal.raise_signal(signal.SIGTERM)
            finally:
                run.close(env, "the training envs")

        assert not env.venv.closed
        assert workers[0].calls == ["terminate", "join"]
        # One that ignores SIGTERM is killed, and waited on: until then it still reads as alive.
        assert workers[1].calls == ["terminate", "join", "kill", "join"]

    def test_close_is_an_ordinary_close_otherwise(self, tmp_path, signal_handlers, caplog):
        workers = [_Worker()]
        env = _Wrapper(_SubprocEnv(workers))
        with _context(tmp_path) as run:
            signal.raise_signal(signal.SIGTERM)  # a stop request: the trainer reached its safe point
            run.close(env, "the training envs")
        assert env.venv.closed and workers[0].calls == []

        class Broken:
            def close(self) -> None:
                raise BrokenPipeError("worker gone")

        with caplog.at_level("WARNING"), _context(tmp_path / "b") as run:
            run.close(Broken(), "the eval env")  # logged, not raised: the run's own outcome matters more
        assert "could not close the eval env" in caplog.text

    def test_an_env_left_in_the_middle_of_a_step_is_never_asked_to_close(self):
        """A worker that died mid-step (OOM kill) left ``waiting`` set, and close() then read a live worker's pipe for good."""
        workers = [_Worker(), _Worker()]
        env = _Wrapper(_SubprocEnv(workers, waiting=True))
        run_context.close_resource(env, "the training envs")
        assert not env.venv.closed and all(w.calls == ["terminate", "join"] for w in workers)

    def test_an_interrupt_unwinding_through_the_caller_counts_as_a_forced_exit(self):
        """Ctrl-C without a RunContext handler (a notebook): the KeyboardInterrupt left step_wait half read too."""
        workers = [_Worker()]
        env = _Wrapper(_SubprocEnv(workers))
        with pytest.raises(KeyboardInterrupt):
            try:
                raise KeyboardInterrupt
            finally:
                run_context.close_resource(env, "the training envs")
        assert not env.venv.closed and workers[0].calls == ["terminate", "join"]

        settled = _Wrapper(_SubprocEnv([_Worker()]))
        try:
            raise KeyboardInterrupt
        except KeyboardInterrupt:
            pass
        run_context.close_resource(settled, "the training envs")  # handled and over: an ordinary close
        assert settled.venv.closed

    def test_an_in_process_env_is_closed_even_after_a_forced_exit(self):
        class Env:
            closed = False
            processes = "not worker processes"

            def close(self) -> None:
                self.closed = True

        env = Env()
        run_context.close_resource(env, "the eval env", forced=True)
        assert env.closed

    def test_the_workers_are_found_under_every_wrapper(self):
        workers = [_Worker(), _Worker()]
        env = _Wrapper(_Wrapper(_SubprocEnv(workers)))
        run_context.close_resource(env, "the training envs", forced=True)
        assert not env.venv.venv.closed and all(w.calls == ["terminate", "join"] for w in workers)

    def test_a_signal_while_the_record_is_written_changes_nothing(self, tmp_path, signal_handlers, monkeypatch):
        """Two signals inside __exit__ used to raise SystemExit out of the status write: a finished run with no record."""
        real = run_context.write_json_atomic

        def interrupted_write(path, payload, **kwargs):
            if Path(path).name == STATUS_FILE:
                signal.raise_signal(signal.SIGTERM)
                signal.raise_signal(signal.SIGTERM)
            real(path, payload, **kwargs)

        monkeypatch.setattr(run_context, "write_json_atomic", interrupted_write)
        with _context(tmp_path) as run:
            run.finish(total_timesteps=128)
        assert (run.status, run.exit_code) == ("completed", 0)
        assert _status(tmp_path)["status"] == "completed"

    def _run_script(self, tmp_path, body: str) -> subprocess.CompletedProcess:
        script = tmp_path / "forced.py"
        script.write_text(
            "import signal, sys, threading, time\n"
            "from reinforcetactics.experiments.run_context import RunContext\n"
            f"run = RunContext({str(tmp_path / 'run')!r}, trainer='t.py', log_name=None, forced_exit_timeout=0.5)\n" + body,
            encoding="utf-8",
        )
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
        return subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=30, env=env)

    def test_cleanup_that_never_returns_cannot_keep_the_process_alive(self, tmp_path):
        """The hang this is for: a finally block waiting on a worker pipe, after 'send it again to exit now'."""
        result = self._run_script(
            tmp_path,
            "with run:\n"
            "    try:\n"
            "        signal.raise_signal(signal.SIGTERM)\n"
            "        signal.raise_signal(signal.SIGTERM)\n"
            "    finally:\n"
            "        threading.Event().wait()\n",
        )
        assert result.returncode == 143, result.stderr
        assert "still unwinding 0.5 s after the forced exit: ending the process" in result.stderr
        status = _status(tmp_path / "run")
        assert status["status"] == "interrupted" and status["forced"] is True and status["exit_code"] == 143

    def test_the_limit_ends_with_the_context(self, tmp_path):
        """A caller that catches the SystemExit (a notebook, a test) is not ended behind its back."""
        result = self._run_script(
            tmp_path,
            "try:\n"
            "    with run:\n"
            "        signal.raise_signal(signal.SIGTERM)\n"
            "        signal.raise_signal(signal.SIGTERM)\n"
            "except SystemExit as exc:\n"
            "    assert exc.code == 143\n"
            "time.sleep(1.5)\n"
            "print('still here')\n",
        )
        assert (result.returncode, result.stdout.strip()) == (0, "still here"), result.stderr

    def test_no_limit_when_the_timeout_is_none(self, tmp_path, signal_handlers, monkeypatch):
        started: list[str] = []
        monkeypatch.setattr(threading.Thread, "start", lambda self: started.append(self.name))
        with pytest.raises(SystemExit), _context(tmp_path, forced_exit_timeout=None):
            signal.raise_signal(signal.SIGTERM)
            signal.raise_signal(signal.SIGTERM)
        assert started == []


# ----------------------------------------------------------------------------- what a resume keeps


class TestCheckpointRunRecord:
    def test_found_from_every_place_a_trainer_saves_a_model(self, tmp_path):
        run_dir = tmp_path / "feudal_rl_20261219_080605"
        (run_dir / "checkpoints").mkdir(parents=True)
        (run_dir / CONFIG_FILE).write_text(json.dumps({"reward_scale": 1.0}), encoding="utf-8")
        for model in ("final_model.pt", "checkpoints/feudal_256.pt", "best_model/best_feudal.pt"):
            assert run_context.checkpoint_run_record(run_dir / model) == ({"reward_scale": 1.0}, run_dir / CONFIG_FILE)

    def test_none_without_a_record_or_with_one_that_is_not_an_object(self, tmp_path, caplog):
        assert run_context.checkpoint_run_record(tmp_path / "loose" / "final_model.pt") is None
        (tmp_path / CONFIG_FILE).write_text("[1, 2]", encoding="utf-8")
        with caplog.at_level("WARNING"):
            assert run_context.checkpoint_run_record(tmp_path / "final_model.pt") is None
        assert CONFIG_FILE in caplog.text


class TestResumeSettings:
    """A resumed run continues as it was trained: the defaults it would otherwise get may have changed since."""

    OPTIONS = {"reward_scale": "--reward-scale", "intrinsic_reward_scale": "--intrinsic-reward-scale"}

    def _settings(self, current, **kwargs):
        recorded = {"reward_scale": 1.0, "intrinsic_reward_scale": 1.0}
        kwargs.setdefault("on_command_line", ())
        return run_context.resume_settings(recorded, current, options=self.OPTIONS, source="recorded in r.json", **kwargs)

    def test_a_default_gives_way_to_the_recorded_value(self):
        kept, notes = self._settings({"reward_scale": 0.001, "intrinsic_reward_scale": 1.0})
        assert kept == {"reward_scale": 1.0}
        ((level, message),) = notes
        assert level == logging.INFO
        assert "reward_scale" in message and "1.0 (recorded in r.json), not the default 0.001" in message
        assert "pass --reward-scale to change it" in message

    def test_so_does_a_config_files_value_with_a_warning(self):
        kept, notes = self._settings({"reward_scale": 0.001, "intrinsic_reward_scale": 1.0}, in_config_file={"reward_scale"})
        assert kept == {"reward_scale": 1.0}
        assert notes[0][0] == logging.WARNING and "not the --config file's 0.001" in notes[0][1]

    def test_a_value_on_the_command_line_stays_with_a_warning_naming_both(self):
        kept, notes = self._settings(
            {"reward_scale": 0.001, "intrinsic_reward_scale": 0.1},
            on_command_line={"reward_scale"},
            in_config_file={"reward_scale"},
        )
        assert kept == {"intrinsic_reward_scale": 1.0}
        warning = next(message for level, message in notes if level == logging.WARNING)
        assert warning.startswith("--reward-scale 0.001 differs from the 1.0") and "continuing with 0.001" in warning

    def test_nothing_to_say_when_they_agree_or_nothing_was_recorded(self):
        assert self._settings({"reward_scale": 1.0, "intrinsic_reward_scale": 1}) == ({}, [])
        assert run_context.resume_settings({}, {"reward_scale": 0.001}, on_command_line=(), options={}, source="") == ({}, [])


# ----------------------------------------------------------------------------- the run lock


def _lock_from_elsewhere(run_dir: Path) -> int:
    """Hold the run lock as another process would: flock on a separate open file."""
    fcntl = pytest.importorskip("fcntl")
    run_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(run_dir / RUN_LOCK, os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fd


class TestRunLock:
    def test_a_directory_another_trainer_holds_is_refused(self, tmp_path, signal_handlers, monkeypatch):
        import time

        monkeypatch.setattr(time, "sleep", lambda seconds: None)  # the lock's retry wait
        fd = _lock_from_elsewhere(tmp_path)
        try:
            run = _context(tmp_path)
            with pytest.raises(RunLockedError, match="in use by another process"):
                run.__enter__()
        finally:
            os.close(fd)
        assert not (tmp_path / STATUS_FILE).exists()
        assert {s: signal.getsignal(s) for s in signal_handlers} == signal_handlers

    def test_the_lock_is_held_for_the_run_and_released_after(self, tmp_path):
        fcntl = pytest.importorskip("fcntl")
        with _context(tmp_path):
            probe = os.open(tmp_path / RUN_LOCK, os.O_RDWR)
            try:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(probe)
        os.close(_lock_from_elsewhere(tmp_path))  # free again

    def test_lock_false_takes_none(self, tmp_path):
        fd = _lock_from_elsewhere(tmp_path)
        try:
            with _context(tmp_path, lock=False) as run:
                pass
        finally:
            os.close(fd)
        assert run.status == "completed"

    def test_a_failure_while_entering_releases_the_lock(self, tmp_path, monkeypatch):
        def refuse(*args, **kwargs):
            raise OSError("no log directory")

        monkeypatch.setattr(logsetup, "add_log_file", refuse)
        with pytest.raises(OSError, match="no log directory"):
            _context(tmp_path, log_name="train").__enter__()
        os.close(_lock_from_elsewhere(tmp_path))


# ----------------------------------------------------------------------------- the run log


class TestRunLog:
    def test_it_opens_the_run_log_and_names_the_run(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RT_LOG_FILES", "1")
        logsetup.configure_logging("INFO", default="INFO")
        run_dir = tmp_path / "self_play_x_s4"
        with _context(run_dir, seed=4, log_name="train"):
            assert logsetup.current_context() == {"run": "self_play_x_s4", "seed": 4}
            log = logsetup.current_log_file()
            assert log is not None and log.parent == run_dir / "logs" and log.name.startswith("train.")

    def test_a_launchers_run_and_seed_win(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RT_LOG_CONTEXT", json.dumps({"run": "g_s3", "seed": 3}))
        logsetup.configure_logging("INFO", default="INFO")
        with _context(tmp_path / "self_play_x_s4", seed=4, log_name="train"):
            assert logsetup.current_context() == {"run": "g_s3", "seed": 3}

    def test_log_name_none_leaves_logging_alone(self, tmp_path):
        with _context(tmp_path, seed=4):
            assert logsetup.current_context() == {}
            assert logsetup.current_log_file() is None


# ----------------------------------------------------------------------------- imports


def test_the_module_imports_without_the_training_stack():
    code = (
        "import sys; import reinforcetactics.experiments.run_context; "
        "heavy = ('torch', 'numpy', 'pandas', 'matplotlib', 'yaml', 'stable_baselines3', "
        "'reinforcetactics.rl', 'reinforcetactics.utils'); "
        "print([name for name in heavy if name in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
    )
    assert out.stdout.strip() == "[]"
