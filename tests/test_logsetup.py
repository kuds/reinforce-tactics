"""reinforcetactics.logsetup: the one module that sets up logging (docs/REVIEW_logging_design_2026-12-18.md).

The autouse fixture in conftest.py sets RT_LOG_FILES=0 and calls logsetup.reset()
after every test; tests that need files delete RT_LOG_FILES themselves. Cases
that depend on what a plain interpreter does (no pytest handlers on root, a
real crash, real worker processes) run in a subprocess on the current
interpreter, so the CI matrix covers 3.11-3.13.
"""

from __future__ import annotations

import argparse
import collections
import contextvars
import io
import json
import logging
import multiprocessing as mp
import os
import re
import subprocess
import sys
import textwrap
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from reinforcetactics import logsetup

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("reinforcetactics.rl.bootstrap")


@pytest.fixture
def files(monkeypatch):
    """Allow log files in this test (conftest turns them off)."""
    monkeypatch.delenv("RT_LOG_FILES", raising=False)


def _owned():
    return [h for h in logging.getLogger().handlers if getattr(h, "_rt_owned", False)]


def _hooks_owned() -> list[str]:
    hooks = {"sys.excepthook": sys.excepthook, "threading.excepthook": threading.excepthook}
    hooks["warnings.showwarning"] = warnings.showwarning
    return [name for name, hook in hooks.items() if getattr(hook, "_rt_owned", False)]


def _read(path: Path) -> str:
    for handler in _owned():
        handler.flush()
    return path.read_text(encoding="utf-8")


def _run(
    code: str,
    *args: str,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    as_file: Path | None = None,
) -> subprocess.CompletedProcess:
    """Run ``code`` on this interpreter with RT_LOG_*, OPENAI_LOG and ANTHROPIC_LOG cleared.

    Pass ``as_file`` when child processes must import ``__main__`` (spawn and
    forkserver cannot re-import a ``-c`` script).
    """
    child_env = {
        k: v for k, v in os.environ.items() if not k.startswith("RT_LOG_") and k not in {"OPENAI_LOG", "ANTHROPIC_LOG"}
    }
    child_env.update(env or {})
    child_env["PYTHONPATH"] = str(ROOT) + os.pathsep + child_env.get("PYTHONPATH", "")
    if as_file is not None:
        as_file.write_text(textwrap.dedent(code), encoding="utf-8")
        argv = [sys.executable, str(as_file), *args]
    else:
        argv = [sys.executable, "-c", textwrap.dedent(code), *args]
    return subprocess.run(
        argv,
        capture_output=True,
        text=True,
        env=child_env,
        cwd=cwd or ROOT,
        timeout=120,
    )


# ----------------------------------------------------------------------------- setup and files


def test_idempotent_and_steps_aside_under_pytest(caplog, tmp_path, files):
    logsetup.configure_logging()
    logsetup.configure_logging()
    # pytest's capture handlers are on root, so the console steps aside ...
    assert not any(isinstance(h, logsetup._StderrHandler) for h in _owned())
    assert logsetup.describe()["stepped_aside"] is True
    assert logsetup.describe()["console_redacted"] is False  # pytest's handlers get no context or redaction
    path = logsetup.add_log_file(tmp_path / "logs", "train")
    logsetup.add_log_file(tmp_path / "logs", "train")
    # ... and a second add_log_file replaces the first file instead of adding one.
    assert sum(getattr(h, "_rt_file", False) for h in _owned()) == 1
    with logsetup.log_context(stage="s2", attempt=1):
        log.info("hello %s", "sk-abcdefghijklmnopqrstuvwx")
    assert "hello" in caplog.text  # caplog still sees every record
    text = _read(logsetup.current_log_file())
    assert "stage=s2 attempt=1" in text and "<redacted>" in text and "abcdefghij" not in text
    assert path is not None and path.name.startswith("train.") and path.name.endswith(f".p{os.getpid()}.log")


def test_format_is_utc_with_pid_and_ordered_context(tmp_path, files):
    logsetup.configure_logging()
    logsetup.set_context(seed=3, run="r1", custom="x")
    path = logsetup.add_log_file(tmp_path, "train")
    with logsetup.log_context(stage="s1"):
        log.warning("ordered")
    line = next(ln for ln in _read(path).splitlines() if "ordered" in ln)
    stamp, level, name, rest = line.split(" ", 3)
    assert stamp.endswith("Z") and "T" in stamp and len(stamp) == len("2026-12-18T10:00:00.123Z")
    assert level == "WARNING" and name == "reinforcetactics.rl.bootstrap"
    assert rest.startswith(f"[pid={os.getpid()} run=r1 seed=3 stage=s1 custom=x]: ordered"), line


def test_rt_log_files_off_creates_nothing(tmp_path):
    logsetup.configure_logging()
    assert logsetup.add_log_file(tmp_path / "logs", "train") is None
    assert not (tmp_path / "logs").exists()
    assert logsetup.current_log_file() is None


def test_unopenable_log_dir_never_raises_into_callers(tmp_path, files, caplog):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    logsetup.configure_logging()
    assert logsetup.add_log_file(blocker / "logs", "train") is None
    assert "file logging disabled" in caplog.text
    log.info("still fine")  # must not raise


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /proc")
def test_failed_open_is_caught_at_attach_time(files, caplog):
    # /proc/self exists, so mkdir succeeds and only the open fails. With a
    # delayed open, Python 3.11/3.12 would raise from the next logger call.
    logsetup.configure_logging()
    assert logsetup.add_log_file("/proc/self", "train") is None
    assert "could not open" in caplog.text
    log.info("still fine")


def test_bad_names_and_specs_are_rejected():
    with pytest.raises(ValueError):
        logsetup.add_log_file("logs", "../escape")
    with pytest.raises(ValueError, match="root"):
        logsetup.configure_logging("root=DEBUG")
    with pytest.raises(ValueError, match="unknown log level"):
        logsetup.configure_logging("LOUD")
    parser = argparse.ArgumentParser()
    logsetup.add_log_level_argument(parser)
    assert parser.parse_args(["--log-level", "DEBUG,reinforcetactics.game=WARNING"]).log_level.startswith("DEBUG")
    with pytest.raises(SystemExit):
        parser.parse_args(["--log-level", "LOUD"])


def test_level_precedence_flag_env_default(monkeypatch):
    package = logging.getLogger("reinforcetactics")
    logsetup.configure_logging(default="WARNING")
    assert package.level == logging.WARNING
    monkeypatch.setenv("RT_LOG_LEVEL", "DEBUG")
    logsetup.configure_logging(default="WARNING")
    assert package.level == logging.DEBUG
    logsetup.configure_logging("ERROR", default="WARNING")
    assert package.level == logging.ERROR


def test_bad_env_level_falls_back_to_default_with_a_warning(monkeypatch, caplog):
    monkeypatch.setenv("RT_LOG_LEVEL", "LOUD")
    logsetup.configure_logging(default="WARNING")
    assert logging.getLogger("reinforcetactics").level == logging.WARNING
    assert "ignoring RT_LOG_LEVEL" in caplog.text
    logsetup.configure_logging(default="INFO")  # an entry point that configures twice warns once
    assert caplog.text.count("ignoring RT_LOG_LEVEL") == 1


def test_log_level_help_names_its_default_once():
    for formatter in (argparse.HelpFormatter, argparse.ArgumentDefaultsHelpFormatter):
        parser = argparse.ArgumentParser(formatter_class=formatter)
        logsetup.add_log_level_argument(parser)
        text = " ".join(parser.format_help().split())
        assert "(default: $RT_LOG_LEVEL, else this command's default)" in text
        assert text.count("(default:") == 1, text


def test_reconfigure_resets_per_logger_levels():
    logsetup.configure_logging("INFO,reinforcetactics.game=DEBUG")
    assert logging.getLogger("reinforcetactics.game").level == logging.DEBUG
    logsetup.configure_logging("WARNING")
    assert logging.getLogger("reinforcetactics.game").level == logging.NOTSET
    assert logging.getLogger("reinforcetactics").level == logging.WARNING


def test_reset_restores_hooks_and_only_its_own_levels():
    before = (sys.excepthook, threading.excepthook, warnings.showwarning)
    logsetup.configure_logging()
    assert _hooks_owned() == ["sys.excepthook", "threading.excepthook", "warnings.showwarning"]
    logging.getLogger("reinforcetactics.ui").setLevel(logging.ERROR)  # not ours: reset leaves it
    logging.getLogger("reinforcetactics").setLevel(logging.CRITICAL)  # changed after us: left alone too
    logsetup.reset()
    try:
        # Absolute, not only "as before": a hook an earlier test leaked would match its own snapshot.
        assert _hooks_owned() == []
        assert (sys.excepthook, threading.excepthook, warnings.showwarning) == before
        assert logging.getLogger("reinforcetactics.ui").level == logging.ERROR
        assert logging.getLogger("reinforcetactics").level == logging.CRITICAL
        assert not _owned()
    finally:
        logging.getLogger("reinforcetactics.ui").setLevel(logging.NOTSET)
        logging.getLogger("reinforcetactics").setLevel(logging.NOTSET)


def test_noisy_third_party_loggers_are_capped_only_when_unset():
    logging.getLogger("urllib3").setLevel(logging.DEBUG)  # an explicit choice is respected
    try:
        logsetup.configure_logging()
        assert logging.getLogger("httpx").level == logging.WARNING
        assert logging.getLogger("urllib3").level == logging.DEBUG
        logsetup.reset()
        assert logging.getLogger("httpx").level == logging.NOTSET
    finally:
        logging.getLogger("urllib3").setLevel(logging.NOTSET)


def test_sdk_debug_is_flagged(caplog, monkeypatch):
    logsetup.configure_logging("INFO,anthropic=DEBUG")
    assert "anthropic at DEBUG can write request bodies" in caplog.text
    logsetup.reset()
    caplog.clear()
    # Set directly (as an SDK does when it is imported), or asked for through the SDK's env var.
    monkeypatch.setenv("OPENAI_LOG", "debug")
    logging.getLogger("httpx").setLevel(logging.DEBUG)
    try:
        logsetup.configure_logging("INFO")
        logsetup.configure_logging("INFO")
    finally:
        logging.getLogger("httpx").setLevel(logging.NOTSET)
    assert caplog.text.count("OPENAI_LOG=debug, httpx at DEBUG can write") == 1  # once, not per configure


def test_every_api_key_variable_is_a_secret(monkeypatch):
    monkeypatch.setenv("SOMEPROVIDER_API_KEY", "plainvalue-1234567")
    logsetup.configure_logging()
    assert logsetup.redact("key plainvalue-1234567 used") == "key <redacted> used"


def test_console_level_is_checked_before_anything_changes():
    logsetup.configure_logging("INFO")
    with pytest.raises(ValueError, match="VERBOSE"):
        logsetup.configure_logging("DEBUG", console_level="VERBOSE")
    assert logging.getLogger("reinforcetactics").level == logging.INFO
    assert logsetup.worker_spec()["levels"] == {"reinforcetactics": logging.INFO}


def test_log_file_false_keeps_no_early_buffer(files):
    def buffered():
        return any(isinstance(h, logsetup._EarlyBuffer) for h in _owned())

    logsetup.configure_logging(log_file=False)
    assert not buffered()
    logsetup.configure_logging()
    assert buffered()
    logsetup.notebook()  # a kernel has no run log
    assert not buffered()


def test_early_records_reach_the_run_file(tmp_path, files):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        logsetup.configure_logging()
        log.info("before the file")
        warnings.warn("config field ignored", UserWarning, stacklevel=1)
    assert len(caught) == 1
    path = logsetup.add_log_file(tmp_path, "train")
    log.info("after the file")
    text = _read(path)
    assert text.index("before the file") < text.index("after the file")
    assert "UserWarning: config field ignored" in text


def _owned_files() -> list[Any]:
    """The run-log file handlers on root (the early buffer is a file target too, but not a file)."""
    return [h for h in _owned() if getattr(h, "_rt_file", False) and not isinstance(h, logsetup._EarlyBuffer)]


def test_a_new_configure_with_a_log_file_starts_a_new_run(tmp_path, files):
    """A second main() in one interpreter: its records never land in the first run's file."""
    logsetup.configure_logging()
    first = logsetup.add_log_file(tmp_path / "first", "train")
    (first_handler,) = _owned_files()
    log.info("first run")
    logsetup.configure_logging()  # the next run's main()
    assert first_handler.stream is None and first_handler not in logging.getLogger().handlers  # closed and detached
    assert logsetup.current_log_file() is None
    log.info("between runs")  # e.g. a config warning before the next file opens
    second = logsetup.add_log_file(tmp_path / "second", "train")
    log.info("second run")
    assert [h.baseFilename for h in _owned_files()] == [str(second)]
    first_text, second_text = _read(first), _read(second)
    assert "first run" in first_text and "between runs" not in first_text and "second run" not in first_text
    assert "first run" not in second_text and second_text.index("between runs") < second_text.index("second run")


def test_a_configure_without_a_log_file_keeps_the_open_file(tmp_path, files):
    logsetup.configure_logging()
    path = logsetup.add_log_file(tmp_path, "train")
    logsetup.configure_logging("DEBUG", log_file=False)
    log.debug("still in the file")
    assert logsetup.current_log_file() == path and len(_owned_files()) == 1
    assert "still in the file" in _read(path)


def test_a_second_configure_before_any_file_keeps_the_buffered_records(tmp_path, files):
    """The CLI configures twice before it opens the play log; what the first phase logged is kept."""
    logsetup.configure_logging(default="INFO", console_level="WARNING")
    log.warning("settings file unreadable")
    logsetup.configure_logging("INFO", console_level="WARNING", log_file=True)
    path = logsetup.add_log_file(tmp_path, "play")
    assert "settings file unreadable" in _read(path)


def test_threads_logging_while_the_file_opens_lose_and_double_nothing(tmp_path, files):
    logsetup.configure_logging("INFO")
    start = threading.Barrier(5)

    def worker(i):
        start.wait()
        for n in range(200):  # 800 in all: never more than the early buffer holds
            log.info("t%d-%d", i, n)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    try:
        start.wait()
        path = logsetup.add_log_file(tmp_path, "train")
    finally:  # a failure here must not leave threads logging into the next test
        for thread in threads:
            thread.join()
    assert path is not None
    seen = collections.Counter(re.findall(r"t\d-\d+$", _read(path), re.M))
    assert len(seen) == 800 and set(seen.values()) == {1}


class _Quiet(logging.Handler):
    def emit(self, record):
        pass


def _buffer() -> logsetup._EarlyBuffer:
    (buffer,) = [h for h in _owned() if isinstance(h, logsetup._EarlyBuffer)]
    return buffer


def test_a_record_already_on_its_way_through_the_buffer_reaches_the_file(tmp_path, files):
    logsetup.configure_logging()
    buffer = _buffer()
    path = logsetup.add_log_file(tmp_path, "train")
    # A thread that read root.handlers before the swap still calls the buffer.
    buffer.handle(log.makeRecord(log.name, logging.INFO, __file__, 1, "straggler", (), None))
    assert "straggler" in _read(path)


def test_a_thread_logging_during_the_replay_lands_after_it_once(tmp_path, files):
    logsetup.configure_logging()
    threads = []

    class LogsFromAnotherThread:
        def __str__(self):  # runs while add_log_file replays the buffer, which holds its lock
            if not threads:
                thread = threading.Thread(target=log.info, args=("from a thread",))
                thread.start()
                thread.join(0.5)
                threads.append(thread)
            return "replayed"

    record = log.makeRecord(log.name, logging.INFO, __file__, 1, LogsFromAnotherThread(), None, None)
    record.rt_ctx, record.rt_ctx_text = {}, ""
    _buffer().records.append(record)
    try:
        path = logsetup.add_log_file(tmp_path, "train")
    finally:
        for thread in threads:
            thread.join()
    text = _read(path)
    assert text.count("from a thread") == 1 and text.index("replayed") < text.index("from a thread")


def test_the_file_takes_the_buffers_place_among_root_handlers(tmp_path, files):
    logsetup.configure_logging()
    root = logging.getLogger()
    later = _Quiet()  # a handler added after configure_logging, say by a host app
    root.addHandler(later)
    try:
        slot = root.handlers.index(_buffer())
        logsetup.add_log_file(tmp_path, "train")
        assert getattr(root.handlers[slot], "_rt_file", False)
        assert root.handlers.index(later) == slot + 1
    finally:
        root.removeHandler(later)


def test_a_handler_removed_on_another_thread_during_the_swap_is_respected(tmp_path):
    # root.handlers is a list that hands control to another thread, which
    # removes a foreign handler, at the moment add_log_file swaps the file in.
    result = _run(
        """
        import logging, sys, threading, time, traceback
        from reinforcetactics import logsetup

        root = logging.getLogger()
        fired = []

        class Handlers(list):
            def _switch(self):
                if not fired and any(f.name == "_replace" for f in traceback.extract_stack()):
                    fired.append(True)
                    remover.start()
                    time.sleep(0.05)

            def index(self, *args):
                found = super().index(*args)
                self._switch()
                return found

            def __iter__(self):
                self._switch()
                return super().__iter__()

        class Quiet(logging.Handler):
            def emit(self, record):
                pass

        early, late = Quiet(), Quiet()
        root.addHandler(early)
        logsetup.configure_logging("INFO", force_console=True, console_level="CRITICAL")
        root.addHandler(late)
        remover = threading.Thread(target=root.removeHandler, args=(early,))
        root.handlers = Handlers(root.handlers)
        path = logsetup.add_log_file(sys.argv[1], "train")
        if fired:
            remover.join()
        logging.getLogger("reinforcetactics.x").info("one line")
        names = [type(h).__name__ for h in root.handlers]
        logsetup.reset()
        left = [h for h in root.handlers if getattr(h, "_rt_owned", False)]
        print(bool(fired), names, late in root.handlers, early in root.handlers, len(left))
        print(path.read_text().count("one line"))
        """,
        str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["True ['_StderrHandler', 'FileHandler', 'Quiet'] True False 0", "1"], (
        result.stdout,
        result.stderr,
    )


def test_early_buffer_is_bounded_and_says_what_it_dropped(tmp_path, files, monkeypatch):
    monkeypatch.setattr(logsetup, "_EARLY_CAPACITY", 5)
    logsetup.configure_logging()
    for i in range(8):
        log.info("early %d", i)
    text = _read(logsetup.add_log_file(tmp_path, "train"))
    assert "3 records from before the log file was opened were not kept" in text
    assert "early 2" not in text and "early 3" in text and "early 7" in text


def test_captured_child_writes_jsonl_named_for_its_run_and_seed(tmp_path, files, monkeypatch):
    monkeypatch.setenv("RT_LOG_CAPTURED", "1")
    monkeypatch.setenv("RT_LOG_CONTEXT", json.dumps({"run": "g1_s3", "seed": 3}))
    logsetup.configure_logging()
    path = logsetup.add_log_file(tmp_path / "logs", "train")
    log.warning("boom")
    row = json.loads(_read(path).splitlines()[-1])
    assert path.suffix == ".jsonl" and path.name.startswith("events.") and ".g1_s3-s3.p" in path.name
    assert row["severity"] == "WARNING" and row["message"] == "boom" and row["run"] == "g1_s3" and row["seed"] == 3
    assert row["ts"].endswith("Z") and row["pid"] == os.getpid()


def test_json_console_format(monkeypatch, capfd):
    monkeypatch.setenv("RT_LOG_FORMAT", "json")
    logsetup.configure_logging(force_console=True)
    log.warning("as json")
    line = [ln for ln in capfd.readouterr().err.splitlines() if "as json" in ln][-1]
    assert json.loads(line)["message"] == "as json"


class _Unprintable:
    def __str__(self):
        raise RuntimeError("no str")

    __repr__ = __str__

    def __format__(self, spec):
        raise RuntimeError("no format")


class _LazyMapping(dict):
    def items(self):  # json reads a dict subclass through items(); repr does not
        raise RuntimeError("backend unavailable")


def test_json_keeps_a_record_whose_context_cannot_be_serialised(monkeypatch, capsys):
    monkeypatch.setenv("RT_LOG_FORMAT", "json")
    logsetup.configure_logging(force_console=True)
    cycle = []
    cycle.append(cycle)
    cases = [
        ("unprintable", _Unprintable()),
        ("nested", {"seed": 7, "policy": _Unprintable()}),  # the value keeps its shape
        ("tuple_keys", {(1, 2): 3}),
        ("cycle", cycle),
        ("lazy", _LazyMapping(a=1)),
    ]
    for name, value in cases:
        logsetup.set_context(obj=value)
        log.warning("record with %s", name)
    logsetup.set_context(obj=None)
    err = capsys.readouterr().err
    assert "Logging error" not in err, err
    lines = [json.loads(ln) for ln in err.splitlines() if "record with" in ln]
    assert [(line["message"], line["obj"]) for line in lines] == [
        ("record with unprintable", "<unprintable>"),
        ("record with nested", {"seed": 7, "policy": "<unprintable>"}),
        ("record with tuple_keys", "{(1, 2): 3}"),
        ("record with cycle", "[[...]]"),
        ("record with lazy", "{'a': 1}"),
    ]


def test_console_level_filters_only_the_console(tmp_path, files, capfd):
    logsetup.configure_logging("INFO", console_level="WARNING", force_console=True)
    path = logsetup.add_log_file(tmp_path, "play")
    log.info("file only")
    log.warning("both")
    err = capfd.readouterr().err
    assert "both" in err and "file only" not in err
    assert "file only" in _read(path)


# ----------------------------------------------------------------------------- redaction


@pytest.mark.parametrize(
    "text",
    [
        "no-mask-ablation_20261218_101010",
        "risk-adjusted_reward_coefficient",
        "task-scheduler_with_a_long_descriptive_name",
        "Bearer of bad news",
    ],
)
def test_redaction_leaves_ordinary_names_alone(text):
    assert logsetup.redact(text) == text


@pytest.mark.parametrize(
    "secret",
    [
        "sk-ant-api03-" + "a" * 40,
        "sk-proj-" + "B" * 40,
        "sk-" + "c" * 40,
        "AIza" + "d" * 35,
    ],
)
def test_redaction_masks_key_shaped_tokens(secret):
    assert logsetup.redact(f"key={secret} done") == "key=<redacted> done"
    assert logsetup.redact(f"Authorization: Bearer {'e' * 30}") == "Authorization: <redacted>"


def test_registered_secrets_are_redacted(tmp_path, files, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "plainvalue-123456")
    logsetup.configure_logging()
    logsetup.register_secret("hunter2hunter2")
    path = logsetup.add_log_file(tmp_path, "train")
    log.warning("keys %s and %s", "plainvalue-123456", "hunter2hunter2")
    text = _read(path)
    assert "plainvalue" not in text and "hunter2" not in text and text.count("<redacted>") == 2


def test_short_values_are_not_registered_as_secrets():
    logsetup.register_secret("short7!")  # 7 characters: would mask ordinary words
    logsetup.register_secret("eight-ch")
    assert logsetup.redact("short7! and eight-ch") == "short7! and <redacted>"


# ----------------------------------------------------------------------------- warnings


def test_warning_hook_installed_inside_a_recorder(tmp_path, files):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        logsetup.configure_logging()  # what a script's main() does first
        path = logsetup.add_log_file(tmp_path, "train")
        warnings.warn("ignored field", UserWarning, stacklevel=1)
    assert len(caught) == 1
    assert "UserWarning: ignored field" in _read(path)


def test_warning_hook_installed_before_a_recorder():
    logsetup.configure_logging()
    with pytest.warns(UserWarning, match="x"):
        warnings.warn("x", UserWarning, stacklevel=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.warn("y", UserWarning, stacklevel=1)
    assert len(caught) == 1


def test_warning_hook_survives_capturewarnings_poisoning(tmp_path, files):
    with warnings.catch_warnings(record=True) as caught:
        with warnings.catch_warnings():
            # The banned call, on purpose: undone when this block exits, and a later call is a no-op.
            logging.captureWarnings(True)  # noqa: TID251
        logging.captureWarnings(False)  # noqa: TID251
        logsetup.configure_logging()
        path = logsetup.add_log_file(tmp_path, "train")
        warnings.simplefilter("always")
        warnings.warn("after", RuntimeWarning, stacklevel=1)
    assert len(caught) == 1
    assert "RuntimeWarning: after" in _read(path)


# ----------------------------------------------------------------------------- context


def test_update_context_outside_a_scope_is_a_logged_no_op(caplog):
    logsetup.update_context(stage="x")
    logsetup.update_context(stage="y")
    assert logsetup.current_context() == {}
    assert caplog.text.count("called outside log_context") == 1


def test_context_scope_discards_its_updates():
    @logsetup.context_scope
    def run():
        logsetup.update_context(stage="s3", attempt=2)
        logsetup.update_context(attempt=None)
        return logsetup.current_context()

    assert run() == {"stage": "s3"}
    assert logsetup.current_context() == {}


def test_context_scope_rejects_generators():
    with pytest.raises(TypeError):

        @logsetup.context_scope
        def gen():
            yield 1


def test_set_context_none_deletes_and_threads_see_process_context():
    logsetup.set_context(run="r1", seed=2)
    logsetup.set_context(seed=None)
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(logsetup.current_context).result() == {"run": "r1"}


def test_scoped_context_needs_copy_context_to_reach_a_pool_thread():
    seen = []
    with logsetup.log_context(game=3):
        with ThreadPoolExecutor(1) as pool:
            pool.submit(lambda: seen.append(logsetup.current_context())).result()
            pool.submit(contextvars.copy_context().run, lambda: seen.append(logsetup.current_context())).result()
    assert seen == [{}, {"game": 3}]


def test_child_env_round_trip(monkeypatch):
    logsetup.configure_logging("DEBUG")
    logsetup.set_context(run="r9")
    env = logsetup.child_env(captured=True, seed=4)
    assert env["RT_LOG_LEVEL"] == "DEBUG" and env["RT_LOG_CAPTURED"] == "1"
    logsetup.reset()
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    logsetup.configure_logging()
    assert logsetup.current_context() == {"run": "r9", "seed": 4}
    assert logging.getLogger("reinforcetactics").level == logging.DEBUG


def test_child_env_does_not_force_the_parents_default_level():
    logsetup.configure_logging(default="WARNING")
    assert "RT_LOG_LEVEL" not in logsetup.child_env()


def test_job_id_from_vertex_env(monkeypatch):
    monkeypatch.setenv("CLOUD_ML_JOB_ID", "123")
    logsetup.configure_logging()
    assert logsetup.current_context()["job"] == "123"


def test_inherited_context_is_only_what_the_parent_passed(monkeypatch):
    monkeypatch.setenv("RT_LOG_CONTEXT", json.dumps({"run": "g_s3", "seed": 3, "stage": None}))
    monkeypatch.setenv("CLOUD_ML_JOB_ID", "123")
    assert logsetup.inherited_context() == {}  # read by the first configure_logging
    logsetup.configure_logging()
    logsetup.set_context(run="mine", attempt=2)
    with logsetup.log_context(game=7):
        assert logsetup.inherited_context() == {"run": "g_s3", "seed": 3, "job": "123"}
    logsetup.inherited_context()["run"] = "changed"  # a copy
    assert logsetup.inherited_context()["run"] == "g_s3"
    logsetup.reset()
    assert logsetup.inherited_context() == {}


def test_inherited_context_never_holds_what_set_context_added():
    """A second main() in one interpreter takes its own run and seed, not the first one's."""
    logsetup.configure_logging()
    logsetup.set_context(run="first", seed=1)
    assert logsetup.inherited_context() == {}
    logsetup.configure_logging()
    assert logsetup.inherited_context() == {}


def test_a_new_run_drops_the_last_runs_context_but_keeps_the_parents(monkeypatch):
    """Between a second configure_logging() and its own set_context(), records carry no earlier run's fields."""
    monkeypatch.setenv("RT_LOG_CONTEXT", json.dumps({"run": "g_s3", "seed": 3}))
    logsetup.configure_logging()
    logsetup.set_context(seed=4, attempt=2)
    logsetup.configure_logging("DEBUG", log_file=False)  # same run, new level
    assert logsetup.current_context() == {"run": "g_s3", "seed": 4, "attempt": 2}
    logsetup.configure_logging()  # the next run's main()
    assert logsetup.current_context() == {"run": "g_s3", "seed": 3}


# ----------------------------------------------------------------------------- say, log_once, throttled, signal_note


def test_say_prints_once_and_writes_the_file(tmp_path, files, capsys, caplog):
    logsetup.configure_logging()
    path = logsetup.add_log_file(tmp_path, "train")
    logsetup.say("Stage 2 complete")
    assert capsys.readouterr().out == "Stage 2 complete\n"
    assert "Stage 2 complete" not in caplog.text  # never through foreign handlers
    assert "INFO reinforcetactics.console" in _read(path) and "Stage 2 complete" in _read(path)


def test_log_once_and_throttled(caplog, monkeypatch):
    logsetup.configure_logging()
    for _ in range(3):
        logsetup.log_once(log, logging.WARNING, "k", "only once")
    assert caplog.text.count("only once") == 1
    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    emit = logsetup.throttled(log, 10)
    emit(logging.WARNING, "truncated %s", "a")
    emit(logging.WARNING, "truncated %s", "b")
    emit(logging.WARNING, "truncated %s", "c")
    now[0] = 111.0
    emit(logging.WARNING, "truncated %s", "d")
    assert "truncated a" in caplog.text and "truncated b" not in caplog.text
    assert "truncated d (2 similar suppressed)" in caplog.text
    # A literal % with no args, and mapping args, survive the suppressed-count suffix.
    for msg, args, text in [("buffer 100% full", (), "buffer 100% full"), ("%(n)s envs", ({"n": 4},), "4 envs")]:
        emit = logsetup.throttled(log, 10)
        emit(logging.WARNING, msg, *args)
        emit(logging.WARNING, msg, *args)
        now[0] += 11
        emit(logging.WARNING, msg, *args)
        assert f"{text} (1 similar suppressed)" in caplog.text


def test_reset_clears_log_once(caplog):
    logsetup.configure_logging()
    logsetup.log_once(log, logging.WARNING, "k", "once per process")
    logsetup.reset()
    logsetup.configure_logging()
    logsetup.log_once(log, logging.WARNING, "k", "once per process")
    assert caplog.text.count("once per process") == 2


def test_reset_closes_a_scope_left_open():
    scope = logsetup.log_context(game=1)
    scope.__enter__()  # never exited, as when a test fails inside the block
    logsetup.reset()
    logsetup.update_context(stage="x")  # outside any scope again: a logged no-op
    assert logsetup.current_context() == {}
    del scope  # keep it referenced until here, or finalising it closes the scope early


def test_signal_note_writes_to_fd2(capfd):
    logsetup.signal_note("received SIGTERM")
    assert capfd.readouterr().err == "received SIGTERM\n"


def test_script_logger_name():
    assert logsetup.script_logger("/app/run_tournament.py").name == "reinforcetactics.scripts.run_tournament"


def test_notebook_does_not_export_env_by_default(monkeypatch):
    monkeypatch.delenv("RT_LOG_LEVEL", raising=False)
    info = logsetup.notebook("DEBUG")
    assert "RT_LOG_LEVEL" not in os.environ and info["levels"]["reinforcetactics"] == "DEBUG"
    logsetup.notebook("DEBUG", export_env=True)
    assert os.environ["RT_LOG_LEVEL"] == "DEBUG"
    logsetup.reset()
    assert "RT_LOG_LEVEL" not in os.environ


# ----------------------------------------------------------------------------- worker processes


def test_worker_spec_leaves_out_attempt_unless_named():
    logsetup.configure_logging()
    with logsetup.log_context(stage="s2", attempt=3):  # workers outlive attempts
        assert logsetup.worker_spec()["ctx"] == {"stage": "s2"}
        assert logsetup.worker_spec(attempt=1)["ctx"] == {"stage": "s2", "attempt": 1}


def test_inprocess_wrapper_is_a_no_op():
    logsetup.configure_logging()
    fns = logsetup.wrap_worker_fns([lambda: mp.current_process().name])
    assert fns[0]() == "MainProcess"


@pytest.mark.skipif("forkserver" not in mp.get_all_start_methods(), reason="needs forkserver")
def test_forkserver_workers_get_rank_stage_and_warnings_with_context(tmp_path):
    # A fresh interpreter: forkserver children write to the forkserver's own
    # stderr, and in a full pytest run an earlier test (SB3's SubprocVecEnv
    # defaults to forkserver) has already started that server outside this
    # test's capture.
    result = _run(
        """
        import logging, multiprocessing as mp, warnings
        from reinforcetactics import logsetup

        def child_logs():
            logging.getLogger("reinforcetactics.rl.gym_env").info("info from worker")
            warnings.warn("worker warn", RuntimeWarning, stacklevel=1)

        if __name__ == "__main__":
            logsetup.configure_logging("INFO")
            logsetup.set_context(run="r1", seed=7)
            with logsetup.log_context(stage="s1"):
                fns = logsetup.wrap_worker_fns([child_logs, child_logs])
            ctx = mp.get_context("forkserver")
            procs = [ctx.Process(target=fn) for fn in fns]
            for proc in procs:
                proc.start()
            for proc in procs:
                proc.join(60)
            print([p.exitcode for p in procs])
        """,
        as_file=tmp_path / "forkserver_workers.py",
    )
    assert result.returncode == 0 and result.stdout.strip() == "[0, 0]", result.stderr
    err = result.stderr
    assert "rank=0" in err and "rank=1" in err and "proc=env-0:s1" in err and "worker started" in err, err
    warned = [ln for ln in err.splitlines() if "worker warn" in ln]
    # One line per worker, each a log record with the worker's context, not a bare warnings print.
    assert len(warned) == 2 and all("py.warnings" in ln and "run=r1 seed=7 stage=s1" in ln for ln in warned), err


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_fork_pool_initializer_drops_the_parents_file(tmp_path):
    # A plain interpreter: under pytest a forked child would inherit pytest's
    # capture handlers on root and (correctly) step aside for them.
    result = _run(
        """
        import logging, multiprocessing as mp, sys
        from concurrent.futures import ProcessPoolExecutor
        from reinforcetactics import logsetup

        def job(i):
            logging.getLogger("reinforcetactics.x").info("job %s", i)
            return mp.current_process().name

        if __name__ == "__main__":
            logsetup.configure_logging("INFO")
            path = logsetup.add_log_file(sys.argv[1], "ladder")
            logging.getLogger("reinforcetactics.x").info("parent line")
            ctx = mp.get_context("fork")
            with ProcessPoolExecutor(1, mp_context=ctx, initializer=logsetup.worker_init,
                                     initargs=(logsetup.worker_spec(),)) as pool:
                print(pool.submit(job, 1).result(60))
            print(path)
        """,
        str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    name, path = result.stdout.split()
    text = Path(path).read_text()
    assert "parent line" in text and "job 1" not in text  # workers never write files
    child = [ln for ln in result.stderr.splitlines() if "job 1" in ln]
    assert len(child) == 1 and "worker started" in result.stderr, result.stderr


@pytest.mark.skipif("spawn" not in mp.get_all_start_methods(), reason="needs spawn")
def test_spawn_worker_uses_the_spec_format_redacts_env_keys_and_drops_attempt(tmp_path):
    result = _run(
        """
        import logging, multiprocessing as mp, os
        from reinforcetactics import logsetup

        def work():
            logging.getLogger("reinforcetactics.game.llm_bot").warning("using key %s", os.environ["SOMEPROVIDER_API_KEY"])

        if __name__ == "__main__":
            logsetup.configure_logging("INFO")
            with logsetup.log_context(stage="s1", attempt=2):
                fns = logsetup.wrap_worker_fns([work], kind="eval")
            proc = mp.get_context("spawn").Process(target=fns[0])
            proc.start()
            proc.join(60)
            print(proc.exitcode)
        """,
        env={"RT_LOG_FORMAT": "json", "SOMEPROVIDER_API_KEY": "plainvalue-1234567"},
        as_file=tmp_path / "spawn_worker.py",
    )
    assert result.returncode == 0 and result.stdout.strip() == "0", result.stderr
    line = json.loads(next(ln for ln in result.stderr.splitlines() if "using key" in ln))
    assert line["message"] == "using key <redacted>" and "plainvalue" not in result.stderr
    assert line["rank"] == 0 and line["stage"] == "s1" and line["proc"] == "eval-0:s1" and "attempt" not in line


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_fork_worker_survives_a_held_lock_and_leaves_the_parents_scope(tmp_path):
    result = _run(
        """
        import json, logging, multiprocessing as mp, threading
        from reinforcetactics import logsetup

        log = logging.getLogger("reinforcetactics.x")

        def job():
            logsetup.update_context(stage="changed")  # no scope is open in the worker
            logsetup.log_once(log, logging.WARNING, "k", "once in the worker")  # a fresh once-cache
            print(json.dumps(logsetup.current_context(), sort_keys=True), flush=True)

        logsetup.configure_logging("INFO")
        logsetup.log_once(log, logging.WARNING, "k", "once in the parent")
        fns = logsetup.wrap_worker_fns([job], kind="pool", stage="s1")
        held, release = threading.Event(), threading.Event()

        def hold():
            with logsetup._lock:  # another thread is inside logsetup when the fork happens
                held.set()
                release.wait(60)

        holder = threading.Thread(target=hold)
        holder.start()
        held.wait(10)
        with logsetup.log_context(game=5):  # the forking thread's scope is not the worker's
            proc = mp.get_context("fork").Process(target=fns[0])
            proc.start()
            proc.join(30)
        if proc.exitcode is None:
            proc.kill()
        release.set()
        holder.join()
        print(proc.exitcode)
        """
    )
    assert result.stdout.split("\n")[:2] == ['{"rank": 0, "stage": "s1"}', "0"], (result.stdout, result.stderr)
    assert "once in the worker" in result.stderr, result.stderr


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_fork_worker_steps_aside_for_an_inherited_foreign_handler():
    result = _run(
        """
        import logging, multiprocessing as mp, sys
        from reinforcetactics import logsetup

        def job():
            logging.getLogger("reinforcetactics.x").warning("from the worker")
            print(sorted(type(h).__name__ for h in logging.getLogger().handlers if getattr(h, "_rt_owned", False)))

        logging.basicConfig(level=logging.INFO, format="FOREIGN %(message)s", stream=sys.stderr)
        logsetup.configure_logging("INFO")
        fns = logsetup.wrap_worker_fns([job], kind="pool")
        proc = mp.get_context("fork").Process(target=fns[0])
        proc.start()
        proc.join(30)
        print(proc.exitcode)
        """
    )
    assert result.stdout.splitlines() == ["[]", "0"], (result.stdout, result.stderr)
    worker = [ln for ln in result.stderr.splitlines() if "from the worker" in ln]
    assert worker == ["FOREIGN from the worker"], result.stderr  # only through the inherited handler


def test_thread_crash_is_recorded_and_thread_exit_is_not(tmp_path):
    result = _run(
        """
        import sys, threading
        from reinforcetactics import logsetup

        logsetup.configure_logging()
        path = logsetup.add_log_file(sys.argv[1], "train")

        def boom():
            raise ValueError("thread kaboom")

        def quits():
            sys.exit(0)  # Python ignores this in a thread

        for target, name in ((boom, "boom"), (quits, "quits")):
            thread = threading.Thread(target=target, name=name)
            thread.start()
            thread.join()
        print(path)
        """,
        str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    text = Path(result.stdout.strip()).read_text()
    assert "ERROR reinforcetactics.uncaught [" in text and "uncaught exception in thread boom" in text
    assert "ValueError: thread kaboom" in text and "quits" not in text and "SystemExit" not in text
    assert result.stderr.count("ValueError: thread kaboom") == 1


def test_keyboard_interrupt_is_recorded_as_info_not_a_crash(tmp_path):
    result = _run(
        """
        import sys
        from reinforcetactics import logsetup

        logsetup.configure_logging()
        print(logsetup.add_log_file(sys.argv[1], "train"), flush=True)
        raise KeyboardInterrupt
        """,
        str(tmp_path),
    )
    assert result.returncode != 0
    text = Path(result.stdout.strip()).read_text()
    assert "INFO reinforcetactics.uncaught [" in text and "interrupted (KeyboardInterrupt)" in text
    assert "CRITICAL" not in text and result.stderr.count("Traceback (most recent call last)") == 1


# ----------------------------------------------------------------------------- plain interpreter


def test_a_bad_log_call_never_raises_into_the_caller(tmp_path):
    # A subprocess: pytest's own capture handler raises on a bad record by design.
    result = _run(
        """
        import logging, sys
        from reinforcetactics import logsetup

        class Unprintable:
            def __format__(self, spec):
                raise RuntimeError("no format")

            def __str__(self):
                raise RuntimeError("no str")

        log = logging.getLogger("reinforcetactics.x")
        logsetup.configure_logging()  # the early buffer is attached until add_log_file
        log.info("step %d", None)
        log.info("value %s", Unprintable())
        logsetup.set_context(model=Unprintable())
        log.info("still running")
        print(logsetup.add_log_file(sys.argv[1], "train"))
        """,
        str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    text = Path(result.stdout.strip()).read_text()
    assert "model=<unprintable>]: still running" in text
    assert result.stderr.count("--- Logging error ---") >= 2  # reported the way logging reports one


def test_reconfiguring_prints_each_line_once():
    result = _run(
        """
        import logging
        from reinforcetactics import logsetup

        logsetup.configure_logging()
        logsetup.configure_logging("INFO")
        logging.getLogger("reinforcetactics.x").info("once")
        """
    )
    assert result.returncode == 0, result.stderr
    assert len([ln for ln in result.stderr.splitlines() if ln.endswith(": once")]) == 1, result.stderr


def test_faulthandler_on_while_configured_and_off_after_reset():
    result = _run(
        """
        import faulthandler
        from reinforcetactics import logsetup

        logsetup.configure_logging()
        print(faulthandler.is_enabled())
        logsetup.reset()
        print(faulthandler.is_enabled())
        """
    )
    assert result.stdout.split() == ["True", "False"], result.stderr


def test_timestamps_are_utc_whatever_the_local_zone():
    result = _run(
        """
        import logging, time
        from reinforcetactics import logsetup

        logsetup.configure_logging()
        before = time.gmtime().tm_hour
        logging.getLogger("reinforcetactics.x").info("stamp")
        print(before, time.gmtime().tm_hour)
        """,
        env={"TZ": "IST-5:30"},  # POSIX form: needs no tz database
    )
    hours = {int(h) for h in result.stdout.split()}
    stamp = next(ln for ln in result.stderr.splitlines() if ln.endswith(": stamp")).split()[0]
    assert int(stamp[11:13]) in hours, (stamp, hours)


def test_hooks_false_and_notebook_leave_the_exception_hooks_alone():
    logsetup.notebook()
    assert _hooks_owned() == ["warnings.showwarning"]
    logsetup.reset()
    logsetup.configure_logging(hooks=False)
    assert _hooks_owned() == ["warnings.showwarning"]


def test_ansi_colour_codes_never_reach_the_file(tmp_path, files):
    logsetup.configure_logging()
    path = logsetup.add_log_file(tmp_path, "train")
    log.warning("\x1b[31mred\x1b[0m alert")
    text = _read(path)
    assert "\x1b" not in text and "red alert" in text


def test_json_console_carries_the_traceback(monkeypatch, capsys):
    monkeypatch.setenv("RT_LOG_FORMAT", "json")
    logsetup.configure_logging(force_console=True)
    try:
        raise ValueError("boom")
    except ValueError:
        log.exception("failed")
    line = json.loads(next(ln for ln in capsys.readouterr().err.splitlines() if '"failed"' in ln))
    assert line["severity"] == "ERROR" and "ValueError: boom" in line["exc"]


def test_console_follows_a_swapped_stderr(monkeypatch):
    logsetup.configure_logging(force_console=True)
    swapped = io.StringIO()
    monkeypatch.setattr(sys, "stderr", swapped)
    log.warning("to the swap")
    assert ": to the swap" in swapped.getvalue()


def test_import_is_light():
    result = _run(
        """
        import sys
        import reinforcetactics.logsetup
        heavy = ("numpy", "pandas", "torch", "yaml", "pygame", "rich", "multiprocessing", "argparse")
        print(sorted(m for m in heavy if m in sys.modules))
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_crash_prints_one_traceback_and_records_it(tmp_path):
    result = _run(
        """
        import sys
        from reinforcetactics import logsetup
        logsetup.configure_logging()
        logsetup.add_log_file(sys.argv[1], "train")
        raise ValueError("kaboom")
        """,
        str(tmp_path),
    )
    assert result.returncode == 1
    assert result.stderr.count("Traceback (most recent call last)") == 1, result.stderr
    (log_file,) = tmp_path.glob("train.*.log")
    text = log_file.read_text()
    assert "CRITICAL reinforcetactics.uncaught" in text and "ValueError: kaboom" in text


def test_console_format_in_a_plain_interpreter():
    result = _run(
        """
        import logging
        from reinforcetactics import logsetup
        logsetup.configure_logging()
        logsetup.set_context(run="r1")
        logging.getLogger("reinforcetactics.game.bot").info("hello")
        logging.getLogger("reinforcetactics.game.bot").debug("hidden")
        """
    )
    assert result.returncode == 0, result.stderr
    lines = [ln for ln in result.stderr.splitlines() if "hello" in ln]
    assert len(lines) == 1 and " INFO reinforcetactics.game.bot [pid=" in lines[0] and "run=r1]: hello" in lines[0]
    assert "hidden" not in result.stderr


def test_foreign_root_handler_sees_say_and_warnings_once():
    # A notebook (or host app) that called basicConfig first: the console steps
    # aside, and nothing logsetup emits for the file may show up twice.
    result = _run(
        """
        import logging, sys, warnings
        logging.basicConfig(level=logging.INFO, format="FOREIGN %(name)s %(message)s", stream=sys.stderr)
        from reinforcetactics import logsetup
        logsetup.notebook("INFO")
        logsetup.say("narrative line")
        warnings.warn("a warning", UserWarning, stacklevel=1)
        logging.getLogger("reinforcetactics.rl").info("library info")
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "narrative line\n"
    assert "narrative line" not in result.stderr
    assert result.stderr.count("a warning") == 1
    assert result.stderr.count("FOREIGN reinforcetactics.rl library info") == 1
    assert "root logger already has StreamHandler" in result.stderr


def test_warnings_in_a_plain_interpreter_print_once_and_respect_filters(tmp_path):
    result = _run(
        """
        import sys, warnings
        from reinforcetactics import logsetup
        logsetup.configure_logging()
        path = logsetup.add_log_file(sys.argv[1], "train")
        warnings.warn("shown", UserWarning, stacklevel=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            warnings.warn("filtered", DeprecationWarning, stacklevel=1)
        print(path)
        """,
        str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr.count("UserWarning: shown") == 1 and "filtered" not in result.stderr
    text = Path(result.stdout.strip()).read_text()
    assert "WARNING py.warnings" in text and "UserWarning: shown" in text and "filtered" not in text


def test_console_redacted_only_when_no_foreign_handler_writes():
    result = _run(
        """
        import logging, sys
        from reinforcetactics import logsetup

        def redacted():
            return logsetup.describe()["console_redacted"]

        flags = [redacted()]  # nothing configured: logging.lastResort prints in clear
        logsetup.configure_logging("INFO")
        flags.append(redacted())
        owned, logging.root.handlers = logging.root.handlers, []  # a host empties root: lastResort again
        flags.append(redacted())
        logging.root.handlers = owned
        logsetup.reset()
        flags.append(redacted())
        logging.basicConfig(level=logging.INFO, format="FOREIGN %(message)s", stream=sys.stdout)
        logsetup.notebook("INFO", force_console=True)  # ours beside the kernel's, which stays unredacted
        flags.append(redacted())
        logsetup.register_secret("hunter2hunter2")
        logging.getLogger("reinforcetactics.x").warning("key hunter2hunter2")
        print(flags)
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["FOREIGN key hunter2hunter2", "[False, True, False, False, False]"], result.stdout
    assert "key <redacted>" in result.stderr


def test_explain_and_the_notice_cope_with_no_stderr(monkeypatch):
    monkeypatch.setenv("RT_LOG_EXPLAIN", "1")
    monkeypatch.setattr(sys, "stderr", None)  # pythonw, a windowless service
    logsetup.configure_logging()
    logsetup.notebook()  # pytest's handlers are on root, so this takes the notice path


def test_anthropic_log_debug_is_flagged(monkeypatch, caplog):
    monkeypatch.setenv("ANTHROPIC_LOG", "debug")
    logsetup.configure_logging()
    assert "ANTHROPIC_LOG=debug at DEBUG can write" in caplog.text


def test_explain_prints_the_setup():
    result = _run(
        """
        from reinforcetactics import logsetup
        logsetup.configure_logging("WARNING")
        """,
        env={"RT_LOG_EXPLAIN": "1"},
    )
    assert result.returncode == 0, result.stderr
    described = json.loads(result.stderr)
    assert described["levels"]["reinforcetactics"] == "WARNING" and described["level_source"] == "flag"
