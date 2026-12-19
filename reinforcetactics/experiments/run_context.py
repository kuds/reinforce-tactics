"""A trainer's run directory and the records every run leaves in it: one context for every trainer script.

Each trainer used to name its directory, write its config record, handle
signals and end its run in its own way, and they had drifted: two runs
started in the same second shared a directory, a record was written only
when the run ended (or only when it ended well), SIGTERM either killed the
run with nothing saved or was reported as exit 0, and a crashed run's
directory looked like a finished one. :class:`RunContext` gives a trainer:

- a unique run directory (:func:`new_run_dir`: a UTC stamp, the seed, and a
  numeric suffix when the name is taken);
- the run lock ``train_bootstrap.py`` takes (:data:`seed_runs.RUN_LOCK`), so
  a second trainer cannot write the same directory;
- the run log and its ``run`` / ``seed`` context
  (:mod:`reinforcetactics.logsetup`);
- ``config.json``, written atomically when the run starts, with a
  ``provenance`` key added: commit, library versions, command line;
- stop-flag signal handling: the first SIGTERM / SIGINT sets
  :attr:`RunContext.stop_requested` for the trainer to act on at its next
  safe point, a second one exits at once;
- ``run_status.json``, written when the run ends: ``completed``,
  ``interrupted`` or ``failed`` (with the exception's type);
- :attr:`RunContext.exit_code`: 0, ``128 + signal`` or 1.

A run that is killed outright (SIGKILL, power loss) writes no
``run_status.json``: as for the curriculum runner, a missing file means the
run never ended.

Usage::

    run = RunContext(new_run_dir(log_dir, "self_play", seed=seed), trainer="train_self_play.py", seed=seed)
    with run:
        run.write_config(record)
        ...  # train, checking run.stop_requested; save
        run.finish(total_timesteps=steps)
    return run.exit_code

Stdlib only at import, and it never imports ``reinforcetactics.rl`` or
``reinforcetactics.utils``.
"""

from __future__ import annotations

import importlib.metadata
import logging
import os
import platform
import signal
import sys
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType, TracebackType
from typing import Any, Literal

from reinforcetactics import logsetup
from reinforcetactics.experiments.artifacts import write_json_atomic
from reinforcetactics.experiments.seed_runs import (
    COMPLETED,
    EXIT_FAILED,
    EXIT_OK,
    FAILED,
    INTERRUPTED,
    acquire_run_lock,
    git_info,
    release_run_lock,
    utc_now,
)

logger = logging.getLogger(__name__)

CONFIG_FILE = "config.json"
STATUS_FILE = "run_status.json"
# The key write_config() adds to a record; the record's own keys stay as they are.
PROVENANCE_KEY = "provenance"
# Set on a Vertex job by run_seeds.py: the training image has no .git.
GIT_COMMIT_ENV = "RT_GIT_COMMIT"
# Distributions whose versions a run records.
LIBRARIES = ("reinforcetactics", "torch", "numpy", "gymnasium", "stable-baselines3", "sb3-contrib")
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT)
_MAX_NAME_ATTEMPTS = 1000
_MAX_ERROR_CHARS = 2000


def new_run_dir(base: str | Path, prefix: str, *, seed: int | None = None, now: datetime | None = None) -> Path:
    """Create and return a run directory no other run has: ``<base>/<prefix>_<UTC stamp>[_s<seed>][_<n>]``.

    The stamp is ``YYYYmmddTHHMMSSZ``, as in the run log's file name. The
    directory is created here, with ``exist_ok=False``: of two runs that
    start in the same second with the same seed, the second gets ``_2``.
    """
    stamp = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    name = f"{prefix}_{stamp}" + (f"_s{seed}" if seed is not None else "")
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, _MAX_NAME_ATTEMPTS + 1):
        candidate = base / (name if attempt == 1 else f"{name}_{attempt}")
        try:
            candidate.mkdir()
        except FileExistsError:
            continue
        return candidate
    raise FileExistsError(f"could not create a run directory named {name!r} in {base}: {_MAX_NAME_ATTEMPTS} names are taken")


def library_versions() -> dict[str, str | None]:
    """The installed version of each of :data:`LIBRARIES` (None when it is not installed); imports none of them."""
    versions: dict[str, str | None] = {}
    for name in LIBRARIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    if versions["reinforcetactics"] is None:  # run from a checkout that is not installed
        versions["reinforcetactics"] = getattr(sys.modules.get("reinforcetactics"), "__version__", None)
    return versions


def commit_info() -> dict[str, Any]:
    """``seed_runs.git_info()``, or the commit a launcher passed in ``RT_GIT_COMMIT`` where there is no checkout."""
    info = git_info()
    if info.get("commit") is None:
        passed = os.environ.get(GIT_COMMIT_ENV, "").strip()
        if passed:
            return {"commit": passed, "short": passed[:7], "dirty": None, "source": GIT_COMMIT_ENV}
    return info


def json_default(obj: Any) -> str:
    """``json.dumps(default=...)`` for a run record: a class by its dotted name, anything else by ``str()``."""
    if isinstance(obj, type):
        return f"{obj.__module__}.{obj.__qualname__}"
    return str(obj)


class RunContext:
    """One training run in ``run_dir``: its lock, log, records, stop signals and exit code.

    Args:
        run_dir: The run's directory (created if missing). Use
            :func:`new_run_dir` for a fresh one.
        trainer: The entry point's name, as recorded (``"train_self_play.py"``).
        seed: The run's seed, for the log context and the provenance record.
        argv: The command line as recorded; ``sys.argv`` when None.
        lock: Take the run-directory lock for the life of the context.
            :class:`seed_runs.RunLockedError` leaves ``__enter__`` when
            another process holds it.
        handle_signals: Handle SIGTERM and SIGINT while the context is open
            (only on the main thread; elsewhere signals are left alone).
        on_signal: ``"stop"``: the first signal only sets
            :attr:`stop_requested`, and the trainer stops at its next safe
            point, saves and leaves the context; a second signal raises
            ``SystemExit(128 + signal)`` at once, for a run stuck before
            that point. ``"exit"``: the first signal raises it, for a
            trainer that saves in its own ``finally`` blocks.
        log_name: Open the run log ``<run_dir>/logs/<log_name>.*.log`` and
            set the log context's ``run`` and ``seed`` (a launcher's values
            win). None leaves logging alone.
    """

    def __init__(
        self,
        run_dir: str | Path,
        *,
        trainer: str,
        seed: int | None = None,
        argv: Sequence[str] | None = None,
        lock: bool = True,
        handle_signals: bool = True,
        on_signal: Literal["stop", "exit"] = "stop",
        log_name: str | None = "train",
    ) -> None:
        if on_signal not in ("stop", "exit"):
            raise ValueError(f"on_signal must be 'stop' or 'exit', got {on_signal!r}")
        self.run_dir = Path(run_dir)
        self.trainer = trainer
        self.seed = seed
        self.argv = list(sys.argv if argv is None else argv)
        self.log_name = log_name
        self.started_at: str | None = None
        # How the run ended (set when the context exits): completed / interrupted / failed.
        self.status: str | None = None
        # The signal that stopped the run, if one did.
        self.signum: int | None = None
        self._lock = lock
        self._handle_signals = handle_signals
        self._on_signal = on_signal
        self._stop = False
        self._finished = False
        self._fields: dict[str, Any] = {}
        self._provenance: dict[str, Any] | None = None
        self._previous_handlers: dict[int, Any] = {}

    # ------------------------------------------------------------------ state

    @property
    def stop_requested(self) -> bool:
        """Whether a stop signal arrived: the trainer should stop at its next safe point and save."""
        return self._stop

    @property
    def exit_code(self) -> int:
        """The process exit code for how the run ended: 0, ``128 + signal`` (interrupted) or 1 (failed)."""
        if self.status is None:
            raise RuntimeError("the run has not ended: exit_code is set when the context exits")
        if self.status == COMPLETED:
            return EXIT_OK
        if self.status == INTERRUPTED:
            return 128 + int(self.signum if self.signum is not None else signal.SIGINT)
        return EXIT_FAILED

    # ---------------------------------------------------------------- records

    def provenance(self) -> dict[str, Any]:
        """Where and from what the run started (read once, then reused)."""
        if self._provenance is None:
            self._provenance = {
                "created_at": self.started_at or utc_now(),
                "trainer": self.trainer,
                "argv": list(self.argv),
                "cwd": os.getcwd(),
                "pid": os.getpid(),
                "host": platform.node() or None,
                "seed": self.seed,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "git": commit_info(),
                "libraries": library_versions(),
            }
        return self._provenance

    def write_config(self, record: Mapping[str, Any], name: str = CONFIG_FILE) -> Path:
        """Write ``record`` to ``<run_dir>/<name>`` atomically, with :meth:`provenance` under ``"provenance"``.

        The record's own keys are written as they are, at the top level.
        Call it when the run starts, and again when the record is known
        better (a resumed model's settings): the file is replaced whole.

        Raises:
            ValueError: ``record`` has a ``"provenance"`` key of its own.
        """
        if PROVENANCE_KEY in record:
            raise ValueError(f"the record already has a {PROVENANCE_KEY!r} key; write_config() adds it")
        path = self.run_dir / name
        write_json_atomic(path, {**record, PROVENANCE_KEY: self.provenance()}, default=json_default)
        return path

    def record(self, **fields: Any) -> None:
        """Add fields to the end-of-run status (steps trained, the model's file name); later values win."""
        self._fields.update(fields)

    def finish(self, **fields: Any) -> None:
        """The trainer reached the end of its work: record ``fields`` and settle the status as ``completed``.

        A stop signal that arrives after this no longer makes the run
        ``interrupted``. A trainer that stopped early for
        :attr:`stop_requested` calls :meth:`record` instead and leaves the
        context.
        """
        self.record(**fields)
        self._finished = True

    # ---------------------------------------------------------------- context

    def __enter__(self) -> RunContext:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self._lock:
            acquire_run_lock(self.run_dir)
        try:
            self.started_at = utc_now()
            if self.log_name is not None:
                parent = logsetup.inherited_context()  # a launcher's run and seed win
                logsetup.set_context(run=parent.get("run", self.run_dir.name), seed=parent.get("seed", self.seed))
                logsetup.add_log_file(self.run_dir / "logs", self.log_name)
            if self._handle_signals and threading.current_thread() is threading.main_thread():
                for signum in STOP_SIGNALS:
                    self._previous_handlers[signum] = signal.signal(signum, self._handle_signal)
        except BaseException:
            self._release()
            raise
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> Literal[False]:
        try:
            payload = self._end(exc)
            try:
                write_json_atomic(self.run_dir / STATUS_FILE, payload, default=json_default)
            except Exception:
                # The run's own outcome (and its exception) matters more than this record.
                logger.warning("could not write %s", self.run_dir / STATUS_FILE, exc_info=True)
        finally:
            self._release()
        return False

    # -------------------------------------------------------------- internals

    def _end(self, exc: BaseException | None) -> dict[str, Any]:
        """Settle :attr:`status` from how the block ended and build the status record."""
        error: BaseException | None = None
        forced = False
        if exc is None:
            self.status = COMPLETED if (self._finished or not self._stop) else INTERRUPTED
        elif isinstance(exc, KeyboardInterrupt):
            self.status = INTERRUPTED
            if self.signum is None:
                self.signum = int(signal.SIGINT)
            forced = True
        elif isinstance(exc, SystemExit) and self.signum is not None and exc.code == 128 + self.signum:
            self.status = INTERRUPTED  # our handler's exit: the second signal, or on_signal="exit"
            forced = True
        elif isinstance(exc, SystemExit) and exc.code in (None, 0):
            self.status = COMPLETED
        else:
            self.status = FAILED
            error = exc
        payload: dict[str, Any] = {
            "status": self.status,
            "written_at": utc_now(),
            "started_at": self.started_at,
            "trainer": self.trainer,
            "exit_code": self.exit_code,
        }
        if self.signum is not None:
            payload["signal"] = {"number": int(self.signum), "name": signal.Signals(self.signum).name}
        if self.status == INTERRUPTED:
            # True: the run was cut off where it stood, not at the trainer's safe point.
            payload["forced"] = forced
        if error is not None:
            kind = type(error)
            payload["error"] = {
                "type": kind.__name__ if kind.__module__ == "builtins" else f"{kind.__module__}.{kind.__qualname__}",
                "message": str(error)[:_MAX_ERROR_CHARS],
            }
        return {**payload, **self._fields}

    def _handle_signal(self, signum: int, frame: FrameType | None) -> None:
        # No logging here (it can deadlock in a handler): signal_note writes to stderr directly.
        name = signal.Signals(signum).name
        if self._stop or self._on_signal == "exit":
            self._stop = True
            self.signum = signum
            self._restore_handlers()
            logsetup.signal_note(f"received {name}: exiting now")
            raise SystemExit(128 + signum)
        self._stop = True
        self.signum = signum
        logsetup.signal_note(f"received {name}: stopping at the next safe point to save; send it again to exit now")

    def _restore_handlers(self) -> None:
        while self._previous_handlers:
            signum, previous = self._previous_handlers.popitem()
            try:
                signal.signal(signum, previous if previous is not None else signal.SIG_DFL)
            except (OSError, ValueError):  # not the main thread any more, or an invalid saved handler
                pass

    def _release(self) -> None:
        self._restore_handlers()
        if self._lock:
            release_run_lock(self.run_dir)
