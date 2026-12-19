"""One place that sets up logging, for every entry point in the repository.

Library code only emits: ``logging.getLogger(__name__)`` plus the helpers below
for context, worker processes and console narrative. Applications (scripts,
the CLI, docker jobs, benchmarks, examples and notebooks) configure once::

    log = logsetup.script_logger(__file__)            # in the package: getLogger(__name__)

    def main():
        parser = argparse.ArgumentParser()
        logsetup.add_log_level_argument(parser)
        args = parser.parse_args()
        logsetup.configure_logging(args.log_level, default="INFO")
        ...                                            # validate, --check-only, take locks
        parent = logsetup.inherited_context()          # a launcher's run and seed win
        logsetup.set_context(run=parent.get("run", run_dir.name), seed=parent.get("seed", args.seed))
        logsetup.add_log_file(run_dir / "logs", "train")

This module is the only code that adds handlers, sets levels or installs the
warnings, exception and fault hooks. It imports nothing but the standard
library, so it can run before torch or SB3 are imported and inside worker
processes. The design and its reasons are in
``docs/REVIEW_logging_design_2026-12-18.md``.

Knobs, highest precedence first: ``--log-level SPEC``, then ``RT_LOG_LEVEL``,
then the entry point's default. A SPEC is ``LEVEL`` or
``LEVEL,logger=LEVEL,...``; a bare ``LEVEL`` applies to ``reinforcetactics``.
The SPEC that wins replaces the default one: the default's per-logger entries
are dropped, and only its bare level still applies when the winner names no
bare level. A bad ``--log-level`` is an argparse error; a bad ``RT_LOG_LEVEL``
is ignored with a warning.
Other environment variables: ``RT_LOG_FORMAT=json`` (JSON console lines),
``RT_LOG_FILES=0`` (no log files), ``RT_LOG_EXPLAIN=1`` (print the resulting
setup). Parents set ``RT_LOG_CONTEXT`` and ``RT_LOG_CAPTURED`` for children
through :func:`child_env`; a child reads the context it was given with
:func:`inherited_context`.

Reserved context keys, in display order: pid, run, seed, job, stage,
stage_index, attempt, rank, proc, thread, tournament, session, game, turn,
player, bot. A new key should be added to this list and to the design doc.
"""

from __future__ import annotations

import collections
import collections.abc
import contextlib
import contextvars
import faulthandler
import functools
import inspect
import json
import logging
import os
import re
import sys
import threading
import time
import warnings
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

_P = ParamSpec("_P")
_R = TypeVar("_R")

PKG = "reinforcetactics"

#: Context keys in the order they are rendered. Other keys follow in insertion order.
RESERVED_KEYS = (
    "pid",
    "run",
    "seed",
    "job",
    "stage",
    "stage_index",
    "attempt",
    "rank",
    "proc",
    "thread",
    "tournament",
    "session",
    "game",
    "turn",
    "player",
    "bot",
)

# Third-party loggers capped at WARNING while they are still NOTSET. Root stays at
# WARNING, so the caps only matter when a host lowers root (a notebook's
# basicConfig(level=INFO), pytest --log-level). Add a noisy dependency with a reason.
_NOISY = (
    "httpx",  # one INFO line per HTTP request (LLM bots)
    "httpcore",  # connection-level DEBUG
    "urllib3",  # connection pool DEBUG (google-cloud-storage, requests)
    "PIL",  # plugin import DEBUG flood
    "matplotlib",  # font_manager DEBUG flood
    "google",  # google-cloud-storage, google-auth
    "google_genai",  # Gemini SDK
    "openai",  # SDK request logging
    "anthropic",  # SDK request logging
    "imageio",  # ffmpeg plugin chatter
    "asyncio",  # debug-mode slow-callback warnings
)
# Loggers that can write request bodies, headers or prompts at DEBUG.
_SDK = ("httpx", "httpcore", "openai", "anthropic", "google_genai")

_SECRET_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_\-])sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{20,}"  # OpenAI / Anthropic keys
    r"|(?<![A-Za-z0-9_\-])AIza[0-9A-Za-z_\-]{30,}"  # Google API keys
    r"|(?i:bearer)\s+[A-Za-z0-9._~+/\-]{16,}=*"  # Authorization headers
)
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_FILE_NAME = re.compile(r"[A-Za-z0-9_.\-]+")
_EARLY_CAPACITY = 1000
# Context keys a worker spec leaves out unless named: workers outlive attempts.
_NOT_FOR_WORKERS = ("attempt",)

_lock = threading.RLock()


def _reinit_lock_in_child() -> None:
    # A fork can happen while another thread holds the lock; the child's copy
    # would then never be released (logging does the same for its own locks).
    global _lock
    _lock = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reinit_lock_in_child)

_secrets: set[str] = set()
_once: set[Any] = set()
_scoped_ctx: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar("rt_log_ctx", default={})
_scope_open: contextvars.ContextVar[bool] = contextvars.ContextVar("rt_log_scope_open", default=False)
# Process-wide context. Replaced, never mutated, so formatters on other threads
# always see a complete dict.
_process_ctx: dict[str, Any] = {}


def _fresh_state() -> dict[str, Any]:
    return {
        "handlers": [],  # owned handlers attached to root
        "levels": {},  # logger name -> (level before us, level we set)
        "spec": None,  # what worker_spec() snapshots
        "spec_source": None,  # "flag" | "env" | "default"
        "spec_text": None,  # the SPEC string that won, passed on to children
        "inherited": {},  # context that arrived through RT_LOG_CONTEXT
        "env_ctx_loaded": False,
        "origin_pid": None,
        "file": None,
        "stepped_aside": False,
        "hooks": None,  # (sys.excepthook, threading.excepthook, faulthandler was enabled)
        "warn_mode": "main",  # "main": file-only record + previous hook; "worker": console record
        "exported_env": None,  # (name, previous value) set by notebook(export_env=True)
    }


_S: dict[str, Any] = _fresh_state()


# ----------------------------------------------------------------------------- redaction


def register_secret(value: str | None) -> None:
    """Redact ``value`` from everything the owned handlers write (ignored when short or empty)."""
    if value and len(value.strip()) >= 8:
        with _lock:
            _secrets.add(value.strip())


def _register_env_secrets() -> None:
    """Register the value of every ``*_API_KEY`` environment variable."""
    for name, value in list(os.environ.items()):
        if name.endswith("_API_KEY"):
            register_secret(value)


def redact(text: str) -> str:
    """Replace registered secrets and key-shaped tokens with ``<redacted>``."""
    for secret in tuple(_secrets):
        if secret in text:
            text = text.replace(secret, "<redacted>")
    return _SECRET_PATTERN.sub("<redacted>", text)


# ----------------------------------------------------------------------------- formatting


def _ordered_context(fields: dict[str, Any]) -> dict[str, Any]:
    ordered = {k: fields[k] for k in RESERVED_KEYS if k in fields}
    ordered.update((k, v) for k, v in fields.items() if k not in ordered)
    return ordered


def _record_context(record: logging.LogRecord) -> dict[str, Any]:
    fields: dict[str, Any] = {"pid": record.process, **_process_ctx, **_scoped_ctx.get()}
    if record.processName not in (None, "MainProcess"):
        fields.setdefault("proc", record.processName)
    if record.threadName not in (None, "MainThread"):
        fields.setdefault("thread", record.threadName)
    return _ordered_context(fields)


def _context_value(value: Any) -> str:
    try:
        return f"{value}"
    except Exception:  # a context value must never break the log call
        return "<unprintable>"


class _ContextFilter(logging.Filter):
    """Stamps the context onto the record once, when it is created (a replay keeps it).

    Filters run outside a handler's error handling, so this one never raises.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "rt_ctx", None) is None:
            try:
                context = _record_context(record)
                text = " [" + " ".join(f"{k}={_context_value(v)}" for k, v in context.items()) + "]"
            except Exception:
                context, text = {}, ""
            record.__dict__.update(rt_ctx=context, rt_ctx_text=text)
        return True


class _TextFormatter(logging.Formatter):
    converter = time.gmtime  # type: ignore[assignment]  # UTC timestamps

    def __init__(self) -> None:
        super().__init__("%(asctime)s.%(msecs)03dZ %(levelname)s %(name)s%(rt_ctx_text)s: %(message)s", "%Y-%m-%dT%H:%M:%S")

    def format(self, record: logging.LogRecord) -> str:
        record.__dict__.setdefault("rt_ctx_text", "")
        return redact(_ANSI.sub("", super().format(record)))


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
        obj: dict[str, Any] = {
            "ts": f"{stamp}.{int(record.msecs):03d}Z",
            "severity": record.levelname,
            "logger": record.name,
            "message": _ANSI.sub("", record.getMessage()),
        }
        for key, value in (getattr(record, "rt_ctx", None) or {}).items():
            obj.setdefault(key, value)
        if record.exc_info and not record.exc_text:
            record.exc_text = self.formatException(record.exc_info)
        if record.exc_text:
            obj["exc"] = record.exc_text
        try:
            text = json.dumps(obj, default=_context_value, ensure_ascii=False)
        except Exception:
            # A context value json cannot take (non-str keys, a cycle, a mapping
            # whose items() raises): write every context value as text, as the
            # text format does, so the record is kept.
            context = getattr(record, "rt_ctx", None) or {}
            text = json.dumps(
                {k: _context_value(v) if k in context else v for k, v in obj.items()},
                default=_context_value,
                ensure_ascii=False,
            )
        return redact(text)


def _formatter(fmt: str | None) -> logging.Formatter:
    return _JsonFormatter() if fmt == "json" else _TextFormatter()


class _StderrHandler(logging.StreamHandler):
    """Writes to whatever ``sys.stderr`` is at emit time, like ``logging.lastResort``.

    pytest's capsys, IPython kernels and rich swap ``sys.stderr``; a handler
    bound to the original stream would write around them.
    """

    def __init__(self) -> None:
        super().__init__(sys.stderr)

    @property  # type: ignore[override]
    def stream(self) -> Any:
        return sys.stderr

    @stream.setter
    def stream(self, value: Any) -> None:
        pass

    def emit(self, record: logging.LogRecord) -> None:
        if sys.stderr is None:  # windowless launch
            return
        super().emit(record)


class _EarlyBuffer(logging.Handler):
    """Holds the records emitted before :func:`add_log_file` so the run log has them too.

    Bounded: once full the oldest records go, and the count of dropped records is
    written when the buffer is flushed into the file. Once the file exists the
    buffer hands any record still on its way through it to the file.
    """

    def __init__(self, capacity: int | None = None) -> None:
        super().__init__()
        self.records: collections.deque[logging.LogRecord] = collections.deque(maxlen=capacity or _EARLY_CAPACITY)
        self.dropped = 0
        self.target: logging.Handler | None = None

    def emit(self, record: logging.LogRecord) -> None:  # called with self.lock held
        if self.target is not None:
            self.target.handle(record)
            return
        try:
            frozen = logging.makeLogRecord(record.__dict__)
            frozen.msg, frozen.args = record.getMessage(), None
            if record.exc_info:
                frozen.exc_text = record.exc_text or logging.Formatter().formatException(record.exc_info)
                frozen.exc_info = None
        except Exception:  # a bad log call is reported, as by any handler, never raised
            self.handleError(record)
            return
        if len(self.records) == self.records.maxlen:
            self.dropped += 1
        self.records.append(frozen)


def _own(handler: logging.Handler, *, file: bool) -> logging.Handler:
    handler.addFilter(_ContextFilter())
    handler._rt_owned = True  # type: ignore[attr-defined]
    handler._rt_file = file  # type: ignore[attr-defined]
    return handler


def _attach(handler: logging.Handler, *, file: bool = False) -> None:
    logging.getLogger().addHandler(_own(handler, file=file))
    _S["handlers"].append(handler)


def _replace(old: logging.Handler, new: logging.Handler) -> None:
    """Put ``new`` in ``old``'s slot on root: a record on another thread reaches exactly one of them.

    Done under the lock ``addHandler``/``removeHandler`` take, on a fresh copy of
    the list, so a handler added or removed on another thread at the same moment
    is neither lost nor overwritten (3.13 replaces the list on removal).
    """
    root = logging.getLogger()
    with logging._lock:  # type: ignore[attr-defined]
        handlers = list(root.handlers)
        if old in handlers:
            handlers[handlers.index(old)] = new
        else:
            handlers.append(new)
        root.handlers = handlers
    _S["handlers"] = [new if h is old else h for h in _S["handlers"]]


def _detach(handlers: Iterable[logging.Handler], *, close: bool = True) -> None:
    root = logging.getLogger()
    for handler in list(handlers):
        root.removeHandler(handler)
        if handler in _S["handlers"]:
            _S["handlers"].remove(handler)
        if close:
            handler.close()


def _owned(kind: type[logging.Handler]) -> list[logging.Handler]:
    return [h for h in _S["handlers"] if isinstance(h, kind)]


def _emit_file_only(name: str, level: int, msg: str, *args: Any, exc_info: Any = None) -> None:
    """Write a record to the run file (or the early buffer) only, never to a console.

    Used for what the console already shows another way: ``say()`` narrative,
    warnings and uncaught tracebacks. Going around the logger hierarchy keeps
    the record away from foreign handlers (pytest, Jupyter), so nothing doubles.
    """
    logger = logging.getLogger(name)
    if not logger.isEnabledFor(level):
        return
    targets = [h for h in list(_S["handlers"]) if getattr(h, "_rt_file", False)]
    if not targets:
        return
    record = logger.makeRecord(name, level, "(logsetup)", 0, msg, args, exc_info)
    for handler in targets:
        if level >= handler.level:
            handler.handle(record)


# ----------------------------------------------------------------------------- levels


def _parse_spec(spec: str) -> dict[str, int]:
    names = logging.getLevelNamesMapping()
    levels: dict[str, int] = {}
    for part in filter(None, (p.strip() for p in spec.split(","))):
        name, _, level = part.rpartition("=")
        name, level = name.strip(), level.strip().upper()
        if level not in names:
            raise ValueError(f"unknown log level {level!r} in {spec!r}")
        if name == "root":
            raise ValueError(f"{spec!r}: the root logger is never changed; name a logger instead")
        levels[name or PKG] = names[level]
    return levels


def _level_number(text: str) -> int:
    number = logging.getLevelNamesMapping().get(text.strip().upper())
    if number is None:
        raise ValueError(f"unknown log level {text!r}")
    return number


def _set_level(name: str, level: int) -> None:
    logger = logging.getLogger(name)
    before = _S["levels"][name][0] if name in _S["levels"] else logger.level
    logger.setLevel(level)
    _S["levels"][name] = (before, level)


def _restore_levels() -> None:
    """Undo the levels this module set, unless someone changed them since."""
    for name, (before, ours) in _S["levels"].items():
        logger = logging.getLogger(name)
        if logger.level == ours:
            logger.setLevel(before)
    _S["levels"] = {}


# ----------------------------------------------------------------------------- setup


def configure_logging(
    level: str | None = None,
    *,
    default: str = "INFO",
    console_level: str | None = None,
    force_console: bool = False,
    hooks: bool = True,
    log_file: bool = True,
) -> None:
    """Set up logging for this process. Idempotent: a second call replaces the first.

    ``level`` is the ``--log-level`` SPEC (``None`` falls back to ``RT_LOG_LEVEL``,
    then ``default``). ``console_level`` filters only the console, so a file can
    keep more. When root already has a handler someone else installed (pytest,
    a notebook kernel, a host application) the console handler steps aside and
    records go there instead; ``force_console=True`` adds ours anyway.
    ``hooks=False`` leaves ``sys.excepthook``, ``threading.excepthook`` and
    ``faulthandler`` alone. Records are held in a bounded buffer until
    :func:`add_log_file` opens the run log; pass ``log_file=False`` in a process
    that never opens one (an eval or report script) to skip the buffer.
    A call with ``log_file=True`` starts a new run: it closes the file an earlier
    :func:`add_log_file` opened, drops what :func:`set_context` added since (what
    the parent passed stays), and buffers until the next one opens a new file.
    With ``log_file=False`` an open file and the context stay as they are.
    """
    _configure(
        level, default=default, console_level=console_level, force_console=force_console, hooks=hooks, log_file=log_file
    )


def _configure(
    level: str | None,
    *,
    default: str,
    console_level: str | None,
    force_console: bool,
    hooks: bool,
    log_file: bool,
    notice: bool = False,
) -> None:
    global _process_ctx
    with _lock:
        # Validate everything before changing anything.
        default_levels = _parse_spec(default)
        console_number = _level_number(console_level) if console_level else None
        env_problem = None
        chosen, source, text = default_levels, "default", default
        if level:
            chosen, source, text = _parse_spec(level), "flag", level
        elif os.environ.get("RT_LOG_LEVEL"):
            try:
                chosen, source, text = _parse_spec(os.environ["RT_LOG_LEVEL"]), "env", os.environ["RT_LOG_LEVEL"]
            except ValueError as exc:
                env_problem = str(exc)
        levels = {PKG: default_levels.get(PKG, logging.INFO), **chosen}

        _restore_levels()
        _detach([h for h in _S["handlers"] if not getattr(h, "_rt_file", False)])
        for name in _NOISY:
            if logging.getLogger(name).level == logging.NOTSET:
                _set_level(name, logging.WARNING)
        for name, value in levels.items():
            _set_level(name, value)

        if not _S["env_ctx_loaded"]:
            _S["env_ctx_loaded"] = True
            inherited: dict[str, Any] = {}
            with contextlib.suppress(ValueError, TypeError):
                loaded = json.loads(os.environ.get("RT_LOG_CONTEXT") or "{}")
                if isinstance(loaded, dict):
                    inherited = {str(k): v for k, v in loaded.items() if v is not None}
            if os.environ.get("CLOUD_ML_JOB_ID"):
                inherited.setdefault("job", os.environ["CLOUD_ML_JOB_ID"])
            _S["inherited"] = inherited
            _process_ctx = {**_process_ctx, **inherited}
        _register_env_secrets()

        fmt = "json" if os.environ.get("RT_LOG_FORMAT", "").lower() == "json" else "text"
        root = logging.getLogger()
        foreign = [h for h in root.handlers if not getattr(h, "_rt_owned", False)]
        _S["stepped_aside"] = bool(foreign) and not force_console
        if not _S["stepped_aside"]:
            console = _StderrHandler()
            if console_number is not None:
                console.setLevel(console_number)
            console.setFormatter(_formatter(fmt))
            _attach(console)
        elif notice and sys.stderr is not None:
            sys.stderr.write(
                "reinforcetactics.logsetup: the root logger already has "
                f"{', '.join(type(h).__name__ for h in foreign)}; records go there, without context or redaction. "
                "Pass force_console=True to add ours as well (lines then print twice, and theirs stay unredacted).\n"
            )
        early = _owned(_EarlyBuffer)
        if not log_file:
            _detach(early)  # a file already open stays open
        else:
            # A new run: the file an earlier add_log_file() opened belongs to the
            # last one, and so does what its set_context() added; what the parent
            # passed stays. A buffer from an earlier call with no file in between
            # (the CLI's first phase) is kept, records and all.
            _detach(_owned(logging.FileHandler))
            _S["file"] = None
            _process_ctx = dict(_S["inherited"])
            if _files_enabled() and not early:
                _attach(_EarlyBuffer(), file=True)

        _S["origin_pid"] = os.getpid()
        _S["spec"] = {"levels": dict(levels), "console_level": console_level, "format": fmt}
        _S["spec_source"] = source
        _S["spec_text"] = text
        _S["warn_mode"] = "main"
        _install_warning_hook()
        if hooks:
            _install_exception_hooks()

    log = logging.getLogger(PKG + ".logsetup")
    if env_problem:
        # Once per process: an entry point that configures twice (the CLI) warns once.
        log_once(log, logging.WARNING, ("bad RT_LOG_LEVEL", env_problem), "ignoring RT_LOG_LEVEL: %s", env_problem)
    sdk_debug = _sdk_debug_sources(levels)
    if sdk_debug:
        log_once(
            log,
            logging.WARNING,
            ("sdk debug", tuple(sdk_debug)),
            "%s at DEBUG can write request bodies, headers and prompts to the log",
            ", ".join(sdk_debug),
        )
    if log.isEnabledFor(logging.DEBUG):
        log.debug("logging configured: %s", describe())
    if os.environ.get("RT_LOG_EXPLAIN") == "1" and sys.stderr is not None:
        sys.stderr.write(json.dumps(describe(), default=str, indent=1) + "\n")


def _sdk_debug_sources(levels: dict[str, int]) -> list[str]:
    """SDK and HTTP loggers at DEBUG: from the SPEC, set directly, or asked for through the SDKs' own env vars."""
    found = {n for n, v in levels.items() if n.split(".")[0] in _SDK and v <= logging.DEBUG}
    found |= {n for n in _SDK if logging.NOTSET < logging.getLogger(n).level <= logging.DEBUG}
    # The SDKs read these when they are imported, which is often after configure_logging.
    found |= {f"{var}=debug" for var in ("OPENAI_LOG", "ANTHROPIC_LOG") if os.environ.get(var, "").lower() == "debug"}
    return sorted(found)


def notebook(level: str | None = None, *, force_console: bool = False, export_env: bool = False) -> dict[str, Any]:
    """Set up logging in a notebook. Call it once, in the first cell after the setup cell.

    Leaves IPython's exception hook alone, keeps no early buffer (a kernel has
    no run log), and prints a one-line notice when the kernel already has a
    root handler. ``export_env=True`` also sets ``RT_LOG_LEVEL`` so subprocess
    cells inherit ``level``. Returns :func:`describe`.
    """
    _configure(
        level, default="INFO", console_level=None, force_console=force_console, hooks=False, log_file=False, notice=True
    )
    if export_env and level:
        with _lock:
            if _S["exported_env"] is None:
                _S["exported_env"] = ("RT_LOG_LEVEL", os.environ.get("RT_LOG_LEVEL"))
            os.environ["RT_LOG_LEVEL"] = level
    return describe()


def _files_enabled() -> bool:
    return os.environ.get("RT_LOG_FILES", "1") != "0"


def _file_tag() -> str:
    """``<run>-s<seed>`` from context a parent passed down, so siblings sharing a directory never collide."""
    inherited = _S["inherited"]
    parts = [str(inherited["run"])] if inherited.get("run") is not None else []
    if inherited.get("seed") is not None:
        parts.append(f"s{inherited['seed']}")
    return re.sub(r"[^A-Za-z0-9_.\-]+", "_", "-".join(parts))[:80]


def add_log_file(log_dir: str | os.PathLike[str], name: str) -> Path | None:
    """Also write every record to ``<log_dir>/<name>.<UTC>[.<run>-s<seed>].p<pid>.log``.

    Call it after validation, ``--check-only`` and any run lock, so those never
    create files in someone else's directory. Records emitted since
    :func:`configure_logging` are written first. With ``RT_LOG_CAPTURED=1`` (the
    console is already redirected to a file) it writes JSON lines to
    ``events.<UTC>[...].p<pid>.jsonl`` instead. Replaces an earlier file. Never
    raises on I/O errors: it logs one warning and returns ``None``, as it does
    when ``RT_LOG_FILES=0``.
    """
    if not _FILE_NAME.fullmatch(name):
        raise ValueError(f"log file name must be a plain name, got {name!r}")
    log = logging.getLogger(PKG + ".logsetup")
    with _lock:
        _detach(_owned(logging.FileHandler))
        early = _owned(_EarlyBuffer)
        if not _files_enabled():
            _detach(early)
            _S["file"] = None
            return None
        captured = os.environ.get("RT_LOG_CAPTURED") == "1"
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        tag = _file_tag()
        stem = "events" if captured else name
        path = Path(log_dir) / f"{stem}.{stamp}{'.' + tag if tag else ''}.p{os.getpid()}.{'jsonl' if captured else 'log'}"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Opened now, not on first emit: on Python 3.11/3.12 a delayed open that
            # fails raises into whatever code made the logging call.
            handler = logging.FileHandler(path, mode="a", encoding="utf-8")
        except OSError as exc:
            _detach(early)
            _S["file"] = None
            failure: OSError | None = exc
        else:
            failure = None
            handler.setFormatter(_formatter("json" if captured else "text"))
            if not early:
                _attach(handler, file=True)
            else:
                buffer = early[0]
                assert isinstance(buffer, _EarlyBuffer)
                _own(handler, file=True)
                # Under the buffer's lock: replay what it holds, then point it at
                # the file, so a record another thread is sending through it
                # lands after the replay, once. Then the file takes the buffer's
                # slot on root, so a record never reaches both or neither.
                buffer.acquire()
                try:
                    if buffer.dropped:
                        note = f"{buffer.dropped} records from before the log file was opened were not kept"
                        handler.handle(log.makeRecord(log.name, logging.WARNING, "(logsetup)", 0, note, (), None))
                    for record in buffer.records:
                        handler.handle(record)
                    buffer.records.clear()
                    buffer.target = handler
                finally:
                    buffer.release()
                _replace(buffer, handler)
                buffer.close()
            _S["file"] = path
    if failure is not None:
        log.warning("file logging disabled, could not open %s: %s", path, failure)
        return None
    return path


def current_log_file() -> Path | None:
    """The file :func:`add_log_file` attached, or ``None``."""
    return _S["file"]


def describe() -> dict[str, Any]:
    """What is configured: levels, root handlers, step-aside, file, context and hooks."""
    on_root = list(logging.getLogger().handlers)
    spec = _S["spec"] or {}
    return {
        "levels": {n: logging.getLevelName(logging.getLogger(n).getEffectiveLevel()) for n in spec.get("levels", {})},
        "level_source": _S["spec_source"],
        "root_handlers": [type(h).__name__ + (" (owned)" if getattr(h, "_rt_owned", False) else "") for h in on_root],
        "stepped_aside": _S["stepped_aside"],
        # True only when our console is on root and nothing else is: a foreign
        # handler, kept beside ours by force_console=True, writes secrets in clear,
        # and so does logging.lastResort when a host has emptied root.
        "console_redacted": any(isinstance(h, _StderrHandler) and getattr(h, "_rt_owned", False) for h in on_root)
        and all(getattr(h, "_rt_owned", False) for h in on_root),
        "file": str(_S["file"]) if _S["file"] else None,
        "context": current_context(),
        "warnings_hook": bool(getattr(warnings.showwarning, "_rt_owned", False)),
        "excepthook": bool(getattr(sys.excepthook, "_rt_owned", False)),
    }


def reset() -> None:
    """Undo everything this module did in this process (for tests)."""
    global _process_ctx
    with _lock:
        _detach(list(_S["handlers"]))
        _restore_levels()
        if getattr(warnings.showwarning, "_rt_owned", False):
            warnings.showwarning = warnings.showwarning._rt_prev  # type: ignore[attr-defined]
        if _S["hooks"] is not None:
            excepthook, thread_hook, fault_was_enabled = _S["hooks"]
            if getattr(sys.excepthook, "_rt_owned", False):
                sys.excepthook = excepthook
            if getattr(threading.excepthook, "_rt_owned", False):
                threading.excepthook = thread_hook
            if not fault_was_enabled and faulthandler.is_enabled():
                faulthandler.disable()
        if _S["exported_env"] is not None:
            name, previous = _S["exported_env"]
            if previous is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous
        _process_ctx = {}
        _scoped_ctx.set({})
        _scope_open.set(False)
        _secrets.clear()
        _once.clear()
        _S.clear()
        _S.update(_fresh_state())


# ----------------------------------------------------------------------------- hooks


def _install_warning_hook() -> None:
    previous = warnings.showwarning
    if getattr(previous, "_rt_owned", False):
        return

    def showwarning(message, category, filename, lineno, file=None, line=None):
        text = f"{filename}:{lineno}: {category.__name__}: {message}"
        if _S["warn_mode"] == "worker" and file is None:
            logger = logging.getLogger("py.warnings")
            if logger.isEnabledFor(logging.WARNING) and logger.hasHandlers():
                logger.warning("%s", text)  # the console line carries the worker's context
                return None
        else:
            with contextlib.suppress(Exception):
                _emit_file_only("py.warnings", logging.WARNING, "%s", text)
        return previous(message, category, filename, lineno, file, line)

    showwarning._rt_owned = True  # type: ignore[attr-defined]
    showwarning._rt_prev = previous  # type: ignore[attr-defined]
    warnings.showwarning = showwarning


def _install_exception_hooks() -> None:
    if _S["hooks"] is None:
        _S["hooks"] = (sys.excepthook, threading.excepthook, faulthandler.is_enabled())
    if not getattr(sys.excepthook, "_rt_owned", False):
        previous = sys.excepthook

        def excepthook(exc_type, exc, tb):
            with contextlib.suppress(Exception):
                if issubclass(exc_type, KeyboardInterrupt):
                    _emit_file_only(PKG + ".uncaught", logging.INFO, "interrupted (KeyboardInterrupt)")
                else:
                    _emit_file_only(PKG + ".uncaught", logging.CRITICAL, "uncaught exception", exc_info=(exc_type, exc, tb))
            return previous(exc_type, exc, tb)  # prints the traceback once; exit status unchanged

        excepthook._rt_owned = True  # type: ignore[attr-defined]
        sys.excepthook = excepthook
    if not getattr(threading.excepthook, "_rt_owned", False):
        thread_previous = threading.excepthook

        def thread_excepthook(args):
            if issubclass(args.exc_type, SystemExit):  # Python ignores these silently; so does the run log
                return thread_previous(args)
            with contextlib.suppress(Exception):
                name = args.thread.name if args.thread is not None else "?"
                exc_info = (args.exc_type, args.exc_value, args.exc_traceback)
                _emit_file_only(PKG + ".uncaught", logging.ERROR, "uncaught exception in thread %s", name, exc_info=exc_info)
            return thread_previous(args)

        thread_excepthook._rt_owned = True  # type: ignore[attr-defined]
        threading.excepthook = thread_excepthook
    if not faulthandler.is_enabled():
        with contextlib.suppress(Exception):  # no usable stderr fd (pythonw, some kernels)
            faulthandler.enable()


# ----------------------------------------------------------------------------- context


def set_context(**fields: Any) -> None:
    """Set process-wide context (``None`` removes a key). For entry points only."""
    global _process_ctx
    with _lock:
        updated = dict(_process_ctx)
        for key, value in fields.items():
            if value is None:
                updated.pop(key, None)
            else:
                updated[key] = value
        _process_ctx = updated


@contextlib.contextmanager
def log_context(**fields: Any) -> Iterator[None]:
    """Add context for the records emitted inside the block (this thread only)."""
    token = _scoped_ctx.set({**_scoped_ctx.get(), **{k: v for k, v in fields.items() if v is not None}})
    opened = _scope_open.set(True)
    try:
        yield
    finally:
        _scope_open.reset(opened)
        _scoped_ctx.reset(token)


def update_context(**fields: Any) -> None:
    """Change the innermost :func:`log_context` / :func:`context_scope` (``None`` removes a key).

    Outside a scope it does nothing but log one warning: an observability call
    never crashes the caller.
    """
    if not _scope_open.get():
        log_once(
            logging.getLogger(PKG + ".logsetup"),
            logging.WARNING,
            ("update_context outside scope", tuple(sorted(fields))),
            "update_context(%s) called outside log_context()/@context_scope; ignored",
            ", ".join(sorted(fields)),
        )
        return
    updated = dict(_scoped_ctx.get())
    for key, value in fields.items():
        if value is None:
            updated.pop(key, None)
        else:
            updated[key] = value
    _scoped_ctx.set(updated)


def context_scope(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """Decorator: run ``fn`` in its own context scope; its updates vanish when it returns.

    For loops a library owns (``run_curriculum``, a tournament run). Not for
    generator functions, whose body runs after the decorator has returned.
    """
    if inspect.isgeneratorfunction(fn) or inspect.isasyncgenfunction(fn) or inspect.iscoroutinefunction(fn):
        raise TypeError("context_scope cannot wrap generators or coroutines; use log_context() inside instead")

    @functools.wraps(fn)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        def run() -> _R:
            _scope_open.set(True)
            return fn(*args, **kwargs)

        return contextvars.copy_context().run(run)

    return wrapper


def current_context() -> dict[str, Any]:
    """Process-wide context merged with this thread's scoped context."""
    return {**_process_ctx, **_scoped_ctx.get()}


def inherited_context() -> dict[str, Any]:
    """The context a parent passed to this process: ``RT_LOG_CONTEXT``, and ``job`` from ``CLOUD_ML_JOB_ID``.

    For an entry point that keeps a launcher's run and seed. Unlike
    :func:`current_context` it never holds what :func:`set_context` or
    :func:`log_context` added, so a second ``main()`` in one interpreter does
    not keep the first run's values. Read once, by the first
    :func:`configure_logging`; empty before it and after :func:`reset`.
    """
    return dict(_S["inherited"])


def child_env(*, captured: bool = False, **fields: Any) -> dict[str, str]:
    """Environment variables that carry this process's logging setup into a child interpreter.

    Merge the result into the child's environment. ``captured=True`` says the
    child's stdout already goes to a file, so its own log file becomes JSON
    events rather than a second text copy.
    """
    context = {k: v for k, v in {**current_context(), **fields}.items() if v is not None}
    env = {"RT_LOG_CONTEXT": json.dumps(context, default=str, sort_keys=True)}
    if _S["spec_source"] in ("flag", "env") and _S["spec_text"]:
        env["RT_LOG_LEVEL"] = _S["spec_text"]  # what this process was asked for, so children match it
    elif os.environ.get("RT_LOG_LEVEL"):
        env["RT_LOG_LEVEL"] = os.environ["RT_LOG_LEVEL"]
    if captured:
        env["RT_LOG_CAPTURED"] = "1"
    return env


# ----------------------------------------------------------------------------- worker processes


def worker_spec(**fields: Any) -> dict[str, Any]:
    """A picklable snapshot of this process's setup, for :func:`worker_init` in a child process.

    The context is the current one plus ``fields``, less ``attempt`` (workers
    outlive attempts) unless ``fields`` names it.
    """
    spec = dict(
        _S["spec"] or {"levels": {PKG: logging.getLogger(PKG).getEffectiveLevel()}, "console_level": None, "format": "text"}
    )
    context = {**current_context(), **fields}
    spec["ctx"] = {k: v for k, v in context.items() if v is not None and (k not in _NOT_FOR_WORKERS or k in fields)}
    spec["origin_pid"] = _S["origin_pid"] or os.getpid()
    return spec


def worker_init(spec: dict[str, Any] | None = None, *, rank: int | None = None, kind: str = "worker") -> None:
    """Set up logging in a worker process from a :func:`worker_spec`.

    Does nothing in the process the spec came from (``DummyVecEnv``, a local
    pool). Workers write to stderr only; they never open log files. A worker
    forked from a process whose root has a foreign handler keeps that handler
    and adds no console of its own, as :func:`configure_logging` would.
    """
    global _process_ctx
    spec = spec if spec is not None else worker_spec()
    if os.getpid() == spec["origin_pid"]:
        return
    import multiprocessing  # lazy: keeps ``import logsetup`` light

    context = dict(spec.get("ctx") or {})
    stage = context.get("stage")
    if rank is not None:
        multiprocessing.current_process().name = f"{kind}-{rank}" + (f":{stage}" if stage is not None else "")
        context["rank"] = rank
    with _lock:
        root = logging.getLogger()
        # A forked child inherits the parent's owned handlers, file descriptors
        # included; drop them without closing so the parent's stream is untouched.
        for handler in [h for h in root.handlers if getattr(h, "_rt_owned", False)]:
            root.removeHandler(handler)
        _S["handlers"] = []
        _S["file"] = None
        _S["levels"] = {}
        _S["inherited"] = {}
        _S["env_ctx_loaded"] = True
        _process_ctx = context
        # A forked child is still inside the parent thread's log_context(); the
        # spec, not that scope, is the worker's context.
        _scoped_ctx.set({})
        _scope_open.set(False)
        _once.clear()
        _register_env_secrets()
        for name, value in spec["levels"].items():
            _set_level(name, value)
        if not [h for h in root.handlers if not getattr(h, "_rt_owned", False)]:
            console = _StderrHandler()
            if spec.get("console_level"):
                console.setLevel(_level_number(spec["console_level"]))
            console.setFormatter(_formatter(spec.get("format")))
            _attach(console)
        _S["spec"] = {k: spec[k] for k in ("levels", "console_level", "format") if k in spec}
        _S["origin_pid"] = os.getpid()
        _S["warn_mode"] = "worker"
        _install_warning_hook()
        if not faulthandler.is_enabled():
            with contextlib.suppress(Exception):
                faulthandler.enable()
    logging.getLogger(PKG + ".logsetup").info("worker started")


class _WorkerFn:
    """Picklable env-fn wrapper: sets up logging in the child, then builds the env."""

    def __init__(self, fn: Callable[[], Any], spec: dict[str, Any], rank: int, kind: str) -> None:
        self.fn, self.spec, self.rank, self.kind = fn, spec, rank, kind

    def __call__(self) -> Any:
        worker_init(self.spec, rank=self.rank, kind=self.kind)
        return self.fn()


def wrap_worker_fns(fns: Iterable[Callable[[], Any]], *, kind: str = "env", **fields: Any) -> list[Callable[[], Any]]:
    """Wrap env fns for ``SubprocVecEnv`` or an eval pool so each worker sets up logging first."""
    spec = worker_spec(**fields)
    return [_WorkerFn(fn, spec, rank, kind) for rank, fn in enumerate(fns)]


# ----------------------------------------------------------------------------- helpers


def script_logger(file: str) -> logging.Logger:
    """The logger for a script: ``reinforcetactics.scripts.<file stem>``."""
    return logging.getLogger(f"{PKG}.scripts.{Path(file).stem}")


def _spec_argument(value: str) -> str:
    import argparse  # lazy: only entry points need it

    try:
        _parse_spec(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return value


def add_log_level_argument(parser: Any) -> None:
    """Add the standard ``--log-level SPEC`` option to an argparse parser (or subparser)."""
    parser.add_argument(
        "--log-level",
        type=_spec_argument,
        default=None,
        metavar="SPEC",
        # "%(default).0s" prints nothing. It is there so ArgumentDefaultsHelpFormatter
        # does not append "(default: None)" after the default this text names.
        help="log level: LEVEL or LEVEL,logger=LEVEL,... (default: $RT_LOG_LEVEL, else this command's default)%(default).0s",
    )


def say(text: str, *, file: Any = None, logger: logging.Logger | None = None) -> None:
    """``print(text)``, and the same text as an INFO record in the run log (never twice on a console)."""
    print(text, file=file if file is not None else sys.stdout)  # noqa: T201 - say() is the sanctioned print
    with contextlib.suppress(Exception):
        _emit_file_only(logger.name if logger is not None else PKG + ".console", logging.INFO, "%s", text)


def log_once(logger: logging.Logger, level: int, key: Any, msg: str, *args: Any) -> None:
    """Emit ``msg`` the first time ``key`` is seen in this process; later calls do nothing."""
    with _lock:
        if key in _once:
            return
        _once.add(key)
    logger.log(level, msg, *args)


def throttled(logger: logging.Logger, interval_s: float) -> Callable[..., None]:
    """A ``log(level, msg, *args)`` that emits at most once every ``interval_s`` seconds.

    The next emitted line says how many were suppressed in between.
    """
    state = {"last": float("-inf"), "suppressed": 0}
    state_lock = threading.Lock()

    def emit(level: int, msg: str, *args: Any) -> None:
        now = time.monotonic()
        with state_lock:
            if now - state["last"] < interval_s:
                state["suppressed"] += 1
                return
            suppressed, state["suppressed"], state["last"] = state["suppressed"], 0, now
        if suppressed:
            logger.log(level, "%s", _WithSuppressed(msg, args, int(suppressed)))
        else:
            logger.log(level, msg, *args)

    return emit


class _WithSuppressed:
    """``msg % args`` plus the suppressed count, formatted only if a handler wants the text.

    Appending to ``msg`` instead would break a message that has a literal ``%``
    and no args, or mapping args.
    """

    __slots__ = ("msg", "args", "count")

    def __init__(self, msg: Any, args: tuple[Any, ...], count: int) -> None:
        self.msg, self.args, self.count = msg, args, count

    def __str__(self) -> str:
        args: Any = self.args
        if len(args) == 1 and isinstance(args[0], collections.abc.Mapping) and args[0]:
            args = args[0]  # as LogRecord does
        text = str(self.msg) % args if args else str(self.msg)
        return f"{text} ({self.count} similar suppressed)"


def signal_note(msg: str) -> None:
    """Write ``msg`` to stderr from a signal handler. Logging there can deadlock; this cannot."""
    with contextlib.suppress(OSError):
        os.write(2, (msg.rstrip("\n") + "\n").encode("utf-8", "replace"))
