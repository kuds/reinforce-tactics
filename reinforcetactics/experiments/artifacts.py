"""The files a training run leaves: one set of readers and atomic writers, and the schema names they share.

A run directory is read by the trainer on resume, by the seed launcher's
status table, by the seed report and by the analysis notebook. Each used to
carry its own JSON / JSONL / YAML reader with its own answer to a torn or
unreadable file (raise, warn, or drop it without a trace). Here the caller
names the policy on every read (``on_error``), and whatever a reader leaves
out is described by a :class:`ReadIssue`; nothing is dropped silently.

Stdlib only at import (``yaml`` is imported inside :func:`read_yaml`): the
analysis notebook and the launcher import this without the training stack.
"""

from __future__ import annotations

import contextlib
import csv
import json
import logging
import os
import shutil
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Schema names shared by the writers and the readers
# ---------------------------------------------------------------------------

# A file still being written; the GCS sync and every reader skip it.
PARTIAL_SUFFIX = ".partial"

# Keys of an eval row (``rl.evaluation.evaluate_model``).
REWARD_COMPONENTS = ("action", "shaping_delta", "invalid_penalty", "terminal")
CAPTURE_TYPES = ("tower", "building", "hq")
END_REASONS = ("hq_capture", "elimination", "max_turns_draw", "max_steps_truncate", "resign")
OUTCOMES = ("wins", "draws", "losses")

# Columns of ``train_metrics.csv`` (``TrainingMetricsCallback``), in file order.
TRAIN_METRICS_TEXT_COLUMNS = ("stage",)
TRAIN_METRICS_INT_COLUMNS = ("timesteps", "attempt")
TRAIN_METRICS_COLUMNS = (
    "timesteps",
    "stage",
    "attempt",
    "rollout/ep_rew_mean",
    "rollout/ep_len_mean",
    "train/approx_kl",
    "train/clip_fraction",
    "train/entropy_loss",
    "train/explained_variance",
    "train/learning_rate",
    "train/loss",
    "train/policy_gradient_loss",
    "train/value_loss",
    "train/ent_coef",
)

# ---------------------------------------------------------------------------
# Read issues and the per-call error policy
# ---------------------------------------------------------------------------

# What a reader does with a file it cannot use (a missing file is never an error):
#   "raise"   raise ArtifactError, whose message starts with the path;
#   "record"  append a ReadIssue to the ``issues`` list the caller passes, and return the default;
#   "warn"    log the issue as a warning (and append it to ``issues`` when a list is given).
OnError = Literal["raise", "record", "warn"]
_POLICIES = ("raise", "record", "warn")

UNREADABLE = "unreadable"  # the file exists but cannot be read (a directory, permissions, not UTF-8)
MALFORMED = "malformed"  # it is not JSON / YAML
WRONG_TYPE = "wrong_type"  # it parses, but is not the kind of value the caller reads
BAD_LINE = "bad_line"  # a line or row of it cannot be used
TORN_TAIL = "torn_tail"  # its last line was cut short (the state a kill leaves)


@dataclass(frozen=True)
class ReadIssue:
    """One thing a reader could not use: the file, the line when there is one, what kind of problem, and the detail."""

    path: str
    line_no: int | None
    kind: str
    message: str

    def __str__(self) -> str:
        where = self.path if self.line_no is None else f"{self.path}:{self.line_no}"
        return f"{where}: {self.message}"


class ArtifactError(ValueError):
    """A run artifact could not be read under ``on_error="raise"``; the message starts with its path."""

    def __init__(self, issue: ReadIssue) -> None:
        super().__init__(str(issue))
        self.issue = issue


def _check_policy(on_error: str, issues: list[ReadIssue] | None) -> None:
    if on_error not in _POLICIES:
        raise ValueError(f"on_error must be one of {_POLICIES}, got {on_error!r}")
    if on_error == "record" and issues is None:
        raise ValueError('on_error="record" needs an issues list to record into')


def _report(issue: ReadIssue, on_error: str, issues: list[ReadIssue] | None, *, fatal: bool = True) -> None:
    """Apply the policy to one issue. ``fatal=False``: reported, but not raised under ``"raise"``."""
    if on_error == "raise" and fatal:
        raise ArtifactError(issue)
    if issues is not None:
        issues.append(issue)
    if on_error == "warn" or issues is None:
        logger.warning("%s", issue)


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _read_bytes(path: Path, on_error: str, issues: list[ReadIssue] | None) -> bytes | None:
    """The file's bytes; None when it does not exist, or cannot be read and the policy does not raise."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        _report(ReadIssue(str(path), None, UNREADABLE, f"cannot be read ({_describe(exc)})"), on_error, issues)
        return None


def read_json(
    path: str | Path,
    *,
    on_error: OnError,
    expect: type | tuple[type, ...] | None = None,
    default: Any = None,
    issues: list[ReadIssue] | None = None,
) -> Any:
    """The JSON value in ``path``; ``default`` when the file does not exist.

    A file that cannot be read, is not JSON (an empty or torn file included)
    or is not an instance of ``expect`` is handled as ``on_error`` says and,
    unless that raises, gives ``default``. ``NaN`` and ``Infinity`` are
    accepted, as ``json`` writes them by default: a diverged value is data.
    """
    path = Path(path)
    _check_policy(on_error, issues)
    raw = _read_bytes(path, on_error, issues)
    if raw is None:
        return default
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError as exc:  # JSONDecodeError and UnicodeDecodeError
        kind = UNREADABLE if isinstance(exc, UnicodeDecodeError) else MALFORMED
        detail = "is empty" if not raw.strip() else f"is not valid JSON ({exc})"
        _report(ReadIssue(str(path), None, kind, detail), on_error, issues)
        return default
    if expect is not None and not isinstance(data, expect):
        names = " or ".join(t.__name__ for t in (expect if isinstance(expect, tuple) else (expect,)))
        _report(
            ReadIssue(str(path), None, WRONG_TYPE, f"holds a {type(data).__name__}, not a {names}"),
            on_error,
            issues,
        )
        return default
    return data


def read_jsonl(path: str | Path, *, on_error: OnError, issues: list[ReadIssue] | None = None) -> list[dict[str, Any]]:
    """The object rows of a JSON Lines file, in file order; ``[]`` when the file does not exist.

    Blank lines are skipped. A line that is not JSON, or is JSON but not an
    object, is left out and reported with its line number. A last line cut
    short with no newline after it is what a kill leaves: it is reported as
    ``torn_tail`` and never raised, so a strict reader still resumes.
    """
    path = Path(path)
    _check_policy(on_error, issues)
    raw = _read_bytes(path, on_error, issues)
    if raw is None:
        return []
    lines = raw.splitlines()
    last = max((i for i, line in enumerate(lines) if line.strip()), default=-1)
    ends_with_newline = raw.endswith((b"\n", b"\r"))
    rows: list[dict[str, Any]] = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line.decode("utf-8"))
        except ValueError as exc:
            if index == last and not ends_with_newline:
                issue = ReadIssue(str(path), index + 1, TORN_TAIL, "last line is cut short; left out")
                _report(issue, on_error, issues, fatal=False)
            else:
                _report(ReadIssue(str(path), index + 1, BAD_LINE, f"not valid JSON ({exc}); left out"), on_error, issues)
            continue
        if not isinstance(row, dict):
            issue = ReadIssue(str(path), index + 1, WRONG_TYPE, f"row is a {type(row).__name__}, not an object; left out")
            _report(issue, on_error, issues)
            continue
        rows.append(row)
    return rows


def read_yaml(path: str | Path, *, on_error: OnError, issues: list[ReadIssue] | None = None) -> dict[str, Any] | None:
    """The mapping in a YAML file; None when the file does not exist.

    A file that cannot be read, does not parse, or holds anything but a
    mapping (an empty file included) is handled as ``on_error`` says and,
    unless that raises, gives None.
    """
    import yaml

    path = Path(path)
    _check_policy(on_error, issues)
    raw = _read_bytes(path, on_error, issues)
    if raw is None:
        return None
    try:
        data = yaml.safe_load(raw.decode("utf-8"))
    except UnicodeDecodeError as exc:
        _report(ReadIssue(str(path), None, UNREADABLE, f"is not UTF-8 text ({exc})"), on_error, issues)
        return None
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        line_no = mark.line + 1 if mark is not None else None
        detail = " ".join(str(exc).split())
        _report(ReadIssue(str(path), line_no, MALFORMED, f"is not valid YAML ({detail})"), on_error, issues)
        return None
    if not isinstance(data, dict):
        detail = "is empty" if data is None else f"holds a {type(data).__name__}, not a mapping"
        _report(ReadIssue(str(path), None, MALFORMED if data is None else WRONG_TYPE, detail), on_error, issues)
        return None
    return data


def read_train_metrics_csv(path: str | Path, *, issues: list[ReadIssue] | None = None) -> list[dict[str, Any]]:
    """The rollout records of a ``train_metrics.csv`` (:data:`TRAIN_METRICS_COLUMNS`); ``[]`` when there is none.

    The one reader of that file (the plots load it through
    ``rl.viz.load_train_metrics_csv``). ``stage`` stays text, ``timesteps``
    and ``attempt`` are ints and every other cell is a float, ``nan`` and
    ``inf`` included: a diverged update is data, not a hole. An empty cell is
    left out; so is one that is not a number, and a row without ``timesteps``
    is dropped. A file that cannot be read to its end gives the rows before
    the damage. A dropped row, a non-numeric cell of one of the writer's
    columns and a damaged file are each described in ``issues`` when a list
    is given, else logged as a warning.
    """
    path = Path(path)
    found: list[ReadIssue] = []
    records: list[dict[str, Any]] = []
    if not path.is_file():
        return records
    dropped: list[int] = []
    bad_cells: list[int] = []
    try:
        with path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for raw in reader:
                rec: dict[str, Any] = {}
                for key, cell in raw.items():
                    if key is None or cell is None or cell == "":  # key None: cells beyond the header
                        continue
                    if key in TRAIN_METRICS_TEXT_COLUMNS:
                        rec[key] = cell
                        continue
                    try:
                        rec[key] = int(float(cell)) if key in TRAIN_METRICS_INT_COLUMNS else float(cell)
                    except (ValueError, OverflowError):
                        if key in TRAIN_METRICS_COLUMNS:  # a column the writer does not write may hold text
                            bad_cells.append(reader.line_num)
                if "timesteps" in rec:
                    records.append(rec)
                else:
                    dropped.append(reader.line_num)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        read = len(records) + len(dropped)
        found.append(
            ReadIssue(str(path), None, UNREADABLE, f"could not be read past its first {read} row(s) ({_describe(exc)})")
        )
    if dropped:
        found.append(
            ReadIssue(str(path), dropped[0], BAD_LINE, f"{len(dropped)} row(s) without a timesteps value were dropped")
        )
    if bad_cells:
        found.append(
            ReadIssue(str(path), bad_cells[0], BAD_LINE, f"{len(bad_cells)} cell(s) that are not numbers were left out")
        )
    if issues is not None:
        issues.extend(found)
    else:
        for issue in found:
            logger.warning("%s", issue)
    return records


# ---------------------------------------------------------------------------
# Atomic writers
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def atomic_path(path: str | Path) -> Iterator[Path]:
    """Yield a temporary sibling of ``path`` to write; it replaces ``path`` when the block ends without an error.

    The parent directory is created. On an error (a kill's KeyboardInterrupt
    included) the temporary file is removed and ``path`` is left as it was,
    so ``path`` is the previous file or the new one, never a half-written one.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + PARTIAL_SUFFIX)
    try:
        yield partial
        os.replace(partial, path)
    except BaseException:
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)
        raise


def write_text_atomic(path: str | Path, text: str) -> None:
    """Write ``text`` (UTF-8, newlines as given) to ``path`` through :func:`atomic_path`."""
    with atomic_path(path) as partial, partial.open("w", encoding="utf-8", newline="") as fh:
        fh.write(text)


def write_json_atomic(path: str | Path, data: Any, *, indent: int | None = 2, default: Any = None) -> None:
    """Write ``data`` as JSON with a final newline through :func:`atomic_path`.

    ``default`` is ``json.dumps``'s: without one, a value JSON cannot hold
    raises TypeError before anything is written.
    """
    write_text_atomic(path, json.dumps(data, indent=indent, default=default) + "\n")


def copy_atomic(src: str | Path, dst: str | Path) -> None:
    """Copy the file ``src`` to ``dst`` through :func:`atomic_path`; its times and mode are kept where the filesystem allows."""
    with atomic_path(dst) as partial:
        shutil.copyfile(src, partial)
        with contextlib.suppress(OSError):
            shutil.copystat(src, partial)


# ---------------------------------------------------------------------------
# Comparing records, and reading an eval row
# ---------------------------------------------------------------------------


def diff_paths(a: Any, b: Any, prefix: str = "", out: list[str] | None = None) -> list[str]:
    """Dotted paths at which two nested records differ (a key in one only, a different leaf, a different list length)."""
    if out is None:
        out = []
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        for key in sorted(set(a) | set(b), key=str):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in a or key not in b:
                out.append(path)
            else:
                diff_paths(a[key], b[key], path, out)
    elif isinstance(a, list) and isinstance(b, list) and all(isinstance(x, Mapping) for x in a + b):
        if len(a) != len(b):
            out.append(f"{prefix} ({len(a)} -> {len(b)} entries)")
            return out
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            diff_paths(x, y, f"{prefix}[{i}]", out)
    elif a != b:
        out.append(prefix)
    return out


def gate_win_rate(row: Mapping[str, Any] | None) -> Any:
    """The win rate an eval row was gated on: its ``gate_win_rate``, else (a row from before seat aggregates) its ``win_rate``."""
    if not row:
        return None
    return row.get("gate_win_rate", row.get("win_rate"))


def episodes_of(row: Mapping[str, Any] | None, default: int = 0) -> int:
    """The episodes an eval row covers: its ``episodes``, else wins + draws + losses, else ``default``."""
    if not row:
        return default
    episodes = row.get("episodes")
    if episodes is None and all(row.get(k) is not None for k in OUTCOMES):
        episodes = sum(int(row[k]) for k in OUTCOMES)
    try:
        return int(episodes) if episodes else default
    except (TypeError, ValueError):
        return default
