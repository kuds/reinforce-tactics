"""Logging conventions that ruff cannot check (docs/REVIEW_logging_design_2026-12-18.md, section 5).

ruff (LOG, G, T20, TID251 in pyproject.toml) catches f-string log calls,
library prints and logging.basicConfig and friends. This module checks the
rest by reading the source:

* library code and scripts never configure logging; only
  reinforcetactics/logsetup.py does, and only entry points call its setup half;
* signal handlers neither log nor print (both can deadlock);
* script loggers have unique names;
* the grandfathered debt only shrinks. The per-file counts below are exact: a
  file may lose violations (then lower its count) but never gain them, and no
  file outside the lists may have any. The counts come from ruff itself, run
  with --isolated --ignore-noqa over every file git tracks or would add, so
  neither a noqa comment (line or file level) nor anything in a ruff config
  (ignores, excludes, a nested config) can hide a new one;
* ``ruff check .`` keeps reporting every logging rule in every file, except
  where policy or the debt lists allow. That is asked of ruff, with the
  project's configuration, so every way to select, ignore, exclude or nest
  settings is covered.
"""

from __future__ import annotations

import ast
import collections
import functools
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APPLICATION_DIRS = ("scripts", "examples", "benchmarks", "docker")
LOG_METHODS = {"debug", "info", "warning", "warn", "error", "exception", "critical", "log"}
LOGGING_RULES = ("T20", "G004", "TID251")
# Every code of the logging linters in ruff 0.17.7: `ruff check .` reports each one everywhere,
# except T20 and TID251 where ALLOWED_IGNORES says so and the grandfathered debt below.
RULE_CODES = (
    *("G001", "G002", "G003", "G004", "G010", "G101", "G201", "G202"),
    *("LOG001", "LOG002", "LOG004", "LOG007", "LOG009", "LOG014", "LOG015"),
    *("T201", "T203", "TID251"),
)
BANNED_APIS = (
    "logging.basicConfig",
    "logging.config.dictConfig",
    "logging.config.fileConfig",
    "logging.captureWarnings",
    "logging.FileHandler",
    "logging.NullHandler",
)

# Library modules allowed to call the entry-point half of logsetup.
ENTRY_POINT_MODULES = {
    "reinforcetactics/cli/main.py",  # the package's own application
    "reinforcetactics/experiments/run_context.py",  # RunContext (step 3 of the migration plan)
}

# Per-file-ignores that are policy, not debt.
ALLOWED_IGNORES = {
    "T20": {"notebooks/**", "scripts/**", "examples/**", "benchmarks/**", "docker/**", "tests/**", "./main.py"},
    "G004": set(),
    "TID251": {"reinforcetactics/logsetup.py"},
}

# ---- shrink-only. Lower a count when you fix some; delete the entry at zero; never raise or add one.
KNOWN_SIGNAL_HANDLERS_THAT_LOG = {
    ("reinforcetactics/rl/alphazero_trainer.py", "_request_stop"),
    ("scripts/train/train_feudal_rl.py", "_request_stop"),
}
# print() and pprint() calls in library code (T20 per-file-ignores), converted per area.
KNOWN_LIBRARY_PRINTS = {
    "reinforcetactics/app/action_executor.py": 9,
    "reinforcetactics/app/bot_factory.py": 4,
    "reinforcetactics/app/game_loop.py": 46,
    "reinforcetactics/app/input_handler.py": 18,
    "reinforcetactics/cli/commands.py": 34,
    "reinforcetactics/cli/main.py": 1,
    "reinforcetactics/rl/bootstrap.py": 29,
    "reinforcetactics/rl/callbacks.py": 6,
    "reinforcetactics/rl/imitation.py": 9,
    "reinforcetactics/rl/saved_policy.py": 1,
    "reinforcetactics/rl/viz.py": 9,
    "reinforcetactics/ui/menus/game_setup/player_config_menu.py": 2,
    "reinforcetactics/ui/menus/in_game/pause_menu.py": 1,
    "reinforcetactics/ui/menus/map_editor/map_editor.py": 4,
    "reinforcetactics/ui/menus/map_editor/map_editor_menu.py": 1,
    "reinforcetactics/ui/menus/save_load/load_game_menu.py": 2,
    "reinforcetactics/ui/menus/settings/api_keys_menu.py": 1,
    "reinforcetactics/utils/dependency_checker.py": 2,
    "reinforcetactics/utils/file_io.py": 18,
    "reinforcetactics/utils/language.py": 2,
    "reinforcetactics/utils/settings.py": 7,
    "reinforcetactics/utils/video.py": 2,
}
# f-string log calls (G004 per-file-ignores), converted to %-style in the tournament step.
KNOWN_FSTRING_LOG_CALLS = {
    "docker/tournament/run_tournament.py": 22,
    "reinforcetactics/tournament/bots.py": 12,
    "reinforcetactics/tournament/results.py": 6,
    "reinforcetactics/tournament/runner.py": 18,
    "scripts/tournament.py": 6,
}
# Uses of a banned API (TID251, each behind a line-level noqa): the logging.basicConfig
# sites, until each entry point calls logsetup.
KNOWN_BANNED_API_USES = {
    "docker/tournament/run_tournament.py": 1,
    "notebooks/balance_analysis.ipynb": 1,
    "notebooks/llm_bot_tournament.ipynb": 1,
    "scripts/cloud/vertex_train.py": 1,
    "scripts/tournament.py": 1,
    "scripts/train/train_alphazero.py": 1,
    "scripts/train/train_self_play.py": 1,
}
TESTS_OF_BANNED_APIS = {"tests/test_logsetup.py": 2}  # captureWarnings, on purpose


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _python_files(*dirs: str) -> Iterator[Path]:
    for name in dirs:
        base = ROOT / name
        if base.is_file():
            yield base
        else:
            yield from sorted(p for p in base.rglob("*.py") if "__pycache__" not in p.parts)


@functools.cache
def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


@functools.cache
def _file_calls(path: Path) -> tuple[ast.Call, ...]:
    return tuple(_calls(_tree(path)))


def _calls(tree: ast.AST) -> Iterator[ast.Call]:
    return (node for node in ast.walk(tree) if isinstance(node, ast.Call))


def _is_print(call: ast.Call) -> bool:
    return isinstance(call.func, ast.Name) and call.func.id == "print"


def _is_logger_name(name: str) -> bool:
    name = name.lower()
    return name in {"log", "_log", "logging"} or name.endswith("logger")


def _is_log_call(call: ast.Call) -> bool:
    func = call.func
    if not isinstance(func, ast.Attribute) or func.attr not in LOG_METHODS:
        return False
    owner = func.value
    if isinstance(owner, ast.Name):  # logger.info(...)
        return _is_logger_name(owner.id)
    if isinstance(owner, ast.Attribute):  # self.logger.info(...)
        return _is_logger_name(owner.attr)
    # logging.getLogger(...).info(...)
    return isinstance(owner, ast.Call) and isinstance(owner.func, ast.Attribute) and owner.func.attr == "getLogger"


# ----------------------------------------------------------------------------- library code only emits


def _logsetup_names(tree: ast.Module) -> tuple[set[str], dict[str, str]]:
    """Names that refer to the logsetup module, and local names bound to its functions."""
    modules, functions = {"logsetup"}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {a.asname for a in node.names if a.asname and a.name.split(".")[-1] == "logsetup"}
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[-1] == "logsetup":  # from reinforcetactics.logsetup import x
                functions.update({a.asname or a.name: a.name for a in node.names})
            else:  # from reinforcetactics import logsetup [as x]
                modules |= {a.asname or a.name for a in node.names if a.name == "logsetup"}
    return modules, functions


def _logsetup_function(call: ast.Call, modules: set[str], functions: dict[str, str]) -> str | None:
    func = call.func
    if isinstance(func, ast.Name):
        return functions.get(func.id)
    if isinstance(func, ast.Attribute):
        owner = func.value
        if isinstance(owner, ast.Name) and owner.id in modules:
            return func.attr
        if isinstance(owner, ast.Attribute) and owner.attr == "logsetup":  # reinforcetactics.logsetup.x()
            return func.attr
    return None


def test_library_code_never_configures_logging():
    configuring_methods = {"addHandler", "removeHandler", "setLevel"}
    entry_point_api = {"configure_logging", "notebook", "add_log_file", "set_context"}
    problems = []
    for path in _python_files("reinforcetactics", "scripts"):
        rel = _rel(path)
        if rel == "reinforcetactics/logsetup.py":
            continue
        tree = _tree(path)
        modules, functions = _logsetup_names(tree)
        library = rel.startswith("reinforcetactics/") and rel not in ENTRY_POINT_MODULES
        for call in _calls(tree):
            func = call.func
            if isinstance(func, ast.Attribute) and func.attr in configuring_methods:
                problems.append(f"{rel}:{call.lineno}: .{func.attr}() - only logsetup configures logging")
            elif isinstance(func, ast.Attribute) and func.attr == "disable" and isinstance(func.value, ast.Name):
                if func.value.id == "logging":
                    problems.append(f"{rel}:{call.lineno}: logging.disable()")
            name = _logsetup_function(call, modules, functions)
            if library and name in entry_point_api:  # scripts are entry points
                problems.append(f"{rel}:{call.lineno}: {name}() belongs in an entry point")
    assert not problems, "\n".join(problems)


# ----------------------------------------------------------------------------- signal handlers


def _signal_handlers_that_log(path: Path) -> set[str]:
    tree = _tree(path)
    functions: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            functions.setdefault(node.name, []).append(node)
    found = set()
    for call in _calls(tree):
        func = call.func
        if not (isinstance(func, ast.Attribute) and func.attr == "signal" and len(call.args) == 2):
            continue
        if not (isinstance(func.value, ast.Name) and func.value.id == "signal"):
            continue
        handler = call.args[1]
        if not isinstance(handler, ast.Name):
            continue
        for definition in functions.get(handler.id, []):
            if any(_is_print(c) or _is_log_call(c) for c in _calls(definition)):
                found.add(handler.id)
    return found


def test_signal_handlers_neither_log_nor_print():
    found = set()
    for path in _python_files("reinforcetactics", *APPLICATION_DIRS, "main.py"):
        found |= {(_rel(path), name) for name in _signal_handlers_that_log(path)}
    new = found - KNOWN_SIGNAL_HANDLERS_THAT_LOG
    assert not new, (
        f"signal handlers that log or print: {sorted(new)}. Set a flag and log from the main loop, "
        "or use logsetup.signal_note() for a line that must go out at once."
    )
    fixed = KNOWN_SIGNAL_HANDLERS_THAT_LOG - found
    assert not fixed, f"fixed, so remove from KNOWN_SIGNAL_HANDLERS_THAT_LOG: {sorted(fixed)}"


# ----------------------------------------------------------------------------- script loggers


def _calls_script_logger(path: Path) -> bool:
    modules, functions = _logsetup_names(_tree(path))
    return any(
        _logsetup_function(call, modules, functions) == "script_logger"
        or (isinstance(call.func, ast.Attribute) and call.func.attr == "script_logger")
        for call in _file_calls(path)
    )


def test_script_logger_names_are_unique():
    stems: dict[str, str] = {}
    duplicates = []
    for path in _python_files(*APPLICATION_DIRS, "main.py"):
        if _calls_script_logger(path):  # however it is imported
            if path.stem in stems:
                duplicates.append(f"{_rel(path)} and {stems[path.stem]}")
            stems[path.stem] = _rel(path)
    assert not duplicates, f"script_logger() names clash: {duplicates}"


# ----------------------------------------------------------------------------- the debt only shrinks


def _ratchet(counts: dict[str, int], known: dict[str, int], what: str) -> list[str]:
    problems = []
    for rel in sorted(set(counts) | set(known)):
        now, allowed = counts.get(rel, 0), known.get(rel, 0)
        if now > allowed:
            problems.append(f"{rel}: {now} {what}, {allowed} allowed. Fix the new ones instead.")
        elif now < allowed:
            problems.append(f"{rel}: {now} {what} now, down from {allowed}: lower its count (or drop it at 0).")
    return problems


def _ruff_command() -> list[str]:
    """The pinned ruff, or a skip (a failure under CI, where the ratchet must run)."""
    pinned = next(
        dep.split("==")[1]
        for dep in tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"][
            "dev"
        ]
        if dep.startswith("ruff==")
    )
    found = shutil.which("ruff")
    command = [sys.executable, "-m", "ruff"] if importlib.util.find_spec("ruff") else [found] if found else None
    version = command and subprocess.run([*command, "--version"], capture_output=True, text=True).stdout.split()[-1:]
    if version != [pinned]:
        reason = f"the ratchet counts with ruff=={pinned}; found {version[0] if version else 'no ruff'}"
        if os.environ.get("CI", "").strip().lower() not in {"", "0", "false", "no"}:
            pytest.fail(reason)
        pytest.skip(reason)
    assert command is not None
    return command


def _candidate_files(*patterns: str) -> list[str]:
    """Every file git tracks or would add (ignored files aside), or every file under ROOT without git."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *patterns],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if listed.returncode == 0:
        return sorted({f for f in listed.stdout.split("\0") if f and (ROOT / f).is_file()})
    return sorted(
        _rel(p)
        for pattern in patterns
        for p in ROOT.rglob(pattern)
        if not any(part.startswith(".") or part in {"node_modules", "__pycache__"} for part in p.relative_to(ROOT).parts[:-1])
    )


@functools.cache
def _ruff_counts() -> dict[str, collections.Counter[str]]:
    """Per-file counts of T20, G004 and TID251 findings, ignoring every noqa and every project ruff setting.

    Files are passed explicitly, so ruff lints them whatever an exclude, a
    .gitignore entry or a nested config says; the banned APIs come from this
    test, not pyproject.toml.
    """
    banned = ", ".join(f'"{api}".msg = "banned"' for api in BANNED_APIS)
    result = subprocess.run(
        [
            *_ruff_command(),
            *("check", "--isolated", "--ignore-noqa", "--no-cache", "--exit-zero", "--output-format", "json"),
            *("--select", "T20,G004,TID251", "--config", f"lint.flake8-tidy-imports.banned-api = {{{banned}}}"),
            *_candidate_files("*.py", "*.pyi", "*.ipynb"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0 and "Failed to lint" not in result.stderr, result.stderr
    counts: dict[str, collections.Counter[str]] = {rule: collections.Counter() for rule in LOGGING_RULES}
    unreadable = []
    for finding in json.loads(result.stdout):
        rel = _rel(Path(finding["filename"]).resolve())
        rule = "T20" if finding["code"].startswith("T20") else finding["code"]
        if rule in counts:
            counts[rule][rel] += 1
        else:  # invalid-syntax: ruff could not parse the file, so nothing in it was counted
            unreadable.append(f"{rel}: {finding['message']}")
    assert not unreadable, "ruff cannot parse these files, so the ratchet cannot count them:\n" + "\n".join(unreadable)
    return counts


def _allowed(rel: str, rule: str) -> bool:
    """Whether a policy per-file-ignore (ALLOWED_IGNORES) covers ``rel``."""
    for pattern in ALLOWED_IGNORES[rule]:
        pattern = pattern.removeprefix("./")
        if rel == pattern or (pattern.endswith("/**") and rel.startswith(pattern[:-2])):
            return True
    return False


def _debt(rule: str) -> dict[str, int]:
    return {rel: n for rel, n in _ruff_counts()[rule].items() if not _allowed(rel, rule)}


def test_library_prints_only_shrink():
    problems = _ratchet(_debt("T20"), KNOWN_LIBRARY_PRINTS, "print()/pprint() calls")
    assert not problems, "Library code logs or uses logsetup.say():\n" + "\n".join(problems)


def test_fstring_log_calls_only_shrink():
    problems = _ratchet(_debt("G004"), KNOWN_FSTRING_LOG_CALLS, "f-string log calls")
    assert not problems, 'Pass arguments instead: logger.info("x=%s", x).\n' + "\n".join(problems)


def test_banned_api_uses_only_shrink():
    problems = _ratchet(_debt("TID251"), {**KNOWN_BANNED_API_USES, **TESTS_OF_BANNED_APIS}, "uses of a banned API")
    assert not problems, "Call reinforcetactics.logsetup instead of the banned API:\n" + "\n".join(problems)


def _parsed_sources(rel: str) -> Iterator[ast.Module]:
    """The module, or each notebook code cell that parses (magics and shell lines dropped)."""
    text = (ROOT / rel).read_text(encoding="utf-8")
    if not rel.endswith(".ipynb"):
        yield ast.parse(text, filename=rel)
        return
    for cell in json.loads(text).get("cells", []):
        if cell.get("cell_type") == "code":
            source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
            lines = [ln for ln in source.splitlines() if not ln.lstrip().startswith(("%", "!"))]
            try:
                yield ast.parse("\n".join(lines))
            except SyntaxError:
                continue


def test_no_star_imports_of_logging_or_logsetup():
    # ruff flags no banned API reached through `from logging import *`, and the
    # AST rules above resolve only names imported one by one.
    found = []
    for rel in _candidate_files("*.py", "*.ipynb"):
        if not re.search(r"import\s+\*", (ROOT / rel).read_text(encoding="utf-8")):
            continue
        for tree in _parsed_sources(rel):
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
                    module = node.module or ""
                    if module in {"logging", "logging.config"} or module.split(".")[-1] == "logsetup":
                        found.append(f"{rel}:{node.lineno}: from {'.' * node.level}{module} import *")
    assert not found, "Import names one by one:\n" + "\n".join(found)


# ----------------------------------------------------------------------------- the lint keeps running

# One violation of each rule in RULE_CODES, and a use of each banned API.
_PROBE = """\
import logging
import logging.config
from pprint import pprint

logger = logging.getLogger(__name__)


def probe(x):
    logger.info("{}".format(x))  # G001
    logger.info("%s" % x)  # G002
    logger.info("a" + str(x))  # G003
    logger.info(f"{x}")  # G004
    logger.warn("x")  # G010
    logger.info("x", extra={"name": x})  # G101
    try:
        x()
    except Exception:
        logger.error("x", exc_info=True)  # G201
    try:
        x()
    except Exception:
        logger.exception("x", exc_info=True)  # G202
    logging.Logger("x")  # LOG001
    logging.getLogger(__file__)  # LOG002
    logger.exception("x")  # LOG004
    try:
        x()
    except Exception:
        logger.exception("x", exc_info=False)  # LOG007
    logger.setLevel(logging.WARN)  # LOG009
    logger.info("x", exc_info=True)  # LOG014
    logging.info("x")  # LOG015
    print(x)  # T201
    pprint(x)  # T203
    logging.basicConfig()  # TID251, once per banned API
    logging.config.dictConfig({})
    logging.config.fileConfig("x")
    logging.captureWarnings(True)
    logging.FileHandler("x")
    logging.NullHandler()
"""


def _probe_findings(rel: str) -> collections.Counter[str]:
    """What `ruff check .` reports for the probe placed at ``rel``, with the project's configuration."""
    probe = _PROBE
    if rel.endswith(".ipynb"):
        cell: dict[str, object] = {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": probe,
        }
        probe = json.dumps({"cells": [cell], "metadata": {}, "nbformat": 4, "nbformat_minor": 5})
    result = subprocess.run(
        [*_ruff_command(), "check", "--no-cache", "--exit-zero", "--output-format", "json", "--stdin-filename", rel, "-"],
        input=probe,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return collections.Counter(f["code"] for f in json.loads(result.stdout) if f["code"] in RULE_CODES)


def _required_codes(rel: str) -> set[str]:
    """The logging rules `ruff check .` must report in ``rel``: all but policy exemptions and grandfathered debt."""
    waived = set()
    if _allowed(rel, "T20") or rel in KNOWN_LIBRARY_PRINTS:
        waived |= {"T201", "T203"}
    if _allowed(rel, "TID251"):
        waived.add("TID251")
    if rel in KNOWN_FSTRING_LOG_CALLS:
        waived.add("G004")
    return set(RULE_CODES) - waived


def test_ruff_check_reports_every_logging_rule_in_every_file():
    paths = _candidate_files("*.py", "*.ipynb")
    assert {"main.py", "reinforcetactics/logsetup.py", "notebooks/balance_analysis.ipynb"} <= set(paths), paths[:5]
    with ThreadPoolExecutor(8) as pool:
        reported = dict(zip(paths, pool.map(_probe_findings, paths), strict=True))
    problems = []
    for rel, found in reported.items():
        required = _required_codes(rel)
        missing = sorted(required - set(found))
        if missing:
            problems.append(f"{rel}: {', '.join(missing)}")
        elif "TID251" in required and found["TID251"] != len(BANNED_APIS):
            problems.append(f"{rel}: TID251 for {found['TID251']} of the {len(BANNED_APIS)} banned APIs")
    assert not problems, (
        "`ruff check .` no longer reports these logging rules. A select, ignore, per-file-ignore, banned-api "
        "or nested ruff config changed, or a fixed file still has its grandfathered ignore:\n" + "\n".join(problems)
    )


def test_ruff_check_lints_every_file():
    result = subprocess.run(
        [*_ruff_command(), "check", "--no-cache", "--show-files", "."], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    shown = {_rel(Path(line).resolve()) for line in result.stdout.splitlines() if line.strip()}
    skipped = sorted(set(_candidate_files("*.py", "*.pyi", "*.ipynb")) - shown)
    assert not skipped, (
        "`ruff check .` skips these files (an include, exclude, .gitignore or .ignore entry, or a nested config):\n"
        + "\n".join(skipped)
    )
