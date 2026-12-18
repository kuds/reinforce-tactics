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
  file outside the lists may have any. The counts are taken from the code, so a
  noqa comment or a wider ruff ignore cannot hide a new print or f-string log call,
  and the ruff configuration itself is checked so the lint keeps running.
"""

from __future__ import annotations

import ast
import functools
import json
import re
import tomllib
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APPLICATION_DIRS = ("scripts", "examples", "benchmarks", "docker")
LINTED = ("reinforcetactics", *APPLICATION_DIRS, "tests", "main.py")  # what `ruff check .` sees, notebooks aside
LOG_METHODS = {"debug", "info", "warning", "warn", "error", "exception", "critical", "log"}
LOGGING_RULES = ("T20", "G004", "TID251")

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
# print() calls in library code (T20 per-file-ignores), converted per area.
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
SANCTIONED_PRINTS = {"reinforcetactics/logsetup.py": 1}  # say()
# f-string log calls (G004 per-file-ignores), converted to %-style in the tournament step.
KNOWN_FSTRING_LOG_CALLS = {
    "docker/tournament/run_tournament.py": 22,
    "reinforcetactics/tournament/bots.py": 12,
    "reinforcetactics/tournament/results.py": 6,
    "reinforcetactics/tournament/runner.py": 18,
    "scripts/tournament.py": 6,
}
# Line-level noqa comments for TID251: the logging.basicConfig sites, until each entry point calls logsetup.
KNOWN_BANNED_API_NOQA = {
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


def _notebooks() -> Iterator[Path]:
    yield from sorted(p for p in (ROOT / "notebooks").rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts)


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


def _is_fstring_log_call(call: ast.Call) -> bool:
    return _is_log_call(call) and bool(call.args) and isinstance(call.args[0], ast.JoinedStr)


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


def test_script_logger_names_are_unique():
    stems: dict[str, str] = {}
    duplicates = []
    for path in _python_files(*APPLICATION_DIRS, "main.py"):
        for call in _file_calls(path):
            func = call.func
            if isinstance(func, ast.Attribute) and func.attr == "script_logger":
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


def test_library_prints_only_shrink():
    counts = {}
    for path in _python_files("reinforcetactics"):
        found = sum(_is_print(c) for c in _file_calls(path))
        if found:
            counts[_rel(path)] = found
    problems = _ratchet(counts, {**KNOWN_LIBRARY_PRINTS, **SANCTIONED_PRINTS}, "print() calls")
    assert not problems, "Library code logs or uses logsetup.say():\n" + "\n".join(problems)


def test_fstring_log_calls_only_shrink():
    counts = {}
    for path in _python_files(*LINTED):
        found = sum(_is_fstring_log_call(c) for c in _file_calls(path))
        if found:
            counts[_rel(path)] = found
    problems = _ratchet(counts, KNOWN_FSTRING_LOG_CALLS, "f-string log calls")
    assert not problems, 'Pass arguments instead: logger.info("x=%s", x).\n' + "\n".join(problems)


# A noqa comment: line-level, bare or with codes, or file-level with a ruff: or flake8: prefix.
_NOQA = re.compile(r"#\s*(?:(?:ruff|flake8)\s*:\s*)?noqa(?::\s*([A-Za-z][A-Za-z0-9]*(?:[\s,]+[A-Za-z][A-Za-z0-9]*)*))?", re.I)


def _suppresses(line: str, rule: str) -> bool:
    """True when ``line`` has a noqa comment that covers ``rule`` (a bare noqa covers everything)."""
    for match in _NOQA.finditer(line):
        codes = match.group(1)
        if codes is None or _covers(re.split(r"[\s,]+", codes.strip()), rule):
            return True
    return False


def _source_lines(path: Path) -> list[str]:
    if path.suffix == ".ipynb":
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        sources = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in cells]
        return "\n".join(sources).splitlines()
    return path.read_text(encoding="utf-8").splitlines()


def test_banned_api_noqa_only_shrinks():
    counts = {}
    for path in [*_python_files(*LINTED), *_notebooks()]:
        rel = _rel(path)
        if rel == "reinforcetactics/logsetup.py":
            continue
        found = sum(_suppresses(line, "TID251") for line in _source_lines(path))
        if found:
            counts[rel] = found
    problems = _ratchet(counts, {**KNOWN_BANNED_API_NOQA, **TESTS_OF_BANNED_APIS}, "noqa comments covering TID251")
    assert not problems, "Call reinforcetactics.logsetup instead of the banned API:\n" + "\n".join(problems)


# ----------------------------------------------------------------------------- the lint keeps running


def _covers(codes: list[str], rule: str) -> bool:
    """Whether ruff ``codes`` (selectors such as T, T2, T201 or ALL) cover ``rule``."""
    return any(c.upper() == "ALL" or rule.startswith(c.upper()) or c.upper().startswith(rule) for c in codes if c)


def _ruff_config() -> tuple[dict, dict]:
    ruff = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["ruff"]
    return ruff, ruff.get("lint", {})


def test_logging_rules_stay_selected_and_unignored():
    ruff, lint = _ruff_config()
    selected = [*lint.get("select", []), *lint.get("extend-select", [])]
    ignored = [
        *lint.get("ignore", []),
        *lint.get("extend-ignore", []),
        *ruff.get("ignore", []),
        *ruff.get("extend-ignore", []),
    ]
    for rule in (*LOGGING_RULES, "LOG", "G"):
        assert _covers(selected, rule), f"{rule} is no longer selected in [tool.ruff.lint]"
        assert not _covers(ignored, rule), f"{rule} is ignored in [tool.ruff]"
    banned = lint.get("flake8-tidy-imports", {}).get("banned-api", {})
    for api in ("logging.basicConfig", "logging.captureWarnings", "logging.FileHandler", "logging.config.dictConfig"):
        assert api in banned, f"{api} is no longer in banned-api"
    nested = [
        _rel(p)
        for name in ("ruff.toml", ".ruff.toml")
        for p in ROOT.rglob(name)
        if not any(part.startswith(".") or part == "node_modules" for part in p.relative_to(ROOT).parts[:-1])
    ]
    assert not nested, f"a nested ruff config can switch the logging rules off: {nested}"


@pytest.mark.parametrize("rule", LOGGING_RULES)
def test_per_file_ignores_match_the_known_debt(rule):
    ruff, lint = _ruff_config()
    entries: dict[str, list[str]] = {}
    for table in (ruff, lint):
        for key in ("per-file-ignores", "extend-per-file-ignores"):
            for pattern, codes in table.get(key, {}).items():
                entries.setdefault(pattern, []).extend(codes)
    ignored = {pattern for pattern, codes in entries.items() if _covers(codes, rule)}
    debt = {"T20": set(KNOWN_LIBRARY_PRINTS), "G004": set(KNOWN_FSTRING_LOG_CALLS), "TID251": set()}[rule]
    expected = ALLOWED_IGNORES[rule] | debt
    assert ignored == expected, (
        f"{rule} per-file-ignores in pyproject.toml differ from this test's lists. "
        f"New: {sorted(ignored - expected)}. Missing: {sorted(expected - ignored)}."
    )
