"""Logging conventions that ruff cannot check (docs/REVIEW_logging_design_2026-12-18.md, section 5).

ruff (LOG, G, T20, TID251 in pyproject.toml) catches f-string log calls,
library prints and logging.basicConfig and friends. This module checks the
rest by reading the source (numbers are the design's rules):

1. every ``__main__``-guarded file under scripts/, examples/, docker/ and
   benchmarks/, plus main.py and reinforcetactics/cli/, calls
   logsetup.configure_logging in the function its guard calls (or in the one
   function that function delegates to, where ENTRY_POINT_DELEGATES says so),
   unless it never imports the package or is a shim for another entry point.
   The call is reached unconditionally: a statement of that function's body,
   or of a try or with block at its top, not inside an if, loop or handler.
   Only argument parsing comes before it: no log call, no return, raise or
   exit, and no call to a function or class of the same file except
   ARGUMENT_HELPERS;
2. script loggers have unique names;
3. every SubprocVecEnv(...), the eval pool's Process(...), every
   ProcessPoolExecutor(...) and every multiprocessing Pool(...) gives its
   workers logging: env fns from logsetup.wrap_worker_fns (directly, through
   a name, list(), a walrus, a loop over them or a same-file helper that
   returns them), or an initializer that is logsetup.worker_init, a
   functools.partial of it or a same-file function that calls it, with
   logsetup.worker_spec() passed in. A list of wrapped fns that changes
   before the site (append, extend, insert, ``fns[i] = ...``, ``+=``) counts
   as unwrapped. SubprocVecEnv, ProcessPoolExecutor and Pool used as a value
   (passed, assigned, put in a partial) are rejected, since the test cannot
   follow them; annotations, isinstance checks and comparisons are fine;
4. nothing outside reinforcetactics/logsetup.py configures logging
   (addHandler, removeHandler, setLevel, logging.disable, or a logger's
   handlers, propagate or disabled changed in place): not the package,
   scripts/, examples/, docker/, benchmarks/, main.py or a notebook cell;
5. every notebook that imports the package calls logsetup.notebook once,
   after its setup. The setup cells that count are those that load API keys
   (wherever they are: logsetup registers the ``*_API_KEY`` values it finds
   when it is set up) and those that clone the repository or pip-install
   before the package is first imported. The call goes in the first code
   cell after the last of them, or in that cell after its setup lines; with
   none, in the first cell that imports the package. Every code cell must
   parse once its IPython syntax is set aside (``%magic``, ``!shell``,
   ``x = !cmd``, ``obj?``; a cell magic whose body is not Python, such as
   ``%%bash``, makes the cell non-Python), so that rules 4, 5 and 8 see all
   of it;
6. the setup half of logsetup (configure_logging, notebook, add_log_file,
   set_context) is called only from entry points: in the package only by the
   modules in ENTRY_POINT_MODULES; under scripts/, examples/, docker/,
   benchmarks/ and main.py only on the path a ``__main__`` guard runs (the
   guard and the functions of its file that it calls by name, directly or
   through each other), never in a helper module or in a function of a
   guarded file that its guard does not reach, since other files import
   guarded files as libraries. ENTRY_POINT_CALLBACKS lists the functions
   that main() hands on instead of calling;
7. signal handlers neither log nor print (both can deadlock);
8. the grandfathered debt only shrinks. The per-file counts below are exact: a
   file may lose violations (then lower its count) but never gain them, and no
   file outside the lists may have any. The counts come from ruff itself, run
   with --isolated --ignore-noqa over every file git tracks or would add, so
   neither a noqa comment (line or file level) nor anything in a ruff config
   (ignores, excludes, a nested config) can hide a new one. Star imports of
   logging, logging.config and logsetup are rejected, since ruff sees no
   banned name behind them and rules 2 and 6 resolve only names imported one
   by one. And ``ruff check .`` keeps reporting every logging rule in every
   file, except where policy or the debt lists allow. That is asked of ruff,
   with the project's configuration, so every way to select, ignore, exclude
   or nest settings is covered.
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
from typing import NamedTuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
APPLICATION_DIRS = ("scripts", "examples", "benchmarks", "docker")
LOG_METHODS = {"debug", "info", "warning", "warn", "error", "exception", "critical", "log"}
PACKAGE = "reinforcetactics"
# The setup half of logsetup: called only by entry points (rule 6).
ENTRY_POINT_API = frozenset({"configure_logging", "notebook", "add_log_file", "set_context"})
# Process pools whose workers need logging set up (rule 3). Pool is multiprocessing's (also ctx.Pool).
POOL_CLASSES = ("SubprocVecEnv", "Process", "ProcessPoolExecutor", "Pool")
# Rule 3: the pool classes whose use as a value (not a call) is rejected; Process is too common a name.
POOL_VALUES = ("SubprocVecEnv", "ProcessPoolExecutor", "Pool")
# Rule 3: where Pool(...) and ProcessPoolExecutor(...) take initializer positionally (initargs follows).
INITIALIZER_POSITIONS = {"Pool": 1, "ProcessPoolExecutor": 2}
LOGGING_RULES = ("T20", "G004", "TID251")
# Every code of the logging linters in ruff 0.17.8: `ruff check .` reports each one everywhere,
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

# Where rule 1 looks for entry points: files with a __main__ guard.
ENTRY_POINT_DIRS = (*APPLICATION_DIRS, "main.py", "reinforcetactics/cli")
# Rule 1 exemptions: asset scripts that never import the package, so have nothing to configure.
ENTRY_POINTS_WITHOUT_THE_PACKAGE = {
    "scripts/generate_map_previews.py",
    "scripts/generate_unit_gifs.py",
    "scripts/split_spritesheet.py",
}
# Rule 1 exemptions: shims whose __main__ guard runs another entry point's main(), which configures.
ENTRY_POINT_SHIMS = {"main.py": "reinforcetactics.cli.main"}
# Rule 1: entry points whose guard calls a wrapper, and the one function it delegates to that configures.
ENTRY_POINT_DELEGATES = {
    "scripts/train/train_bootstrap.py": "_main",  # main() only releases _main()'s run locks, in a finally
}
# Rule 1: functions of an entry point's own file that may run before configure_logging, because
# they only build or parse its arguments. Add a name here only if that is all it does.
ARGUMENT_HELPERS = {"build_parser", "parse_args"}
# Rule 6: functions of a guarded file that may set logging up although its __main__ guard does not reach
# them by name (main() hands one on as a callback, say), each with the reason. Each must still exist.
ENTRY_POINT_CALLBACKS: dict[str, set[str]] = {}
# Rule 3: the process pools that must give their workers logging. Each file must still have its site,
# so a rename cannot leave the rule checking nothing.
PROCESS_SITES = {
    "reinforcetactics/rl/evaluation.py": "Process",  # _ProcessEvalPool, one process per eval env
    "reinforcetactics/rl/masking.py": "SubprocVecEnv",  # build_vec_env: every env factory's one pool site
    "scripts/eval/bot_ladder.py": "ProcessPoolExecutor",
}
# Rule 5 exemption: notebooks that never import the package (this one tests the kaggle-environments port).
NOTEBOOKS_WITHOUT_THE_PACKAGE = {"notebooks/kaggle_environments_smoke_test.ipynb"}

# Per-file-ignores that are policy, not debt.
ALLOWED_IGNORES = {
    "T20": {"notebooks/**", "scripts/**", "examples/**", "benchmarks/**", "docker/**", "tests/**", "./main.py"},
    "G004": set(),
    "TID251": {"reinforcetactics/logsetup.py"},
}

# ---- shrink-only. Lower a count when you fix some; delete the entry at zero; never raise or add one.
KNOWN_SIGNAL_HANDLERS_THAT_LOG: set[tuple[str, str]] = set()
# print() and pprint() calls in library code (T20 per-file-ignores), converted per area.
KNOWN_LIBRARY_PRINTS = {
    "reinforcetactics/app/action_executor.py": 9,
    "reinforcetactics/app/game_loop.py": 41,
    "reinforcetactics/app/input_handler.py": 15,
    "reinforcetactics/cli/commands.py": 23,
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
    "reinforcetactics/utils/dependency_checker.py": 2,
    "reinforcetactics/utils/file_io.py": 7,
    "reinforcetactics/utils/language.py": 2,
    "reinforcetactics/utils/settings.py": 4,
    "reinforcetactics/utils/video.py": 2,
}
# f-string log calls (G004 per-file-ignores), converted to %-style in the tournament step.
KNOWN_FSTRING_LOG_CALLS = {
    "docker/tournament/run_tournament.py": 17,
    "reinforcetactics/tournament/bots.py": 9,
    "reinforcetactics/tournament/results.py": 6,
    "reinforcetactics/tournament/runner.py": 18,
    "scripts/tournament.py": 5,
}
# Uses of a banned API (TID251) outside logsetup.py. Empty since the seven
# logging.basicConfig sites became logsetup calls; kept so that a new use fails.
KNOWN_BANNED_API_USES: dict[str, int] = {}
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


def _name(node: ast.AST) -> str | None:
    return node.id if isinstance(node, ast.Name) else None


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


def _logsetup_ref(expr: ast.expr, modules: set[str], functions: dict[str, str]) -> str | None:
    """The logsetup function ``expr`` names (``logsetup.x``, an imported ``x``), or None."""
    if isinstance(expr, ast.Name):
        return functions.get(expr.id)
    if isinstance(expr, ast.Attribute):
        owner = expr.value
        if isinstance(owner, ast.Name) and owner.id in modules:
            return expr.attr
        if isinstance(owner, ast.Attribute) and owner.attr == "logsetup":  # reinforcetactics.logsetup.x
            return expr.attr
    return None


def _logsetup_function(call: ast.Call, modules: set[str], functions: dict[str, str]) -> str | None:
    return _logsetup_ref(call.func, modules, functions)


def _is_a_logger(expr: ast.expr) -> bool:
    """``expr`` reads as a logger: ``getLogger(...)``, ``logging.root``, or a name such as ``log`` or ``self._logger``."""
    if isinstance(expr, ast.Call):
        func = expr.func
        return (isinstance(func, ast.Name) and func.id == "getLogger") or (
            isinstance(func, ast.Attribute) and func.attr == "getLogger"
        )
    if isinstance(expr, ast.Attribute):
        return (expr.attr == "root" and _name(expr.value) == "logging") or _is_logger_name(expr.attr)
    return isinstance(expr, ast.Name) and _is_logger_name(expr.id)


def _configuring_calls(tree: ast.AST) -> Iterator[tuple[int, str]]:
    """(line, what) for each call or assignment in ``tree`` that configures logging (rule 4)."""
    for call in _calls(tree):
        func = call.func
        if isinstance(func, ast.Attribute) and func.attr in {"addHandler", "removeHandler", "setLevel"}:
            yield call.lineno, f".{func.attr}()"
        elif isinstance(func, ast.Attribute) and func.attr == "disable" and _name(func.value) == "logging":
            yield call.lineno, "logging.disable()"
        elif (  # logger.handlers.clear(), .append(h), ...
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Attribute)
            and func.value.attr == "handlers"
            and _is_a_logger(func.value.value)
        ):
            yield call.lineno, f".handlers.{func.attr}()"
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign | ast.AugAssign | ast.AnnAssign | ast.Delete):
            targets = node.targets if isinstance(node, ast.Assign | ast.Delete) else [node.target]
            for target in targets:
                if isinstance(target, ast.Subscript):  # logger.handlers[:] = []
                    target = target.value
                if not isinstance(target, ast.Attribute):
                    continue
                if target.attr == "propagate" or (target.attr in {"handlers", "disabled"} and _is_a_logger(target.value)):
                    yield node.lineno, f".{target.attr} ="


def test_library_code_never_configures_logging():
    problems = []
    for path in _python_files("reinforcetactics", *APPLICATION_DIRS, "main.py"):
        rel = _rel(path)
        if rel == "reinforcetactics/logsetup.py":
            continue
        tree = _tree(path)
        problems += [f"{rel}:{line}: {what} - only logsetup configures logging" for line, what in _configuring_calls(tree)]
        if rel.startswith("reinforcetactics/") and rel not in ENTRY_POINT_MODULES:  # scripts are entry points
            modules, functions = _logsetup_names(tree)
            for call in _calls(tree):
                name = _logsetup_function(call, modules, functions)
                if name in ENTRY_POINT_API:
                    problems.append(f"{rel}:{call.lineno}: {name}() belongs in an entry point")
    for rel in _candidate_files("*.ipynb"):
        for cell in _notebook_code_cells(rel):
            if cell.tree is not None:
                problems += [
                    f"{rel} cells[{cell.number}] line {line}: {what} - only logsetup configures logging"
                    for line, what in _configuring_calls(cell.tree)
                ]
    assert not problems, (
        "Only reinforcetactics/logsetup.py configures logging, and only entry points set it up. Set levels with a "
        'SPEC instead: configure_logging(args.log_level, default="INFO,<logger>=DEBUG") in an entry point, '
        'logsetup.notebook("INFO,<logger>=DEBUG") in a notebook (docs/logging.md):\n' + "\n".join(problems)
    )


# ----------------------------------------------------------------------------- entry points configure


def _main_guard(tree: ast.Module) -> ast.If | None:
    """The module-level ``if __name__ == "__main__":`` block, or None."""
    for node in tree.body:
        if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
            continue
        test = node.test
        if len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq):
            sides = [test.left, *test.comparators]
            names = {side.id for side in sides if isinstance(side, ast.Name)}
            constants = {side.value for side in sides if isinstance(side, ast.Constant)}
            if names == {"__name__"} and constants == {"__main__"}:
                return node
    return None


def _own_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """``node`` and everything below it, except what nested functions, lambdas and classes hold."""
    yield node
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef):
            yield from _own_nodes(child)


def _own_calls(node: ast.AST) -> Iterator[ast.Call]:
    return (n for n in _own_nodes(node) if isinstance(n, ast.Call))


def _called_names(node: ast.AST) -> set[str]:
    return {call.func.id for call in _own_calls(node) if isinstance(call.func, ast.Name)}


def _imports_the_package(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] == PACKAGE for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == PACKAGE:
            return True
    return False


def _is_configure_statement(stmt: ast.stmt, modules: set[str], functions: dict[str, str]) -> bool:
    """``logsetup.configure_logging(...)`` as a statement of its own (``x = ...`` included)."""
    value = stmt.value if isinstance(stmt, ast.Expr | ast.Assign | ast.AnnAssign) else None
    return isinstance(value, ast.Call) and _logsetup_function(value, modules, functions) == "configure_logging"


def _before_configure(body: list[ast.stmt], modules: set[str], functions: dict[str, str]) -> list[ast.AST] | None:
    """What runs before the first configure_logging statement that ``body`` always reaches, or None.

    That statement is one of ``body``, or (recursively) of the body of a
    ``try`` or ``with`` in it; one inside an if, a loop or a handler does not count.
    """
    before: list[ast.AST] = []
    for stmt in body:
        if _is_configure_statement(stmt, modules, functions):
            return before
        if isinstance(stmt, ast.Try | ast.TryStar | ast.With | ast.AsyncWith):
            inner = _before_configure(stmt.body, modules, functions)
            if inner is not None:
                items = [item.context_expr for item in stmt.items] if isinstance(stmt, ast.With | ast.AsyncWith) else []
                return before + items + inner
        before.append(stmt)
    return None


def _is_exit_call(call: ast.Call) -> bool:
    """``sys.exit()``, ``os._exit()``, ``exit()`` or ``quit()``."""
    func = call.func
    if isinstance(func, ast.Attribute):
        return (_name(func.value), func.attr) in {("sys", "exit"), ("os", "_exit")}
    return _name(func) in {"exit", "quit"}


def _early_work(before: list[ast.AST], local: set[str]) -> list[tuple[int, str]]:
    """(line, what) for each thing in ``before`` that must wait for configure_logging (rule 1).

    ``local`` holds the functions and classes of the entry point's own file.
    """
    found = []
    for node in before:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            local = local | {node.name}  # a nested def runs nothing until called
            continue
        for n in _own_nodes(node):
            if isinstance(n, ast.Return | ast.Raise):
                found.append((n.lineno, "returns" if isinstance(n, ast.Return) else "raises"))
            elif isinstance(n, ast.Call) and _is_exit_call(n):
                found.append((n.lineno, "exits"))
            elif isinstance(n, ast.Call) and _is_log_call(n):
                found.append((n.lineno, "logs"))
            elif isinstance(n, ast.Call) and _name(n.func) in local - ARGUMENT_HELPERS:
                found.append((n.lineno, f"calls {_name(n.func)}() of this file"))
    return found


def _configure_calls(fn: ast.AST, tree: ast.Module) -> list[ast.Call]:
    modules, functions = _logsetup_names(tree)
    return [c for c in _own_calls(fn) if _logsetup_function(c, modules, functions) == "configure_logging"]


def _configure_problem(rel: str, fn: ast.FunctionDef | ast.AsyncFunctionDef, tree: ast.Module) -> str | None:
    """Why ``fn``, which calls configure_logging, does not do so first thing (rule 1), or None."""
    modules, functions = _logsetup_names(tree)
    before = _before_configure(fn.body, modules, functions)
    if before is None:
        line = _configure_calls(fn, tree)[0].lineno
        return (
            f"{rel}:{line}: {fn.name}() calls logsetup.configure_logging only inside an if, a loop or a handler: "
            f"make it a statement of {fn.name}() itself, or of a try or with block at its top"
        )
    local = {n.name for n in tree.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)}
    early = _early_work(before, local)
    if not early:
        return None
    line, what = early[0]
    hint = " (or, if all it does is build or parse arguments, add it to ARGUMENT_HELPERS)" if "of this file" in what else ""
    return (
        f"{rel}:{line}: {fn.name}() {what} before logsetup.configure_logging: configure first, right after parse_args(){hint}"
    )


def _entry_point_problem(rel: str, tree: ast.Module, guard: ast.If) -> str | None:
    """Why the entry point ``rel`` does not configure logging in main() (rule 1), or None.

    "In main()" means in the body of the function of this file that the
    ``__main__`` guard calls, whatever its name; a function nested in it does
    not count. Where ENTRY_POINT_DELEGATES names one, the configure call is in
    that function instead, and the guard's function must call it.
    """
    if rel in ENTRY_POINTS_WITHOUT_THE_PACKAGE:
        if _imports_the_package(tree):
            return (
                f"{rel}: imports the package now: configure logging in main() and drop it from "
                "ENTRY_POINTS_WITHOUT_THE_PACKAGE"
            )
        return None
    called = _called_names(guard)
    if rel in ENTRY_POINT_SHIMS:
        target = ENTRY_POINT_SHIMS[rel]
        imported = {
            a.asname or a.name for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == target for a in n.names
        }
        if not called & imported:
            return f"{rel}: its __main__ guard no longer runs a function of {target}: drop it from ENTRY_POINT_SHIMS"
        return None
    defined = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)}
    entry = [defined[name] for name in sorted(called & set(defined))]
    if not entry:
        return f"{rel}: its __main__ guard calls no function of this file: put the entry point in main() and call that"
    if rel in ENTRY_POINT_DELEGATES:
        delegate = ENTRY_POINT_DELEGATES[rel]
        if delegate not in defined or not any(delegate in _called_names(fn) for fn in entry):
            names = ", ".join(fn.name + "()" for fn in entry)
            return f"{rel}: {names} no longer calls {delegate}(): update ENTRY_POINT_DELEGATES"
        entry = [defined[delegate]]
    configuring = [fn for fn in entry if _configure_calls(fn, tree)]
    if not configuring:
        return f"{rel}: {', '.join(fn.name + '()' for fn in entry)} does not call logsetup.configure_logging"
    problems = [_configure_problem(rel, fn, tree) for fn in configuring]
    return None if None in problems else problems[0]


def test_entry_points_configure_logging_in_main():
    problems, guarded = [], set()
    for path in _python_files(*ENTRY_POINT_DIRS):
        rel, tree = _rel(path), _tree(path)
        guard = _main_guard(tree)
        if guard is None:
            continue
        guarded.add(rel)
        problem = _entry_point_problem(rel, tree, guard)
        if problem:
            problems.append(problem)
    listed = ENTRY_POINTS_WITHOUT_THE_PACKAGE | set(ENTRY_POINT_SHIMS) | set(ENTRY_POINT_DELEGATES)
    problems += [f"{rel}: listed in this test, but it is gone or has no __main__ guard" for rel in sorted(listed - guarded)]
    assert not problems, (
        "Every entry point calls logsetup.configure_logging(args.log_level, default=...) in main(), right after "
        "parse_args() (docs/REVIEW_logging_design_2026-12-18.md, section 4):\n" + "\n".join(problems)
    )


def _guarded_calls(tree: ast.Module, guard: ast.If, callbacks: set[str]) -> set[ast.Call]:
    """The calls on the path ``guard`` runs: in it and in the functions of this file it calls by name, transitively.

    The functions named in ``callbacks`` count as reached too, with what they call.
    """
    defined = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)}
    reached: set[ast.Call] = set()
    seen = callbacks & set(defined)
    todo: list[ast.AST] = [guard, *(defined[name] for name in seen)]
    while todo:
        calls = set(_calls(todo.pop()))  # nested functions and lambdas included
        reached |= calls
        for name in {c.func.id for c in calls if isinstance(c.func, ast.Name)} & set(defined) - seen:
            seen.add(name)
            todo.append(defined[name])
    return reached


def test_application_helpers_never_set_up_logging():
    # The application half of rule 6: under scripts/ & co., only a file that runs
    # as a program sets logging up, and only on the path its __main__ guard runs.
    # A helper module takes what its caller set; so does a function of a guarded
    # file that another file imports (difficulty_report imports bot_ladder).
    problems, listed = [], set()
    for path in _python_files(*APPLICATION_DIRS, "main.py"):
        rel, tree = _rel(path), _tree(path)
        guard = _main_guard(tree)
        callbacks = ENTRY_POINT_CALLBACKS.get(rel, set())
        defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)}
        if guard is not None:
            listed |= {(rel, name) for name in callbacks & defined}
        reached = _guarded_calls(tree, guard, callbacks) if guard is not None else set()
        modules, functions = _logsetup_names(tree)
        for call in _file_calls(path):
            name = _logsetup_function(call, modules, functions)
            if name not in ENTRY_POINT_API or call in reached:
                continue
            if guard is None:
                problems.append(f"{rel}:{call.lineno}: {name}() in a helper module (it has no __main__ guard)")
            else:
                problems.append(
                    f"{rel}:{call.lineno}: {name}() off the path its __main__ guard runs (the guard, and the functions "
                    "of this file it calls by name, directly or through each other); another file may import this one. "
                    "If main() hands the function on as a callback, list it in ENTRY_POINT_CALLBACKS"
                )
    stale = {(rel, name) for rel, names in ENTRY_POINT_CALLBACKS.items() for name in names} - listed
    problems += [
        f"{rel}: {name}() is in ENTRY_POINT_CALLBACKS, but gone or not in a guarded file" for rel, name in sorted(stale)
    ]
    assert not problems, "Only entry points set up logging; move the call into the main() that runs this:\n" + "\n".join(
        problems
    )


# ----------------------------------------------------------------------------- worker processes


def _call_name(call: ast.Call) -> str | None:
    """``f`` for ``f(...)`` and ``x.f(...)``."""
    func = call.func
    return func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None


def _pool_class(call: ast.Call, aliases: dict[str, str]) -> str | None:
    name = _call_name(call)
    return aliases.get(name) if name else None


def _pool_aliases(tree: ast.Module) -> dict[str, str]:
    """Local names of the POOL_CLASSES, ``import ... as`` included."""
    aliases = {name: name for name in POOL_CLASSES}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            aliases.update({a.asname: a.name for a in node.names if a.asname and a.name in POOL_CLASSES})
    return aliases


# How each pool gives its workers logging, for rule 3's messages.
_POOL_FIXES = {
    "SubprocVecEnv": 'SubprocVecEnv(env_fns) with env_fns = logsetup.wrap_worker_fns(env_fns, kind="env") first, '
    "and no change to env_fns in between",
    "Process": 'Process(args=(..., env_fn)) with env_fn from logsetup.wrap_worker_fns(env_fns, kind="eval")',
    "ProcessPoolExecutor": "ProcessPoolExecutor(..., initializer=logsetup.worker_init, initargs=(logsetup.worker_spec(),))",
    "Pool": "Pool(..., initializer=logsetup.worker_init, initargs=(logsetup.worker_spec(),))",
}


def _scope_nodes(scope: ast.AST) -> Iterator[ast.AST]:
    """``scope`` and everything below it, lambdas included, except what nested functions and classes hold."""
    yield scope
    for child in ast.iter_child_nodes(scope):
        if not isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            yield from _scope_nodes(child)


def _stores(node: ast.AST, name: str) -> int:
    """How many times ``node`` binds ``name`` (nested functions, lambdas and classes aside)."""
    return sum(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store) for n in _own_nodes(node))


def _mutates(node: ast.AST, name: str) -> bool:
    """Whether ``node`` changes the list ``name`` in place: ``name.append/extend/insert(...)`` or ``name[i] = ...``."""
    for n in _own_nodes(node):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in {"append", "extend", "insert"}:
            if _name(n.func.value) == name:
                return True
        if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and _name(n.value) == name:
            return True
    return False


def _item_source(target: ast.AST, iterable: ast.expr, name: str) -> ast.expr | None:
    """The iterable whose items ``name`` takes in ``for target in iterable``, through zip() and enumerate(), or None."""
    if _name(target) == name:
        return iterable
    if isinstance(target, ast.Tuple | ast.List) and isinstance(iterable, ast.Call):
        if _name(iterable.func) == "zip":
            pairs = list(zip(target.elts, iterable.args))
        elif _name(iterable.func) == "enumerate" and len(target.elts) == 2 and iterable.args:
            pairs = [(target.elts[1], iterable.args[0])]
        else:
            pairs = []
        for elt, arg in pairs:
            found = _item_source(elt, arg, name)
            if found is not None:
                return found
    return None


class _WorkerFlow:
    """Which expressions in one scope hold worker fns from logsetup.wrap_worker_fns (rule 3).

    A name holds them when the assignment that reaches the site binds it to
    wrapped fns. That assignment is found by walking back from the site
    through the statements before it, then through the blocks around it, so
    an assignment in another branch never counts. A statement before the site
    that may rebind the name another way (an ``if`` that assigns it, tuple
    unpacking, ``fns += ...``) or changes the list in place (``append``,
    ``extend``, ``insert``, ``fns[i] = ...``) stops the walk, and the name
    counts as unwrapped; so does a parameter, a lambda's included. Wrapped
    fns are a ``wrap_worker_fns(...)`` call, ``list()`` or ``tuple()`` of
    them, a walrus that binds them (in the statement, or in the test of an
    ``if`` or ``while`` around the site), or a call to a function of this
    file whose every return is wrapped fns (one level: not through a second
    helper, and never into another file). One wrapped fn is an item of such a
    list: a ``for`` or comprehension target over it, through ``zip`` and
    ``enumerate`` (``for i, (a, fn) in enumerate(zip(xs, fns))``), ``fns[i]``,
    or either of those inside ``CloudpickleWrapper(...)``.
    """

    def __init__(
        self,
        scope: ast.AST,
        modules: set[str],
        functions: dict[str, str],
        helpers: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    ) -> None:
        self.scope, self.modules, self.functions, self.helpers = scope, modules, functions, helpers
        self.parents = {child: node for node in ast.walk(scope) for child in ast.iter_child_nodes(node)}

    @staticmethod
    def _assigned(stmt: ast.stmt, name: str) -> ast.expr | None:
        """The value ``stmt`` always binds to ``name``: ``name = v``, ``name: T = v``, or a walrus at its top."""
        if isinstance(stmt, ast.Assign) and [_name(t) for t in stmt.targets] == [name]:
            return stmt.value
        if isinstance(stmt, ast.AnnAssign) and _name(stmt.target) == name and stmt.value is not None:
            return stmt.value
        top = getattr(stmt, "test" if isinstance(stmt, ast.If | ast.While) else "value", None)
        if isinstance(top, ast.NamedExpr) and top.target.id == name and _stores(stmt, name) == 1:
            return top.value if not _mutates(stmt, name) else None
        return None

    def _binding(self, name: str, at: ast.AST) -> tuple[str, ast.expr, ast.AST] | None:
        """("value", expr, where) for ``name = expr``, ("item", iterable, where) for a loop target, or None."""
        child, parent = at, self.parents.get(at)
        while parent is not None:
            for field in ("body", "orelse", "finalbody", "handlers"):
                block = getattr(parent, field, None)
                if isinstance(block, list) and child in block:
                    for stmt in reversed(block[: block.index(child)]):
                        value = self._assigned(stmt, name)
                        if value is not None:
                            return ("value", value, stmt)
                        if _stores(stmt, name) or _mutates(stmt, name):
                            return None
            test = parent.test if isinstance(parent, ast.If | ast.While) and child is not parent.test else None
            if isinstance(test, ast.NamedExpr) and test.target.id == name:
                return ("value", test.value, parent)
            loops: list[ast.For | ast.AsyncFor | ast.comprehension] = []
            if isinstance(parent, ast.For | ast.AsyncFor) and child in parent.body:
                loops = [parent]
            if isinstance(parent, ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp):
                loops = list(parent.generators)
            for loop in loops:
                if _stores(loop.target, name):
                    iterable = _item_source(loop.target, loop.iter, name)
                    return ("item", iterable, parent) if iterable is not None else None
            if isinstance(parent, ast.Lambda) and name in {a.arg for a in ast.walk(parent.args) if isinstance(a, ast.arg)}:
                return None
            if parent is self.scope:
                return None
            child, parent = parent, self.parents.get(parent)
        return None

    def _returns_wrapped(self, helper: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        """Whether every ``return`` of ``helper``, a function of this file, gives wrapped fns."""
        nodes = list(_own_nodes(helper))
        returns = [n for n in nodes if isinstance(n, ast.Return)]
        if not returns or any(isinstance(n, ast.Yield | ast.YieldFrom) for n in nodes):
            return False
        flow = _WorkerFlow(helper, self.modules, self.functions, helpers={})  # one level only
        return all(flow.wrapped_list(r.value, r) for r in returns)

    def wrapped_list(self, expr: ast.expr | None, at: ast.AST) -> bool:
        if isinstance(expr, ast.NamedExpr):
            return self.wrapped_list(expr.value, at)
        if isinstance(expr, ast.Call):
            if _logsetup_function(expr, self.modules, self.functions) == "wrap_worker_fns":
                return True
            if _name(expr.func) in {"list", "tuple"} and len(expr.args) == 1 and not expr.keywords:
                return self.wrapped_list(expr.args[0], at)
            helper = self.helpers.get(_name(expr.func) or "")
            return helper is not None and self._returns_wrapped(helper)
        if isinstance(expr, ast.Name):
            found = self._binding(expr.id, at)
            return found is not None and found[0] == "value" and self.wrapped_list(found[1], found[2])
        return False

    def wrapped_fn(self, expr: ast.expr, at: ast.AST) -> bool:
        if isinstance(expr, ast.Call) and _call_name(expr) == "CloudpickleWrapper" and len(expr.args) == 1:
            return self.wrapped_fn(expr.args[0], at)
        if isinstance(expr, ast.Subscript):
            return self.wrapped_list(expr.value, at)
        if isinstance(expr, ast.Name):
            found = self._binding(expr.id, at)
            if found is None:
                return False
            kind, value, where = found
            return self.wrapped_list(value, where) if kind == "item" else self.wrapped_fn(value, where)
        return False

    def worker_spec(self, expr: ast.expr | None, at: ast.AST) -> bool:
        if isinstance(expr, ast.NamedExpr):
            return self.worker_spec(expr.value, at)
        if isinstance(expr, ast.Call):
            return _logsetup_function(expr, self.modules, self.functions) == "worker_spec"
        if isinstance(expr, ast.Name):
            found = self._binding(expr.id, at)
            return found is not None and found[0] == "value" and self.worker_spec(found[1], found[2])
        return False

    def _is_worker_init(self, expr: ast.expr | None) -> bool:
        return expr is not None and _logsetup_ref(expr, self.modules, self.functions) == "worker_init"

    def initializer_ok(self, call: ast.Call, kind: str) -> bool:
        """Whether a Pool or ProcessPoolExecutor runs logsetup.worker_init with a worker_spec() from the parent.

        The initializer is worker_init itself (initargs[0] is the spec), a
        functools.partial of it (the spec bound there or in initargs[0]), or a
        function of this file that calls it (the spec anywhere in initargs).
        """
        keywords = {k.arg: k.value for k in call.keywords if k.arg}
        at = INITIALIZER_POSITIONS[kind]
        initializer = keywords.get("initializer", call.args[at] if len(call.args) > at else None)
        initargs = keywords.get("initargs", call.args[at + 1] if len(call.args) > at + 1 else None)
        specs = initargs.elts if isinstance(initargs, ast.Tuple | ast.List) else []
        if self._is_worker_init(initializer):
            return bool(specs) and self.worker_spec(specs[0], call)
        if isinstance(initializer, ast.Call) and _call_name(initializer) == "partial" and initializer.args:
            if self._is_worker_init(initializer.args[0]):
                bound = initializer.args[1:2] or [k.value for k in initializer.keywords if k.arg == "spec"] or specs[:1]
                return bool(bound) and self.worker_spec(bound[0], call)
            return False
        helper = self.helpers.get(_name(initializer) or "") if initializer is not None else None
        if helper is not None and any(self._is_worker_init(c.func) for c in _own_calls(helper)):
            return any(self.worker_spec(spec, call) for spec in specs)
        return False

    def problem(self, call: ast.Call, kind: str) -> str | None:
        keywords = {k.arg: k.value for k in call.keywords if k.arg}
        if kind == "SubprocVecEnv":
            ok = self.wrapped_list(call.args[0] if call.args else keywords.get("env_fns"), call)
        elif kind == "Process":
            args = keywords.get("args")
            ok = any(self.wrapped_fn(item, call) for item in (args.elts if isinstance(args, ast.Tuple | ast.List) else []))
        else:
            ok = self.initializer_ok(call, kind)
        return None if ok else _POOL_FIXES[kind]


def _pool_values(tree: ast.Module, aliases: dict[str, str]) -> Iterator[tuple[ast.expr, str]]:
    """(node, class) for each use of a POOL_VALUES class other than a call to it (rule 3).

    An argument (``make_vec_env(vec_env_cls=SubprocVecEnv)``), an assignment
    or a ``functools.partial(...)`` hides the call, so its workers cannot be
    checked. An annotation, an isinstance() or issubclass() check, a
    comparison or a cast() only names the class, so it does not count.
    """
    found: list[tuple[ast.expr, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name | ast.Attribute) and isinstance(node.ctx, ast.Load):
            kind = aliases.get(node.id if isinstance(node, ast.Name) else node.attr)
            if kind is not None and kind in POOL_VALUES:
                found.append((node, kind))
    if not found:
        return
    naming: set[ast.AST] = set()
    for node in ast.walk(tree):
        names: list[ast.AST | None] = []
        if isinstance(node, ast.Call):
            names = [node.func]
            if _name(node.func) in {"isinstance", "issubclass"} and len(node.args) == 2:
                names.append(node.args[1])
            elif _call_name(node) == "cast" and node.args:
                names.append(node.args[0])
        elif isinstance(node, ast.arg | ast.AnnAssign):
            names = [node.annotation]
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            names = [node.returns]
        elif isinstance(node, ast.Compare):
            names = [node.left, *node.comparators]
        naming.update(n for expr in names if expr is not None for n in ast.walk(expr))
    for node, kind in found:
        if node not in naming:
            yield node, kind


def test_worker_processes_set_up_logging():
    problems, found = [], collections.defaultdict(set)
    for path in _python_files("reinforcetactics", *APPLICATION_DIRS):
        rel, tree = _rel(path), _tree(path)
        aliases = _pool_aliases(tree)
        modules, functions = _logsetup_names(tree)
        helpers = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)}
        scopes = [tree, *(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef))]
        for scope in scopes:
            flow = None
            for call in (n for n in _scope_nodes(scope) if isinstance(n, ast.Call)):
                kind = _pool_class(call, aliases)
                if kind is None or (kind == "Process" and PROCESS_SITES.get(rel) != "Process"):
                    continue  # only the eval pool's Process: other Process calls start no env workers
                found[rel].add(kind)
                flow = flow or _WorkerFlow(scope, modules, functions, helpers)
                problem = flow.problem(call, kind)
                if problem:
                    problems.append(f"{rel}:{call.lineno}: use {problem}")
        for node, kind in _pool_values(tree, aliases):
            found[rel].add(kind)
            problems.append(
                f"{rel}:{node.lineno}: {kind} used as a value (passed, assigned or put in a partial), so its workers "
                f"cannot be checked: call it where the pool starts, as {_POOL_FIXES[kind]}"
            )
    missing = [f"{rel}: no {kind}(...) call" for rel, kind in sorted(PROCESS_SITES.items()) if kind not in found[rel]]
    assert not missing, "PROCESS_SITES names a site this test no longer finds; update it:\n" + "\n".join(missing)
    assert not problems, (
        "Worker processes take the parent's logging setup (docs/REVIEW_logging_design_2026-12-18.md, "
        "section 3.5):\n" + "\n".join(problems)
    )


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
        # A function (on_term) or a bound method (self._handle_signal), found by its name among the file's functions.
        if isinstance(handler, ast.Name):
            name = handler.id
        elif isinstance(handler, ast.Attribute):
            name = handler.attr
        else:
            continue
        for definition in functions.get(name, []):
            if any(_is_print(c) or _is_log_call(c) for c in _calls(definition)):
                found.add(name)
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


def test_the_signal_handler_check_sees_bound_methods(tmp_path):
    """The trainers' handler is RunContext._handle_signal, registered as ``self._handle_signal``: an attribute, not a name."""
    source = tmp_path / "handlers.py"
    source.write_text(
        "import logging, signal\n"
        "logger = logging.getLogger(__name__)\n"
        "def on_term(signum, frame):\n"
        "    logger.warning('received %s', signum)\n"
        "class Context:\n"
        "    def _handle_signal(self, signum, frame):\n"
        "        print('stopping')\n"
        "    def _quiet(self, signum, frame):\n"
        "        self.stop = True\n"
        "    def install(self):\n"
        "        signal.signal(signal.SIGTERM, on_term)\n"
        "        signal.signal(signal.SIGINT, self._handle_signal)\n"
        "        signal.signal(signal.SIGHUP, self._quiet)\n"
        "        signal.signal(signal.SIGUSR1, signal.SIG_DFL)\n",
        encoding="utf-8",
    )
    assert _signal_handlers_that_log(source) == {"on_term", "_handle_signal"}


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
    """The module, or each notebook code cell that parses (IPython syntax set aside)."""
    if not rel.endswith(".ipynb"):
        yield ast.parse((ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        return
    yield from (cell.tree for cell in _notebook_code_cells(rel) if cell.tree is not None)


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


# ----------------------------------------------------------------------------- notebook cells


class _Cell(NamedTuple):
    """One code cell of a notebook."""

    number: int  # its index in the notebook's cells, markdown cells included
    source: str
    magic: str | None  # the cell magic's name ("bash" for %%bash), or None
    tree: ast.Module | None  # None for a non-Python cell or a cell that does not parse
    error: str | None  # why a Python cell does not parse, or None


# A line IPython runs itself: a %magic, a !shell command (not a `!=` continuation) or a ?help request.
_MAGIC_LINE = re.compile(r"\s*(?:%{1,2}[A-Za-z_]|!(?!=)|\?)")
# `files = !ls` and `out = %sx ls`: a value from IPython (its own pattern for the targets).
_MAGIC_VALUE = re.compile(r"(\s*[\w.]+(?:\s*,\s*[\w.]+)*\s*=)\s*[!%]")
# `obj?` and `obj??`: IPython's help.
_HELP_SUFFIX = re.compile(r"(\s*[\w.]+)\?\??\s*")
# Cell magics whose body is Python. Any other cell magic (%%bash, %%writefile, %%html, ...) makes a non-Python cell.
PYTHON_CELL_MAGICS = {"capture", "time", "timeit", "prun"}


def _python_lines(lines: list[str]) -> list[str]:
    """``lines`` with their IPython syntax set aside, one line out per line in, so line numbers hold.

    A magic or shell line becomes ``pass`` at its indent (an if-body of only
    ``!cmd`` still parses) and its backslash continuations become blank;
    ``x = !cmd`` becomes ``x = None``; ``obj?`` becomes ``obj``.
    """
    out, continued = [], False
    for line in lines:
        value, magic = _MAGIC_VALUE.match(line), _MAGIC_LINE.match(line)
        if continued:
            out.append("")
        elif value:
            out.append(value.group(1) + " None")
        elif magic:
            out.append(line[: len(line) - len(line.lstrip())] + "pass")
        else:
            help_request = _HELP_SUFFIX.fullmatch(line)
            out.append(help_request.group(1) if help_request else line)
        continued = bool(continued or value or magic) and line.endswith("\\")
    return out


@functools.cache
def _notebook_code_cells(rel: str) -> tuple[_Cell, ...]:
    """The code cells of a notebook, each parsed as Python once its IPython syntax is set aside (:func:`_python_lines`).

    The source keeps that syntax, and the AST's line numbers match it.
    """
    cells = []
    for index, cell in enumerate(json.loads((ROOT / rel).read_text(encoding="utf-8")).get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        lines = source.splitlines()
        start = next((i for i, line in enumerate(lines) if line.strip()), 0)
        found = re.match(r"%%(\w+)", lines[start]) if lines else None
        magic = found.group(1) if found else None
        tree, error = None, None
        if magic is None or magic in PYTHON_CELL_MAGICS:
            if magic is not None:
                lines = [*lines[:start], "", *lines[start + 1 :]]  # the cell magic's own line
            try:
                tree = ast.parse("\n".join(_python_lines(lines)))
            except SyntaxError as exc:
                error = f"line {exc.lineno}: {exc.msg}"
        cells.append(_Cell(index, source, magic, tree, error))
    return tuple(cells)


def test_notebook_code_cells_parse():
    # Rules 4, 5 and 8 read notebook cells as Python, so a cell that does not
    # parse would hide whatever it does from all of them.
    broken = [
        f"{rel} cells[{cell.number}] {cell.error}"
        for rel in _candidate_files("*.ipynb")
        for cell in _notebook_code_cells(rel)
        if cell.error
    ]
    assert not broken, (
        "These notebook code cells do not parse as Python, even with their IPython syntax (%magic, !shell, "
        "x = !cmd, obj?) set aside, so the logging rules cannot read them. Fix the cell, or start a cell that is not "
        "Python with its cell magic (%%bash):\n" + "\n".join(broken)
    )


# ----------------------------------------------------------------------------- notebooks

# A clone or an install: pip, pip3, python -m pip or uv pip, with any flags before install.
_SETUP_COMMAND = re.compile(r"\bgit\s+clone\b|\bpip3?(?:\s+-\S+)*\s+install\b")
# %env WANDB_API_KEY=... (and %set_env).
_KEY_MAGIC = re.compile(r"\s*%(?:set_)?env\s.*_API_KEY")
_SHELL_CALLS = {"system", "run", "call", "check_call", "check_output", "Popen", "getoutput", "getstatusoutput"}
# Cell magics whose every line is a shell command.
SHELL_CELL_MAGICS = {"bash", "sh", "script", "sx", "system"}


def _static_text(expr: ast.expr) -> str | None:
    """The text of a string, an f-string (fields as ``?``), a ``+`` of those, or a list or tuple of them; else None."""
    if isinstance(expr, ast.Constant):
        return expr.value if isinstance(expr.value, str) else None
    if isinstance(expr, ast.JoinedStr):
        return "".join(str(v.value) if isinstance(v, ast.Constant) else "?" for v in expr.values)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return f"{_static_text(expr.left) or '?'}{_static_text(expr.right) or '?'}"
    if isinstance(expr, ast.List | ast.Tuple):
        return " ".join(_static_text(e) or "?" for e in expr.elts)
    return None


def _may_be_api_key(key: ast.expr | None) -> bool:
    """Whether an os.environ key may be an ``*_API_KEY``: a constant that ends so, or anything but a constant."""
    if isinstance(key, ast.Constant):
        return isinstance(key.value, str) and key.value.endswith("_API_KEY")
    return True


def _is_environ(expr: ast.expr) -> bool:
    return (isinstance(expr, ast.Attribute) and expr.attr == "environ") or _name(expr) == "environ"


def _loads_api_key(node: ast.AST) -> bool:
    """Whether ``node`` may put an ``*_API_KEY`` into os.environ: a store, setdefault(), update() or load_dotenv()."""
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) and _is_environ(node.value):
        return _may_be_api_key(node.slice)
    if not isinstance(node, ast.Call):
        return False
    if _call_name(node) == "load_dotenv":
        return True
    func = node.func
    if not (isinstance(func, ast.Attribute) and _is_environ(func.value)):
        return False
    if func.attr == "setdefault":
        return _may_be_api_key(node.args[0] if node.args else None)
    if func.attr == "update":  # a dict's keys and keyword names; anything else (or **mapping) may hold one
        keys = [key for arg in node.args for key in (arg.keys if isinstance(arg, ast.Dict) else [None])]
        keys += [None if k.arg is None else ast.Constant(k.arg) for k in node.keywords]
        return any(_may_be_api_key(key) for key in keys)
    return False


def _setup_lines(cell: _Cell) -> tuple[list[int], list[int]]:
    """The lines of ``cell`` that clone or install, and those that load API keys (rule 5).

    A clone or install is a shell line (``!``, ``%``, ``x = !...``, or any line
    of a %%bash or %%sh cell) or a command passed to ``os.system`` or
    ``subprocess``: a string, an f-string or a list of words
    (``[sys.executable, "-m", "pip", "install", ...]``). Keys count when they
    may go into ``os.environ`` (:func:`_loads_api_key`) or come from
    ``load_dotenv()`` or a ``%env ..._API_KEY`` line.
    """
    installs, keys = [], []
    for number, line in enumerate(cell.source.splitlines(), 1):
        shell = cell.magic in SHELL_CELL_MAGICS or _MAGIC_LINE.match(line) or _MAGIC_VALUE.match(line)
        if shell and _SETUP_COMMAND.search(line):
            installs.append(number)
        if _KEY_MAGIC.match(line):
            keys.append(number)
    nodes = ast.walk(cell.tree) if cell.tree is not None else ()
    for node in (n for n in nodes if isinstance(n, ast.expr)):  # commands and stores are expressions
        if isinstance(node, ast.List | ast.Tuple):
            commands: list[ast.expr] = [node]
        elif isinstance(node, ast.Call) and _call_name(node) in _SHELL_CALLS:
            commands = [*node.args, *(k.value for k in node.keywords if k.arg == "args")]
        else:
            commands = []
        if any(_SETUP_COMMAND.search(_static_text(command) or "") for command in commands):
            installs.append(node.lineno)
        if _loads_api_key(node):
            keys.append(node.lineno)
    return installs, keys


def test_notebooks_call_logsetup_notebook_after_their_setup():
    """Rule 5: ``logsetup.notebook(...)`` once, after the notebook's setup (:func:`_setup_lines`).

    On a fresh Colab or Kaggle runtime the package cannot be imported before
    the clone and install, so those count when they come before the first
    cell that imports the package; a later ``!pip install`` of an extra does
    not. logsetup registers for redaction only the ``*_API_KEY`` values
    already loaded when it is set up, so a cell that loads keys counts
    wherever it is. The call goes in the first code cell after the last setup
    cell that counts, or in that cell after its last setup line; with none,
    in the first cell that imports the package. Cells are numbered as in the
    notebook's JSON, markdown cells included.
    """
    notebooks = _candidate_files("*.ipynb")
    problems, importing = [], set()
    for rel in notebooks:
        cells = _notebook_code_cells(rel)
        first = next((i for i, cell in enumerate(cells) if cell.tree and _imports_the_package(cell.tree)), None)
        if first is None:
            continue
        importing.add(rel)
        modules, functions = set(), {}
        for cell in cells:
            if cell.tree is not None:
                names = _logsetup_names(cell.tree)
                modules |= names[0]
                functions.update(names[1])
        calling = [
            (i, call.lineno)
            for i, cell in enumerate(cells)
            if cell.tree is not None
            for call in _calls(cell.tree)
            if _logsetup_function(call, modules, functions) == "notebook"
        ]
        setup = []  # (position in cells, last setup line, what it does) of each setup cell that counts
        for i, cell in enumerate(cells):
            installs, keys = _setup_lines(cell)
            if keys or (installs and i <= first):
                what = "it loads API keys" if keys else "it clones or installs before the package is imported"
                setup.append((i, max(installs + keys), what))
        where = ", ".join(f"cells[{cells[i].number}]" for i, _ in calling) or "no cell"
        if not setup:
            if [i for i, _ in calling] != [first]:
                problems.append(
                    f"{rel}: logsetup.notebook() in {where}; call it once, in cells[{cells[first].number}] "
                    "(the first cell to import the package)"
                )
            continue
        last, line, what = setup[-1]
        if len(calling) == 1 and (calling[0][0] == last + 1 or (calling[0][0] == last and calling[0][1] > line)):
            continue
        after = f"after line {line} of setup cells[{cells[last].number}] ({what})"
        if last + 1 < len(cells):
            problems.append(
                f"{rel}: logsetup.notebook() in {where}; call it once, in cells[{cells[last + 1].number}] (the first "
                f"code cell after the last setup cell) or {after}"
            )
        else:
            problems.append(f"{rel}: logsetup.notebook() in {where}; call it once, {after}")
    assert importing, notebooks
    problems += [
        f"{rel}: imports the package now: call logsetup.notebook() and drop it from NOTEBOOKS_WITHOUT_THE_PACKAGE"
        for rel in sorted(NOTEBOOKS_WITHOUT_THE_PACKAGE & importing)
    ]
    problems += [
        f"{rel}: in NOTEBOOKS_WITHOUT_THE_PACKAGE, but gone" for rel in sorted(NOTEBOOKS_WITHOUT_THE_PACKAGE - set(notebooks))
    ]
    assert not problems, "Set up logging in a notebook with logsetup.notebook() (design section 3.9):\n" + "\n".join(problems)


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
