"""Check command lines against the scripts' own argparse parsers, without running the scripts.

Run as a program by tests/test_documented_commands.py::

    python tests/helpers/parse_only.py < commands.json > verdicts.json

stdin: a JSON list of ``{"script": path, "argv": [...], "elided": bool}``;
stdout: a JSON list with, per command, null (it parses) or what is wrong.

Each script is executed as ``__main__`` with ``sys.argv`` set, but with
``argparse.ArgumentParser.parse_args`` replaced by a version that parses for
real and then stops the script: the parser is the script's own (subcommands,
``choices``, types, required and mutually exclusive options and all, and the
two-pass parsers that read ``--config`` for their defaults), and nothing
after the parse runs. A separate process, because a script may install
signal handlers or change the environment before it parses.

A script that never calls ``parse_args`` would run to its end here, so the
caller only sends scripts whose source calls it (and this program refuses
the others again, by the same test).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import runpy
import sys
from pathlib import Path

# A stand-in for a value in documentation: <run dir>, $SEEDS, ${RUN}, {ckpt}, N, DIR.
PLACEHOLDER = re.compile(r"^(<[^>]*>|\$\{?\w+\}?|\{[^{}]*\}|[A-Z]+)$")
_TYPE_ERROR = re.compile(r"invalid (?:int|float|\w+) value: '([^']*)'")
_CHOICE_ERROR = re.compile(r"invalid choice: '([^']*)' \(choose from '?([^',)]+)")
_REQUIRED = "the following arguments are required"


class _Parsed(BaseException):
    """The script's parser accepted the command line (BaseException: no ``except Exception`` in a script swallows it)."""


_real_parse_args = argparse.ArgumentParser.parse_args


def _parse_then_stop(self: argparse.ArgumentParser, args=None, namespace=None):  # type: ignore[no-untyped-def]
    _real_parse_args(self, args, namespace)  # SystemExit(2) with the usage error on stderr if it does not parse
    raise _Parsed


def calls_parse_args(script: str | Path) -> bool:
    """Whether the script's source parses a command line (so that running it here stops at the parse)."""
    try:
        source = Path(script).read_text(encoding="utf-8")
    except OSError:
        return False
    return "argparse" in source and "parse_args(" in source


def _attempt(script: str, argv: list[str]) -> str | None:
    """None if ``argv`` parses, else the usage error (or what else stopped the script)."""
    captured = io.StringIO()
    saved_argv, saved_path = sys.argv, list(sys.path)
    sys.argv = [script, *argv]
    sys.path.insert(0, str(Path(script).resolve().parent))  # as `python script.py` does (sibling imports)
    try:
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            runpy.run_path(script, run_name="__main__")
    except _Parsed:
        return None
    except SystemExit as exc:
        if exc.code in (0, None):  # --help / --version: printed and done
            return None
        lines = [line.strip() for line in captured.getvalue().splitlines() if line.strip()]
        return lines[-1] if lines else f"exit {exc.code}"
    except Exception as exc:  # noqa: BLE001 - reported, not raised: one bad command must not hide the others
        return f"{type(exc).__name__} before the arguments were parsed: {exc}"
    finally:
        sys.argv, sys.path[:] = saved_argv, saved_path
    return "the script ran to its end without parsing its arguments"


def check(script: str, argv: list[str], elided: bool = False) -> str | None:
    """None if the script's parser accepts ``argv``, else why not.

    A placeholder given where a number is expected (``--seed S``) is
    replaced by ``1``, one given where the parser has ``choices``
    (``--device $DEVICE``) by the first choice, and the line is tried again.
    With ``elided`` (the documentation wrote ``...`` for the rest of the
    command) a missing required argument is not an error.
    """
    if not Path(script).is_file():
        return "no such script"
    if not calls_parse_args(script):
        return "the script takes no arguments (it never calls parse_args)" if argv else None
    argv = list(argv)
    for _ in range(len(argv) + 1):
        problem = _attempt(script, argv)
        if problem is None or (elided and _REQUIRED in problem):
            return None
        wrong_type, wrong_choice = _TYPE_ERROR.search(problem), _CHOICE_ERROR.search(problem)
        match = wrong_type or wrong_choice
        if match is None or not PLACEHOLDER.match(match.group(1)) or match.group(1) not in argv:
            return problem
        argv[argv.index(match.group(1))] = "1" if wrong_type else match.group(2)
    return problem


def main() -> int:
    argparse.ArgumentParser.parse_args = _parse_then_stop  # type: ignore[method-assign]
    commands = json.load(sys.stdin)
    verdicts = [check(c["script"], c["argv"], bool(c.get("elided"))) for c in commands]
    json.dump(verdicts, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
