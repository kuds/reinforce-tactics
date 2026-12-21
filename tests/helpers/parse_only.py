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

A parse stops before a script reads its config, so a command line that
parses is then checked the way ``--check-only`` would see it, without
building anything (:func:`check_config`): its ``--config`` file must
exist, and its ``--set`` items must apply to that config and be fields the
script takes there.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import io
import json
import re
import runpy
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

# A stand-in for a value in documentation: <run dir>, $SEEDS, ${RUN}, {ckpt}, N, DIR.
PLACEHOLDER = re.compile(r"^(<[^>]*>|\$\{?\w+\}?|\{[^{}]*\}|[A-Z]+)$")
# One inside a value: runs/<run>/x.zip, $RUN/x, {ckpt}.zip.
_PLACEHOLDER_PART = re.compile(r"<[^>]*>|\$\{?\w+|\{\w+\}")
_TYPE_ERROR = re.compile(r"invalid (?:int|float|\w+) value: '([^']*)'")
_CHOICE_ERROR = re.compile(r"invalid choice: '([^']*)' \(choose from '?([^',)]+)")
_REQUIRED = "the following arguments are required"
# The config a script's --set items apply to when the command gives no --config.
_DEFAULT_CONFIG = {"scripts/train/train_bootstrap.py": "configs/ppo/bootstrap.yaml"}


class _Parsed(BaseException):
    """The script's parser accepted the command line (BaseException: no ``except Exception`` in a script swallows it)."""

    def __init__(self, parser: argparse.ArgumentParser, namespace: argparse.Namespace) -> None:
        super().__init__()
        self.parser, self.namespace = parser, namespace


_real_parse_args = argparse.ArgumentParser.parse_args


def _parse_then_stop(self: argparse.ArgumentParser, args=None, namespace=None):  # type: ignore[no-untyped-def]
    parsed = _real_parse_args(self, args, namespace)  # SystemExit(2) with the usage error on stderr if it does not parse
    raise _Parsed(self, parsed)


def calls_parse_args(script: str | Path) -> bool:
    """Whether the script's source parses a command line (so that running it here stops at the parse)."""
    try:
        source = Path(script).read_text(encoding="utf-8")
    except OSError:
        return False
    return "argparse" in source and "parse_args(" in source


def _attempt(script: str, argv: list[str]) -> tuple[str | None, _Parsed | None]:
    """``(None, the parse)`` if ``argv`` parses (None for --help), else ``(the usage error or what else stopped it, None)``."""
    captured = io.StringIO()
    saved_argv, saved_path = sys.argv, list(sys.path)
    sys.argv = [script, *argv]
    sys.path.insert(0, str(Path(script).resolve().parent))  # as `python script.py` does (sibling imports)
    try:
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            runpy.run_path(script, run_name="__main__")
    except _Parsed as parsed:
        return None, parsed
    except SystemExit as exc:
        if exc.code in (0, None):  # --help / --version: printed and done
            return None, None
        lines = [line.strip() for line in captured.getvalue().splitlines() if line.strip()]
        return (lines[-1] if lines else f"exit {exc.code}"), None
    except Exception as exc:  # noqa: BLE001 - reported, not raised: one bad command must not hide the others
        return f"{type(exc).__name__} before the arguments were parsed: {exc}", None
    finally:
        sys.argv, sys.path[:] = saved_argv, saved_path
    return "the script ran to its end without parsing its arguments", None


def is_placeholder(value: str) -> bool:
    """Whether a documented value is, or holds, one the reader fills in (``<run dir>``, ``runs/<run>/x.zip``, ``...``)."""
    return bool(PLACEHOLDER.match(value) or _PLACEHOLDER_PART.search(value)) or "..." in value


def _dest(parser: argparse.ArgumentParser, flag: str) -> str | None:
    """The ``dest`` of the parser's option ``flag``, in a subcommand's parser too (None: it has no such option)."""
    for action in parser._actions:
        if flag in action.option_strings:
            return action.dest
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                dest = _dest(sub, flag)
                if dest is not None:
                    return dest
    return None


def check_config(script: str, parser: argparse.ArgumentParser, args: argparse.Namespace) -> str | None:
    """None if what a parsed command names exists and validates, else what is wrong.

    The ``--config`` file must exist, and the ``--set`` items must apply to
    it (or to the script's default config) through the override validator
    ``--check-only`` uses, ``apply_overrides``: an unknown key or a value
    that does not validate is an error. A script whose ``--set`` takes only
    the fields it reads (train_alphazero.py) says which through its
    ``set_key_problem(key)``, and a key it refuses is an error too.
    Placeholders are not checked: a
    ``--config <yours>``, a ``--set`` item holding one in its key
    (``KEY=VALUE``), and the value of one holding it in its value
    (``ppo.learning_rate=<lr>``), whose key is still judged by
    ``set_key_problem``: the script refuses a key it does not read whatever
    the value.
    """
    config_dest, set_dest = _dest(parser, "--config"), _dest(parser, "--set")
    config = getattr(args, config_dest, None) if config_dest else None
    config = None if config is None or is_placeholder(str(config)) else str(config)
    if config is not None and not Path(config).is_file():
        return f"--config {config}: no such file"
    items = list(getattr(args, set_dest, None) or []) if set_dest else []
    keyed = [item for item in items if not is_placeholder(item.partition("=")[0])]
    items = [item for item in keyed if not is_placeholder(item.partition("=")[2])]
    if not keyed:
        return None
    if items:
        from reinforcetactics.rl.cli_config import parse_set_items
        from reinforcetactics.rl.config import apply_overrides

        try:
            apply_overrides(_load_config(config or _DEFAULT_CONFIG.get(script)), parse_set_items(items))
        except Exception as exc:  # noqa: BLE001 - reported, as the script would report it
            # A KeyError is a key the config does not have; str() of one is its message in quotes.
            message = str(exc.args[0] if isinstance(exc, KeyError) and exc.args else exc)
            return message if message.startswith("--set") else f"--set: {message}"
    set_key_problem = _set_key_check(script)
    if set_key_problem is not None:
        for item in keyed:
            problem = set_key_problem(item.partition("=")[0].strip())
            if problem is not None:
                return problem
    return None


@functools.cache
def _set_key_check(script: str) -> Callable[[str], str | None] | None:
    """The script's own ``set_key_problem``, or None for a script whose ``--set`` takes any config field.

    Only a script that defines one is executed for it, as a module (its
    ``if __name__ == "__main__"`` block does not run).
    """
    try:
        source = Path(script).read_text(encoding="utf-8")
    except OSError:
        return None
    if "\ndef set_key_problem(" not in source:
        return None
    return runpy.run_path(script, run_name="parse_only_set_keys")["set_key_problem"]


@functools.cache
def _load_config(path: str | None) -> Any:
    """The config at ``path`` (None: the dataclass defaults); ``apply_overrides`` works on a copy."""
    from reinforcetactics.rl.config import TrainingConfig, load_config

    return TrainingConfig() if path is None else load_config(path)


def check(script: str, argv: list[str], elided: bool = False) -> str | None:
    """None if the script's parser accepts ``argv``, else why not.

    A placeholder given where a number is expected (``--seed S``) is
    replaced by ``1``, one given where the parser has ``choices``
    (``--device $DEVICE``) by the first choice, and the line is tried again.
    With ``elided`` (the documentation wrote ``...`` for the rest of the
    command) a missing required argument is not an error. A command line
    that parses is then checked by :func:`check_config`.
    """
    if not Path(script).is_file():
        return "no such script"
    if not calls_parse_args(script):
        return "the script takes no arguments (it never calls parse_args)" if argv else None
    argv = list(argv)
    for _ in range(len(argv) + 1):
        problem, parsed = _attempt(script, argv)
        if problem is None:
            return None if parsed is None else check_config(script, parsed.parser, parsed.namespace)
        if elided and _REQUIRED in problem:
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
