"""From a trainer's command line to its validated ``TrainingConfig``: the one path every trainer script takes.

Each trainer script used to write this block itself (pre-parse ``--config``,
load it, seed the argparse defaults, parse, report the config fields it does
not read, write the flags back and validate), and each stated its defaults
twice: once in ``add_argument(default=...)`` and once in the config
dataclasses. The two disagreed, so passing ``--config`` with a file that
left a field out, even an empty file, changed that setting.

:func:`resolve_cli_config` is that block, with one source of defaults:

1. the config dataclasses, with the trainer's own deliberate deviations
   (``base_defaults``) laid over them;
2. the ``--config`` file, over that;
3. the flags given on the command line, over that.

A mapped flag declares no default of its own (:func:`check_cli_mapping`
enforces it), so ``parse_args([])`` and ``parse_args(["--config", empty])``
resolve to the same settings.

The config fields a run does not read are still judged on the file alone
(what its author wrote), not on the merged config: a trainer's own base
default is not something the file "sets".

Every configuration or argument problem it finds ends the command as
:func:`usage_error` does: ``<script>: error: <message>`` on stderr, exit code
2 (:data:`EXIT_USAGE`), no traceback; argparse still reports a malformed
command line with its usage text first.
"""

from __future__ import annotations

import argparse
import copy
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NoReturn

from reinforcetactics.rl.config import (
    IgnoredConfigFieldError,
    TrainingConfig,
    apply_overrides,
    check_ignored_config_fields,
    config_field_values,
    config_from_dict,
    config_to_argparse_defaults,
    effective_config,
    read_config_tree,
)

# The exit code of a usage error, argparse's own (train_bootstrap.py's EXIT_USAGE).
EXIT_USAGE = 2

_UNSET: Any = object()
# Actions that read the value already in the namespace, so cannot start from the probe's marker.
_ACCUMULATING_ACTIONS = (argparse._AppendAction, argparse._AppendConstAction, argparse._CountAction)


@dataclass(frozen=True)
class ResolvedCli:
    """What :func:`resolve_cli_config` resolved.

    Attributes:
        args: The parsed arguments; every mapped one holds the validated
            config's value (coerced as the config coerces it).
        config: The config the run uses: base defaults, the file and the
            flags, validated.
        config_path: ``--config``, or None.
        raw: The file's raw tree with ``extends`` resolved (None without one).
        ignored: The fields the file sets that this run does not read
            (reported as a warning; an error with ``--strict``).
        explicit: The argparse ``dest`` of every option given on the command line.
        arg_to_config: The entry point's mapping, for :meth:`given`.
    """

    args: argparse.Namespace
    config: TrainingConfig
    config_path: str | None
    raw: Mapping[str, Any] | None
    ignored: tuple[str, ...]
    explicit: frozenset[str]
    arg_to_config: Mapping[str, str]

    def given(self, dest: str) -> bool:
        """Whether the user chose ``dest``'s value: on the command line, or in the ``--config`` file."""
        if dest in self.explicit:
            return True
        path = self.arg_to_config.get(dest)
        return path is not None and self.raw is not None and file_sets(self.raw, path)


def usage_error(parser: argparse.ArgumentParser, message: str) -> NoReturn:
    """End the command with a usage error: ``<prog>: error: <message>`` on stderr, exit code 2, no traceback.

    ``parser.error`` without the usage text in front of it: for a trainer
    that is dozens of lines about flags the error is not about. The
    trainers end this way on a configuration error and on their own checks
    of the command line, as ``train_bootstrap.py`` does.
    """
    parser.exit(EXIT_USAGE, f"{parser.prog}: error: {message}\n")


def config_error_message(path: str | os.PathLike[str], exc: BaseException, *, label: str | None = None) -> str:
    """The message of a usage error for the config at ``path``, which ``exc`` says does not load or validate.

    It names the file (as ``label`` when given, ``--bc-scenarios <path>``
    say, unless the message names it already), and a YAML parser's message,
    which spreads the place it stopped over several lines, is put on one.
    """
    from yaml import YAMLError

    # A KeyError is a key the config does not have; str() of one is its message in quotes.
    message = str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)
    if isinstance(exc, YAMLError):
        message = " ".join(message.split())
    return message if str(path) in message else f"{label or path}: {message}"


def check_run_inputs(
    parser: argparse.ArgumentParser,
    *,
    map_file: str | None = None,
    device: str | None = None,
    map_label: str = "env.map_file",
) -> None:
    """End with a usage error on a ``map_file`` that does not exist or a ``device`` torch cannot parse.

    A run opens both only after it has created its directory, so each used
    to end in a traceback (exit 1) and leave a run recorded as failed.
    ``train_bootstrap.py`` refuses the same two before anything is written.
    Call it once the run's settings are final. ``map_label`` names where
    the map came from in the message.
    """
    if map_file:
        from reinforcetactics.core.setup import resolve_map_path

        try:
            resolve_map_path(map_file)
        except FileNotFoundError as exc:
            usage_error(parser, f"{map_label}: {exc}")
    from reinforcetactics.rl.runtime import check_device

    try:
        check_device(device)
    except ValueError as exc:
        usage_error(parser, str(exc))


def add_config_arguments(parser: argparse.ArgumentParser) -> None:
    """Add ``--config`` and ``--strict``, which :func:`resolve_cli_config` reads."""
    parser.add_argument("--config", type=str, default=None, help="Path to YAML/JSON training config")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Make config fields this script does not read an error (default: a warning)",
    )


def parse_set_items(items: Iterable[str] | None) -> dict[str, Any]:
    """``--set KEY=VALUE`` items as overrides for :func:`reinforcetactics.rl.config.apply_overrides`.

    A value is parsed as a YAML scalar or list. A YAML null (``null``, ``~``
    or an empty value) becomes the ``"null"`` marker ``apply_overrides``
    unsets a field on; a plain None would be skipped there.

    Raises:
        ValueError: An item without ``=``, or a value that is not YAML
            (``--set: a value is not YAML (...)``, the parser's message on
            one line), each a usage error in every script that takes ``--set``.
    """
    import yaml

    overrides: dict[str, Any] = {}
    for item in items or ():
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--set expects KEY=VALUE, got: {item!r}")
        try:
            value = yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            raise ValueError(f"--set: a value is not YAML ({' '.join(str(exc).split())})") from None
        overrides[key.strip()] = "null" if value is None else value
    return overrides


def file_sets(raw: Mapping[str, Any], dotted_path: str) -> bool:
    """Whether a config file's raw tree names the field at ``dotted_path`` (``"env.n_envs"``, ``"seed"``)."""
    node: Any = raw
    for part in dotted_path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return False
        node = node[part]
    return True


def _config_paths() -> frozenset[str]:
    return frozenset(config_field_values(TrainingConfig()))


def check_cli_mapping(
    parser: argparse.ArgumentParser, arg_to_config: Mapping[str, str], base_defaults: Mapping[str, Any] | None = None
) -> None:
    """Check an entry point's flag-to-config mapping against its parser and the config schema.

    Every key must be an argparse ``dest`` of ``parser``, every value (and
    every ``base_defaults`` key) a ``TrainingConfig`` field, and no mapped
    option may declare a default of its own: the config is the only source
    of defaults. A ``store_true`` flag always has one (False), so a mapped
    boolean is an ``argparse.BooleanOptionalAction``, which also lets the
    command line turn off what a config turned on.

    Raises:
        ValueError: The mapping breaks one of the rules (a programming error).
    """
    actions = {action.dest: action for action in parser._actions}
    paths = _config_paths()
    problems = [f"{dest!r} is not an option of the parser" for dest in arg_to_config if dest not in actions]
    problems += [
        f"{dest!r} maps to {path!r}, which is not a config field" for dest, path in arg_to_config.items() if path not in paths
    ]
    problems += [f"base default {path!r} is not a config field" for path in (base_defaults or {}) if path not in paths]
    for dest in arg_to_config:
        action = actions.get(dest)
        if action is not None and action.default is not None:
            problems.append(
                f"{'/'.join(action.option_strings) or dest} declares default={action.default!r}; a mapped option takes its "
                "default from the config (for a boolean, use argparse.BooleanOptionalAction without a default)"
            )
    if problems:
        raise ValueError("bad flag-to-config mapping:\n  " + "\n  ".join(problems))


def load_trainer_config(
    config_path: str | None, base_defaults: Mapping[str, Any] | None = None, *, validate_as: str | None = None
) -> tuple[TrainingConfig, TrainingConfig | None, dict[str, Any] | None]:
    """The config a trainer's flags default to: ``(config, the file alone, the file's raw tree)``.

    ``base_defaults`` (dotted path -> value) are the trainer's deviations
    from the dataclass defaults. They apply wherever the file does not name
    the field, so they are the same with no file, an empty file, and a file
    about other things. A value of None is not written into the config:
    it marks a flag that stays unset by default (see
    :func:`resolve_cli_config`).

    ``validate_as`` is the ``algorithm`` of a trainer that trains one thing
    whatever label the file carries (``"feudal"``, ``"alphazero"``,
    ``"self_play"``). The config is then validated as that trainer's and
    carries its label: a rule that depends on the algorithm (the
    shaping/discount pairing, which binds only the trainers that read those
    two settings) is judged for the trainer that runs. Trusting the file
    instead rejected a config with no label, which reads as
    ``maskable_ppo``, for a setting the feudal trainer only ignores, and
    let a feudal-labelled one past the self-play trainer, which reads it.
    The file-alone config keeps the label its author wrote, so the
    ignored-field report still names a label that describes another trainer.
    """
    base = {path: value for path, value in (base_defaults or {}).items() if value is not None}
    label = {} if validate_as is None else {"algorithm": validate_as}
    if config_path is None:
        return apply_overrides(TrainingConfig(), {**base, **label}), None, None
    raw = read_config_tree(config_path)
    validated = config_from_dict({**raw, **label})
    file_cfg = validated
    if validate_as is not None:
        file_cfg = copy.deepcopy(validated)
        # Validated on its own (an unknown label is still an error); absent, the default.
        file_cfg.algorithm = config_from_dict({k: raw[k] for k in ("algorithm",) if k in raw}).algorithm
    unset = {path: value for path, value in base.items() if not file_sets(raw, path)}
    return apply_overrides(validated, unset), file_cfg, raw


def explicit_dests(parser: argparse.ArgumentParser, argv: Sequence[str] | None) -> frozenset[str]:
    """The ``dest`` of every option ``argv`` gives, however it is spelled (``--flag=value``, an abbreviation).

    ``argv`` is parsed a second time into a namespace where every ``dest``
    starts as a marker; the ones that no longer hold it were given. Call it
    only with an ``argv`` the parser has already accepted. A positional with
    ``nargs='?'`` or ``'*'`` always counts as given (argparse assigns its
    default like a value).
    """
    probe = argparse.Namespace()
    accumulating = set()
    for action in parser._actions:
        if action.dest == argparse.SUPPRESS:
            continue
        if isinstance(action, _ACCUMULATING_ACTIONS):
            accumulating.add(action.dest)
            setattr(probe, action.dest, None)
        else:
            setattr(probe, action.dest, _UNSET)
    for dest in parser._defaults:
        if not hasattr(probe, dest):
            setattr(probe, dest, _UNSET)
    parsed, _ = parser.parse_known_args(None if argv is None else list(argv), namespace=probe)
    return frozenset(
        dest for dest, value in vars(parsed).items() if (value is not None if dest in accumulating else value is not _UNSET)
    )


def _per_run(value: Any, args: argparse.Namespace) -> Any:
    """``value``, or ``value(args)`` when it depends on the parsed arguments (the run's mode)."""
    return value(args) if callable(value) else value


def resolve_cli_config(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None,
    *,
    arg_to_config: Mapping[str, str],
    entry_point: str | Callable[[argparse.Namespace], str],
    consumed: Iterable[str] | Callable[[argparse.Namespace], Iterable[str]],
    algorithms: Iterable[str] | Callable[[argparse.Namespace], Iterable[str] | None] | None = None,
    base_defaults: Mapping[str, Any] | None = None,
    convert: Mapping[str, Callable[[Any], Any]] | None = None,
    hints: Mapping[str, str] | None = None,
    extra_defaults: Callable[[TrainingConfig], Mapping[str, Any]] | None = None,
    check_args: Callable[[argparse.ArgumentParser, argparse.Namespace], None] | None = None,
    validate_as: str | None = None,
) -> ResolvedCli:
    """Parse ``argv`` with ``parser`` and resolve the validated config the run uses.

    Args:
        parser: The trainer's parser, with :func:`add_config_arguments`
            applied and no default on any mapped option.
        argv: The command line (None: ``sys.argv[1:]``).
        arg_to_config: argparse ``dest`` -> dotted config path, for every
            flag that sets a config field.
        entry_point: The script's name in the ignored-field report.
        consumed: The config paths the run reads (exact, or ``"section.*"``).
        algorithms: The ``algorithm`` labels that describe the run.
        base_defaults: The trainer's deviations from the dataclass defaults
            (dotted path -> value); see :func:`load_trainer_config`. A
            None value leaves the mapped flag unset (None) unless the file
            or the command line gives one, for an option whose absence
            means something (no fixed seed, say).
        convert: Per-``dest`` conversion from the argparse value to the
            config field's shape.
        hints: Explanations for the ignored-field report.
        extra_defaults: Parser defaults derived from the config for options
            that are not config fields (``--mode`` from
            ``self_play.mixed_training``).
        check_args: Called with ``(parser, args)`` right after parsing,
            before the config checks, for usage errors between flags.
        validate_as: The ``algorithm`` of a trainer that trains one thing
            whatever label the file carries; the config is validated as
            that trainer's and carries its label (see
            :func:`load_trainer_config`).

    ``entry_point``, ``consumed`` and ``algorithms`` may be callables of the
    parsed arguments, for a script whose modes read different fields.

    Raises:
        SystemExit: A usage error (exit 2, :func:`usage_error`; argparse's
            own for a malformed command line): bad flags; a ``--config``
            file that is missing, does not parse or does not validate; with
            ``--strict``, a field it sets that this run does not read; flags
            and config that do not validate together.
    """
    dests = {action.dest for action in parser._actions}
    if not {"config", "strict"} <= dests:
        raise ValueError("the parser has no --config / --strict: call add_config_arguments(parser) first")
    check_cli_mapping(parser, arg_to_config, base_defaults)

    # --config has to be known before the real parse: it sets that parse's defaults.
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, default=None)
    config_path = pre_parser.parse_known_args(None if argv is None else list(argv))[0].config

    from yaml import YAMLError

    try:
        cfg, file_cfg, raw = load_trainer_config(config_path, base_defaults, validate_as=validate_as)
    except (OSError, TypeError, ValueError, YAMLError) as exc:
        if config_path is None:
            raise  # the trainer's own base defaults: a programming error
        usage_error(parser, config_error_message(config_path, exc))
    defaults = config_to_argparse_defaults(cfg, arg_to_config)
    for dest, path in arg_to_config.items():
        if base_defaults and path in base_defaults and base_defaults[path] is None and not (raw and file_sets(raw, path)):
            defaults[dest] = None
    if extra_defaults is not None:
        defaults.update(extra_defaults(cfg))
    parser.set_defaults(**defaults)

    args = parser.parse_args(None if argv is None else list(argv))
    if args.config != config_path:
        usage_error(parser, "spell --config in full, and give it once")
    explicit = explicit_dests(parser, argv)
    if check_args is not None:
        check_args(parser, args)

    ignored: list[str] = []
    if file_cfg is not None:
        try:
            ignored = check_ignored_config_fields(
                file_cfg,
                _per_run(consumed, args),
                entry_point=_per_run(entry_point, args),
                strict=args.strict,
                algorithms=_per_run(algorithms, args),
                hints=hints,
            )
        except IgnoredConfigFieldError as exc:
            usage_error(parser, config_error_message(str(config_path), exc))
    # The flags override the config's values: validate what the run will use
    # (a bad value is a usage error) and run with the validated values.
    try:
        effective = effective_config(cfg, args, arg_to_config, convert=convert, write_back=True)
    except (TypeError, ValueError) as exc:
        usage_error(parser, str(exc))
    return ResolvedCli(
        args=args,
        config=effective,
        config_path=config_path,
        raw=raw,
        ignored=tuple(ignored),
        explicit=explicit,
        arg_to_config=dict(arg_to_config),
    )
