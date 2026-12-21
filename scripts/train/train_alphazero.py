"""
Training script for AlphaZero-based agents.

Runs the full AlphaZero training pipeline:
1. Self-play with MCTS to generate training data
2. Network training on self-play data (policy + value loss)
3. Periodic evaluation against previous best network

Every run has a directory of its own, ``<--checkpoint-dir>/alphazero_<UTC>[_s<seed>]``
(or exactly ``--output-dir``), holding ``config.json``, the run log,
checkpoints, ``replay_buffer.npz``, ``training_history.json`` and, when the
run ends, ``run_status.json`` (completed / interrupted / failed).

SIGTERM or Ctrl-C stops the run at the next action or batch: it saves
``alphazero_interrupted.pt`` and exits with ``128 + signal``. ``--resume``
continues a run in its own directory with the checkpoint's settings and
replay buffer; only the settings given again (flags, ``--set``, or a
``--config`` file) change.

Exit codes: 0 completed; 1 a failure (an exception, with its traceback);
2 a usage error, one ``train_alphazero.py: error: ...`` message on stderr (no
traceback, no usage text) and nothing written (bad arguments, among them a
map file that does not exist; a ``--config`` file or ``--set`` item that
does not load or validate; a
``--set`` field this script does not read; with ``--strict`` a config field
it does not read; a ``--resume`` the checkpoint cannot honour); 130 / 143
stopped by Ctrl-C / SIGTERM.

Usage:
    # A small run on the 6x6 starter map, which finishes on a CPU
    python scripts/train/train_alphazero.py --config configs/alphazero/alphazero_small.yaml

    # The defaults: random 20x20 maps and a 6x128 network, months of work for a CPU
    python scripts/train/train_alphazero.py

    # Train on a specific map with more simulations
    python scripts/train/train_alphazero.py --map-file maps/1v1/beginner.csv --num-simulations 200

    # Resume a run (to the iteration total it was started with)
    python scripts/train/train_alphazero.py --resume checkpoints/alphazero/<run>/alphazero_interrupted.pt

    # Train further than the run was started for
    python scripts/train/train_alphazero.py --resume checkpoints/alphazero/<run>/alphazero_final.pt --iterations 200

    # Stay on the CPU (the default takes a GPU when there is one)
    python scripts/train/train_alphazero.py --device cpu

    # Quick test run (an arena every iteration)
    python scripts/train/train_alphazero.py --iterations 2 --games-per-iter 2 --num-simulations 10 \\
        --set alphazero.eval_interval=1
"""

import argparse
import inspect
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Add project root to path for imports (scripts/train/train_alphazero.py -> repo root)
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from reinforcetactics import logsetup  # noqa: E402
from reinforcetactics.core.setup import GameSetup, new_game  # noqa: E402
from reinforcetactics.experiments.run_context import RunContext, new_run_dir  # noqa: E402
from reinforcetactics.experiments.seed_runs import COMPLETED  # noqa: E402
from reinforcetactics.rl.alphazero_trainer import (  # noqa: E402
    FINAL_CHECKPOINT,
    INTERRUPTED_CHECKPOINT,
    AlphaZeroTrainer,
    infer_alphazero_arch,
    trainer_kwargs,
)
from reinforcetactics.rl.cli_config import (  # noqa: E402
    ResolvedCli,
    add_config_arguments,
    check_run_inputs,
    file_sets,
    parse_set_items,
    resolve_cli_config,
    usage_error,
)
from reinforcetactics.rl.config import (  # noqa: E402
    TrainingConfig,
    apply_overrides,
    config_field_values,
    config_to_argparse_defaults,
)
from reinforcetactics.rl.runtime import limit_torch_threads, resolve_device, seed_everything  # noqa: E402

logger = logsetup.script_logger(__file__)

RUN_PREFIX = "alphazero"

_ARG_TO_CONFIG_PATH = {
    "map_file": "env.map_file",
    "res_blocks": "alphazero.res_blocks",
    "channels": "alphazero.channels",
    "num_simulations": "alphazero.num_simulations",
    "c_puct": "alphazero.c_puct",
    "dirichlet_alpha": "alphazero.dirichlet_alpha",
    "iterations": "alphazero.iterations",
    "games_per_iter": "alphazero.games_per_iter",
    "epochs_per_iter": "alphazero.epochs_per_iter",
    "batch_size": "alphazero.batch_size",
    "buffer_size": "alphazero.buffer_size",
    "max_game_steps": "alphazero.max_game_steps",
    "temperature_threshold": "alphazero.temperature_threshold",
    "eval_games": "alphazero.eval_games",
    "eval_threshold": "alphazero.eval_threshold",
    "lr": "alphazero.lr",
    "weight_decay": "alphazero.weight_decay",
    # The directory new runs are created in (each run gets its own under it).
    "checkpoint_dir": "logging.log_dir",
    "enabled_units": "env.enabled_units",
    # The run's seed (without it a config-driven run drew a fresh seed per game).
    "seed": "seed",
}

# Where this script deliberately differs from the config dataclasses'
# defaults. ``seed: None`` leaves --seed unset unless the command line or the
# config file gives one: no seed means an unseeded run.
BASE_DEFAULTS: dict[str, Any] = {
    "logging.log_dir": "checkpoints/alphazero",
    "seed": None,
}

# Every config field this script reads; anything else a --config sets away
# from its default is reported (an error with --strict). The whole
# ``alphazero`` section is read (AlphaZeroTrainer.from_config); the fields
# without a flag of their own are set in the file or with --set.
CONSUMED_CONFIG_FIELDS: frozenset[str] = frozenset(_ARG_TO_CONFIG_PATH.values()) | {"alphazero.*", "env.fog_of_war"}
CONSUMED_ALGORITHMS: tuple[str, ...] = ("alphazero",)
IGNORED_FIELD_HINTS: dict[str, str] = {
    "algorithm": "this script always trains AlphaZero",
    "env.max_steps": "the self-play game length is alphazero.max_game_steps",
    "env.*": "AlphaZero reads only env.map_file, env.enabled_units and env.fog_of_war",
    "logging.*": "only logging.log_dir (the directory new runs are created in) is read",
    "ppo.*": "read only by the PPO trainers",
    "eval.*": "AlphaZero evaluates with alphazero.eval_games / eval_interval / eval_threshold",
    "curriculum.*": "read only by train_bootstrap.py",
    "feudal.*": "read only by train_feudal_rl.py",
    "self_play.*": "read only by train_self_play.py / train_feudal_rl.py",
}

# The trainer arguments that are the network itself, by the config field that sets each:
# a resumed run cannot change them.
_NETWORK_ARGS: dict[str, str] = {
    "num_res_blocks": "alphazero.res_blocks",
    "channels": "alphazero.channels",
    "fog_of_war": "env.fog_of_war",
}


def _default(path: str) -> Any:
    """The default of the config field at ``path``, for a help text."""
    return BASE_DEFAULTS[path] if path in BASE_DEFAULTS else config_field_values(TrainingConfig())[path]


def build_parser() -> argparse.ArgumentParser:
    """The command line. A mapped option has no default of its own: it takes the config's (see :func:`parse_args`)."""
    parser = argparse.ArgumentParser(description="AlphaZero training for Reinforce Tactics")
    add_config_arguments(parser)
    parser.add_argument(
        "--set",
        dest="set_overrides",
        action="append",
        metavar="KEY=VALUE",
        help="Set a config field this script reads by its dotted key, for the settings without a flag of their own, "
        "e.g. --set alphazero.eval_interval=1 --set alphazero.gate_mode=revert. Repeatable.",
    )

    def option(flag: str, path: str, text: str, **kwargs: Any) -> None:
        parser.add_argument(flag, help=f"{text} (default: {_default(path)})", **kwargs)

    # Map configuration
    parser.add_argument("--map-file", type=str, help="Path to map CSV file. If not specified, random maps are generated.")

    # Network architecture
    option("--res-blocks", "alphazero.res_blocks", "Number of residual blocks in the network", type=int)
    option("--channels", "alphazero.channels", "Number of channels in residual blocks", type=int)

    # MCTS configuration
    option("--num-simulations", "alphazero.num_simulations", "Number of MCTS simulations per move", type=int)
    option("--c-puct", "alphazero.c_puct", "PUCT exploration constant", type=float)
    option("--dirichlet-alpha", "alphazero.dirichlet_alpha", "Dirichlet noise alpha", type=float)

    # Training configuration
    option(
        "--iterations",
        "alphazero.iterations",
        "Total training iterations. With --resume it is still the total: the run trains up to it, not this many more",
        type=int,
    )
    option("--games-per-iter", "alphazero.games_per_iter", "Self-play games per iteration", type=int)
    option("--epochs-per-iter", "alphazero.epochs_per_iter", "Passes over the whole replay buffer per iteration", type=int)
    option("--batch-size", "alphazero.batch_size", "Training batch size", type=int)
    option("--lr", "alphazero.lr", "Learning rate", type=float)
    option("--weight-decay", "alphazero.weight_decay", "Weight decay", type=float)
    option("--buffer-size", "alphazero.buffer_size", "Replay buffer capacity", type=int)
    option("--max-game-steps", "alphazero.max_game_steps", "Maximum actions per self-play game", type=int)
    option(
        "--temperature-threshold",
        "alphazero.temperature_threshold",
        "Actions before switching to greedy in self-play",
        type=int,
    )

    # Evaluation
    option(
        "--eval-games",
        "alphazero.eval_games",
        "Arena games against the best network so far, every alphazero.eval_interval iterations; 0 runs no arena",
        type=int,
    )
    option("--eval-threshold", "alphazero.eval_threshold", "Arena score that makes the new network the best", type=float)

    # Infrastructure
    option(
        "--checkpoint-dir",
        "logging.log_dir",
        "Directory new runs are created in: each run gets <dir>/alphazero_<UTC>[_s<seed>]. Not with --resume",
        type=str,
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="The run's directory, exactly (it must not hold another run's checkpoints). "
        "Default: a new one under --checkpoint-dir, or with --resume the checkpoint's own",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Torch device; auto is cuda when available, else cpu (default: auto)",
    )
    parser.add_argument("--torch-threads", type=int, default=None, help="Limit torch's CPU threads (default: torch's own)")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Checkpoint to continue a run from, with its settings and its replay buffer. Settings given here "
        "(flags, --set, a --config file) replace the checkpoint's; the network cannot change",
    )

    # Game configuration
    parser.add_argument("--enabled-units", type=str, nargs="*", help="Enabled unit types (e.g., W M A). Default: all units.")
    parser.add_argument(
        "--seed",
        type=int,
        help="Run seed: the network's initial weights, every game's combat RNG and search noise, random maps and "
        "the replay shuffle derive from it, so two runs with one seed match (same machine, same torch thread "
        "count). Default: unseeded.",
    )
    logsetup.add_log_level_argument(parser)
    return parser


def _reads(path: str) -> bool:
    """Whether this script reads the config field at ``path``."""
    return path in CONSUMED_CONFIG_FIELDS or f"{path.split('.', 1)[0]}.*" in CONSUMED_CONFIG_FIELDS


def set_key_problem(path: str) -> str | None:
    """Why ``--set <path>=...`` is refused (None: it is accepted): not a config field, or one this script does not read.

    Also what tests/helpers/parse_only.py checks a documented ``--set`` item against.
    """
    if path not in config_field_values(TrainingConfig()):
        return f"--set {path}: not a config field"
    if not _reads(path):
        return f"--set {path}: train_alphazero.py does not read this field"
    return None


def _apply_set_overrides(parser: argparse.ArgumentParser, resolved: ResolvedCli) -> tuple[TrainingConfig, dict[str, Any]]:
    """The resolved config with the ``--set`` items written in (validated), and the items by dotted path."""
    args = resolved.args
    try:
        sets = parse_set_items(args.set_overrides)
    except ValueError as exc:
        usage_error(parser, str(exc))
    if not sets:
        return resolved.config, {}
    dest_of = {path: dest for dest, path in _ARG_TO_CONFIG_PATH.items()}
    for path in sets:
        problem = set_key_problem(path)
        if problem is not None:
            usage_error(parser, problem)
        if dest_of.get(path) in resolved.explicit:
            usage_error(parser, f"--set {path} and --{dest_of[path].replace('_', '-')} set the same field; give one")
    try:
        cfg = apply_overrides(resolved.config, sets)
    except (KeyError, TypeError, ValueError) as exc:
        usage_error(parser, f"--set: {exc}")
    mapped = {dest: path for dest, path in _ARG_TO_CONFIG_PATH.items() if path in sets}
    for dest, value in config_to_argparse_defaults(cfg, mapped).items():
        setattr(args, dest, value)
    return cfg, sets


def _holds_checkpoints(directory: Path) -> bool:
    return directory.is_dir() and any(directory.glob("alphazero_*.pt"))


def _read_checkpoint(path: Path) -> tuple[dict[str, Any], int]:
    """A checkpoint's recorded settings and the iteration it was saved at."""
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("not an AlphaZero checkpoint (it has no 'model_state_dict')")
    return infer_alphazero_arch(checkpoint), int(checkpoint.get("iteration", 0))


def _resume_overrides(
    parser: argparse.ArgumentParser, args: argparse.Namespace, cfg: TrainingConfig, chosen: frozenset[str]
) -> dict[str, Any]:
    """The trainer arguments a ``--resume`` run replaces: the settings given again, and only those.

    ``chosen`` holds the config paths set on the command line, with ``--set``
    or in the ``--config`` file. Everything else stays as the checkpoint
    recorded it. A setting the resume cannot honour is a usage error.
    """
    path = Path(args.resume)
    if not path.is_file():
        usage_error(parser, f"--resume: checkpoint '{path}' does not exist")
    try:
        recorded, iteration = _read_checkpoint(path)
    except Exception as exc:  # an unreadable file, or a removed layout (infer_alphazero_arch says which)
        usage_error(parser, f"--resume {path}: {exc}")

    alphazero_fields = {p.split(".", 1)[1] for p in chosen if p.startswith("alphazero.")}
    overrides = trainer_kwargs(cfg.alphazero, only=alphazero_fields)
    if "env.map_file" in chosen:
        overrides["map_file"] = cfg.env.map_file
    if "env.enabled_units" in chosen:
        overrides["enabled_units"] = cfg.env.enabled_units
    if "env.fog_of_war" in chosen:
        overrides["fog_of_war"] = cfg.env.fog_of_war
    if "seed" in chosen:
        overrides["seed"] = args.seed
    # The map the resumed run plays: the one given again, else the checkpoint's.
    if "map_file" in overrides:
        check_run_inputs(parser, map_file=overrides["map_file"])
    else:
        check_run_inputs(parser, map_file=recorded.get("map_file"), map_label=f"--resume {path}: the checkpoint's map")

    for name, config_path in _NETWORK_ARGS.items():
        if name in overrides and name in recorded and overrides[name] != recorded[name]:
            usage_error(
                parser,
                f"--resume: {config_path} is {overrides[name]!r} here and {recorded[name]!r} in the checkpoint. A resumed "
                "run keeps the checkpoint's network: drop the setting, or start a new run",
            )
    if overrides.get("map_file") and "grid_height" in recorded and "grid_width" in recorded:
        try:
            grid = new_game(GameSetup(map_file=overrides["map_file"], num_players=2)).grid
        except Exception as exc:
            usage_error(parser, f"--map-file {overrides['map_file']}: {exc}")
        if (grid.height, grid.width) != (recorded["grid_height"], recorded["grid_width"]):
            usage_error(
                parser,
                f"--resume: map {overrides['map_file']} is {grid.width}x{grid.height}, and the checkpoint's network was "
                f"trained on a {recorded['grid_width']}x{recorded['grid_height']} grid",
            )

    # A checkpoint from before the total was recorded resumes with the trainer's default.
    trainer_default = inspect.signature(AlphaZeroTrainer.__init__).parameters["num_iterations"].default
    total = overrides.get("num_iterations", recorded.get("num_iterations", trainer_default))
    if total <= iteration:
        usage_error(
            parser,
            f"--resume: the checkpoint is at iteration {iteration} and the run's total is {total} iterations, so there "
            f"is nothing left to train. --iterations is the total, not an addition: pass one above {iteration}",
        )
    if "seed" not in overrides:
        args.seed = recorded.get("seed")  # the run's seed, for its log context and record
    return overrides


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line and validate the settings the run will use.

    One path for every setting (:func:`reinforcetactics.rl.cli_config.resolve_cli_config`):
    the config dataclass defaults with :data:`BASE_DEFAULTS` over them, then
    ``--config``, then the flags and ``--set``. The validated config rides
    along as ``args._cfg``, and the mapped arguments carry its values.

    A map file that does not exist is a usage error
    (:func:`reinforcetactics.rl.cli_config.check_run_inputs`). With
    ``--resume`` the checkpoint is read here, so that what the resume
    cannot honour is a usage error before anything is written: a network
    setting that differs from the checkpoint's, a map of another size or
    one that does not exist (the checkpoint's own included),
    ``--checkpoint-dir``, or an iteration total the checkpoint has already
    reached. ``args._resume_overrides`` then holds the trainer arguments
    that replace the checkpoint's: the ones given on the command line, with
    ``--set``, or named in the ``--config`` file.
    """
    parser = build_parser()
    resolved = resolve_cli_config(
        parser,
        argv,
        arg_to_config=_ARG_TO_CONFIG_PATH,
        base_defaults=BASE_DEFAULTS,
        entry_point="train_alphazero.py",
        consumed=CONSUMED_CONFIG_FIELDS,
        algorithms=CONSUMED_ALGORITHMS,
        hints=IGNORED_FIELD_HINTS,
        validate_as="alphazero",
    )
    args = resolved.args
    cfg, sets = _apply_set_overrides(parser, resolved)
    args._cfg = cfg
    args._ignored_config_fields = resolved.ignored
    if args.torch_threads is not None and args.torch_threads < 1:
        usage_error(parser, "--torch-threads must be >= 1")
    if not args.resume:
        check_run_inputs(parser, map_file=cfg.env.map_file)

    output_dir = Path(args.output_dir) if args.output_dir else None
    args._resume_overrides = {}
    if args.resume:
        if "checkpoint_dir" in resolved.explicit or "logging.log_dir" in sets:
            usage_error(
                parser,
                "--checkpoint-dir is where new runs are created; a resumed run continues in its checkpoint's directory. "
                "Use --output-dir to write the resumed run somewhere else",
            )
        chosen = {path for dest, path in _ARG_TO_CONFIG_PATH.items() if dest in resolved.explicit} | set(sets)
        if resolved.raw is not None:
            chosen |= {path for path in config_field_values(cfg) if _reads(path) and file_sets(resolved.raw, path)}
        # logging.log_dir in a config file is where its new runs go; it says nothing about this one.
        args._resume_overrides = _resume_overrides(parser, args, cfg, frozenset(chosen - {"logging.log_dir"}))
        own_dir = Path(args.resume).parent
        if output_dir is not None and output_dir.resolve() != own_dir.resolve() and _holds_checkpoints(output_dir):
            usage_error(parser, f"--output-dir {output_dir} already holds another run's checkpoints; name another directory")
    elif output_dir is not None and _holds_checkpoints(output_dir):
        usage_error(
            parser,
            f"--output-dir {output_dir} already holds a run's checkpoints: continue it with --resume, or name "
            "another directory",
        )
    return args


def run_directory(args: argparse.Namespace) -> Path:
    """The run's directory, created: ``--output-dir``, else the resumed checkpoint's own, else a new one."""
    if args.output_dir:
        directory = Path(args.output_dir)
    elif args.resume:
        directory = Path(args.resume).parent
    else:
        return new_run_dir(args.checkpoint_dir, RUN_PREFIX, seed=args.seed)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def build_trainer(args: argparse.Namespace, run_dir: str | Path) -> AlphaZeroTrainer:
    """Build or resume an ``AlphaZeroTrainer`` that writes into ``run_dir``, from parsed CLI arguments."""
    if args.resume:
        logger.info("Resuming from checkpoint: %s", args.resume)
        return AlphaZeroTrainer.load_checkpoint(
            args.resume,
            device=resolve_device(args.device),
            checkpoint_dir=str(run_dir),
            **args._resume_overrides,
        )
    cfg: TrainingConfig = args._cfg
    return AlphaZeroTrainer.from_config(
        cfg.alphazero,
        map_file=cfg.env.map_file,
        enabled_units=cfg.env.enabled_units,
        fog_of_war=cfg.env.fog_of_war,
        seed=args.seed,
        checkpoint_dir=str(run_dir),
        device=resolve_device(args.device),
    )


def run_record(args: argparse.Namespace, trainer: AlphaZeroTrainer) -> dict[str, Any]:
    """What ``config.json`` records: the settings the trainer runs with, and where a resumed run started."""
    record: dict[str, Any] = {
        "algorithm": "alphazero",
        "seed": trainer.seed,
        "settings": trainer.settings(),
        "config_file": args.config,
        # The --config fields this run does not read (parse_args warned about them).
        "ignored_config_fields": list(args._ignored_config_fields),
        "device_requested": getattr(args, "device_requested", args.device),
        "torch_threads": getattr(args, "effective_torch_threads", None),
        "resume": None,
    }
    if args.resume:
        record["resume"] = {
            "from": str(args.resume),
            "start_iteration": trainer.start_iteration,
            "replay_buffer_restored": trainer.replay_buffer_restored,
            "replay_buffer_examples": len(trainer.replay_buffer),
            # The settings given again on this command line, which replaced the checkpoint's.
            "overrides": dict(args._resume_overrides),
        }
    return record


def run_alphazero(args: argparse.Namespace, *, argv: Sequence[str] | None = None) -> RunContext:
    """Train (or resume) in the run's directory.

    Returns:
        The run's context, closed: ``run_dir``, ``status`` (completed, or
        interrupted by a stop signal) and ``exit_code``. A failure raises,
        after ``run_status.json`` has recorded it.
    """
    run = RunContext(run_directory(args), trainer="train_alphazero.py", seed=args.seed, argv=argv)
    with run:
        if not args.resume:
            # The network's initial weights come from torch's global generator. A resumed run draws nothing
            # from the global generators: everything after the first weights has a seed derived from the run's.
            seed_everything(args.seed)
        trainer = build_trainer(args, run.run_dir)
        previous = run.run_dir / "config.json"
        if args.resume and previous.is_file():
            # The record of the leg this one continues (its command line, commit and settings) stays readable.
            previous.replace(run.run_dir / f"config.before_iter_{trainer.start_iteration + 1:04d}.json")
        config_path = run.write_config(run_record(args, trainer))
        logger.info("AlphaZero training settings (also in %s):", config_path)
        for key, value in trainer.settings().items():
            logger.info("  %s: %s", key, value)

        history = trainer.train(should_stop=lambda: run.stop_requested)

        completed = len(history["iteration"])
        checkpoint = run.run_dir / (INTERRUPTED_CHECKPOINT if trainer.stopped_early else FINAL_CHECKPOINT)
        run.record(
            iterations_completed=completed,
            iterations_total=trainer.num_iterations,
            checkpoint=checkpoint.name,
            replay_buffer_examples=len(trainer.replay_buffer),
        )
        if trainer.stopped_early:
            logger.warning(
                "Training stopped by a signal after %d of %d iterations. Continue it with: --resume %s",
                completed,
                trainer.num_iterations,
                checkpoint,
            )
        else:
            run.finish()
            logger.info("\n=== Training Complete ===")
            if completed:
                logger.info("Final policy loss: %.4f", history["policy_loss"][-1])
                logger.info("Final value loss: %.4f", history["value_loss"][-1])
            logger.info("Total iterations: %d", completed)
    return run


def main(argv: list[str] | None = None) -> int:
    """Main entry point. Returns the exit code: 0, or ``128 + signal`` for a run a signal stopped."""
    args = parse_args(argv)
    logsetup.configure_logging(args.log_level, default="INFO")

    args.device_requested = args.device
    args.device = resolve_device(args.device)
    args.effective_torch_threads = limit_torch_threads(args.torch_threads)

    run = run_alphazero(args, argv=sys.argv if argv is None else [Path(__file__).name, *argv])

    if run.status == COMPLETED:
        logger.info("Run directory: %s", run.run_dir)
    else:
        logger.warning("Training %s (exit code %d). Run directory: %s", run.status, run.exit_code, run.run_dir)
    return run.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
