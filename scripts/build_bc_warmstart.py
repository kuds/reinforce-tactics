#!/usr/bin/env python3
"""Build a behaviour-cloning warm-start checkpoint for a curriculum config.

A command-line front for ``reinforcetactics.rl.imitation.build_bc_warmstart_for_config``,
the builder that ``train_bootstrap.py --build-bc`` and ``notebooks/ppo_bootstrap.ipynb``
use. Everything the checkpoint must agree on with the run that loads it comes
from ``--curriculum-config``: the template env is the env the curriculum
trains its first stage in (``bootstrap.make_stage_env``) and the model is built
from the config's ``ppo`` section.

The demonstrations are made for that env. A scenario that names no
``enabled_units`` or ``demonstrator_player`` takes the config's roster and the
seats its ``env.agent_seat`` trains (both for ``random``). A scenario whose
map grid, roster or fog setting would give observations or labels that are not
the training env's is refused before any demonstration is collected.
``--val-fraction`` of every scenario's episodes is held out; the loss and
accuracy on them (per seat) are printed and written with the other statistics,
beside each scenario's count of unique games and of actions that could not be
recorded.

The BC defaults are the builder's, which are also those of ``train_bootstrap.py --bc-*``.

Usage:
    python scripts/build_bc_warmstart.py \\
        --curriculum-config configs/ppo/skirmish_bc_selfplay.yaml \\
        --scenarios configs/imitation/bc_skirmish_warmstart.yaml
    python scripts/train/train_bootstrap.py --config configs/ppo/skirmish_bc_selfplay.yaml \\
        --set warm_start_path=benchmarks/bc/<timestamp>/bc_warmstart.zip

``train_bootstrap.py --config <config> --build-bc --bc-scenarios <scenarios>``
does both steps in one run directory.

Exit codes: 0, the checkpoint is written; 1, a failure (an exception, the RL
dependencies missing, or scenarios whose map grid, roster or fog setting
the template env cannot use, in the builder's words); 2, a usage error, one
``build_bc_warmstart.py: error: ...`` message on stderr (no traceback, no
usage text) and nothing written:
bad arguments, an input file that does not exist, an ``--output`` that does
not end in ``.zip``, a curriculum config that does not load or validate
(the shaping/discount pairing judged for MaskablePPO, which the curriculum
trains whatever its ``algorithm`` label says, included),
has no stages or names a stage map that does not exist, or a scenario file
that does not load or holds a value no episode can be played with (an
unknown bot, a map file that does not exist, a count that is not a positive
integer, a value of the wrong type). These are ``train_bootstrap.py
--build-bc``'s codes for the same checks, made before any episode.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

from reinforcetactics import logsetup

AUTO_END_TURN_WEIGHT = "auto"


def _end_turn_weight(text: str) -> float | None:
    """``--end-turn-weight``: a float, or ``auto`` (``None`` for the builder: n_non_end / n_end)."""
    if text.strip().lower() == AUTO_END_TURN_WEIGHT:
        return None
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number or '{AUTO_END_TURN_WEIGHT}', got {text!r}") from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--curriculum-config",
        required=True,
        help="Curriculum YAML the checkpoint will be loaded into. Its first stage and env/ppo sections define the model.",
    )
    parser.add_argument(
        "--scenarios",
        required=True,
        help=(
            "YAML describing the demonstration scenario mix (configs/imitation/). Its maps must match the config's "
            "first-stage grid (or fit a flat_discrete config's padding)."
        ),
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Checkpoint path, ending in .zip (default: benchmarks/bc/<timestamp>/bc_warmstart.zip). The scenario and "
            "per-epoch statistics are written next to it, under charts/bc/."
        ),
    )
    parser.add_argument("--epochs", type=int, default=60, help="BC training epochs (default: 60).")
    parser.add_argument("--batch-size", type=int, default=128, help="BC minibatch size (default: 128).")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="BC Adam learning rate (default: 3e-4).")
    parser.add_argument("--seed", type=int, default=42, help="Seed for demonstration collection (default: 42).")
    parser.add_argument(
        "--end-turn-weight",
        type=_end_turn_weight,
        default=30.0,
        help=(
            "Loss weight of the end_turn demonstrations (default: 30.0), which the other action types outnumber about "
            f"10 to 1. '{AUTO_END_TURN_WEIGHT}' balances them exactly (n_non_end / n_end); 1.0 disables the weighting."
        ),
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.1,
        help=(
            "Fraction of every scenario's episodes held out of training and measured after each epoch (default: 0.1; "
            "0 trains on everything and reports no held-out metrics)."
        ),
    )
    logsetup.add_log_level_argument(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logsetup.configure_logging(args.log_level, default="INFO", log_file=False)

    try:
        from yaml import YAMLError

        from reinforcetactics.rl.bootstrap import check_turn_shaping_as_trained, preflight_config, resolve_config
        from reinforcetactics.rl.cli_config import config_error_message, usage_error
        from reinforcetactics.rl.config import load_config
        from reinforcetactics.rl.imitation import (
            bc_config_record,
            build_bc_warmstart_for_config,
            check_bc_scenarios_for_config,
            load_bc_scenarios_for_config,
            save_bc_diagnostics,
        )
    except ImportError as exc:
        print(f"Error: the RL dependencies are required (pip install sb3-contrib): {exc}", file=sys.stderr)
        return 1

    for flag, value in (("--curriculum-config", args.curriculum_config), ("--scenarios", args.scenarios)):
        if not Path(value).is_file():
            usage_error(parser, f"{flag} {value} does not exist")
    output = (
        Path(args.output) if args.output else Path("benchmarks") / "bc" / time.strftime("%Y%m%d_%H%M%S") / "bc_warmstart.zip"
    )
    if output.suffix != ".zip":
        usage_error(parser, f"--output must end in .zip, got {output}")
    if args.epochs < 1 or args.batch_size < 1:
        usage_error(parser, f"--epochs and --batch-size must be >= 1, got {args.epochs} and {args.batch_size}")
    if not args.learning_rate > 0:
        usage_error(parser, f"--learning-rate must be > 0, got {args.learning_rate}")
    if not 0.0 <= args.val_fraction < 1.0:
        usage_error(parser, f"--val-fraction must be in [0, 1), got {args.val_fraction}")

    try:
        cfg = load_config(args.curriculum_config)
        if not cfg.curriculum.stages:
            raise ValueError("has no curriculum stages; the template env is its first stage")
        preflight_config(cfg)  # a config the model cannot be built from: an unknown policy class, say
        check_turn_shaping_as_trained(cfg)  # as train_bootstrap.py judges it, whatever its algorithm label
        # Resolved as the build resolves it, without the warm start it replaces
        # (train_bootstrap.py --build-bc too): a stage map that is not there is
        # this file's error, not the scenario file's.
        resolve_config(dataclasses.replace(cfg, warm_start_path=None))
    except (OSError, TypeError, ValueError, YAMLError) as exc:
        usage_error(parser, config_error_message(args.curriculum_config, exc))
    # The checks the build makes before its first episode (train_bootstrap.py --build-bc makes them too).
    try:
        scenarios = load_bc_scenarios_for_config(cfg, args.scenarios)
    except (OSError, TypeError, ValueError, YAMLError) as exc:
        usage_error(parser, config_error_message(args.scenarios, exc))
    try:
        check_bc_scenarios_for_config(cfg, scenarios, seed=args.seed)
    except TypeError as exc:
        # A value of a type the loader does not check (enabled_units: 5, say).
        usage_error(parser, f"{args.scenarios}: {exc}")
    except (OSError, ValueError) as exc:
        print(f"Error: {args.scenarios}: {exc}", file=sys.stderr)
        return 1
    first = cfg.curriculum.stages[0]
    print(f"BC warm-start for {args.curriculum_config}: template env = stage '{first.name}' on {first.map_file}")

    started = time.time()
    _model, dataset, stats, checkpoint = build_bc_warmstart_for_config(
        cfg,
        output.parent,
        scenarios_path=args.scenarios,
        n_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        end_turn_weight=args.end_turn_weight,
        checkpoint_name=output.name,
        val_fraction=args.val_fraction,
    )
    bc_config = bc_config_record(
        curriculum_config=args.curriculum_config,
        scenarios=args.scenarios,
        n_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        end_turn_weight=AUTO_END_TURN_WEIGHT if args.end_turn_weight is None else args.end_turn_weight,
        val_fraction=args.val_fraction,
    )
    saved = save_bc_diagnostics(dataset, stats, output.parent / "charts", bc_config=bc_config)
    if saved["table"]:
        print(saved["table"])
    print(f"BC checkpoint written in {time.time() - started:.1f}s: {checkpoint}")
    print(f"Statistics: {saved['charts_dir']}")
    print("Next step:")
    print(f"  python scripts/train/train_bootstrap.py --config {args.curriculum_config} --set warm_start_path={checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
