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
"""

from __future__ import annotations

import argparse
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
    args = build_parser().parse_args(argv)
    logsetup.configure_logging(args.log_level, default="INFO", log_file=False)

    for what, value in (("curriculum config", args.curriculum_config), ("scenarios file", args.scenarios)):
        if not Path(value).is_file():
            print(f"Error: {what} not found: {value}", file=sys.stderr)
            return 1
    output = (
        Path(args.output) if args.output else Path("benchmarks") / "bc" / time.strftime("%Y%m%d_%H%M%S") / "bc_warmstart.zip"
    )
    if output.suffix != ".zip":
        print(f"Error: --output must end in .zip, got {output}", file=sys.stderr)
        return 1

    try:
        from reinforcetactics.rl.config import load_config
        from reinforcetactics.rl.imitation import build_bc_warmstart_for_config, save_bc_diagnostics
    except ImportError as exc:
        print(f"Error: the RL dependencies are required (pip install sb3-contrib): {exc}", file=sys.stderr)
        return 1

    cfg = load_config(args.curriculum_config)
    if not cfg.curriculum.stages:
        print(
            f"Error: {args.curriculum_config} has no curriculum stages; the template env is its first stage.", file=sys.stderr
        )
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
    bc_config = {
        "curriculum_config": str(args.curriculum_config),
        "scenarios": str(args.scenarios),
        "n_epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "end_turn_weight": AUTO_END_TURN_WEIGHT if args.end_turn_weight is None else args.end_turn_weight,
        "val_fraction": args.val_fraction,
    }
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
