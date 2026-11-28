#!/usr/bin/env python3
"""Evaluate one bootstrap checkpoint on fresh seeds in both seats, on one or more recorded stages.

From the repository root:
    python scripts/eval/evaluate_checkpoint.py --run-dir RUN --checkpoint RUN/final_model.zip \
        --stage beginner_simple --episodes 60 --seed 100000 --mode both --output held_out.json

For an older archive without resolved_config.yaml, supply its original training YAML using --config.
The report identifies the evaluator checkout. Game rules and bots come from that checkout.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from reinforcetactics.rl.checkpoint_eval import evaluate_checkpoint  # noqa: E402
from reinforcetactics.utils.run_config import write_run_config  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path, help="Bootstrap run containing resolved_config.yaml")
    source.add_argument("--config", type=Path, help="Explicit training YAML for a legacy archive")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Exact path to the frozen SB3 policy zip")
    parser.add_argument("--stage", action="append", required=True, help="Name of a target stage (repeat for retention)")
    parser.add_argument("--episodes", type=int, default=60, help="Episode count per seat and policy mode (default 60)")
    parser.add_argument("--seed", type=int, default=100_000, help="First held-out episode seed (default 100000)")
    parser.add_argument("--mode", choices=("greedy", "stochastic", "both"), default="both")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True, help="Path to the new JSON report")
    args = parser.parse_args(argv)
    cfg = args.config or args.run_dir / "resolved_config.yaml"
    try:
        if args.output.exists():
            raise ValueError(f"Report path already exists: {args.output}")
        record = evaluate_checkpoint(
            args.checkpoint,
            cfg,
            args.stage,
            config_source="supplied_yaml" if args.config else "run_resolved_config",
            n_episodes=args.episodes,
            seed=args.seed,
            mode=args.mode,
            device=args.device,
        )
        write_run_config(record, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"Saved held-out results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
