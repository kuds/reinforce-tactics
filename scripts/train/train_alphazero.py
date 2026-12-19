"""
Training script for AlphaZero-based agents.

Runs the full AlphaZero training pipeline:
1. Self-play with MCTS to generate training data
2. Network training on self-play data (policy + value loss)
3. Periodic evaluation against previous best network

Usage:
    # Basic training with defaults
    python scripts/train/train_alphazero.py

    # Train on a specific map with more simulations
    python scripts/train/train_alphazero.py --map-file maps/1v1/beginner.csv --num-simulations 200

    # Resume from checkpoint
    python scripts/train/train_alphazero.py --resume checkpoints/alphazero/alphazero_iter_0050.pt

    # Train with GPU
    python scripts/train/train_alphazero.py --device cuda

    # Quick test run
    python scripts/train/train_alphazero.py --iterations 2 --games-per-iter 2 --num-simulations 10
"""

import argparse
import sys
from pathlib import Path

# Add project root to path for imports (scripts/train/train_alphazero.py -> repo root)
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from reinforcetactics import logsetup  # noqa: E402
from reinforcetactics.rl.alphazero_trainer import AlphaZeroTrainer  # noqa: E402

logger = logsetup.script_logger(__file__)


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
    "checkpoint_dir": "logging.log_dir",
    "enabled_units": "env.enabled_units",
    # The config's seed seeds every game's combat RNG, as ``--seed`` does
    # (without it a config-driven run drew a fresh seed per game).
    "seed": "seed",
}

# Every config field this script reads; anything else a --config sets away
# from its default is reported (an error with --strict).
CONSUMED_CONFIG_FIELDS: frozenset[str] = frozenset(_ARG_TO_CONFIG_PATH.values())
CONSUMED_ALGORITHMS: tuple[str, ...] = ("alphazero",)
IGNORED_FIELD_HINTS: dict[str, str] = {
    "algorithm": "this script always trains AlphaZero",
    "env.max_steps": "the self-play game length is alphazero.max_game_steps",
    "env.*": "AlphaZero reads only env.map_file and env.enabled_units",
    "logging.*": "only logging.log_dir (the checkpoint directory) is read",
    "ppo.*": "read only by the PPO trainers",
    "eval.*": "AlphaZero evaluates with alphazero.eval_games / eval_threshold",
    "curriculum.*": "read only by train_bootstrap.py",
    "feudal.*": "read only by train_feudal_rl.py",
    "self_play.*": "read only by train_self_play.py / train_feudal_rl.py",
}


def parse_args(argv: list[str] | None = None):
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, default=None, help="Path to YAML/JSON training config")
    pre_args, _ = pre_parser.parse_known_args(argv)

    parser = argparse.ArgumentParser(
        description="AlphaZero training for Reinforce Tactics",
        parents=[pre_parser],
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Make config fields this script does not read an error (default: a warning)",
    )

    # Map configuration
    parser.add_argument(
        "--map-file",
        type=str,
        default=None,
        help="Path to map CSV file. If not specified, random maps are generated.",
    )

    # Network architecture
    parser.add_argument(
        "--res-blocks",
        type=int,
        default=6,
        help="Number of residual blocks in the network (default: 6)",
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=128,
        help="Number of channels in residual blocks (default: 128)",
    )

    # MCTS configuration
    parser.add_argument(
        "--num-simulations",
        type=int,
        default=100,
        help="Number of MCTS simulations per move (default: 100)",
    )
    parser.add_argument(
        "--c-puct",
        type=float,
        default=1.5,
        help="PUCT exploration constant (default: 1.5)",
    )
    parser.add_argument(
        "--dirichlet-alpha",
        type=float,
        default=0.3,
        help="Dirichlet noise alpha (default: 0.3)",
    )

    # Training configuration
    parser.add_argument(
        "--iterations",
        type=int,
        default=100,
        help="Number of training iterations (default: 100)",
    )
    parser.add_argument(
        "--games-per-iter",
        type=int,
        default=25,
        help="Self-play games per iteration (default: 25)",
    )
    parser.add_argument(
        "--epochs-per-iter",
        type=int,
        default=10,
        help="Training epochs per iteration (default: 10)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Training batch size (default: 256)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate (default: 1e-3)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="Weight decay (default: 1e-4)",
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=100_000,
        help="Replay buffer capacity (default: 100000)",
    )
    parser.add_argument(
        "--max-game-steps",
        type=int,
        default=400,
        help="Maximum steps per self-play game (default: 400)",
    )
    parser.add_argument(
        "--temperature-threshold",
        type=int,
        default=30,
        help="Actions before switching to greedy in self-play (default: 30)",
    )

    # Evaluation
    parser.add_argument(
        "--eval-games",
        type=int,
        default=20,
        help="Number of evaluation games against previous best (default: 20)",
    )
    parser.add_argument(
        "--eval-threshold",
        type=float,
        default=0.55,
        help="Win rate threshold to accept new network (default: 0.55)",
    )

    # Infrastructure
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints/alphazero",
        help="Directory for saving checkpoints",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda", "mps"],
        help="Torch device (default: cpu)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from",
    )

    # Game configuration
    parser.add_argument(
        "--enabled-units",
        type=str,
        nargs="*",
        default=None,
        help="Enabled unit types (e.g., W M A). Default: all units.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Base seed for every game's combat RNG (Rogue evade). Default: a fresh seed per game.",
    )
    logsetup.add_log_level_argument(parser)

    cfg = None
    if pre_args.config:
        from reinforcetactics.rl.config import config_to_argparse_defaults, load_config

        cfg = load_config(pre_args.config)
        parser.set_defaults(**config_to_argparse_defaults(cfg, _ARG_TO_CONFIG_PATH))

    args = parser.parse_args(argv)
    from reinforcetactics.rl.config import check_ignored_config_fields, effective_config

    if cfg is not None:
        check_ignored_config_fields(
            cfg,
            CONSUMED_CONFIG_FIELDS,
            entry_point="train_alphazero.py",
            strict=args.strict,
            algorithms=CONSUMED_ALGORITHMS,
            hints=IGNORED_FIELD_HINTS,
        )
    # The flags override the validated config's values: validate what the
    # run will actually use (a bad value is a usage error), and run with the
    # validated values as coerced (write_back).
    try:
        effective_config(cfg, args, _ARG_TO_CONFIG_PATH, write_back=True)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    return args


def build_trainer(args) -> AlphaZeroTrainer:
    """Build or resume an ``AlphaZeroTrainer`` from parsed CLI arguments."""
    if args.resume:
        logger.info("Resuming from checkpoint: %s", args.resume)
        # Preserve checkpoint's saved map_file, enabled_units, lr, architecture,
        # and iteration counter; only forward explicitly provided overrides.
        overrides: dict = {
            "num_iterations": args.iterations,
            "games_per_iteration": args.games_per_iter,
            "epochs_per_iteration": args.epochs_per_iter,
            "checkpoint_dir": args.checkpoint_dir,
        }
        if args.map_file is not None:
            overrides["map_file"] = args.map_file
        if args.enabled_units is not None:
            overrides["enabled_units"] = args.enabled_units
        if args.seed is not None:
            overrides["seed"] = args.seed
        return AlphaZeroTrainer.load_checkpoint(
            args.resume,
            device=args.device,
            **overrides,
        )

    return AlphaZeroTrainer(
        map_file=args.map_file,
        num_res_blocks=args.res_blocks,
        channels=args.channels,
        num_simulations=args.num_simulations,
        c_puct=args.c_puct,
        dirichlet_alpha=args.dirichlet_alpha,
        replay_buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_iterations=args.iterations,
        games_per_iteration=args.games_per_iter,
        epochs_per_iteration=args.epochs_per_iter,
        max_game_steps=args.max_game_steps,
        temperature_threshold=args.temperature_threshold,
        eval_games=args.eval_games,
        eval_win_threshold=args.eval_threshold,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
        enabled_units=args.enabled_units,
        seed=args.seed,
    )


def main():
    args = parse_args()
    logsetup.configure_logging(args.log_level, default="INFO")
    parent = logsetup.inherited_context()  # a launcher's seed wins
    logsetup.set_context(seed=parent.get("seed", args.seed))

    logger.info("AlphaZero Training Configuration:")
    for key, value in vars(args).items():
        if key == "log_level":  # logging's own option, not the training configuration
            continue
        logger.info("  %s: %s", key, value)

    trainer = build_trainer(args)
    # The checkpoint directory is shared between runs (no per-run directory
    # yet); the file name's timestamp and pid keep runs apart.
    logsetup.add_log_file(Path(args.checkpoint_dir) / "logs", "train")
    history = trainer.train()

    # Print summary
    if history["iteration"]:
        final_idx = -1
        logger.info("\n=== Training Complete ===")
        logger.info("Final policy loss: %.4f", history["policy_loss"][final_idx])
        logger.info("Final value loss: %.4f", history["value_loss"][final_idx])
        logger.info("Total iterations: %d", len(history["iteration"]))
        logger.info("Checkpoints saved in: %s", args.checkpoint_dir)


if __name__ == "__main__":
    main()
