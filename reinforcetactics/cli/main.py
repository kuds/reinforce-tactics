"""
Reinforce Tactics - Main Entry Point

A turn-based strategy game with reinforcement learning capabilities.

Usage:
    # Play manually (GUI mode)
    python main.py --mode play

    # Evaluate a trained checkpoint with the settings its run recorded
    python main.py --mode evaluate --model runs/bootstrap/final_model.zip --episodes 10

    # List the models, checkpoints and TensorBoard logs in the working directory
    python main.py --mode stats

Training is not a mode of this command: scripts/train/train_bootstrap.py trains
(start with ``--config configs/ppo/maskable_ppo.yaml``).
"""

import argparse
import sys

from reinforcetactics import logsetup
from reinforcetactics.cli.commands import evaluate_mode, play_mode, stats_mode
from reinforcetactics.game.bot_registry import accepted_names
from reinforcetactics.utils.dependency_checker import check_dependencies

# Log level when neither --log-level nor RT_LOG_LEVEL names one. Evaluate and
# stats print their results and log only problems. Play shows warnings on the
# console and keeps INFO in its log file.
LOG_DEFAULTS = {"evaluate": "WARNING", "play": "INFO", "stats": "WARNING"}


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Reinforce Tactics - Play the game and evaluate trained checkpoints",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Play manually
  python main.py --mode play

  # Evaluate a trained checkpoint
  python main.py --mode evaluate --model runs/bootstrap/final_model.zip --episodes 20

  # View stats
  python main.py --mode stats

Training lives in scripts/train/train_bootstrap.py (start with
--config configs/ppo/maskable_ppo.yaml); this command has no train mode.
        """,
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="play",
        choices=["evaluate", "play", "stats"],
        help="Mode: evaluate, play, or stats",
    )

    # Evaluation arguments
    parser.add_argument("--model", type=str, default=None, help="Path to model for evaluation")
    # Every scripted bot the registry knows. 'self' is not offered: a
    # standalone evaluation needs a scripted opponent.
    parser.add_argument(
        "--opponent",
        type=str,
        default=None,
        choices=accepted_names(),
        help="Evaluate against this scripted opponent instead of the one the run recorded",
    )
    parser.add_argument("--map-file", type=str, default=None, help="Evaluate on this map instead of the one the run recorded")
    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation episodes")
    parser.add_argument("--seed", type=int, help="First evaluation episode seed")
    parser.add_argument("--save-replays", action="store_true", help="Save evaluation games to replays/")
    parser.add_argument("--render", action="store_true", help="Render during evaluation")
    logsetup.add_log_level_argument(parser)

    args = parser.parse_args()
    play = args.mode == "play"
    logsetup.configure_logging(
        args.log_level, default=LOG_DEFAULTS[args.mode], console_level="WARNING" if play else None, log_file=play
    )

    # Pygame is optional for headless training and evaluation.
    if (args.mode == "play" or (args.mode == "evaluate" and args.render)) and not check_dependencies():
        sys.exit(1)

    # Route to appropriate mode
    if args.mode == "evaluate":
        evaluate_mode(args)
    elif args.mode == "play":
        # Only play reads settings.json; the other modes never load it.
        from reinforcetactics.utils.settings import get_settings

        logsetup.add_log_file(get_settings().get("paths.logs", "logs"), "play")
        play_mode(args)
    elif args.mode == "stats":
        stats_mode(args)

    print("\n✅ Done!\n")


if __name__ == "__main__":
    main()
