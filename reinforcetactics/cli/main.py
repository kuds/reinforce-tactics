"""
Reinforce Tactics - Main Entry Point

A turn-based strategy game with reinforcement learning capabilities.

Usage:
    # Train with Stable-Baselines3 (PPO)
    python main.py --mode train --algorithm ppo --timesteps 100000

    # Evaluate trained agent
    python main.py --mode evaluate --model models/ppo_final.zip --episodes 10

    # Play manually (GUI mode)
    python main.py --mode play

    # View training stats
    python main.py --mode stats
"""

import argparse
import sys

from reinforcetactics import logsetup
from reinforcetactics.cli.commands import evaluate_mode, play_mode, stats_mode, train_mode
from reinforcetactics.game.bot_registry import accepted_names
from reinforcetactics.utils.dependency_checker import check_dependencies

# Log level when neither --log-level nor RT_LOG_LEVEL names one. Training logs
# its progress; evaluate and stats print their results and log only problems.
# Play shows warnings on the console and keeps INFO in its log file.
LOG_DEFAULTS = {"train": "INFO", "evaluate": "WARNING", "play": "INFO", "stats": "WARNING"}


def main():
    """Main entry point."""
    # Before the settings load, so what they log is formatted (and kept for the
    # play log); set up again below once --mode and --log-level are known.
    logsetup.configure_logging(default="INFO", console_level="WARNING")

    # Initialize settings
    from reinforcetactics.utils.language import get_language
    from reinforcetactics.utils.settings import get_settings

    settings = get_settings()
    _ = get_language()  # Initialize language system

    # Ensure all directories exist
    settings.ensure_directories()

    parser = argparse.ArgumentParser(
        description="Reinforce Tactics - Play, train single-opponent baselines, and evaluate checkpoints",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train PPO agent
  python main.py --mode train --algorithm ppo --timesteps 100000

  # Evaluate trained model
  python main.py --mode evaluate --model models/ppo_final.zip --episodes 20

  # Play manually
  python main.py --mode play

  # View stats
  python main.py --mode stats
        """,
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="play",
        choices=["train", "evaluate", "play", "stats"],
        help="Mode: train, evaluate, play, or stats",
    )

    # Training arguments
    parser.add_argument(
        "--algorithm", type=str, default="ppo", choices=["ppo", "a2c", "dqn"], help="RL algorithm for training"
    )
    parser.add_argument("--timesteps", type=int, default=100000, help="Total training timesteps")
    # Every scripted bot the registry knows. 'self' is not offered: this path
    # builds a bare StrategyGameEnv with no self-play wrapper, where 'self'
    # meant no opponent at all (use scripts/train/train_self_play.py).
    parser.add_argument(
        "--opponent",
        type=str,
        default=None,
        choices=accepted_names(),
        help="Single scripted training opponent, or override the saved evaluation opponent",
    )
    parser.add_argument("--map-file", type=str, default=None, help="Path to map file (None for random)")
    parser.add_argument("--model-name", type=str, default=None, help="Name for saved model")

    # Reward shaping
    parser.add_argument("--reward-income", type=float, default=0.0, help="Reward coefficient for income difference")
    parser.add_argument("--reward-units", type=float, default=0.0, help="Reward coefficient for unit advantage")
    parser.add_argument("--reward-structures", type=float, default=0.0, help="Reward coefficient for structure control")

    # Evaluation arguments
    parser.add_argument("--model", type=str, default=None, help="Path to model for evaluation")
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
    if args.mode == "train":
        args.opponent = args.opponent or "bot"
        train_mode(args)
    elif args.mode == "evaluate":
        evaluate_mode(args)
    elif args.mode == "play":
        logsetup.add_log_file(settings.get_path("logs"), "play")  # logs/ unless settings.json names paths.logs
        play_mode(args)
    elif args.mode == "stats":
        stats_mode(args)

    print("\n✅ Done!\n")


if __name__ == "__main__":
    main()
