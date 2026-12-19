"""
Reinforce Tactics Tournament Library.

This package provides a unified tournament system for running round-robin
tournaments between bots. It supports:
- Built-in bots (SimpleBot, MediumBot, AdvancedBot, MasterBot)
- Trained model bots (Stable-Baselines3, Feudal RL, AlphaZero)
- Elo rating tracking
- Concurrent game execution
- Resume interrupted tournaments
- Results export (JSON/CSV)

Example usage:
    from reinforcetactics.tournament import (
        TournamentRunner,
        BotDescriptor,
        TournamentConfig
    )

    # Create bot descriptors
    bots = [
        BotDescriptor.simple_bot("SimpleBot"),
        BotDescriptor.medium_bot("MediumBot"),
    ]

    # Configure and run tournament
    config = TournamentConfig(
        maps=["maps/1v1/beginner.csv"],
        games_per_side=2
    )
    runner = TournamentRunner(config)
    results = runner.run(bots)
"""

from .bots import BotDescriptor, BotType, create_bot_instance
from .config import TournamentConfig, parse_bots_from_config, startable_maps_in_directory
from .elo import EloRatingSystem
from .results import (
    GameResult,
    ResultsExporter,
    TournamentResults,
)
from .runner import TournamentRunner
from .schedule import (
    MapConfig,
    ScheduledGame,
    generate_round_robin_schedule,
)

__all__ = [
    # Elo
    "EloRatingSystem",
    # Bots
    "BotDescriptor",
    "BotType",
    "create_bot_instance",
    # Scheduling
    "ScheduledGame",
    "MapConfig",
    "generate_round_robin_schedule",
    # Results
    "GameResult",
    "TournamentResults",
    "ResultsExporter",
    # Config
    "TournamentConfig",
    "parse_bots_from_config",
    "startable_maps_in_directory",
    # Runner
    "TournamentRunner",
]
