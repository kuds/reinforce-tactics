"""
Bot Factory for Reinforce Tactics.

This module provides factory functions for creating bot instances,
eliminating duplication between start_new_game() and load_saved_game().
"""

import logging
from pathlib import Path

from reinforcetactics.game.bot_registry import (
    DIFFICULTY_BOTS,
    bot_family,
    build_model_bot,
    build_scripted,
    player_type,
)
from reinforcetactics.utils.language import get_language

logger = logging.getLogger(__name__)


def get_player_name(bot, bot_type, model_path=None):
    """
    Get the player name for a bot.

    Args:
        bot: The bot instance
        bot_type: String identifier for bot type ('SimpleBot', 'ModelBot', etc.)
        model_path: Path to model file (for ModelBot)

    Returns:
        String name for the player
    """
    if bot_type in DIFFICULTY_BOTS:
        return get_language().get(f"player_config.{bot_type}")

    # For basic bots (SimpleBot, MediumBot, AdvancedBot, MasterBot), use the class name
    if bot_type in ("SimpleBot", "MediumBot", "AdvancedBot", "MasterBot"):
        return bot_type

    # For ModelBot / AlphaZeroBot, use the base filename from model_path
    if bot_type in ("ModelBot", "AlphaZeroBot") and model_path:
        return Path(model_path).stem

    # Fallback to bot_type
    return bot_type


def get_player_type(bot_type):
    """
    Get the standardized player type for a bot.

    Args:
        bot_type: String identifier for bot type ('SimpleBot', 'ModelBot', etc.)

    Returns:
        Player type string: 'bot' or 'rl'
    """
    return player_type(bot_type)


def create_bot(game, player_num, bot_type, model_path=None):
    """
    Create a single bot instance.

    Args:
        game: The GameState instance
        player_num: The player number for this bot
        bot_type: Any identifier the bot registry knows: a scripted bot's
            class or short name ('SimpleBot', 'difficulty_medium'),
            'ModelBot' or 'AlphaZeroBot'
        model_path: Path to model file (required for ModelBot and AlphaZeroBot)

    Returns:
        Bot instance

    Raises:
        ValueError: If ``bot_type`` names no bot (the removed LLM bots, such
            as 'ClaudeBot', included), or bot creation fails due to
            configuration issues
        ImportError: If required dependencies for bot type are missing
    """
    # An unknown name is an error (ValueError), not a SimpleBot: see
    # create_bots_from_config for what the GUI does about it.
    family = bot_family(bot_type)
    if family == "scripted":
        # GUI bots take no rng — they stay deterministic, matching historic
        # behavior.
        return build_scripted(bot_type, game, player=player_num)
    if family == "alphazero":
        from reinforcetactics.game.alphazero_bot import AlphaZeroBot

        if not model_path:
            raise ValueError("model_path is required for AlphaZeroBot")
        return AlphaZeroBot(game, player=player_num, model_path=model_path)
    # A trained model: SB3 (.zip), Feudal RL (.pt) or AlphaZero (.pt), told
    # apart by the registry so Custom Model selection takes any of them.
    if not model_path:
        raise ValueError("model_path is required for ModelBot")
    return build_model_bot(game, player_num, model_path)


def create_bots_from_config(game, player_configs, notices=None):
    """
    Create bots based on player configurations.

    A bot that cannot be built is replaced by SimpleBot rather than aborting
    the game, whatever the reason: an unknown type, such as an LLM bot in a
    save made before they were removed (ValueError), a missing optional
    dependency (ImportError), or a ModelBot whose model file has moved
    since the game was saved (FileNotFoundError,
    which used to escape and abort loading the save). Each replacement is
    logged as a warning and reported through ``notices``; an unknown type
    used to be replaced without either.

    Updates player_configs with:
    - 'player_name': Display name for the player
    - 'player_type': Standardized type ('human', 'bot', 'rl')

    Player name sources:
    - Human players: "Human"
    - SimpleBot/MediumBot/AdvancedBot: Class name (e.g., "SimpleBot")
    - ModelBot: Base filename from model_path (e.g., "agent_v1")

    Args:
        game: The GameState instance
        player_configs: List of player configuration dictionaries
        notices: Optional list that receives one player-facing message per
            fallback, so the GUI can show it on screen (the log is invisible
            to a GUI player).

    Returns:
        Dictionary mapping player numbers to bot instances
    """
    bots = {}

    if not player_configs:
        return bots

    for i, config in enumerate(player_configs):
        player_num = i + 1
        if config["type"] == "computer":
            bot_type = config.get("bot_type", "SimpleBot")
            model_path = config.get("model_path", None)
            try:
                bot = create_bot(game, player_num, bot_type, model_path)
                bots[player_num] = bot
                config["player_name"] = get_player_name(bot, bot_type, model_path)
                config["player_type"] = get_player_type(bot_type)
                logger.info("Bot created for Player %s (%s)", player_num, bot_type)
            except Exception as e:
                reason = f"missing dependency: {e}" if isinstance(e, ImportError) else str(e)
                logger.warning(
                    "Could not create %s for Player %s: %s. Falling back to SimpleBot", bot_type, player_num, reason
                )
                if notices is not None:
                    notices.append(f"Player {player_num}: {bot_type} unavailable ({reason}); using SimpleBot")
                bot = create_bot(game, player_num, "SimpleBot")
                bots[player_num] = bot
                config["player_name"] = "SimpleBot"
                config["player_type"] = "bot"
        else:
            # Human player
            config["player_name"] = "Human"
            config["player_type"] = "human"

    return bots
