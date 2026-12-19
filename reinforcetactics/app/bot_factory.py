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
    resolve_llm,
)
from reinforcetactics.utils.language import get_language

logger = logging.getLogger(__name__)

# Retry limits for LLM bots created for GUI games (see create_bot).
GUI_LLM_RETRY_BUDGET_S = 15.0
GUI_LLM_MAX_FAILED_TURNS = 2
# One request may take this long before it counts as a (transient) timeout.
# The library default ("auto", up to 300 s) is sized for unattended runs of
# slow reasoning models; in the GUI a hung endpoint blocked the window for
# ~15 minutes per turn. 60 s still leaves room for a slow legitimate reply.
GUI_LLM_REQUEST_TIMEOUT_S = 60.0
# Attempts guaranteed whatever the budget; fast transient failures (429/5xx)
# are still retried within GUI_LLM_RETRY_BUDGET_S after this.
GUI_LLM_MAX_RETRIES = 1


def get_player_name(bot, bot_type, model_path=None):
    """
    Get the player name for a bot.

    Args:
        bot: The bot instance
        bot_type: String identifier for bot type ('SimpleBot', 'OpenAIBot', etc.)
        model_path: Path to model file (for ModelBot)

    Returns:
        String name for the player
    """
    if bot_type in DIFFICULTY_BOTS:
        return get_language().get(f"player_config.{bot_type}")

    # For basic bots (SimpleBot, MediumBot, AdvancedBot, MasterBot), use the class name
    if bot_type in ("SimpleBot", "MediumBot", "AdvancedBot", "MasterBot"):
        return bot_type

    # For LLM bots (OpenAIBot, ClaudeBot, GeminiBot), use the model name
    if bot_type in ("OpenAIBot", "ClaudeBot", "GeminiBot"):
        return getattr(bot, "model", bot_type)

    # For ModelBot / AlphaZeroBot, use the base filename from model_path
    if bot_type in ("ModelBot", "AlphaZeroBot") and model_path:
        return Path(model_path).stem

    # Fallback to bot_type
    return bot_type


def get_player_type(bot_type):
    """
    Get the standardized player type for a bot.

    Args:
        bot_type: String identifier for bot type ('SimpleBot', 'OpenAIBot', etc.)

    Returns:
        Player type string: 'bot', 'llm', or 'rl'
    """
    return player_type(bot_type)


def create_bot(game, player_num, bot_type, settings, model_path=None):
    """
    Create a single bot instance.

    Args:
        game: The GameState instance
        player_num: The player number for this bot
        bot_type: Any identifier the bot registry knows: a scripted bot's
            class or short name ('SimpleBot', 'difficulty_medium'), an LLM
            bot ('OpenAIBot', 'ClaudeBot', 'GeminiBot'), 'ModelBot' or
            'AlphaZeroBot'
        settings: Settings instance for API keys
        model_path: Path to model file (required for ModelBot and AlphaZeroBot)

    Returns:
        Bot instance

    Raises:
        ValueError: If ``bot_type`` names no bot, or bot creation fails due
            to configuration issues
        ImportError: If required dependencies for bot type are missing
    """
    # An unknown name is an error (ValueError), not a SimpleBot: see
    # create_bots_from_config for what the GUI does about it.
    family = bot_family(bot_type)
    if family == "scripted":
        # GUI bots take no rng — they stay deterministic, matching historic
        # behavior.
        return build_scripted(bot_type, game, player=player_num)
    if family == "llm":
        provider, llm_class = resolve_llm(bot_type)
        # LLM turns run on the GUI thread, so an outage must give up quickly:
        # the library defaults (60 s of transient retries per call, 3 failed
        # turns) suit unattended tournaments but froze the window for
        # minutes. After GUI_LLM_MAX_FAILED_TURNS unanswered turns the bot
        # raises LLMBotError and InputHandler hands the seat to SimpleBot.
        return llm_class(
            game,
            player=player_num,
            api_key=settings.get_api_key(provider) or None,
            retry_budget_s=GUI_LLM_RETRY_BUDGET_S,
            max_consecutive_failed_turns=GUI_LLM_MAX_FAILED_TURNS,
            request_timeout=GUI_LLM_REQUEST_TIMEOUT_S,
            max_retries=GUI_LLM_MAX_RETRIES,
        )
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


def create_bots_from_config(game, player_configs, settings, notices=None):
    """
    Create bots based on player configurations.

    A bot that cannot be built is replaced by SimpleBot rather than aborting
    the game, whatever the reason: a missing API key or unknown type
    (ValueError), a missing optional dependency (ImportError), or a ModelBot
    whose model file has moved since the game was saved (FileNotFoundError,
    which used to escape and abort loading the save). Each replacement is
    logged as a warning and reported through ``notices``; an unknown type
    used to be replaced without either.

    Updates player_configs with:
    - 'player_name': Display name for the player
    - 'player_type': Standardized type ('human', 'bot', 'llm', 'rl')
    - For LLM bots: 'temperature' and 'max_tokens' from bot instance

    Player name sources:
    - Human players: "Human"
    - SimpleBot/MediumBot/AdvancedBot: Class name (e.g., "SimpleBot")
    - LLM bots: Model name (e.g., "gpt-5-mini-2025-08-07", "claude-sonnet-4-6")
    - ModelBot: Base filename from model_path (e.g., "agent_v1")

    Args:
        game: The GameState instance
        player_configs: List of player configuration dictionaries
        settings: Settings instance for API keys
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
                bot = create_bot(game, player_num, bot_type, settings, model_path)
                bots[player_num] = bot
                config["player_name"] = get_player_name(bot, bot_type, model_path)
                config["player_type"] = get_player_type(bot_type)

                # Add LLM-specific fields
                if config["player_type"] == "llm":
                    config["temperature"] = getattr(bot, "temperature", None)
                    config["max_tokens"] = getattr(bot, "max_tokens", None)

                logger.info("Bot created for Player %s (%s)", player_num, bot_type)
            except Exception as e:
                reason = f"missing dependency: {e}" if isinstance(e, ImportError) else str(e)
                logger.warning(
                    "Could not create %s for Player %s: %s. Falling back to SimpleBot", bot_type, player_num, reason
                )
                if notices is not None:
                    notices.append(f"Player {player_num}: {bot_type} unavailable ({reason}); using SimpleBot")
                bot = create_bot(game, player_num, "SimpleBot", settings)
                bots[player_num] = bot
                config["player_name"] = "SimpleBot"
                config["player_type"] = "bot"
        else:
            # Human player
            config["player_name"] = "Human"
            config["player_type"] = "human"

    return bots
