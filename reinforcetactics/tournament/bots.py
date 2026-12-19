"""
Bot descriptors and factory for tournament participants.

This module provides a unified way to describe and create bot instances
for tournament play.
"""

import logging
import random
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from reinforcetactics.game.bot_registry import (
    DIFFICULTY_BOTS,
    bot_family,
    build_model_bot,
    build_scripted,
    canonical_name,
    is_scripted_name,
    llm_provider,
    resolve_llm,
    resolve_scripted,
    validate_scripted_kwargs,
)

if TYPE_CHECKING:
    from reinforcetactics.core.game_state import GameState

logger = logging.getLogger(__name__)


class BotType(Enum):
    """Types of bots that can participate in tournaments.

    Every scripted bot of the registry (``bot_registry.SCRIPTED_BOTS``) has a
    member whose value is its registry name, so a tournament can field the
    same opponents the RL env trains against; then ``llm``, ``model`` and
    ``alphazero``.
    """

    SIMPLE = "simple"
    MEDIUM = "medium"
    ADVANCED = "advanced"
    MASTER = "master"
    MIXED = "mixed"
    RANDOM = "random"
    BALANCED_RANDOM = "balanced_random"
    NOOP = "noop"
    DIFFICULTY_BEGINNER = "difficulty_beginner"
    DIFFICULTY_MEDIUM = "difficulty_medium"
    DIFFICULTY_ADVANCED = "difficulty_advanced"
    DIFFICULTY_MASTER = "difficulty_master"
    LLM = "llm"
    MODEL = "model"
    ALPHAZERO = "alphazero"

    @classmethod
    def parse(cls, value: Any) -> Self:
        """The member any identifier the bot registry knows stands for.

        Besides the members' own values this takes what the GUI and the RL
        env take: the alias ``bot``, class names (``SimpleBot``,
        ``ModelBot``, ``ClaudeBot``) and any letter case.

        Raises:
            ValueError: If ``value`` names no bot (``Unknown bot type: ...``).
        """
        if isinstance(value, cls):
            return value
        family = bot_family(value)
        return cls(canonical_name(value) if family == "scripted" else family)


SCRIPTED_TOURNAMENT_TYPES = tuple(member.value for member in BotType if is_scripted_name(member))


@dataclass
class BotDescriptor:
    """
    Describes a bot that can participate in a tournament.

    This is a lightweight descriptor that holds configuration for creating
    bot instances. The actual bot is created lazily when needed.

    Attributes:
        name: Display name for the bot
        bot_type: Type of bot (simple, medium, advanced, llm, model)
        model: For LLM bots, the model name (e.g., "gpt-4")
        provider: For LLM bots, the provider (openai, anthropic, google)
        model_path: For model bots, path to the trained model
        temperature: For LLM bots, sampling temperature
        max_tokens: For LLM bots, max tokens in response
        api_key: Optional API key (if not using environment variables)
        extra_kwargs: Additional keyword arguments for the bot's constructor.
            For a scripted bot they are checked here, when the descriptor is
            made (``bot_registry.validate_scripted_kwargs``), e.g.
            ``{"easy": "simple", "hard": "medium", "p_hard": 0.5}`` for
            ``mixed`` or ``{"max_actions": 10}`` for ``random``.
    """

    name: str
    bot_type: BotType
    model: str | None = None
    provider: str | None = None
    model_path: str | None = None
    temperature: float | None = None
    max_tokens: int = 8000
    api_key: str | None = None
    extra_kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate the descriptor after initialization."""
        if not isinstance(self.bot_type, BotType):
            named = self.bot_type
            self.bot_type = BotType.parse(named)
            if self.bot_type is BotType.LLM and self.provider is None:
                # "ClaudeBot" names its provider; plain "llm" does not.
                self.provider = llm_provider(named)
        if is_scripted_name(self.bot_type):
            # A kwarg the bot does not take used to be dropped without a word.
            validate_scripted_kwargs(self.bot_type, self.extra_kwargs)

    @classmethod
    def simple_bot(cls, name: str = "SimpleBot") -> Self:
        """Create a SimpleBot descriptor."""
        return cls(name=name, bot_type=BotType.SIMPLE)

    @classmethod
    def medium_bot(cls, name: str = "MediumBot") -> Self:
        """Create a MediumBot descriptor."""
        return cls(name=name, bot_type=BotType.MEDIUM)

    @classmethod
    def advanced_bot(cls, name: str = "AdvancedBot") -> Self:
        """Create an AdvancedBot descriptor."""
        return cls(name=name, bot_type=BotType.ADVANCED)

    @classmethod
    def master_bot(cls, name: str = "MasterBot") -> Self:
        """Create a MasterBot descriptor."""
        return cls(name=name, bot_type=BotType.MASTER)

    @classmethod
    def llm_bot(
        cls,
        name: str,
        provider: str,
        model: str,
        temperature: float | None = None,
        max_tokens: int = 8000,
        api_key: str | None = None,
        **kwargs,
    ) -> Self:
        """
        Create an LLM bot descriptor.

        Args:
            name: Display name
            provider: LLM provider (openai, anthropic, google)
            model: Model name (e.g., "gpt-5-mini-2025-08-07", "claude-sonnet-4-6")
            temperature: Sampling temperature
            max_tokens: Max response tokens
            api_key: Optional API key
            **kwargs: Additional arguments passed to bot
        """
        return cls(
            name=name,
            bot_type=BotType.LLM,
            provider=provider,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key,
            extra_kwargs=kwargs,
        )

    @classmethod
    def model_bot(cls, name: str, model_path: str) -> Self:
        """
        Create a trained model bot descriptor.

        Args:
            name: Display name
            model_path: Path to the trained model file
        """
        return cls(name=name, bot_type=BotType.MODEL, model_path=model_path)

    @classmethod
    def alphazero_bot(
        cls,
        name: str,
        model_path: str,
        *,
        num_simulations: int = 100,
        temperature: float = 0.0,
        **kwargs,
    ) -> Self:
        """
        Create an AlphaZero bot descriptor.

        Args:
            name: Display name
            model_path: Path to the trained AlphaZero ``.pt`` checkpoint
            num_simulations: MCTS simulations per move
            temperature: Action selection temperature (0 = greedy)
            **kwargs: Additional arguments passed to :class:`AlphaZeroBot`
        """
        extra = dict(kwargs)
        if num_simulations != 100:
            extra["num_simulations"] = num_simulations
        return cls(
            name=name,
            bot_type=BotType.ALPHAZERO,
            model_path=model_path,
            temperature=temperature if temperature != 0.0 else None,
            extra_kwargs=extra,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """
        Create BotDescriptor from dictionary.

        Args:
            data: Dictionary with bot configuration

        Returns:
            BotDescriptor instance
        """
        bot_type = data.get("type", data.get("bot_type", "simple"))
        return cls(
            name=data["name"],
            bot_type=bot_type,
            model=data.get("model"),
            provider=data.get("provider"),
            model_path=data.get("model_path"),
            temperature=data.get("temperature"),
            max_tokens=data.get("max_tokens", 8000),
            api_key=data.get("api_key"),
            extra_kwargs=data.get("extra_kwargs", {}),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        result: dict[str, Any] = {
            "name": self.name,
            "type": self.bot_type.value,
        }
        if self.model:
            result["model"] = self.model
        if self.provider:
            result["provider"] = self.provider
        if self.model_path:
            result["model_path"] = self.model_path
        if self.temperature is not None:
            result["temperature"] = self.temperature
        if self.max_tokens != 8000:
            result["max_tokens"] = self.max_tokens
        if self.extra_kwargs:
            result["extra_kwargs"] = self.extra_kwargs
        return result

    def get_display_info(self) -> str:
        """Get a human-readable description of the bot."""
        if self.bot_type == BotType.LLM:
            model_str = f" ({self.model})" if self.model else ""
            temp_str = f" [temp={self.temperature}]" if self.temperature else ""
            return f"{self.name}: {self.provider}{model_str}{temp_str}"
        elif self.bot_type == BotType.ALPHAZERO:
            return f"{self.name}: AlphaZero ({self.model_path})"
        elif self.bot_type == BotType.MODEL:
            return f"{self.name}: Model ({self.model_path})"
        elif self.bot_type.value in DIFFICULTY_BOTS:
            return f"{self.name}: {self.bot_type.value.removeprefix('difficulty_').title()}"
        else:
            return f"{self.name}: {resolve_scripted(self.bot_type).__name__}"

    def __repr__(self) -> str:
        return f"BotDescriptor(name={self.name!r}, type={self.bot_type.value!r})"


def create_bot_instance(
    descriptor: BotDescriptor,
    game_state: "GameState",
    player: int,
    log_conversations: bool = False,
    conversation_log_dir: str | None = None,
    game_session_id: str | None = None,
    should_reason: bool = False,
    rng: random.Random | None = None,
) -> Any:
    """
    Create a bot instance from a descriptor.

    Args:
        descriptor: Bot descriptor
        game_state: Game state instance
        player: Player number (1 or 2)
        log_conversations: Enable conversation logging for LLM bots
        conversation_log_dir: Directory for conversation logs
        game_session_id: Unique session ID for logging
        should_reason: Enable reasoning output for LLM bots
        rng: Optional ``random.Random`` for stochastic tiebreaking on
            scripted bots. ``None`` (default) keeps the bot fully
            deterministic. LLM/RL bots ignore this argument.

    Returns:
        Bot instance ready to play

    Raises:
        ValueError: If the descriptor lacks what its type needs (a provider,
            a model path) or names an unknown LLM provider
        ImportError: If required package is not installed
    """
    bot_type = descriptor.bot_type

    if is_scripted_name(bot_type):
        return build_scripted(bot_type, game_state, player=player, rng=rng, **descriptor.extra_kwargs)

    elif bot_type == BotType.LLM:
        return _create_llm_bot(
            descriptor,
            game_state,
            player,
            log_conversations,
            conversation_log_dir,
            game_session_id,
            should_reason,
        )

    elif bot_type == BotType.ALPHAZERO:
        from reinforcetactics.game.alphazero_bot import AlphaZeroBot

        if not descriptor.model_path:
            raise ValueError(f"AlphaZero bot {descriptor.name} requires model_path")
        az_kwargs: dict[str, Any] = dict(descriptor.extra_kwargs)
        if descriptor.temperature is not None:
            az_kwargs.setdefault("temperature", descriptor.temperature)
        return AlphaZeroBot(game_state, player, model_path=descriptor.model_path, **az_kwargs)

    else:
        # BotType.MODEL: an SB3, Feudal RL or AlphaZero file; the registry
        # picks the class that plays it.
        if not descriptor.model_path:
            raise ValueError(f"Model bot {descriptor.name} requires model_path")
        return build_model_bot(game_state, player, descriptor.model_path, **descriptor.extra_kwargs)


def _create_llm_bot(
    descriptor: BotDescriptor,
    game_state: "GameState",
    player: int,
    log_conversations: bool,
    conversation_log_dir: str | None,
    game_session_id: str | None,
    should_reason: bool,
) -> Any:
    """Create an LLM bot instance."""
    provider = descriptor.provider

    if not provider:
        raise ValueError(f"LLM bot {descriptor.name} requires provider")

    # Build kwargs for bot creation
    kwargs = {
        "game_state": game_state,
        "player": player,
        "model": descriptor.model,
        "max_tokens": descriptor.max_tokens,
        "should_reason": should_reason,
        "log_conversations": log_conversations,
        "conversation_log_dir": conversation_log_dir,
        "game_session_id": game_session_id,
    }

    if descriptor.temperature is not None:
        kwargs["temperature"] = descriptor.temperature

    if descriptor.api_key:
        kwargs["api_key"] = descriptor.api_key

    # Add any extra kwargs
    kwargs.update(descriptor.extra_kwargs)

    _, llm_class = resolve_llm(provider)  # ValueError for an unknown provider
    return llm_class(**kwargs)


def discover_builtin_bots(include_difficulty_tiers: bool = False) -> list[BotDescriptor]:
    """
    Discover the historical comparison roster, optionally adding the four GUI levels.
    """
    bots = [
        BotDescriptor.simple_bot("SimpleBot"),
        BotDescriptor.medium_bot("MediumBot"),
        BotDescriptor.advanced_bot("AdvancedBot"),
        BotDescriptor.master_bot("MasterBot"),
    ]
    if include_difficulty_tiers:
        bots.extend(
            BotDescriptor(name=name.removeprefix("difficulty_").title(), bot_type=BotType(name)) for name in DIFFICULTY_BOTS
        )
    return bots


def discover_llm_bots(
    test_keys: bool = True,
    log_conversations: bool = False,
    conversation_log_dir: str | None = None,
) -> list[BotDescriptor]:
    """
    Discover available LLM bots based on configured API keys.

    Args:
        test_keys: If True, test API keys before adding bots
        log_conversations: Enable conversation logging
        conversation_log_dir: Directory for logs

    Returns:
        List of BotDescriptors for available LLM bots
    """
    from reinforcetactics.utils.settings import get_settings

    bots = []
    settings = get_settings()

    # Check OpenAI
    openai_key = settings.get_api_key("openai")
    if openai_key:
        if not test_keys or _test_openai_key(openai_key):
            bots.append(
                BotDescriptor.llm_bot(
                    name="OpenAIBot",
                    provider="openai",
                    model="gpt-5-mini-2025-08-07",
                    api_key=openai_key,
                )
            )
            logger.info("Discovered OpenAIBot")

    # Check Anthropic
    anthropic_key = settings.get_api_key("anthropic")
    if anthropic_key:
        if not test_keys or _test_anthropic_key(anthropic_key):
            bots.append(
                BotDescriptor.llm_bot(
                    name="ClaudeBot",
                    provider="anthropic",
                    model="claude-haiku-4-5-20251001",
                    api_key=anthropic_key,
                )
            )
            logger.info("Discovered ClaudeBot")

    # Check Google
    google_key = settings.get_api_key("google")
    if google_key:
        if not test_keys or _test_google_key(google_key):
            bots.append(
                BotDescriptor.llm_bot(
                    name="GeminiBot",
                    provider="google",
                    model="gemini-2.5-flash",
                    api_key=google_key,
                )
            )
            logger.info("Discovered GeminiBot")

    return bots


def discover_model_bots(models_dir: str, test_models: bool = True) -> list[BotDescriptor]:
    """
    Discover trained model bots from a directory.

    Args:
        models_dir: Directory containing model files. ``.zip`` files
            (Stable-Baselines3 PPO/MaskablePPO/A2C/DQN) and Feudal RL ``.pt``
            checkpoints become ``BotType.MODEL`` descriptors, while AlphaZero
            ``.pt`` checkpoints are detected by payload and returned as
            ``BotType.ALPHAZERO`` descriptors.
        test_models: If True, test that models can be loaded

    Returns:
        List of BotDescriptors for valid model bots
    """
    bots: list[BotDescriptor] = []
    models_path = Path(models_dir)

    if not models_path.exists():
        logger.warning(f"Models directory not found: {models_dir}")
        return bots

    model_files = sorted(models_path.glob("*.zip")) + sorted(models_path.glob("*.pt"))

    for model_file in model_files:
        if model_file.suffix == ".pt":
            kind = "unknown"
            ckpt = None
            try:
                from reinforcetactics.rl.saved_policy import inspect_pt_checkpoint

                kind, ckpt = inspect_pt_checkpoint(model_file)
            except Exception as e:
                if test_models:
                    logger.warning(f"Failed to inspect .pt checkpoint {model_file.name}: {e}")
                    continue

            if kind == "alphazero":
                if not test_models or _test_alphazero_file(model_file, preloaded_ckpt=ckpt):
                    bot_name = f"AlphaZero_{model_file.stem}"
                    bots.append(BotDescriptor.alphazero_bot(bot_name, str(model_file)))
                    logger.info(f"Discovered AlphaZero bot: {bot_name}")
            elif kind == "feudal" or not test_models:
                if not test_models or _test_model_file(model_file, preloaded_ckpt=ckpt):
                    bot_name = f"Model_{model_file.stem}"
                    bots.append(BotDescriptor.model_bot(bot_name, str(model_file)))
                    logger.info(f"Discovered model bot: {bot_name}")
            else:
                logger.warning(f"Skipping unrecognized .pt checkpoint {model_file.name}")
            continue

        if not test_models or _test_model_file(model_file):
            bot_name = f"Model_{model_file.stem}"
            bots.append(BotDescriptor.model_bot(bot_name, str(model_file)))
            logger.info(f"Discovered model bot: {bot_name}")

    return bots


def discover_all_bots(
    models_dir: str | None = None,
    test_keys: bool = True,
    test_models: bool = True,
    include_llm: bool = True,
    include_models: bool = True,
    include_difficulty_tiers: bool = False,
) -> list[BotDescriptor]:
    """
    Discover all available bots.

    Args:
        models_dir: Directory for trained models
        test_keys: Test API keys before adding LLM bots
        test_models: Test model files before adding model bots
        include_llm: Include LLM bots in discovery
        include_models: Include model bots in discovery
        include_difficulty_tiers: Include the four GUI difficulty levels

    Returns:
        List of all discovered BotDescriptors
    """
    bots = discover_builtin_bots(include_difficulty_tiers=include_difficulty_tiers)

    if include_llm:
        bots.extend(discover_llm_bots(test_keys=test_keys))

    if include_models and models_dir:
        bots.extend(discover_model_bots(models_dir, test_models=test_models))

    logger.info(f"Discovered {len(bots)} bots total")
    return bots


def _test_openai_key(api_key: str) -> bool:
    """Test if OpenAI API key is valid."""
    try:
        import openai

        client = openai.OpenAI(api_key=api_key)
        client.models.list()
        return True
    except Exception as e:
        logger.warning(f"OpenAI API key test failed: {e}")
        return False


def _test_anthropic_key(api_key: str) -> bool:
    """Test if Anthropic API key is valid."""
    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        # Building the client sends nothing; list the models (free) so that a bad key fails here.
        client.models.list()
        return True
    except Exception as e:
        logger.warning(f"Anthropic API key test failed: {e}")
        return False


def _test_google_key(api_key: str) -> bool:
    """Test if Google API key is valid."""
    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        # Attempt a lightweight API call to verify the key
        client.models.get(model="gemini-2.5-flash")
        return True
    except Exception as e:
        logger.warning(f"Google API key test failed: {e}")
        return False


def _test_alphazero_file(model_path: Path, preloaded_ckpt: dict[str, Any] | None = None) -> bool:
    """Test if an AlphaZero ``.pt`` checkpoint can be loaded into ``AlphaZeroNet``."""
    try:
        from reinforcetactics.game.alphazero_bot import AlphaZeroBot

        net, _ = AlphaZeroBot.load_network_from_checkpoint(
            preloaded_ckpt if preloaded_ckpt is not None else model_path,
            device="cpu",
        )
        return net is not None
    except Exception as e:
        logger.warning(f"Failed to load AlphaZero model {model_path.name}: {e}")
        return False


def _test_model_file(model_path: Path, preloaded_ckpt: dict[str, Any] | None = None) -> bool:
    """Test if a model file can be loaded.

    Both SB3 ``.zip`` files (set ``bot.model``) and feudal ``.pt`` files
    (set ``bot.feudal_agent``) are valid — the bot exposes ``is_feudal``
    so we accept either. Mismatched grid dims are a load-time error and
    will be reported in the warning log.
    """
    try:
        from reinforcetactics.core.setup import GameSetup, new_game
        from reinforcetactics.game.model_bot import ModelBot

        # Create a dummy game state for testing. The map file just needs to
        # exist and be 1v1; ``beginner.csv`` is a 6x6 starter, found from
        # any working directory of a source checkout.
        dummy_state = new_game(GameSetup(map_file="maps/1v1/beginner.csv"))

        kwargs: dict[str, Any] = {"model_path": str(model_path)}
        if preloaded_ckpt is not None:
            kwargs["preloaded_feudal_ckpt"] = preloaded_ckpt
        bot = ModelBot(dummy_state, player=2, **kwargs)
        return bot.model is not None or bot.is_feudal
    except Exception as e:
        logger.warning(f"Failed to load model {model_path.name}: {e}")
        return False
