"""
Tournament configuration.

This module provides a unified configuration class for tournament settings.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

from reinforcetactics.core.setup import load_map_file, startable_map_problems, validate_map
from reinforcetactics.game.bot_registry import llm_provider
from reinforcetactics.rules import unknown_unit_codes

from .bots import SCRIPTED_TOURNAMENT_TYPES, BotDescriptor, BotType
from .schedule import MapConfig

logger = logging.getLogger(__name__)

# Tournament games are 1v1.
_NUM_PLAYERS = 2


def startable_maps_in_directory(directory: str | Path, num_players: int = _NUM_PLAYERS) -> list[str]:
    """The ``*.csv`` maps in ``directory`` a new ``num_players`` game can be played on, sorted.

    A file is left out, with the reason logged, when it is not a valid map
    for the seats or when a seat owns no building: on such terrain (the
    layouts under the bundled scenario saves) nobody can recruit a unit, so
    every game would be a draw at the turn limit.
    """
    maps = []
    for path in sorted(Path(directory).glob("*.csv")):
        try:
            problems = startable_map_problems(load_map_file(path), num_players)
        except ValueError as exc:
            problems = [str(exc)]
        if problems:
            logger.warning("Skipping map %s: %s", path, "; ".join(problems))
        else:
            maps.append(str(path))
    return maps


@dataclass
class TournamentConfig:
    """
    Configuration for a tournament.

    This class holds all settings needed to run a tournament, including
    maps, game settings, and output options.

    Attributes:
        name: Tournament name
        maps: List of map configurations
        games_per_side: Games per side per matchup
        max_turns: Default maximum turns per game
        map_pool_mode: How to select maps ('all', 'cycle', 'random')
        output_dir: Directory for results and replays
        save_replays: Whether to save game replays
        replay_dir: Directory for replays (default: output_dir/replays)
        log_conversations: Enable LLM conversation logging
        conversation_log_dir: Directory for conversation logs
        should_reason: Enable LLM reasoning output
        concurrent_games: Number of concurrent games
        llm_api_delay: Delay between LLM API calls (seconds)
    """

    # Tournament identification
    name: str = "Tournament"

    # Map settings
    maps: list[MapConfig] = field(default_factory=list)
    map_pool_mode: str = "all"

    # Game settings
    games_per_side: int = 2
    max_turns: int = 500

    # Output settings
    output_dir: str = "tournament_results"
    save_replays: bool = True
    replay_dir: str | None = None

    # LLM settings
    log_conversations: bool = False
    conversation_log_dir: str | None = None
    should_reason: bool = False
    llm_api_delay: float = 1.0

    # Unit restriction settings
    enabled_units: list[str] | None = None

    # Stochastic tiebreak settings. ``rng_seed=None`` keeps every scripted
    # bot fully deterministic (every replay of the same matchup is
    # identical unless a Rogue's evade roll differs: the engine then seeds
    # each game's combat RNG from entropy and records that seed in the
    # replay -- the historical behaviour). When set, each game is
    # assigned a per-game seed derived from ``(rng_seed, game_id,
    # map_stem, bot1_name, bot2_name)`` and that seed feeds a
    # ``random.Random`` instance into each bot's constructor and the
    # game's combat RNG (the Rogue evade roll). Bots use
    # the rng to tiebreak at every sort/max/min site (see
    # ``BotUnitMixin._maybe_shuffle``), so games with the same matchup
    # produce *distinct* episodes while a re-run of the whole tournament
    # with the same ``rng_seed`` reproduces the same set of games. This
    # is the recommended setting for balance-analysis runs -- without
    # it, ``games_per_side > 1`` writes duplicate replays instead of
    # producing independent samples.
    rng_seed: int | None = None

    # Execution settings
    concurrent_games: int = 1

    def __post_init__(self):
        """Process configuration after initialization."""
        # Convert string maps to MapConfig
        processed_maps = []
        for m in self.maps:
            if isinstance(m, str):
                processed_maps.append(MapConfig(path=m, max_turns=self.max_turns))
            elif isinstance(m, dict):
                processed_maps.append(MapConfig.from_config(m, self.max_turns))
            elif isinstance(m, MapConfig):
                processed_maps.append(m)
            else:
                raise ValueError(f"Invalid map config: {m}")
        self.maps = processed_maps

        # Set default directories
        if self.replay_dir is None:
            self.replay_dir = str(Path(self.output_dir) / "replays")

        if self.log_conversations and self.conversation_log_dir is None:
            self.conversation_log_dir = str(Path(self.output_dir) / "llm_conversations")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """
        Create TournamentConfig from dictionary.

        Supports both flat config and nested 'tournament' key format.

        Args:
            data: Configuration dictionary

        Returns:
            TournamentConfig instance
        """
        # Handle nested format (docker config style)
        if "tournament" in data:
            tournament_data = data["tournament"]
            output_data = data.get("output", {})
            maps_data = data.get("maps", [])

            return cls(
                name=tournament_data.get("name", "Tournament"),
                maps=[MapConfig.from_config(m, tournament_data.get("max_turns", 500)) for m in maps_data],
                map_pool_mode=tournament_data.get("map_pool_mode", "all"),
                games_per_side=tournament_data.get("games_per_matchup", 2),
                max_turns=tournament_data.get("max_turns", 500),
                output_dir=output_data.get("results_dir", "tournament_results"),
                save_replays=tournament_data.get("save_replays", True),
                replay_dir=output_data.get("replay_dir"),
                log_conversations=tournament_data.get("log_conversations", False),
                conversation_log_dir=output_data.get("conversation_log_dir"),
                should_reason=tournament_data.get("should_reason", False),
                llm_api_delay=tournament_data.get("llm_api_delay", 1.0),
                concurrent_games=tournament_data.get("concurrent_games", 1),
                enabled_units=tournament_data.get("enabled_units"),
                rng_seed=tournament_data.get("rng_seed"),
            )

        # Handle flat format
        maps = data.get("maps", [])
        if isinstance(maps, str):
            maps = [maps]

        return cls(
            name=data.get("name", "Tournament"),
            maps=maps,
            map_pool_mode=data.get("map_pool_mode", "all"),
            games_per_side=data.get("games_per_side", 2),
            max_turns=data.get("max_turns", 500),
            output_dir=data.get("output_dir", "tournament_results"),
            save_replays=data.get("save_replays", True),
            replay_dir=data.get("replay_dir"),
            log_conversations=data.get("log_conversations", False),
            conversation_log_dir=data.get("conversation_log_dir"),
            should_reason=data.get("should_reason", False),
            llm_api_delay=data.get("llm_api_delay", 1.0),
            concurrent_games=data.get("concurrent_games", 1),
            enabled_units=data.get("enabled_units"),
            rng_seed=data.get("rng_seed"),
        )

    @classmethod
    def from_json(cls, filepath: str) -> Self:
        """
        Load configuration from JSON file.

        Args:
            filepath: Path to JSON config file

        Returns:
            TournamentConfig instance
        """
        with open(filepath, encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "name": self.name,
            "maps": [m.to_dict() for m in self.maps],
            "map_pool_mode": self.map_pool_mode,
            "games_per_side": self.games_per_side,
            "max_turns": self.max_turns,
            "output_dir": self.output_dir,
            "save_replays": self.save_replays,
            "replay_dir": self.replay_dir,
            "log_conversations": self.log_conversations,
            "conversation_log_dir": self.conversation_log_dir,
            "should_reason": self.should_reason,
            "llm_api_delay": self.llm_api_delay,
            "concurrent_games": self.concurrent_games,
            "enabled_units": self.enabled_units,
            "rng_seed": self.rng_seed,
        }

    def to_json(self, filepath: str) -> None:
        """Save configuration to JSON file."""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    def validate(self) -> list[str]:
        """
        Validate configuration.

        Returns:
            List of validation error messages (empty if valid)
        """
        errors = []

        if not self.maps:
            errors.append("At least one map is required")

        for m in self.maps:
            if not Path(m.path).exists():
                errors.append(f"Map file not found: {m.path}")
                continue
            try:
                problems = validate_map(load_map_file(m.path), _NUM_PLAYERS)
            except ValueError as exc:
                problems = [str(exc)]
            errors.extend(f"Map {m.path}: {problem}" for problem in problems)

        if self.games_per_side < 1:
            errors.append("games_per_side must be at least 1")

        if self.max_turns < 1:
            errors.append("max_turns must be at least 1")

        if self.map_pool_mode not in ("all", "cycle", "random"):
            errors.append(f"Invalid map_pool_mode: {self.map_pool_mode}")

        if self.concurrent_games < 1:
            errors.append("concurrent_games must be at least 1")

        if self.enabled_units is not None:
            invalid = unknown_unit_codes(self.enabled_units)
            if invalid:
                errors.append(f"Invalid unit types in enabled_units: {invalid}")
            if not self.enabled_units:
                errors.append("enabled_units cannot be empty")

        return errors

    def add_map(self, path: str, max_turns: int | None = None) -> Self:
        """
        Add a map to the configuration.

        Args:
            path: Path to map file
            max_turns: Optional max turns override

        Returns:
            self for chaining
        """
        self.maps.append(MapConfig(path=path, max_turns=max_turns or self.max_turns))
        return self


def parse_bots_from_config(data: dict[str, Any]) -> list[BotDescriptor]:
    """
    Parse bot configurations from config dictionary.

    Each entry's ``type`` is any name the bot registry knows
    (``BotType.parse``): a scripted bot by registry or class name, ``llm``,
    ``model`` or ``alphazero``. A scripted bot's constructor arguments go
    under ``extra_kwargs`` (``mixed``: ``easy`` / ``hard`` / ``p_hard``;
    ``random``: ``max_actions``).

    Args:
        data: Configuration dictionary with 'bots' key

    Returns:
        List of BotDescriptor objects

    Raises:
        ValueError: If an entry's type names no bot, or a scripted bot is
            given an argument it does not take.
    """
    bots = []
    bots_data = data.get("bots", [])

    for bot_config in bots_data:
        name = bot_config.get("name", "Bot")
        named_type = bot_config.get("type", "simple")
        bot_type = BotType.parse(named_type)

        if bot_type.value in SCRIPTED_TOURNAMENT_TYPES:
            bots.append(
                BotDescriptor(
                    name=name,
                    bot_type=bot_type,
                    extra_kwargs=dict(bot_config.get("extra_kwargs") or {}),
                )
            )
        elif bot_type is BotType.LLM:
            bots.append(
                BotDescriptor(
                    name=name,
                    bot_type=BotType.LLM,
                    provider=bot_config.get("provider") or llm_provider(named_type),
                    model=bot_config.get("model"),
                    temperature=bot_config.get("temperature"),
                    max_tokens=bot_config.get("max_tokens", 8000),
                )
            )
        elif bot_type is BotType.MODEL:
            bots.append(
                BotDescriptor(
                    name=name,
                    bot_type=BotType.MODEL,
                    model_path=bot_config.get("model_path"),
                )
            )
        else:
            extra = {
                k: v
                for k, v in bot_config.items()
                if k in ("num_simulations", "c_puct", "eval_batch_size", "reuse_tree", "device") and v is not None
            }
            bots.append(
                BotDescriptor(
                    name=name,
                    bot_type=BotType.ALPHAZERO,
                    model_path=bot_config.get("model_path"),
                    temperature=bot_config.get("temperature"),
                    extra_kwargs=extra,
                )
            )

    return bots
