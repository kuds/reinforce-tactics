"""
Tournament runner - core execution engine.

This module provides the main TournamentRunner class that executes
tournament games and manages the overall tournament flow.
"""

import hashlib
import logging
import os
import random
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

from reinforcetactics import logsetup
from reinforcetactics.core.game_state import GameState, derive_seed
from reinforcetactics.game.bot_registry import player_type as bot_player_type
from reinforcetactics.utils.file_io import FileIO

from .bots import BotDescriptor, BotType, create_bot_instance
from .config import TournamentConfig
from .elo import EloRatingSystem
from .results import GameResult, ResultsExporter, TournamentResults
from .schedule import (
    CompletedMatchInfo,
    MapConfig,
    ScheduledGame,
    generate_round_robin_schedule,
)

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class TournamentRunner:
    """
    Runs round-robin tournaments between bots.

    This class handles:
    - Game scheduling and execution
    - Concurrent game execution (optional)
    - Progress tracking and logging
    - Results aggregation
    - Replay saving

    Example usage:
        config = TournamentConfig(
            maps=["maps/1v1/6x6_beginner.csv"],
            games_per_side=2
        )
        runner = TournamentRunner(config)
        bots = [
            BotDescriptor.simple_bot("SimpleBot"),
            BotDescriptor.medium_bot("MediumBot"),
        ]
        results = runner.run(bots)
    """

    def __init__(
        self,
        config: TournamentConfig,
        elo_system: EloRatingSystem | None = None,
    ):
        """
        Initialize tournament runner.

        Args:
            config: Tournament configuration
            elo_system: Optional EloRatingSystem (creates new one if None)
        """
        self.config = config
        self.elo_system = elo_system or EloRatingSystem()
        self.results = TournamentResults(self.elo_system)
        self.exporter = ResultsExporter(config.output_dir)

        # For concurrent execution
        self._results_lock = Lock()

        # Progress callback
        self._progress_callback: Callable[[int, int, GameResult], None] | None = None

        # Completed matches for resume support
        self._completed_matches: dict[str, list[CompletedMatchInfo]] | None = None

        # Create output directories
        self._setup_directories()

    def _setup_directories(self) -> None:
        """Create necessary output directories."""
        os.makedirs(self.config.output_dir, exist_ok=True)

        if self.config.save_replays and self.config.replay_dir:
            os.makedirs(self.config.replay_dir, exist_ok=True)

        if self.config.log_conversations and self.config.conversation_log_dir:
            os.makedirs(self.config.conversation_log_dir, exist_ok=True)

    def set_progress_callback(self, callback: Callable[[int, int, GameResult], None]) -> None:
        """
        Set a callback for progress updates.

        Args:
            callback: Function(completed, total, last_result) called after each game
        """
        self._progress_callback = callback

    def set_completed_matches(self, completed: dict[str, list[CompletedMatchInfo]]) -> None:
        """
        Set completed matches for resume support.

        Args:
            completed: Dictionary of completed matches
        """
        self._completed_matches = completed

    @logsetup.context_scope
    def run(self, bots: list[BotDescriptor]) -> TournamentResults:
        """
        Run the tournament.

        Args:
            bots: List of bot descriptors to compete

        Returns:
            TournamentResults with all game data

        Raises:
            ValueError: If less than 2 bots provided
        """
        if len(bots) < 2:
            raise ValueError("Need at least 2 bots for a tournament")

        # Validate configuration
        errors = self.config.validate()
        if errors:
            raise ValueError(f"Invalid configuration: {'; '.join(errors)}")

        # Initialize Elo ratings
        for bot in bots:
            self.elo_system.initialize_bot(bot.name)

        # Log tournament info
        self._log_tournament_start(bots)

        # Mark start time
        self.results.start()

        # Generate schedule
        schedule, skipped = generate_round_robin_schedule(
            bots=bots,
            map_configs=self.config.maps,
            games_per_side=self.config.games_per_side,
            map_pool_mode=self.config.map_pool_mode,
            completed_matches=self._completed_matches,
            rng_seed=self.config.rng_seed,
        )

        total_games = sum(len(round_games) for round_games in schedule)
        logger.info(f"Schedule: {len(schedule)} rounds, {total_games} games")
        if skipped > 0:
            logger.info(f"Skipping {skipped} already completed games")

        # Execute games
        completed_count = 0
        for round_idx, round_games in enumerate(schedule):
            if not round_games:
                continue

            map_name = round_games[0].map_config.name
            logger.info(f"\nRound {round_idx + 1}/{len(schedule)}: {map_name}")
            logger.info(f"Games in round: {len(round_games)}")

            if self.config.concurrent_games > 1:
                completed_count = self._run_round_concurrent(round_games, completed_count, total_games)
            else:
                completed_count = self._run_round_sequential(round_games, completed_count, total_games)

        # Mark end time
        self.results.finish()

        # Log final results
        self.exporter.print_standings(self.results)

        return self.results

    def _run_round_sequential(
        self,
        games: list[ScheduledGame],
        completed_count: int,
        total_games: int,
    ) -> int:
        """Run games sequentially."""
        for game in games:
            # The lines about a game, logged here, name it as its own records do.
            with logsetup.log_context(game=game.game_id):
                logger.info(f"  Game {completed_count + 1}/{total_games}: {game.bot1.name} vs {game.bot2.name}")

                result = self._execute_game(game)
                self.results.add_game_result(result)
                completed_count += 1

                logger.info(f"    Result: {result.winner_name} ({result.turns} turns)")

                if self._progress_callback:
                    self._progress_callback(completed_count, total_games, result)

        return completed_count

    def _run_round_concurrent(
        self,
        games: list[ScheduledGame],
        completed_count: int,
        total_games: int,
    ) -> int:
        """Run games concurrently and apply results in deterministic game_id order."""
        concurrency = min(self.config.concurrent_games, len(games))
        logger.info(f"  Running with {concurrency} concurrent workers")

        round_results: list[GameResult] = []
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            future_to_game = {executor.submit(self._execute_game, game): game for game in games}

            for future in as_completed(future_to_game):
                game = future_to_game[future]
                # The lines about a game, logged here, name it as its own records do.
                with logsetup.log_context(game=game.game_id):
                    try:
                        result = future.result()
                        with self._results_lock:
                            round_results.append(result)
                            completed_count += 1
                            logger.info(
                                f"  [{completed_count}/{total_games}] "
                                f"{game.bot1.name} vs {game.bot2.name}: "
                                f"{result.winner_name} ({result.turns} turns)"
                            )
                            if self._progress_callback:
                                self._progress_callback(completed_count, total_games, result)
                    except Exception as e:
                        logger.error(f"  Error in game {game.game_id}: {e}")
                        completed_count += 1

        # Apply incremental Elo updates in deterministic schedule order so
        # concurrent tournaments reproduce sequential Elo ratings exactly.
        for result in sorted(round_results, key=lambda r: r.game_id):
            self.results.add_game_result(result)

        return completed_count

    def _make_per_game_rngs(
        self,
        game_id: int,
        map_stem: str,
        bot1_name: str,
        bot2_name: str,
    ) -> tuple[random.Random | None, random.Random | None]:
        """Derive deterministic per-side ``random.Random`` instances for a game.

        Returns ``(None, None)`` when ``self.config.rng_seed`` is None,
        which keeps every scripted bot fully deterministic (the historical
        behaviour). When the tournament has a seed set, each side gets a
        seed derived from ``(rng_seed, game_id, map_stem, bot_name,
        player)`` via SHA-256, so the seed is stable across runs (re-run
        the tournament with the same config → same games) but distinct
        per game (each game samples an independent trajectory). Hashing
        with SHA-256 rather than Python's ``hash()`` matters because
        ``hash()`` is salted per process and would break reproducibility
        across runs.
        """
        seed = self.config.rng_seed
        if seed is None:
            return None, None

        def _seed_for(player: int, bot_name: str) -> int:
            key = f"{seed}|{game_id}|{map_stem}|{bot1_name}|{bot2_name}|p{player}|{bot_name}"
            digest = hashlib.sha256(key.encode("utf-8")).digest()
            # First 8 bytes -> 64-bit int. ``random.Random`` accepts any
            # int, but we mask to a sensible width for stable repr.
            return int.from_bytes(digest[:8], "big")

        return random.Random(_seed_for(1, bot1_name)), random.Random(_seed_for(2, bot2_name))

    def _engine_seed_for_game(self, game_id: int, map_stem: str, bot1_name: str, bot2_name: str) -> int | None:
        """Seed for a game's combat RNG (the Rogue evade roll), or None.

        Derived from the same inputs as the bot seeds, with its own label so
        the stream is independent of both bots'. Without it the engine rolled
        with the module-global ``random``, so a re-run with the same
        ``rng_seed`` diverged whenever a Rogue attacked into a counter, and
        concurrent games shared one stream (review persist-6). With no
        ``rng_seed`` the GameState draws its own seed from entropy; the
        replay records it either way.
        """
        if self.config.rng_seed is None:
            return None
        return derive_seed(self.config.rng_seed, game_id, map_stem, bot1_name, bot2_name, "engine")

    def _execute_game(self, scheduled_game: ScheduledGame) -> GameResult:
        """
        Execute a single scheduled game.

        Args:
            scheduled_game: Game to execute

        Returns:
            GameResult with outcome
        """
        # Every record of the game, on whichever thread plays it, names the game.
        with logsetup.log_context(game=scheduled_game.game_id):
            return self._play_game(scheduled_game)

    def _play_game(self, scheduled_game: ScheduledGame) -> GameResult:
        """Play ``scheduled_game`` to its end; see :meth:`_execute_game`."""
        bot1_desc = scheduled_game.bot1
        bot2_desc = scheduled_game.bot2
        map_config = scheduled_game.map_config

        # Set up directories for this game
        replay_path = None
        matchup_log_dir = None

        if self.config.save_replays and self.config.replay_dir:
            replay_subdir = Path(self.config.replay_dir) / map_config.stem
            replay_subdir.mkdir(parents=True, exist_ok=True)

        if self.config.log_conversations and self.config.conversation_log_dir:
            matchup_log_dir = str(
                Path(self.config.conversation_log_dir) / map_config.stem / f"{bot1_desc.name}_vs_{bot2_desc.name}"
            )
            os.makedirs(matchup_log_dir, exist_ok=True)

        # Create session ID for logging (include game_id to avoid same-second collisions)
        session_id = (
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_id{scheduled_game.game_id:04d}_{bot1_desc.name}_vs_{bot2_desc.name}"
        )

        # Check if LLM bots are involved (for API delay)
        has_llm = BotType.LLM in (bot1_desc.bot_type, bot2_desc.bot_type)
        game_state: GameState | None = None

        try:
            # Load map and create game state inside try so a bad map file
            # records an errored GameResult instead of aborting the tournament.
            map_data = FileIO.load_map(map_config.path)
            game_state = GameState(
                map_data,
                num_players=2,
                enabled_units=self.config.enabled_units,
                seed=self._engine_seed_for_game(scheduled_game.game_id, map_config.stem, bot1_desc.name, bot2_desc.name),
            )
            max_turns = map_config.max_turns or self.config.max_turns
            game_state.max_turns = max_turns

            # Per-game stochastic tiebreak seeds. When the tournament-level
            # ``rng_seed`` is None every bot stays fully deterministic and the
            # ``games_per_side > 1`` runs just write duplicate replays.
            # When it's set, derive a stable per-game seed from
            # ``(rng_seed, game_id, map_stem, bot_name)`` so:
            #   * the same tournament re-run with the same seed produces the
            #     same set of games (reproducibility), and
            #   * each game gets a distinct seed (independent samples).
            # Each side gets its own rng so bot1 and bot2 don't share state.
            bot1_rng, bot2_rng = self._make_per_game_rngs(
                scheduled_game.game_id, map_config.stem, bot1_desc.name, bot2_desc.name
            )

            # Bots are built inside the try: an LLM bot whose SDK isn't
            # installed raises ImportError here, and a missing key raises
            # ValueError. Outside it, that aborted a sequential tournament
            # (and was only logged per game in concurrent mode); inside it,
            # the game becomes an errored result like one whose bot raised
            # LLMBotError mid-game.
            bot1 = create_bot_instance(
                bot1_desc,
                game_state,
                player=1,
                log_conversations=self.config.log_conversations,
                conversation_log_dir=matchup_log_dir,
                game_session_id=session_id,
                should_reason=self.config.should_reason,
                rng=bot1_rng,
            )
            bot2 = create_bot_instance(
                bot2_desc,
                game_state,
                player=2,
                log_conversations=self.config.log_conversations,
                conversation_log_dir=matchup_log_dir,
                game_session_id=session_id,
                should_reason=self.config.should_reason,
                rng=bot2_rng,
            )
            bots = {1: bot1, 2: bot2}

            # Play the game; force end_turn if a bot returns without advancing
            # the turn so buggy bots cannot hang the tournament indefinitely.
            max_turn_iterations = max_turns * 4 + 10
            iterations = 0
            while not game_state.game_over and game_state.turn_number < max_turns:
                if iterations >= max_turn_iterations:
                    logger.warning(
                        "Game %d exceeded %d turn iterations without advancing; terminating as draw",
                        scheduled_game.game_id,
                        max_turn_iterations,
                    )
                    break
                iterations += 1
                current_player = game_state.current_player
                turn_before = game_state.turn_number
                logsetup.update_context(turn=turn_before, player=current_player)
                current_bot = bots[current_player]
                current_bot.take_turn()
                if (
                    not game_state.game_over
                    and game_state.current_player == current_player
                    and game_state.turn_number == turn_before
                ):
                    stalled_name = bot1_desc.name if current_player == 1 else bot2_desc.name
                    logger.warning(
                        "Bot '%s' (player %d) returned from take_turn() without ending turn; forcing end_turn()",
                        stalled_name,
                        current_player,
                    )
                    game_state.end_turn()

            # Determine winner
            if game_state.game_over and game_state.winner:
                winner = game_state.winner
                winner_name = bot1_desc.name if winner == 1 else bot2_desc.name
            elif game_state.turn_number >= max_turns:
                game_state.game_over = True
                winner = 0
                winner_name = "Draw"
            else:
                winner = 0
                winner_name = "Draw"

            # Save replay
            if self.config.save_replays and self.config.replay_dir:
                replay_path = self._save_replay(
                    game_state,
                    bot1_desc,
                    bot2_desc,
                    winner,
                    winner_name,
                    map_config,
                    scheduled_game.game_id,
                    bot1=bot1,
                    bot2=bot2,
                )

            # Apply LLM API delay
            if has_llm and self.config.llm_api_delay > 0:
                time.sleep(self.config.llm_api_delay)

            end_reason = game_state.end_reason
            if end_reason is None and game_state.game_over and winner == 0:
                end_reason = "max_turns_draw"

            return GameResult(
                game_id=scheduled_game.game_id,
                bot1_name=bot1_desc.name,
                bot2_name=bot2_desc.name,
                winner=winner,
                winner_name=winner_name,
                turns=game_state.turn_number,
                map_name=map_config.name,
                replay_path=replay_path,
                end_reason=end_reason,
            )

        except Exception as e:
            logger.exception("Error in game: %s", e)
            return GameResult(
                game_id=scheduled_game.game_id,
                bot1_name=bot1_desc.name,
                bot2_name=bot2_desc.name,
                winner=0,
                winner_name="Error",
                turns=game_state.turn_number if game_state is not None else 0,
                map_name=map_config.name,
                error=str(e),
            )

    def _save_replay(
        self,
        game_state: GameState,
        bot1_desc: BotDescriptor,
        bot2_desc: BotDescriptor,
        winner: int,
        winner_name: str,
        map_config: MapConfig,
        game_id: int,
        bot1: Any | None = None,
        bot2: Any | None = None,
    ) -> str:
        """Save game replay and return path."""
        # ``game_id`` is included in the filename to disambiguate multiple
        # games of the same matchup that complete within the same second.
        # Without it, the second-precision timestamp causes silent replay
        # overwrites when ``games_per_side > 1`` -- a pre-existing bug
        # that only became visible once stochastic mode produced distinct
        # games per matchup instead of identical reruns.
        replay_filename = (
            f"game_{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
            f"id{game_id:04d}_{bot1_desc.name}_vs_{bot2_desc.name}_{map_config.stem}.json"
        )
        assert self.config.replay_dir is not None
        replay_path = str(Path(self.config.replay_dir) / map_config.stem / replay_filename)

        # Inline the unpadded map data so the replay is self-contained --
        # video rendering and the replay viewer no longer need the source
        # CSV to still exist at ``map_config.path`` and the
        # balance_analysis notebook's special-case "load map from path"
        # workaround can be retired for replays produced from here on.
        initial_map = None
        try:
            initial_map = FileIO.load_map_with_metadata(map_config.path)["original_map_data"]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not inline initial_map from %s: %s", map_config.path, exc)

        # Prefer the engine's classification (set by _set_game_over). Fall
        # back to max_turns_draw when the tournament loop exited on the
        # turn check without the engine recording a reason (rare -- end_turn
        # normally sets it, but the loop's redundant turn-limit check at
        # runner.py:316 covers paths that don't go through end_turn).
        end_reason = game_state.end_reason
        if end_reason is None and game_state.game_over and winner == 0:
            end_reason = "max_turns_draw"

        from reinforcetactics import __version__ as _rt_version

        # Final-state snapshot. Used by the replay-determinism test as a
        # checksum -- after running the action log through the replay
        # player, the simulated game_state.units must match these counts
        # and HP totals or the replay diverged.
        final_units_p1 = [u for u in game_state.units if u.player == 1]
        final_units_p2 = [u for u in game_state.units if u.player == 2]

        # Capability telemetry (Step 1): scripted bots tally how often each
        # decision heuristic fired. Stored per-player in game_info so the
        # balance notebook can correlate decision frequency with outcome.
        # Bots without the BaseBot hook (or LLM/RL bots that don't record)
        # contribute an empty dict.
        def _capabilities_for(b: Any | None) -> dict[str, int]:
            if b is None:
                return {}
            getter = getattr(b, "get_capabilities_fired", None)
            if callable(getter):
                try:
                    return dict(getter())
                except Exception:  # noqa: BLE001
                    return {}
            return dict(getattr(b, "capabilities_fired", {}) or {})

        capabilities_p1 = _capabilities_for(bot1)
        capabilities_p2 = _capabilities_for(bot2)

        game_info = {
            "bot1": bot1_desc.name,
            "bot2": bot2_desc.name,
            "bot1_player": 1,
            "bot2_player": 2,
            "winner": winner,
            "winner_name": winner_name,
            "capabilities_p1": capabilities_p1,
            "capabilities_p2": capabilities_p2,
            "turns": game_state.turn_number,
            "max_turns": map_config.max_turns or self.config.max_turns,
            "map": map_config.path,
            "initial_map": initial_map,
            "game_over": game_state.game_over,
            "end_reason": end_reason,
            "winning_action_index": game_state.game_over_action_index,
            # Seed of the game's combat RNG, so the game can be re-run.
            "seed": game_state.seed,
            "library_version": _rt_version,
            "replay_schema_version": 3,
            "final_units_p1": len(final_units_p1),
            "final_units_p2": len(final_units_p2),
            "final_hp_total_p1": sum(u.health for u in final_units_p1),
            "final_hp_total_p2": sum(u.health for u in final_units_p2),
            # Structure auto-heal economics (HP restored / gold spent over
            # the game). Lets the balance notebook read the auto-heal
            # subsidy per side straight from game_info instead of
            # re-simulating the action log; also an extra determinism
            # checksum since playback re-executes end_turn.
            "heal_hp_p1": game_state.healing_totals.get(1, {}).get("hp", 0),
            "heal_gold_p1": game_state.healing_totals.get(1, {}).get("gold", 0),
            "heal_hp_p2": game_state.healing_totals.get(2, {}).get("hp", 0),
            "heal_gold_p2": game_state.healing_totals.get(2, {}).get("gold", 0),
            # The temperature is read from the bot when it has one: an LLM
            # bot drops a configured temperature its model rejects (Claude
            # Opus 4.7+, GPT-5 mini, ...), and the replay should record the
            # value the games were actually played with.
            "player_configs": [
                GameState.build_player_config(
                    player_no=1,
                    name=bot1_desc.name,
                    player_type=bot_player_type(bot1_desc.bot_type),
                    temperature=getattr(bot1, "temperature", bot1_desc.temperature),
                    max_tokens=bot1_desc.max_tokens,
                ),
                GameState.build_player_config(
                    player_no=2,
                    name=bot2_desc.name,
                    player_type=bot_player_type(bot2_desc.bot_type),
                    temperature=getattr(bot2, "temperature", bot2_desc.temperature),
                    max_tokens=bot2_desc.max_tokens,
                ),
            ],
        }

        FileIO.save_replay(game_state.action_history, game_info, replay_path)
        return replay_path

    def _log_tournament_start(self, bots: list[BotDescriptor]) -> None:
        """Log tournament start information."""
        logger.info("=" * 70)
        logger.info(f"TOURNAMENT: {self.config.name}")
        logger.info("=" * 70)

        if len(self.config.maps) == 1:
            m = self.config.maps[0]
            logger.info(f"Map: {m.path} (max_turns: {m.max_turns})")
        else:
            logger.info(f"Maps: {len(self.config.maps)}")
            for m in self.config.maps:
                logger.info(f"  - {m.path} (max_turns: {m.max_turns})")
            logger.info(f"Map Pool Mode: {self.config.map_pool_mode}")

        logger.info(f"Participants: {len(bots)}")
        for bot in bots:
            logger.info(f"  - {bot.get_display_info()}")

        logger.info(f"Games per side: {self.config.games_per_side}")

        if self.config.concurrent_games > 1:
            logger.info(f"Concurrent games: {self.config.concurrent_games}")
        if self.config.should_reason:
            logger.info("LLM Reasoning: ENABLED")
        if self.config.log_conversations:
            logger.info("Conversation Logging: ENABLED")
        if self.config.save_replays:
            logger.info("Replay Saving: ENABLED")

        logger.info("=" * 70)

    def export_results(self, timestamp: str | None = None) -> dict[str, str]:
        """
        Export results to all formats.

        Args:
            timestamp: Optional timestamp for filenames

        Returns:
            Dictionary mapping format to file path
        """
        return self.exporter.export_all(
            self.results,
            config=self.config.to_dict(),
            timestamp=timestamp,
        )
