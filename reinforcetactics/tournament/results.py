"""
Tournament results handling and export.

This module provides classes for tracking game results and exporting
tournament data to various formats (JSON, CSV).
"""

import json
import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from reinforcetactics.experiments.stats import wilson_interval

from .elo import EloRatingSystem

logger = logging.getLogger(__name__)


def _compute_bradley_terry(
    bot_names: list[str],
    matchups: dict[str, dict[str, int]],
    *,
    prior: float = 1.0,
    iterations: int = 10_000,
    tol: float = 1e-10,
) -> dict[str, dict[str, float]]:
    """Order-invariant Bradley-Terry ratings on the Elo scale (centered at 0).

    Fits strengths by Hunter's (2004) MM algorithm with ``2 * prior`` virtual
    games against a strength-1 anchor and computes centered standard errors
    from the full projected inverse Fisher information matrix ``P H^+ P``.
    """
    n_players = len(bot_names)
    if n_players == 0:
        return {}
    index = {name: i for i, name in enumerate(bot_names)}
    n_ij = [[0.0] * n_players for _ in range(n_players)]
    wins = [prior] * n_players
    for key, stats in matchups.items():
        bot1, bot2 = key.split("|", 1)
        if bot1 not in index or bot2 not in index or bot1 == bot2:
            continue
        i, j = index[bot1], index[bot2]
        w1 = int(stats.get("bot1_wins", 0))
        w2 = int(stats.get("bot2_wins", 0))
        d = int(stats.get("draws", 0))
        n = w1 + w2 + d
        if n <= 0:
            continue
        n_ij[i][j] += n
        n_ij[j][i] += n
        wins[i] += w1 + 0.5 * d
        wins[j] += w2 + 0.5 * d

    strength = [1.0] * n_players
    for _ in range(iterations):
        new: list[float] = []
        for i in range(n_players):
            denom = 2.0 * prior / (strength[i] + 1.0)
            denom += sum(n_ij[i][j] / (strength[i] + strength[j]) for j in range(n_players) if n_ij[i][j])
            new.append(wins[i] / denom if denom > 0 else strength[i])
        delta = max(abs(math.log(x) - math.log(y)) for x, y in zip(new, strength, strict=True))
        strength = new
        if delta < tol:
            break

    scale = 400.0 / math.log(10.0)
    raw_elo = [scale * math.log(s) for s in strength]
    mean_elo = sum(raw_elo) / n_players
    centered = [e - mean_elo for e in raw_elo]

    if n_players == 1:
        se = [0.0]
    else:
        import numpy as np

        h_mat = np.zeros((n_players, n_players), dtype=np.float64)
        for i in range(n_players):
            diag = 2.0 * prior * strength[i] / (strength[i] + 1.0) ** 2
            for j in range(n_players):
                if i != j and n_ij[i][j]:
                    w = n_ij[i][j] * strength[i] * strength[j] / (strength[i] + strength[j]) ** 2
                    diag += w
                    h_mat[i, j] = -w
            h_mat[i, i] = diag
        proj = np.eye(n_players, dtype=np.float64) - (1.0 / n_players)
        cov = proj @ np.linalg.pinv(h_mat) @ proj
        se = [scale * math.sqrt(max(0.0, float(cov[i, i]))) if h_mat[i, i] > 0.0 else float("inf") for i in range(n_players)]

    ordered = sorted(
        range(n_players),
        key=lambda i: centered[i],
        reverse=True,
    )
    return {
        bot_names[i]: {
            "elo": round(centered[i], 2),
            "elo_se": round(se[i], 2) if math.isfinite(se[i]) else None,  # type: ignore[dict-item]
        }
        for i in ordered
    }


@dataclass
class GameResult:
    """
    Result of a completed tournament game.

    Attributes:
        game_id: Unique game identifier
        bot1_name: Name of bot who played as player 1
        bot2_name: Name of bot who played as player 2
        winner: Winner (0=draw, 1=bot1, 2=bot2)
        winner_name: Name of winning bot (or "Draw")
        turns: Number of turns played
        map_name: Name of the map
        replay_path: Path to replay file (if saved)
        error: Error message if the game failed (a bot couldn't be built or
            raised, e.g. a model bot whose file is missing). Such a game has no result:
            TournamentResults counts it under ``errors``, not as a draw.
        end_reason: Engine end reason (e.g. ``hq_capture``, ``elimination``,
            ``max_turns_draw``), when recorded.
    """

    game_id: int
    bot1_name: str
    bot2_name: str
    winner: int
    winner_name: str
    turns: int
    map_name: str
    replay_path: str | None = None
    error: str | None = None
    end_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        result = {
            "game_id": self.game_id,
            "bot1": self.bot1_name,
            "bot2": self.bot2_name,
            "winner": self.winner,
            "winner_name": self.winner_name,
            "turns": self.turns,
            "map": self.map_name,
        }
        if self.replay_path:
            result["replay_path"] = self.replay_path
        if self.error:
            result["error"] = self.error
        if self.end_reason:
            result["end_reason"] = self.end_reason
        return result


@dataclass
class BotStanding:
    """
    Tournament standing for a single bot.

    Attributes:
        bot_name: Name of the bot
        wins: Total wins
        losses: Total losses
        draws: Total draws
        elo: Current Elo rating
        elo_change: Elo change since start
        per_map_stats: Per-map win/loss/draw breakdown
        errors: Games involving this bot that ended in an error; not part
            of the record, the win rate or Elo
        p1_stats: Win/loss/draw counts when playing as player 1
        p2_stats: Win/loss/draw counts when playing as player 2
        win_rate_ci95: Two-sided 95% Wilson confidence interval for win_rate
        bradley_terry_elo: Order-invariant Bradley-Terry Elo (centered at 0)
        bradley_terry_se: Centered Fisher standard error for bradley_terry_elo
    """

    bot_name: str
    wins: int = 0
    losses: int = 0
    draws: int = 0
    elo: float = 1500.0
    elo_change: float = 0.0
    per_map_stats: dict[str, dict[str, int]] = field(default_factory=dict)
    errors: int = 0
    p1_stats: dict[str, int] = field(default_factory=lambda: {"wins": 0, "losses": 0, "draws": 0})
    p2_stats: dict[str, int] = field(default_factory=lambda: {"wins": 0, "losses": 0, "draws": 0})
    win_rate_ci95: tuple[float, float] | None = None
    bradley_terry_elo: float | None = None
    bradley_terry_se: float | None = None

    @property
    def total_games(self) -> int:
        """Total games played to a result (errored games excluded)."""
        return self.wins + self.losses + self.draws

    @property
    def win_rate(self) -> float:
        """Win rate as a fraction."""
        if self.total_games == 0:
            return 0.0
        return self.wins / self.total_games

    @property
    def p1_win_rate(self) -> float:
        """Win rate when moving first (player 1)."""
        n = self.p1_stats["wins"] + self.p1_stats["losses"] + self.p1_stats["draws"]
        return self.p1_stats["wins"] / n if n else 0.0

    @property
    def p2_win_rate(self) -> float:
        """Win rate when moving second (player 2)."""
        n = self.p2_stats["wins"] + self.p2_stats["losses"] + self.p2_stats["draws"]
        return self.p2_stats["wins"] / n if n else 0.0

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "bot": self.bot_name,
            "wins": self.wins,
            "losses": self.losses,
            "draws": self.draws,
            "total_games": self.total_games,
            "win_rate": self.win_rate,
            "win_rate_ci95": [round(x, 4) for x in self.win_rate_ci95] if self.win_rate_ci95 is not None else None,
            "elo": round(self.elo, 0),
            "elo_change": round(self.elo_change, 0),
            "bradley_terry_elo": round(self.bradley_terry_elo, 2) if self.bradley_terry_elo is not None else None,
            "bradley_terry_se": round(self.bradley_terry_se, 2) if self.bradley_terry_se is not None else None,
            "seat_stats": {
                "p1": {**self.p1_stats, "win_rate": round(self.p1_win_rate, 4)},
                "p2": {**self.p2_stats, "win_rate": round(self.p2_win_rate, 4)},
            },
            "per_map_stats": self.per_map_stats,
            "errors": self.errors,
        }


@dataclass
class MatchupResult:
    """
    Head-to-head results between two bots.

    Attributes:
        bot1: Name of first bot (alphabetically first)
        bot2: Name of second bot
        bot1_wins: Number of wins for bot1
        bot2_wins: Number of wins for bot2
        draws: Number of draws
    """

    bot1: str
    bot2: str
    bot1_wins: int = 0
    bot2_wins: int = 0
    draws: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "bot1": self.bot1,
            "bot2": self.bot2,
            "bot1_wins": self.bot1_wins,
            "bot2_wins": self.bot2_wins,
            "draws": self.draws,
        }


class TournamentResults:
    """
    Aggregates and manages tournament results.

    This class tracks all game results, updates statistics, and provides
    methods for generating standings and matchup data.
    """

    def __init__(self, elo_system: EloRatingSystem | None = None):
        """
        Initialize tournament results tracker.

        Args:
            elo_system: EloRatingSystem to use (creates new one if None)
        """
        self.elo_system = elo_system or EloRatingSystem()
        self.game_results: list[GameResult] = []
        self.bot_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"wins": 0, "losses": 0, "draws": 0})
        self.seat_stats: dict[str, dict[str, dict[str, int]]] = defaultdict(
            lambda: {
                "p1": {"wins": 0, "losses": 0, "draws": 0},
                "p2": {"wins": 0, "losses": 0, "draws": 0},
            }
        )
        self.per_map_stats: dict[str, dict[str, dict[str, int]]] = defaultdict(
            lambda: defaultdict(lambda: {"wins": 0, "losses": 0, "draws": 0})
        )
        self.matchup_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"bot1_wins": 0, "bot2_wins": 0, "draws": 0})
        self.per_map_matchup_stats: dict[str, dict[str, dict[str, int]]] = defaultdict(
            lambda: defaultdict(lambda: {"bot1_wins": 0, "bot2_wins": 0, "draws": 0})
        )
        self.end_reasons: dict[str, int] = defaultdict(int)
        self.end_reasons_by_map: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        # Errored games per bot, kept apart from bot_stats (see add_game_result).
        self.error_counts: dict[str, int] = defaultdict(int)
        self.maps_used: list[str] = []
        self.start_time: datetime | None = None
        self.end_time: datetime | None = None

    def start(self) -> None:
        """Mark tournament start time."""
        self.start_time = datetime.now()

    def finish(self) -> None:
        """Mark tournament end time."""
        self.end_time = datetime.now()

    def add_game_result(self, result: GameResult) -> None:
        """
        Add a game result and update all statistics.

        Args:
            result: GameResult to add
        """
        self.game_results.append(result)

        bot1 = result.bot1_name
        bot2 = result.bot2_name
        map_name = result.map_name

        # Track maps used
        if map_name not in self.maps_used:
            self.maps_used.append(map_name)

        # An errored game (a bot that couldn't be built, or raised mid-game,
        # e.g. a model bot whose file is missing) has no result. The
        # runner reports it as winner 0, which would otherwise score it as a
        # draw: a misconfigured bot would collect draws and Elo instead of
        # showing up as broken. It is counted separately and changes neither
        # record nor rating.
        if result.error:
            for name in (bot1, bot2):
                self.error_counts[name] += 1
            logger.warning(
                "Game %s (%s vs %s) ended in an error and is excluded from standings and Elo: %s",
                result.game_id,
                bot1,
                bot2,
                result.error,
            )
            return

        if result.end_reason:
            self.end_reasons[result.end_reason] += 1
            self.end_reasons_by_map[map_name][result.end_reason] += 1

        # Create sorted matchup key
        sorted_bots = tuple(sorted([bot1, bot2]))
        matchup_key = f"{sorted_bots[0]}|{sorted_bots[1]}"

        # Update statistics based on winner
        if result.winner == 1:  # bot1 wins
            self.bot_stats[bot1]["wins"] += 1
            self.bot_stats[bot2]["losses"] += 1
            self.seat_stats[bot1]["p1"]["wins"] += 1
            self.seat_stats[bot2]["p2"]["losses"] += 1
            self.per_map_stats[bot1][map_name]["wins"] += 1
            self.per_map_stats[bot2][map_name]["losses"] += 1

            if bot1 == sorted_bots[0]:
                self.matchup_stats[matchup_key]["bot1_wins"] += 1
                self.per_map_matchup_stats[map_name][matchup_key]["bot1_wins"] += 1
            else:
                self.matchup_stats[matchup_key]["bot2_wins"] += 1
                self.per_map_matchup_stats[map_name][matchup_key]["bot2_wins"] += 1

            self.elo_system.update_ratings(bot1, bot2, 1)

        elif result.winner == 2:  # bot2 wins
            self.bot_stats[bot2]["wins"] += 1
            self.bot_stats[bot1]["losses"] += 1
            self.seat_stats[bot2]["p2"]["wins"] += 1
            self.seat_stats[bot1]["p1"]["losses"] += 1
            self.per_map_stats[bot2][map_name]["wins"] += 1
            self.per_map_stats[bot1][map_name]["losses"] += 1

            if bot2 == sorted_bots[0]:
                self.matchup_stats[matchup_key]["bot1_wins"] += 1
                self.per_map_matchup_stats[map_name][matchup_key]["bot1_wins"] += 1
            else:
                self.matchup_stats[matchup_key]["bot2_wins"] += 1
                self.per_map_matchup_stats[map_name][matchup_key]["bot2_wins"] += 1

            self.elo_system.update_ratings(bot2, bot1, 1)

        else:  # Draw
            self.bot_stats[bot1]["draws"] += 1
            self.bot_stats[bot2]["draws"] += 1
            self.seat_stats[bot1]["p1"]["draws"] += 1
            self.seat_stats[bot2]["p2"]["draws"] += 1
            self.per_map_stats[bot1][map_name]["draws"] += 1
            self.per_map_stats[bot2][map_name]["draws"] += 1
            self.matchup_stats[matchup_key]["draws"] += 1
            self.per_map_matchup_stats[map_name][matchup_key]["draws"] += 1
            self.elo_system.update_ratings(bot1, bot2, 0)

    def get_bradley_terry_ratings(self, map_name: str | None = None, *, prior: float = 1.0) -> dict[str, dict[str, float]]:
        """Compute order-invariant Bradley-Terry ratings overall or for one map."""
        if map_name is None:
            bot_names = sorted(self.bot_stats)
            return _compute_bradley_terry(bot_names, self.matchup_stats, prior=prior)
        map_matchups = self.per_map_matchup_stats.get(map_name, {})
        bot_names = sorted({name for key in map_matchups for name in key.split("|", 1)})
        return _compute_bradley_terry(bot_names, map_matchups, prior=prior)

    def get_standings(self) -> list[BotStanding]:
        """
        Get tournament standings sorted by Elo rating.

        Returns:
            List of BotStanding objects, sorted by Elo descending
        """
        standings = []
        bt_overall = self.get_bradley_terry_ratings()

        # A bot whose every game errored has no bot_stats entry but must
        # still be listed, so its errors are visible.
        bot_names = list(self.bot_stats) + [name for name in self.error_counts if name not in self.bot_stats]
        for bot_name in bot_names:
            stats = self.bot_stats.get(bot_name, {"wins": 0, "losses": 0, "draws": 0})
            total = stats["wins"] + stats["losses"] + stats["draws"]
            ci95 = wilson_interval(stats["wins"], total, 0.95) if total > 0 else None
            bt = bt_overall.get(bot_name)
            seats = self.seat_stats.get(
                bot_name,
                {"p1": {"wins": 0, "losses": 0, "draws": 0}, "p2": {"wins": 0, "losses": 0, "draws": 0}},
            )
            standing = BotStanding(
                bot_name=bot_name,
                wins=stats["wins"],
                losses=stats["losses"],
                draws=stats["draws"],
                elo=self.elo_system.get_rating(bot_name),
                elo_change=self.elo_system.get_rating_change(bot_name),
                per_map_stats={
                    map_name: dict(map_stats) for map_name, map_stats in self.per_map_stats.get(bot_name, {}).items()
                },
                errors=self.error_counts.get(bot_name, 0),
                p1_stats=dict(seats["p1"]),
                p2_stats=dict(seats["p2"]),
                win_rate_ci95=ci95,
                bradley_terry_elo=bt["elo"] if bt else None,
                bradley_terry_se=bt["elo_se"] if bt else None,
            )
            standings.append(standing)

        # Sort by Elo descending
        standings.sort(key=lambda x: x.elo, reverse=True)
        return standings

    def get_matchups(self) -> list[MatchupResult]:
        """
        Get head-to-head matchup results.

        Returns:
            List of MatchupResult objects
        """
        matchups = []

        for matchup_key, stats in self.matchup_stats.items():
            bot1, bot2 = matchup_key.split("|")
            matchups.append(
                MatchupResult(
                    bot1=bot1,
                    bot2=bot2,
                    bot1_wins=stats["bot1_wins"],
                    bot2_wins=stats["bot2_wins"],
                    draws=stats["draws"],
                )
            )

        return matchups

    def to_dict(self) -> dict[str, Any]:
        """
        Convert all results to dictionary for serialization.

        Returns:
            Complete results dictionary
        """
        standings = self.get_standings()
        matchups = self.get_matchups()
        valid_games = [g for g in self.game_results if not g.error]
        p1_wins = sum(1 for g in valid_games if g.winner == 1)
        p2_wins = sum(1 for g in valid_games if g.winner == 2)
        draws = sum(1 for g in valid_games if g.winner == 0)
        n_valid = len(valid_games)
        bt_overall = self.get_bradley_terry_ratings()
        bt_by_map = {m: self.get_bradley_terry_ratings(map_name=m) for m in self.maps_used}

        return {
            "timestamp": self.end_time.isoformat() if self.end_time else datetime.now().isoformat(),
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "maps_used": self.maps_used,
            "total_games": len(self.game_results),
            "errored_games": sum(1 for g in self.game_results if g.error),
            "end_reasons": dict(self.end_reasons),
            "end_reasons_by_map": {m: dict(counts) for m, counts in self.end_reasons_by_map.items()},
            "seat_summary": {
                "games": n_valid,
                "p1_wins": p1_wins,
                "p2_wins": p2_wins,
                "draws": draws,
                "p1_win_rate": round(p1_wins / n_valid, 4) if n_valid else None,
                "p2_win_rate": round(p2_wins / n_valid, 4) if n_valid else None,
            },
            "bradley_terry": {
                "overall": bt_overall,
                "by_map": bt_by_map,
            },
            "standings": [s.to_dict() for s in standings],
            "matchups": [m.to_dict() for m in matchups],
            "elo_history": {
                bot_name: [round(r, 0) for r in history] for bot_name, history in self.elo_system.rating_history.items()
            },
            "games": [g.to_dict() for g in self.game_results],
        }


class ResultsExporter:
    """
    Exports tournament results to various formats.
    """

    def __init__(self, output_dir: str):
        """
        Initialize exporter.

        Args:
            output_dir: Directory for output files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export_all(
        self,
        results: TournamentResults,
        config: dict[str, Any] | None = None,
        timestamp: str | None = None,
    ) -> dict[str, str]:
        """
        Export results to all formats.

        Args:
            results: TournamentResults to export
            config: Optional configuration to include
            timestamp: Optional timestamp for filenames

        Returns:
            Dictionary mapping format to file path
        """
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        paths = {}

        # Export JSON
        paths["json"] = self.export_json(results, config, timestamp)

        # Export standings CSV
        paths["standings_csv"] = self.export_standings_csv(results, timestamp)

        # Export matchups CSV
        paths["matchups_csv"] = self.export_matchups_csv(results, timestamp)

        # Export matrix CSV
        paths["matrix_csv"] = self.export_matrix_csv(results, timestamp)

        return paths

    def export_json(
        self,
        results: TournamentResults,
        config: dict[str, Any] | None = None,
        timestamp: str | None = None,
    ) -> str:
        """Export results to JSON."""
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        data = results.to_dict()

        # Add config if provided (sanitized)
        if config:
            data["config"] = _sanitize_config(config)

        # Add metadata
        data["metadata"] = {
            "export_time": datetime.now().isoformat(),
            "timestamp": timestamp,
        }

        filepath = self.output_dir / f"tournament_results_{timestamp}.json"
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        logger.info(f"Results saved to: {filepath}")
        return str(filepath)

    def export_standings_csv(self, results: TournamentResults, timestamp: str | None = None) -> str:
        """Export standings to CSV."""
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        standings = results.get_standings()
        filepath = self.output_dir / f"tournament_standings_{timestamp}.csv"

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("Bot,Wins,Losses,Draws,Total Games,Win Rate,Elo,Elo Change\n")
            for s in standings:
                f.write(
                    f"{s.bot_name},{s.wins},{s.losses},{s.draws},"
                    f"{s.total_games},{s.win_rate:.3f},"
                    f"{s.elo:.0f},{s.elo_change:+.0f}\n"
                )

        logger.info(f"Standings saved to: {filepath}")
        return str(filepath)

    def export_matchups_csv(self, results: TournamentResults, timestamp: str | None = None) -> str:
        """Export matchups to CSV."""
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        matchups = results.get_matchups()
        filepath = self.output_dir / f"tournament_matchups_{timestamp}.csv"

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("Bot 1,Bot 2,Bot 1 Wins,Bot 2 Wins,Draws\n")
            for m in matchups:
                f.write(f"{m.bot1},{m.bot2},{m.bot1_wins},{m.bot2_wins},{m.draws}\n")

        logger.info(f"Matchups saved to: {filepath}")
        return str(filepath)

    def export_matrix_csv(self, results: TournamentResults, timestamp: str | None = None) -> str:
        """Export results as a matrix table."""
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        matchups = results.get_matchups()
        filepath = self.output_dir / f"tournament_matrix_{timestamp}.csv"

        # Get all bot names
        bots_set = set()
        for m in matchups:
            bots_set.add(m.bot1)
            bots_set.add(m.bot2)
        bots_list = sorted(list(bots_set))

        # Build matrix
        matrix = {b1: {b2: "0-0-0" for b2 in bots_list} for b1 in bots_list}
        for b in bots_list:
            matrix[b][b] = "X"

        for m in matchups:
            b1, b2 = m.bot1, m.bot2
            w1, w2, d = m.bot1_wins, m.bot2_wins, m.draws
            matrix[b1][b2] = f"{w1}-{w2}-{d}"
            matrix[b2][b1] = f"{w2}-{w1}-{d}"

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("," + ",".join(bots_list) + "\n")
            for b1 in bots_list:
                row = [matrix[b1][b2] for b2 in bots_list]
                f.write(f"{b1}," + ",".join(row) + "\n")

        logger.info(f"Matrix saved to: {filepath}")
        return str(filepath)

    def print_standings(self, results: TournamentResults) -> None:
        """Print standings to logger."""
        standings = results.get_standings()

        logger.info("=" * 84)
        logger.info("TOURNAMENT RESULTS")
        logger.info("=" * 84)
        logger.info(f"{'Rank':<6}{'Bot':<25}{'Wins':<8}{'Losses':<8}{'Draws':<8}{'Win Rate':<10}{'Elo':<8}{'Change':<8}")
        logger.info("-" * 84)

        for rank, s in enumerate(standings, 1):
            elo_change_str = f"{s.elo_change:+.0f}"
            logger.info(
                f"{rank:<6}{s.bot_name:<25}{s.wins:<8}{s.losses:<8}"
                f"{s.draws:<8}{s.win_rate:.1%}{'':2}{s.elo:<8.0f}{elo_change_str:<8}"
            )

        errored = [s for s in standings if s.errors]
        if errored:
            logger.warning(
                "Errored games (not counted above): %s. See 'error' in the games list of the results JSON.",
                ", ".join(f"{s.bot_name} {s.errors}" for s in errored),
            )

        logger.info("=" * 84)


def _sanitize_config(config: dict[str, Any]) -> dict[str, Any]:
    """
    Remove sensitive data from configuration.

    Args:
        config: Configuration dictionary

    Returns:
        Sanitized configuration
    """
    sensitive_patterns = [
        "api_key",
        "apikey",
        "api-key",
        "secret",
        "password",
        "token",
        "credential",
        "auth_key",
        "private_key",
        "access_key",
    ]

    def is_sensitive(field_name: str) -> bool:
        field_lower = field_name.lower()
        return any(pattern in field_lower for pattern in sensitive_patterns)

    def sanitize(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: sanitize(v) for k, v in value.items() if not is_sensitive(k)}
        if isinstance(value, list):
            return [sanitize(item) for item in value]
        return value

    return sanitize(config)
