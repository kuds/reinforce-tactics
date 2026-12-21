#!/usr/bin/env python3
"""Summarize adjacent difficulty tiers from one or more raw bot_ladder.py JSON panels."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from bot_ladder import WDL, Board, GameRecord, build_parser, resolve_inputs

from reinforcetactics import logsetup

TIERS = ("difficulty_beginner", "difficulty_medium", "difficulty_advanced", "difficulty_master")


def paired_interval(score: float, seeds: int) -> tuple[float, float]:
    """Two-sided 95% Chernoff interval for a mean of independent bounded seed scores."""
    radius = math.log(2 / 0.05) / seeds

    def lower(p: float) -> float:
        if p == 0:
            return 0.0
        lo, hi = 0.0, p
        for _ in range(48):
            q = (lo + hi) / 2
            kl = p * math.log(p / q)
            if p < 1:
                kl += (1 - p) * math.log((1 - p) / (1 - q))
            if kl > radius:
                lo = q
            else:
                hi = q
        return lo

    return lower(score), 1 - lower(1 - score)


def render_report(paths: list[Path], boards: list[Board], tiers: tuple[str, ...] = TIERS) -> str:
    if len(tiers) != 4 or len(set(tiers)) != 4:
        raise ValueError("supply four distinct tiers in ascending order")
    edges = {(lo, hi) for lo, hi in zip(tiers, tiers[1:])}
    expected = {(b.map_file, b.max_turns): b for b in boards}
    # One outcome for the harder tier per board, edge, seed and seat.
    panel: dict[tuple[Board, str, str], dict[tuple[int, int], str | None]] = {}
    provenance = None
    for path in paths:
        data = json.loads(path.read_text())
        meta = data["meta"]
        identity = (meta["seed_base"], meta["n_seeds"], meta["git_commit"], meta["git_dirty"])
        if provenance is not None and identity != provenance:
            raise ValueError(f"{path}: files must share the same seed panel and revision")
        provenance = identity
        for b in data["boards"]:
            board = expected.get((b["map_file"], b["max_turns"]))
            if board is None:
                raise ValueError(f"{path}: unexpected board {b['map_file']} at {b['max_turns']} turns")
            if (
                board.fog_of_war != b["fog_of_war"]
                or list(board.enabled_units or []) != list(b["enabled_units"] or [])
                or board.engine_overrides != b["engine_overrides"]
            ):
                raise ValueError(f"{path}: board settings differ from the configuration for {board.label}")
            for pairing in b["pairings"]:
                a, other = pairing["a"], pairing["b"]
                lo, hi = (a, other) if (a, other) in edges else (other, a)
                if (lo, hi) not in edges:
                    continue
                key = (board, lo, hi)
                if key in panel:
                    raise ValueError(f"duplicate pairing on {board.label}: {lo} vs {hi}")
                games = panel[key] = {}
                for fields in pairing["games"]:
                    game = GameRecord(*fields)
                    if game.error or game.forced_end_turns or game.end_reason in ("error", "unfinished"):
                        raise ValueError(f"{board.label} seed {game.seed}: incomplete or forced game")
                    if game.a_seat not in (1, 2) or game.winner not in ("a", "b", None):
                        raise ValueError(f"{board.label} seed {game.seed}: invalid seat or outcome")
                    seat = game.a_seat if a == hi else 3 - game.a_seat
                    if (game.seed, seat) in games:
                        raise ValueError(f"{board.label}: duplicate seed {game.seed}, seat {seat}")
                    winner = None if game.winner is None else (a if game.winner == "a" else other)
                    games[game.seed, seat] = winner

    if provenance is None or provenance[1] < 1:
        raise ValueError("a nonempty seed panel is required")
    first, count, revision, dirty = provenance
    seeds = range(first, first + count)
    required = {(seed, seat) for seed in seeds for seat in (1, 2)}
    lines = [
        f"Revision `{revision}`" + (" (working tree had local changes)." if dirty else "."),
        f"Seeds {first}–{seeds.stop - 1}. Each pair plays both seats on each configured board.",
        "",
        "W–D–L and score are from the harder tier’s side. A draw scores half a win. "
        "The 95% intervals use one score per seed, averaging its two seats and, for the aggregate, "
        "all listed boards equally. The bounds use the two-sided Chernoff inequality for independent "
        "seed scores in [0, 1]. Each interval applies to its own matchup.",
    ]
    for lo, hi in zip(tiers, tiers[1:]):
        lines.extend(
            [
                "",
                f"## {hi} vs {lo}",
                "",
                "| Board | P1 W–D–L | P2 W–D–L | Total W–D–L | Score | 95% interval |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for board in boards:
            games = panel.get((board, lo, hi), {})
            if games.keys() != required:
                raise ValueError(f"{board.label}: need one {hi} vs {lo} game per seed in each seat")
        for label, group in [(b.label, [b]) for b in boards] + [("All boards", boards)]:
            p1, p2, total = WDL(), WDL(), WDL()
            for b in group:
                for (_, seat), winner in panel[b, lo, hi].items():
                    (p1 if seat == 1 else p2).add(winner, hi)
                    total.add(winner, hi)
            # Every seed contributes exactly 2 * len(group) games. The pooled
            # score equals the unweighted mean of those within-seed scores.
            lower, upper = paired_interval(total.score_rate, count)
            lines.append(f"| {label} | {p1} | {p2} | {total} | {total.score_rate:.3f} | {lower:.3f}–{upper:.3f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ladder_json", type=Path, nargs="+", help="One full ladder or one JSON per adjacent pair")
    parser.add_argument("--config", default="configs/ppo/bootstrap.yaml", help="Boards, turn limits and engine settings")
    parser.add_argument("--tiers", nargs=4, default=TIERS, metavar=("LOW", "MID", "HIGH", "TOP"))
    logsetup.add_log_level_argument(parser)
    args = parser.parse_args(argv)
    logsetup.configure_logging(args.log_level, default="WARNING", log_file=False)
    try:
        ladder_args = build_parser().parse_args(["--config", args.config])
        boards, _, _ = resolve_inputs(ladder_args)
        sys.stdout.write(render_report(args.ladder_json, boards, tuple(args.tiers)))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
