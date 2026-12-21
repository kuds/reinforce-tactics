#!/usr/bin/env python3
"""Report a complete bot_ladder.py round robin from its raw, seat-paired games."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

from bot_ladder import WDL, LadderResult, OpponentSpec, load_json
from difficulty_report import TIERS, paired_interval

from reinforcetactics import logsetup

HISTORICAL = ("simple", "medium", "advanced", "master")
# These public classes inherit the entire policy from the corresponding historical class.
EQUIVALENT = {"difficulty_beginner": "simple", "difficulty_medium": "medium"}


def _sum_records(records: Iterable[WDL | None]) -> WDL:
    total = WDL()
    for r in records:
        if r is None:
            raise ValueError("missing head-to-head record")
        total.w += r.w
        total.d += r.d
        total.l += r.l
    return total


def _verify(panel: LadderResult, raw: dict) -> None:
    if not panel.boards or panel.n_seeds < 1:
        raise ValueError("at least one board and seed are required")
    if raw.get("errors"):
        raise ValueError("the raw tournament contains game errors")
    opponents = set(panel.boards[0].opponents)
    if len(opponents) < 2:
        raise ValueError("at least two opponents are required")
    required = set(product(range(panel.seed_base, panel.seed_base + panel.n_seeds), (1, 2)))
    if len({br.board for br in panel.boards}) != len(panel.boards):
        raise ValueError("duplicate board")
    for br, original in zip(panel.boards, raw["boards"], strict=True):
        if opponents != set(br.opponents) or len(br.opponents) != len(opponents):
            raise ValueError(f"{br.board.label}: each board needs the same distinct registered opponents")
        if len(br.pairings) != len(original["pairings"]):
            raise ValueError(f"{br.board.label}: duplicate pairing")
        for a, b in combinations(br.opponents, 2):
            present = (a.key, b.key) in br.pairings, (b.key, a.key) in br.pairings
            if sum(present) != 1:
                raise ValueError(f"{br.board.label}: expected one pairing for {a.label} vs {b.label}")
        for pair in br.pairings.values():
            context = f"{br.board.label}, {pair.a.label} vs {pair.b.label}"
            keys = {(g.seed, g.a_seat) for g in pair.records}
            if keys != required or len(pair.records) != len(required):
                raise ValueError(f"{context}: expected one game per seed in each seat")
            for g in pair.records:
                if g.error is not None or g.forced_end_turns or g.end_reason in ("error", "unfinished"):
                    raise ValueError(f"{context}, seed {g.seed}: incomplete or forced game")
                if g.winner not in ("a", "b", None):
                    raise ValueError(f"{context}, seed {g.seed}: unknown winner {g.winner!r}")


def _display(spec: OpponentSpec) -> str:
    return spec.label if spec.kwargs else spec.name


def _policy_groups(opponents: Iterable[OpponentSpec]) -> dict[OpponentSpec, list[OpponentSpec]]:
    groups: dict[OpponentSpec, list[OpponentSpec]] = {}
    for o in opponents:
        key = OpponentSpec(EQUIVALENT.get(o.name, o.name), o.kwargs_json)
        groups.setdefault(key, []).append(o)
    return groups


def _standings(
    groups: Mapping[OpponentSpec, list[OpponentSpec]],
    totals: Mapping[tuple[OpponentSpec, OpponentSpec], WDL],
    *,
    show_record: bool = False,
) -> list[str]:
    """Each opposing strategy has identical weight, regardless of how many names it uses."""
    lines = (
        ["| Rank | Bot | W–D–L | Score |", "|---:|---|---:|---:|"]
        if show_record
        else ["| Rank | Bot | Score |", "|---:|---|---:|"]
    )
    if len(groups) < 2:
        names = " / ".join(f"`{_display(s)}`" for s in next(iter(groups.values())))
        return [*lines, f"| 1 | {names} | No distinct opponent |"]
    points = {}
    records = {}
    for policy, members in groups.items():
        vs = []
        for other, rivals in groups.items():
            if policy == other:
                continue
            r = _sum_records(totals[a, b] for a, b in product(members, rivals))
            vs.append(r)
        records[policy] = _sum_records(vs)
        points[policy] = sum((Fraction(2 * r.w + r.d, 2 * r.n) for r in vs), Fraction()) / len(vs)
    ordered = sorted(groups, key=lambda p: (-points[p], _display(p)))
    for index, policy in enumerate(ordered):
        if index == 0 or points[ordered[index - 1]] != points[policy]:
            rank = index + 1
        names = " / ".join(f"`{_display(s)}`" for s in groups[policy])
        record = f" {records[policy]} |" if show_record else ""
        lines.append(f"| {rank} | {names} |{record} {float(points[policy]):.2%} |")
    return lines


def render_report(raw: dict) -> str:
    panel = load_json(raw)
    _verify(panel, raw)
    opponents = panel.boards[0].opponents
    groups = _policy_groups(opponents)
    totals: dict[tuple[OpponentSpec, OpponentSpec], WDL] = {}
    for a, b in combinations(opponents, 2):
        total = _sum_records(br.head_to_head(a, b) for br in panel.boards)
        totals[a, b], totals[b, a] = total, total.flipped()
    games = sum(totals[a, b].n for a, b in combinations(opponents, 2))
    first, count = panel.seed_base, panel.n_seeds
    meta = raw["meta"]
    revision = meta.get("git_commit") or "unknown"
    lines = [
        "# Scripted bot round robin",
        "",
        f"Revision `{revision}`" + (" (working tree had local changes)." if meta.get("git_dirty") else "."),
        f"{games:,} games between distinct entries, {len(opponents)} entries, {len(panel.boards)} boards, "
        f"seeds {first}–{first + count - 1}, both seats. Every matchup completed without a forced end turn or error.",
        "",
        "## Standings for every registered entry",
        "",
        "Each entry plays every other entry equally often. Wins score one point and draws half a point. "
        "The score divides earned points by games played. Equal scores share a rank.",
        "",
        *_standings({s: [s] for s in opponents}, totals, show_record=True),
        "",
        "## Standings by distinct policy",
        "",
        "These standings average scores equally across opposing policies. "
        "Entries on the same row share a strategy and use separate seeded tie-breaks. "
        "Their games against other policies are pooled within each matchup. "
        "Games within a strategy are excluded. Equal scores share a rank.",
        "",
        *_standings(groups, totals),
    ]
    # Each cohort answers a different question. Use just the games between its actual entries.
    by_name = {s.name: s for s in opponents if not s.kwargs}
    for title, subset in (("Public difficulty levels", TIERS), ("Historical tactical bots", HISTORICAL)):
        if all(name in by_name for name in subset):
            cohort = {by_name[name]: [by_name[name]] for name in subset}
            lines.extend(["", f"## {title}", "", "Rank and score use games within these four entries.", ""])
            lines.extend(_standings(cohort, totals))
    lines.extend(
        [
            "",
            "## All registered matchups",
            "",
            "Each cell gives wins–draws–losses for the row entry across all boards and both seats. "
            "The column numbers follow the row order. Direct matchups can differ from the standings.",
            "",
            "| # | Bot | " + " | ".join(str(i) for i in range(1, len(opponents) + 1)) + " |",
            "|---:|---|" + "---:|" * len(opponents),
        ]
    )
    for i, row in enumerate(opponents, 1):
        cells = [str(totals[row, col]) if row != col else "·" for col in opponents]
        lines.append(f"| {i} | `{_display(row)}` | " + " | ".join(cells) + " |")
    master = by_name.get("difficulty_master")
    if master is not None:
        lines.extend(
            [
                "",
                "## Public Master head-to-head",
                "",
                "Each cell gives Master’s wins–draws–losses. The 95% intervals apply separately to each pooled score, "
                "using a bounded score per independent seed averaged over its two seats and all boards.",
                "",
                "| Opponent | " + " | ".join(br.board.label for br in panel.boards) + " | All boards | Score | 95% interval |",
                "|---|" + "---:|" * (len(panel.boards) + 3),
            ]
        )
        for other in opponents:
            if other == master:
                continue
            maps = " | ".join(str(br.head_to_head(master, other)) for br in panel.boards)
            total = totals[master, other]
            lo, hi = paired_interval(total.score_rate, count)
            lines.append(f"| `{_display(other)}` | {maps} | {total} | {total.score_rate:.1%} | {lo:.1%}–{hi:.1%} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ladder_json", type=Path, help="Raw output of a complete bot_ladder.py round robin")
    logsetup.add_log_level_argument(parser)
    args = parser.parse_args()
    logsetup.configure_logging(args.log_level, default="WARNING", log_file=False)
    try:
        report = render_report(json.loads(args.ladder_json.read_text()))
    except (KeyError, IndexError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(report, end="")


if __name__ == "__main__":
    main()
