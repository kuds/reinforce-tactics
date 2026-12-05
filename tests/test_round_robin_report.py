"""Hand-score the complete round-robin report independently of the ladder ratings."""

import sys
from itertools import combinations
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "eval"))
from round_robin_report import render_report  # noqa: E402

sys.path.pop(0)


def _panel(names, outcome):
    pairs = []
    for i, j in combinations(range(len(names)), 2):
        # Exercise both representations of a matchup, including the public Master as side b.
        a, b = (j, i) if (i + j) % 2 else (i, j)
        games = []
        for seat in (1, 2):
            winner = outcome(names[a], names[b], seat)
            side = None if winner is None else ("a" if winner == names[a] else "b")
            games.append([42, seat, side, "turn_limit", 5, 0, None])
        pairs.append({"a_index": a, "b_index": b, "games": games})
    return {
        "boards": [
            {
                "map_file": "one.csv",
                "max_turns": 5,
                "opponents": [{"name": name, "kwargs": {}} for name in names],
                "pairings": pairs,
            }
        ],
        "meta": {"seed_base": 42, "n_seeds": 1, "git_commit": "rev"},
    }


def test_direct_records_preserve_orientation_and_tied_cyclic_standings():
    beats = {"simple": "difficulty_master", "difficulty_master": "advanced", "advanced": "simple"}
    data = _panel(list(beats), lambda a, b, seat: None if seat == 1 else (a if beats[a] == b else b))
    report = render_report(data)
    for name in beats:
        assert f"| 1 | `{name}` | 1-2-1 | 50.00% |" in report
        assert f"| 1 | `{name}` | 50.00% |" in report
    assert "| 1 | `simple` | · | 1-1-0 | 0-1-1 |" in report
    assert "| 2 | `difficulty_master` | 0-1-1 | · | 1-1-0 |" in report
    assert "| `simple` | 0-1-1 | 0-1-1 | 25.0% |" in report
    assert "| `advanced` | 1-1-0 | 1-1-0 | 75.0% |" in report


def test_equivalent_entries_have_one_vote_and_public_standings_use_only_the_cohort():
    names = ["simple", "difficulty_beginner", "difficulty_medium", "difficulty_advanced", "difficulty_master", "noop"]

    def winner(a, b, seat):
        if "difficulty_advanced" in (a, b) and "noop" in (a, b):
            return "noop"
        if a in ("simple", "difficulty_beginner") or b in ("simple", "difficulty_beginner"):
            return "difficulty_advanced" if "difficulty_advanced" in (a, b) else None
        return None

    report = render_report(_panel(names, winner))
    # Advanced beats both aliases, loses to noop and draws its remaining opponents.
    # Counting aliases twice would give 60%; its policy-weighted score is exactly 50%.
    full, public = report.split("## Public difficulty levels")
    assert "| 1 | `difficulty_advanced` | 4-4-2 | 60.00% |" in full
    assert "| 2 | `difficulty_advanced` | 50.00% |" in full
    assert "| 5 | `simple` / `difficulty_beginner` | 37.50% |" in full
    assert "| 1 | `difficulty_advanced` | 66.67% |" in public
    assert "| 4 | `difficulty_beginner` | 33.33% |" in public


def test_alias_match_alone_has_a_record_but_no_cross_policy_score():
    report = render_report(_panel(["simple", "difficulty_beginner"], lambda a, b, seat: a))
    assert "| 1 | `simple` / `difficulty_beginner` | No distinct opponent |" in report
    assert "| 1 | `simple` | · | 0-0-2 |" in report


@pytest.mark.parametrize("damage", ["missing pair", "missing seat", "forced", "error", "unfinished", "no seeds"])
def test_incomplete_or_unreliable_games_cannot_enter_standings(damage):
    data = _panel(["simple", "medium", "master"], lambda a, b, seat: None)
    pairs = data["boards"][0]["pairings"]
    if damage == "missing pair":
        pairs.pop()
    elif damage == "missing seat":
        pairs[0]["games"].pop()
    elif damage == "no seeds":
        data["meta"]["n_seeds"] = 0
    else:
        field, value = {"forced": (5, 1), "error": (6, "failed"), "unfinished": (3, "unfinished")}[damage]
        pairs[0]["games"][0][field] = value
    with pytest.raises(ValueError, match="expected one|incomplete or forced|at least one board and seed"):
        render_report(data)
