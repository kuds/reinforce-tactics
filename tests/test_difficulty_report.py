"""Validate the paired-seat difficulty report against hand-scored games."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "eval"))
from bot_ladder import Board  # noqa: E402
from difficulty_report import paired_interval, render_report  # noqa: E402

sys.path.pop(0)

TIERS = ("beginner", "medium", "advanced", "master")
BOARDS = [Board("one.csv", 3), Board("two.csv", 7)]


def _sample():
    data = {"meta": {"git_commit": "abc", "git_dirty": False, "seed_base": 9, "n_seeds": 2}, "boards": []}
    for board in BOARDS:
        row = {
            "map_file": board.map_file,
            "max_turns": board.max_turns,
            "fog_of_war": False,
            "engine_overrides": None,
            "enabled_units": None,
            "pairings": [],
        }
        for edge, (lo, hi) in enumerate(zip(TIERS, TIERS[1:])):
            # Harder tier wins both P1 games, draws the first P2 game and loses the second.
            a, b = (lo, hi) if edge == 0 else (hi, lo)
            games = []
            for seed in (9, 10):
                for seat in (1, 2):
                    hard_seat = seat if a == hi else 3 - seat
                    winner = ("a" if a == hi else "b") if hard_seat == 1 else ("b" if a == hi else "a")
                    if seed == 9 and hard_seat == 2:
                        winner = None
                    games.append([seed, seat, winner, "turn_limit", 3, 0, None])
            row["pairings"].append({"a": a, "b": b, "games": games})
        data["boards"].append(row)
    return data


def test_full_and_adjacent_files_agree_on_seats_maps_and_cluster_count(tmp_path):
    data = _sample()
    full = tmp_path / "full.json"
    full.write_text(json.dumps(data))
    report = render_report([full], BOARDS, TIERS)
    pieces = []
    for i in range(3):
        out = tmp_path / f"edge{i}.json"
        out.write_text(json.dumps({**data, "boards": [{**b, "pairings": [b["pairings"][i]]} for b in data["boards"]]}))
        pieces.append(out)
    assert render_report(pieces, BOARDS, TIERS) == report
    # 5/8 points per seed on average; the same two seed IDs recur on both boards.
    lo, hi = paired_interval(0.625, 2)
    assert report.count(f"| one@3 | 2-0-0 | 0-1-1 | 2-1-1 | 0.625 | {lo:.3f}–{hi:.3f} |") == 3
    assert report.count(f"| All boards | 4-0-0 | 0-2-2 | 4-2-2 | 0.625 | {lo:.3f}–{hi:.3f} |") == 3


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("seed", "per seed"),
        ("board", "per seed"),
        ("edge", "per seed"),
        ("duplicate", "duplicate seed"),
        ("forced", "forced game"),
        ("settings", "board settings"),
    ],
)
def test_invalid_panels_fail(tmp_path, corruption, message):
    data = _sample()
    b = data["boards"][0]
    games = b["pairings"][0]["games"]
    if corruption == "seed":
        games.pop()
    elif corruption == "board":
        data["boards"].pop()
    elif corruption == "edge":
        b["pairings"].pop()
    elif corruption == "duplicate":
        games[0] = games[1]
    elif corruption == "forced":
        games[0][5] = 1
    elif corruption == "settings":
        b["fog_of_war"] = True
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=message):
        render_report([path], BOARDS, TIERS)


def test_bounded_interval_at_extremes_has_finite_uncertainty():
    # All wins: KL(1 || p) = -log(p), so the lower endpoint has a closed form.
    lo, hi = paired_interval(1.0, 64)
    assert lo == pytest.approx((0.05 / 2) ** (1 / 64)) and hi == 1
    assert paired_interval(0.0, 64) == pytest.approx((0, 1 - lo))
    assert paired_interval(0.5, 20)[0] < paired_interval(0.5, 64)[0] < 0.5
