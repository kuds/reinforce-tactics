"""One way to start a game: ``core.setup.GameSetup`` / ``new_game`` and the checks around them.

Every driver (GUI, gym env, tournament runner, bot ladder, behaviour cloning,
AlphaZero) builds its ``GameState`` through ``new_game``, so a missing map
file, a map the seats do not fit and a bad ``enabled_units`` list fail the
same way everywhere, at setup, with a message that names the problem.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pygame
import pytest

from reinforcetactics import rules
from reinforcetactics.core.game_state import GameState
from reinforcetactics.core.setup import (
    GameSetup,
    is_startable_map,
    load_map_data,
    load_map_file,
    new_game,
    resolve_map_path,
    startable_map_problems,
    validate_map,
)
from reinforcetactics.rules import ALL_UNIT_TYPES, normalize_enabled_units, unknown_unit_codes
from reinforcetactics.utils.file_io import FileIO

REPO_ROOT = Path(__file__).resolve().parent.parent
MAPS = sorted((REPO_ROOT / "maps").glob("*/*.csv"))
MAP_IDS = [f"{p.parent.name}/{p.stem}" for p in MAPS]
SEATS = {"1v1": 2, "1v1v1": 3, "2v2": 4}
BEGINNER = "maps/1v1/beginner.csv"
THREE_SEAT_MAP = "maps/1v1v1/triangle_arena.csv"

# Terrain for the bundled scenario saves: headquarters and towers, but no
# building, so a new game on them never fields a unit.
SCENARIO_TERRAIN = {
    "cavalry_charge",
    "cleric_vigil",
    "last_stand",
    "mage_showdown",
    "mountain_snipers",
    "rogue_flank",
    "sorcerer_cabal",
}

OVERRIDES = {"starting_gold": 400, "unit_data": {"W": {"cost": 150}}}


def _state(game: GameState) -> dict:
    state = game.to_dict()
    state.pop("timestamp")
    return state


# ---------------------------------------------------------------------------
# Map files
# ---------------------------------------------------------------------------


def test_a_map_resolves_as_given_and_from_the_repository_root(tmp_path, monkeypatch):
    assert resolve_map_path(REPO_ROOT / BEGINNER) == REPO_ROOT / BEGINNER
    monkeypatch.chdir(tmp_path)
    assert resolve_map_path(BEGINNER) == REPO_ROOT / BEGINNER
    (tmp_path / "local.csv").write_text("h_1,b_1\nh_2,b_2\n")
    assert resolve_map_path("local.csv") == Path("local.csv")  # the working directory wins


def test_a_missing_map_names_the_file_and_where_it_was_looked_for(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"map file not found: maps/1v1/no_such_map\.csv \(looked in .+ and .+\)"):
        resolve_map_path("maps/1v1/no_such_map.csv")
    with pytest.raises(FileNotFoundError, match="no_such_map"):
        new_game(GameSetup(map_file=str(tmp_path / "no_such_map.csv")))


def test_a_missing_map_names_each_directory_once(monkeypatch):
    """Run from the repository root (as the docs' commands are), it named that directory twice: "looked in /x and /x"."""
    monkeypatch.chdir(REPO_ROOT)
    with pytest.raises(FileNotFoundError) as missing:
        resolve_map_path("maps/1v1/no_such_map.csv")
    assert str(missing.value) == f"map file not found: maps/1v1/no_such_map.csv (looked in {REPO_ROOT})"


@pytest.mark.parametrize("path", MAPS, ids=MAP_IDS)
def test_the_raising_loader_reads_every_shipped_map_like_load_map(path):
    assert load_map_file(path).equals(FileIO.load_map(str(path)))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("h_1,b_1,p\nh_2,b_2\n", "row 2 has no tile code in column 3"),  # a short row
        ("h_1,,p\nh_2,b_2,p\n", "row 1 has no tile code in column 2"),  # an empty cell
        ("h_1,b_1\nh_2,b_2,p\n", "not a rectangular grid"),  # a long row
        ("", "not a rectangular grid"),
    ],
)
def test_a_map_file_that_is_not_a_rectangular_grid_is_refused(tmp_path, text, message):
    """``FileIO.load_map`` fills a missing cell with grass; a game is not started on a guess."""
    path = tmp_path / "ragged.csv"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        load_map_file(path)
    with pytest.raises(ValueError, match="ragged.csv"):
        new_game(GameSetup(map_file=str(path)))


# ---------------------------------------------------------------------------
# validate_map and the startable check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", MAPS, ids=MAP_IDS)
def test_every_shipped_map_is_valid_for_the_seats_of_its_mode(path):
    num_players = SEATS[path.parent.name]
    map_data = load_map_file(path)
    assert validate_map(map_data, num_players) == []
    # Only the scenario terrain cannot be started as a new game.
    assert is_startable_map(map_data, num_players) == (path.stem not in SCENARIO_TERRAIN)


def test_the_scenario_terrain_is_the_seven_building_less_1v1_layouts():
    unstartable = {p.stem for p in MAPS if not is_startable_map(load_map_file(p), SEATS[p.parent.name])}
    assert unstartable == SCENARIO_TERRAIN
    problems = startable_map_problems(load_map_file(REPO_ROOT / "maps/1v1/last_stand.csv"), 2)
    assert problems == ["player 1, 2 owns no building, so it can never recruit a unit"]


def test_a_seat_may_own_more_than_one_headquarters():
    """tower_rush is the one shipped map with two headquarters per seat."""
    map_data = load_map_file(REPO_ROOT / "maps/1v1/tower_rush.csv")
    owners = [str(code).split("_")[1] for code in map_data.to_numpy().ravel() if str(code).startswith("h_")]
    assert sorted(owners) == ["1", "1", "2", "2"]
    assert validate_map(map_data, 2) == []
    assert new_game(GameSetup(map_data=map_data)).num_players == 2


@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_a_generated_map_is_valid_for_its_seats_and_set_by_its_seed(num_players):
    setup = GameSetup(num_players=num_players, map_seed=5, random_map_size=(22, 20))
    first, second = load_map_data(setup), load_map_data(setup)
    assert first.shape == (20, 22) and first.equals(second)
    assert startable_map_problems(first, num_players) == []
    assert not first.equals(load_map_data(GameSetup(num_players=num_players, map_seed=6, random_map_size=(22, 20))))


@pytest.mark.parametrize(
    ("grid", "num_players", "problem"),
    [
        ([["h_1", "X9", "h_2"]], 2, "unknown tile code 'X9' at (1, 0)"),
        ([["h_1", "h_x", "h_2"]], 2, "unknown tile code 'h_x' at (1, 0)"),
        ([["h_1", "", "h_2"]], 2, "unknown tile code '' at (1, 0)"),
        ([["h_1", "t_7", "h_2"]], 2, "tiles belong to player 7, but the game has players 1 to 2"),
        ([["h_1", "b_2", "p"]], 2, "player 2 has no headquarters"),
        ([["p", "p"], ["p", "p"]], 2, "player 1, 2 has no headquarters"),
        ([["h_1", "h_2"], ["p"]], 2, "the map is not a rectangular grid of tile codes"),
        ([], 2, "the map is not a rectangular grid of tile codes"),
    ],
)
def test_validate_map_names_each_problem(grid, num_players, problem):
    assert validate_map(grid, num_players) == [problem]


def test_validate_map_reports_every_problem_at_once():
    problems = validate_map([["h_1", "zz", "t_3"]], 2)
    assert problems == [
        "unknown tile code 'zz' at (1, 0)",
        "tiles belong to player 3, but the game has players 1 to 2",
        "player 2 has no headquarters",
    ]


def test_team_codes_are_valid_tile_codes():
    assert validate_map(load_map_file(REPO_ROOT / "maps/2v2/beginner.csv"), 4) == []
    assert validate_map([["h_1_1", "b_1_1", "h_2_2", "b_2_2"]], 2) == []


# ---------------------------------------------------------------------------
# Seat count against the map (the wrong-winner and never-ending games)
# ---------------------------------------------------------------------------


def test_two_seats_on_a_three_player_map_is_refused():
    """It used to start, and seizing the absent third player's headquarters ended the game as a win."""
    with pytest.raises(
        ValueError, match=r"Cannot start a 2-player game on maps/1v1v1/triangle_arena\.csv: tiles belong to player 3"
    ):
        new_game(GameSetup(map_file=THREE_SEAT_MAP, num_players=2))
    assert new_game(GameSetup(map_file=THREE_SEAT_MAP, num_players=3)).num_players == 3


def test_three_seats_on_a_two_player_map_is_refused():
    """It used to start with a third player who owned nothing and could never be eliminated."""
    with pytest.raises(
        ValueError, match=r"Cannot start a 3-player game on maps/1v1/beginner\.csv: player 3 has no headquarters"
    ):
        new_game(GameSetup(map_file=BEGINNER, num_players=3))


def test_a_partial_board_needs_validate_false():
    board = [["p", "b_1", "p"], ["p", "p", "p"]]
    with pytest.raises(ValueError, match="Cannot start a 2-player game on the given map: player 1, 2 has no headquarters"):
        new_game(GameSetup(map_data=board))
    assert new_game(GameSetup(map_data=board), validate=False).grid.width == 3


# ---------------------------------------------------------------------------
# new_game builds exactly the GameState the options describe
# ---------------------------------------------------------------------------


def test_new_game_is_the_game_state_constructor_plus_the_map_reference():
    setup = GameSetup(
        map_file=BEGINNER,
        max_turns=30,
        enabled_units=["S", "W", "A"],
        fog_of_war=True,
        engine_overrides=OVERRIDES,
        seed=11,
    )
    game = new_game(setup)
    direct = GameState(
        FileIO.load_map(str(REPO_ROOT / BEGINNER)),
        num_players=2,
        max_turns=30,
        enabled_units=["S", "W", "A"],
        fog_of_war=True,
        engine_overrides=OVERRIDES,
        seed=11,
    )
    assert game.map_file_used == BEGINNER  # saves and replays name the map
    direct.map_file_used = BEGINNER
    assert _state(game) == _state(direct)
    assert game.get_legal_actions(1) == direct.get_legal_actions(1)
    assert game.max_turns == 30 and game.unit_data["W"]["cost"] == 150 and game.player_gold == {1: 400, 2: 400}


def test_a_given_grid_wins_over_the_map_file_which_is_still_recorded():
    grid = FileIO.load_map(str(REPO_ROOT / "maps/1v1/starter.csv"))
    game = new_game(GameSetup(map_data=grid, map_file=BEGINNER, seed=3))
    assert game.initial_map_data == grid.to_numpy().tolist()
    assert game.map_file_used == BEGINNER
    assert new_game(GameSetup(map_data=grid, seed=3)).map_file_used is None


def test_new_game_passes_teams_and_seats():
    game = new_game(GameSetup(num_players=4, map_seed=1, teams={1: 1, 2: 2, 3: 1, 4: 2}))
    assert game.num_players == 4 and game.teams == {1: 1, 2: 2, 3: 1, 4: 2}
    assert game.map_file_used is None


def test_a_setup_can_be_varied_with_replace():
    from dataclasses import replace

    base = GameSetup(map_file=BEGINNER, seed=1)
    varied = replace(base, seed=2, fog_of_war=True)
    assert (base.seed, base.fog_of_war) == (1, False)
    assert new_game(varied).seed == 2 and new_game(varied).fog_of_war


# ---------------------------------------------------------------------------
# enabled_units
# ---------------------------------------------------------------------------


def test_enabled_units_keep_the_callers_order_and_lose_duplicates():
    assert normalize_enabled_units(["S", "W", "S", "A", "W"]) == ["S", "W", "A"]
    assert normalize_enabled_units(("A", "M")) == ["A", "M"]
    assert normalize_enabled_units([]) == []  # a game in which nothing can be recruited
    given = ["W", "A"]
    assert normalize_enabled_units(given) is not given
    assert unknown_unit_codes(["W", "x", 3, None, "A"]) == ["x", 3, None]


def test_unknown_unit_codes_and_strings_are_refused():
    with pytest.raises(ValueError, match=r"Unknown enabled_units \['X', 'w'\]; unit codes are W, M, C, A, K, R, S, B"):
        normalize_enabled_units(["W", "X", "w"])
    with pytest.raises(TypeError, match="not the string 'WM'"):
        normalize_enabled_units("WM")


def test_game_state_validates_enabled_units_at_construction():
    """An unknown code used to construct fine and raise KeyError from the first legal-action call."""
    grid = FileIO.load_map(str(REPO_ROOT / BEGINNER))
    with pytest.raises(ValueError, match=r"Unknown enabled_units \['X'\]"):
        GameState(grid, enabled_units=["X"])
    with pytest.raises(TypeError, match="not the string"):
        GameState(grid, enabled_units="WM")
    with pytest.raises(ValueError, match=r"Unknown enabled_units \['X'\]"):
        new_game(GameSetup(map_file=BEGINNER, enabled_units=["X"]))
    with pytest.raises(TypeError, match="not the string"):
        new_game(GameSetup(map_file=BEGINNER, enabled_units="WM"))


def test_duplicate_enabled_units_no_longer_duplicate_create_actions():
    grid = FileIO.load_map(str(REPO_ROOT / BEGINNER))
    game = GameState(grid, enabled_units=["W", "W"])
    assert game.enabled_units == ["W"]
    creates = game.get_legal_actions(1)["create_unit"]
    assert len(creates) == len({json.dumps(a, sort_keys=True) for a in creates})


def test_create_actions_follow_the_order_of_enabled_units():
    grid = FileIO.load_map(str(REPO_ROOT / BEGINNER))
    for order in (["A", "W"], ["W", "A"]):
        game = GameState(grid, enabled_units=order, engine_overrides={"starting_gold": 1000})
        assert game.enabled_units == order
        seen = list(dict.fromkeys(a["unit_type"] for a in game.get_legal_actions(1)["create_unit"]))
        assert seen == order
    assert GameState(grid, enabled_units=[]).get_legal_actions(1)["create_unit"] == []
    assert GameState(grid).enabled_units == ALL_UNIT_TYPES


# ---------------------------------------------------------------------------
# The drivers
# ---------------------------------------------------------------------------


def test_the_gym_env_names_a_missing_map_and_finds_shipped_maps_from_any_directory(tmp_path, monkeypatch):
    from reinforcetactics.rl.gym_env import StrategyGameEnv

    monkeypatch.chdir(tmp_path)
    # It used to print "Map file not found" and raise "map_data must be a 2D grid ... got shape ()".
    with pytest.raises(FileNotFoundError, match=r"map file not found: maps/1v1/no_such_map\.csv"):
        StrategyGameEnv(map_file="maps/1v1/no_such_map.csv", opponent="bot")
    env = StrategyGameEnv(map_file=BEGINNER, opponent="bot")
    env.reset(seed=0)
    assert (env.game_state.grid.width, env.game_state.grid.height) == (6, 6)
    env.close()


def test_the_gym_env_refuses_a_map_its_two_seats_do_not_fit():
    from reinforcetactics.rl.gym_env import StrategyGameEnv

    with pytest.raises(ValueError, match="Cannot start a 2-player game on the given map: tiles belong to player 3"):
        StrategyGameEnv(map_file=THREE_SEAT_MAP, opponent="bot")
    with pytest.raises(TypeError, match="not the string 'WM'"):
        StrategyGameEnv(map_file=BEGINNER, opponent="bot", enabled_units="WM")


def test_the_gym_env_reset_rebuilds_the_same_game_with_the_episode_seed():
    from reinforcetactics.rl.gym_env import StrategyGameEnv

    env = StrategyGameEnv(
        map_file=BEGINNER, opponent="bot", enabled_units=["W", "A"], fog_of_war=True, max_turns=25, engine_overrides=OVERRIDES
    )
    env.reset(seed=4)
    game = env.game_state
    expected = GameState(
        FileIO.load_map(str(REPO_ROOT / BEGINNER)),
        num_players=2,
        max_turns=25,
        enabled_units=["W", "A"],
        fog_of_war=True,
        engine_overrides=OVERRIDES,
        seed=game.seed,
    )
    assert _state(game) == _state(expected)
    env.close()


def _play_tiny_tournament(tmp_path, monkeypatch, **config_kwargs):
    from reinforcetactics.tournament import BotDescriptor, BotType, TournamentConfig, TournamentRunner
    from reinforcetactics.tournament import runner as runner_module

    games = []

    def recording_new_game(setup, **kwargs):
        games.append(new_game(setup, **kwargs))
        return games[-1]

    monkeypatch.setattr(runner_module, "new_game", recording_new_game)
    config = TournamentConfig(output_dir=str(tmp_path), save_replays=False, games_per_side=1, max_turns=3, **config_kwargs)
    results = TournamentRunner(config).run(
        [BotDescriptor(name="A", bot_type=BotType.SIMPLE), BotDescriptor(name="B", bot_type=BotType.SIMPLE)]
    )
    return games, results


def test_a_tournament_game_knows_its_map_and_turn_limit(tmp_path, monkeypatch):
    """Saves and replays read ``map_file_used``; tournament games used to leave it None."""
    map_path = str(REPO_ROOT / BEGINNER)
    games, _results = _play_tiny_tournament(
        tmp_path, monkeypatch, maps=[{"path": map_path, "max_turns": 2}], enabled_units=["W", "A"], rng_seed=5
    )
    assert len(games) == 2
    for game in games:
        assert game.map_file_used == map_path
        assert game.max_turns == 2 and game.enabled_units == ["W", "A"] and game.num_players == 2
        assert game.seed is not None


def test_a_tournament_config_reports_a_map_its_two_seats_do_not_fit(tmp_path):
    from reinforcetactics.tournament import BotDescriptor, BotType, TournamentConfig, TournamentRunner

    ragged = tmp_path / "ragged.csv"
    ragged.write_text("h_1,b_1,p\nh_2,b_2\n")
    config = TournamentConfig(
        maps=[str(REPO_ROOT / BEGINNER), str(REPO_ROOT / THREE_SEAT_MAP), str(ragged), str(tmp_path / "gone.csv")],
        output_dir=str(tmp_path),
        enabled_units=["W", "X"],
    )
    errors = config.validate()
    assert errors == [
        f"Map {REPO_ROOT / THREE_SEAT_MAP}: tiles belong to player 3, but the game has players 1 to 2",
        f"Map {ragged}: Map file {ragged} is not a rectangular grid of tile codes: row 2 has no tile code in column 3",
        f"Map file not found: {tmp_path / 'gone.csv'}",
        "Invalid unit types in enabled_units: ['X']",
    ]
    bots = [BotDescriptor(name="A", bot_type=BotType.SIMPLE), BotDescriptor(name="B", bot_type=BotType.SIMPLE)]
    with pytest.raises(ValueError, match="Invalid configuration: Map .*triangle_arena"):
        TournamentRunner(config).run(bots)


def test_a_directory_tournament_skips_scenario_terrain_with_a_logged_reason(caplog):
    """7 of the 20 maps in maps/1v1 have no building: every game on them was a 0-unit draw at the turn limit."""
    from reinforcetactics.tournament import startable_maps_in_directory

    with caplog.at_level(logging.WARNING, logger="reinforcetactics.tournament.config"):
        maps = startable_maps_in_directory(REPO_ROOT / "maps/1v1")
    assert maps == sorted(maps) and len(maps) == 13
    assert {Path(m).stem for m in maps}.isdisjoint(SCENARIO_TERRAIN)
    assert {"beginner", "skirmish", "tower_rush"} <= {Path(m).stem for m in maps}
    skipped = {Path(record.args[0]).stem: record.args[1] for record in caplog.records}
    assert set(skipped) == SCENARIO_TERRAIN
    assert set(skipped.values()) == {"player 1, 2 owns no building, so it can never recruit a unit"}


def test_a_directory_tournament_skips_maps_for_other_seat_counts_and_broken_files(tmp_path, caplog):
    from reinforcetactics.tournament import startable_maps_in_directory

    (tmp_path / "good.csv").write_text("h_1,b_1\nh_2,b_2\n")
    (tmp_path / "ragged.csv").write_text("h_1,b_1,p\nh_2,b_2\n")
    (tmp_path / "three.csv").write_text("h_1,b_1,h_3\nh_2,b_2,b_3\n")
    (tmp_path / "notes.txt").write_text("not a map")
    with caplog.at_level(logging.WARNING, logger="reinforcetactics.tournament.config"):
        assert startable_maps_in_directory(tmp_path) == [str(tmp_path / "good.csv")]
        assert startable_maps_in_directory(tmp_path, num_players=3) == [str(tmp_path / "three.csv")]
    messages = [record.getMessage() for record in caplog.records]
    assert any("ragged.csv" in m and "row 2 has no tile code in column 3" in m for m in messages)
    assert any("three.csv" in m and "tiles belong to player 3" in m for m in messages)
    assert any("good.csv" in m and "player 3 has no headquarters" in m for m in messages)


def test_the_model_file_check_builds_its_board_from_any_directory(tmp_path, monkeypatch):
    """From another directory the missing map used to be reported as a broken model."""
    from reinforcetactics.game import model_bot
    from reinforcetactics.tournament.bots import _test_model_file

    boards = []

    class LoadedModel:
        model = object()
        is_feudal = False

        def __init__(self, game_state, player, **kwargs):
            boards.append(game_state)

    monkeypatch.setattr(model_bot, "ModelBot", LoadedModel)
    monkeypatch.chdir(tmp_path)
    assert _test_model_file(tmp_path / "policy.zip") is True
    assert (boards[0].grid.width, boards[0].grid.height, boards[0].num_players) == (6, 6, 2)


def _bot_ladder():
    import importlib.util
    import sys

    name = "bot_ladder_for_game_setup"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts/eval/bot_ladder.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def test_the_bot_ladder_starts_its_games_through_new_game(tmp_path, monkeypatch):
    ladder = _bot_ladder()
    assert ladder.resolve_map_path is resolve_map_path
    monkeypatch.chdir(tmp_path)  # boards name maps relative to the repository
    board = ladder.Board(BEGINNER, 12, fog_of_war=True, enabled_units=("W", "A"), engine_overrides_json=json.dumps(OVERRIDES))
    game = ladder._new_game(board, seed=7000)
    expected = GameState(
        FileIO.load_map(str(REPO_ROOT / BEGINNER)),
        num_players=2,
        max_turns=12,
        enabled_units=["W", "A"],
        fog_of_war=True,
        engine_overrides=OVERRIDES,
        seed=7000,
    )
    expected.map_file_used = BEGINNER
    assert _state(game) == _state(expected)


def test_behaviour_cloning_and_alphazero_refuse_a_missing_map():
    from reinforcetactics.rl.alphazero_trainer import AlphaZeroTrainer
    from reinforcetactics.rl.imitation import _grid_dims_from_map, record_episode

    assert _grid_dims_from_map(BEGINNER) == (6, 6)
    assert _grid_dims_from_map(None, 3) == (20, 20)
    with pytest.raises(FileNotFoundError, match="no_such_map"):
        record_episode(map_file="maps/1v1/no_such_map.csv", max_turns=2, seed=1)
    with pytest.raises(FileNotFoundError, match="no_such_map"):
        AlphaZeroTrainer(map_file="maps/1v1/no_such_map.csv", num_res_blocks=1, channels=8)


def test_the_alphazero_trainer_reads_its_board_from_the_setup(tmp_path):
    from reinforcetactics.rl.alphazero_trainer import AlphaZeroTrainer

    common = dict(num_res_blocks=1, channels=8, checkpoint_dir=str(tmp_path), eval_games=0)
    on_file = AlphaZeroTrainer(map_file=BEGINNER, **common)
    assert (on_file.grid_width, on_file.grid_height) == (6, 6)
    assert on_file.map_data.equals(FileIO.load_map(str(REPO_ROOT / BEGINNER)))
    generated = AlphaZeroTrainer(map_file=None, grid_width=22, grid_height=20, seed=9, **common)
    again = AlphaZeroTrainer(map_file=None, grid_width=22, grid_height=20, seed=9, **common)
    assert (generated.grid_width, generated.grid_height) == (22, 20)
    assert generated.map_data.equals(again.map_data)


# ---------------------------------------------------------------------------
# The GUI
# ---------------------------------------------------------------------------


@pytest.fixture
def launched(monkeypatch):
    """Games ``start_new_game`` hands to a session, without running one."""
    from reinforcetactics.app import game_loop

    pygame.init()
    pygame.display.set_mode((64, 64))
    games = []

    def launch(game, renderer, bots, bot_notices, num_players=None):
        games.append(game)
        return "main_menu"

    monkeypatch.setattr(game_loop, "_launch_session", launch)
    return games


HUMAN_VS_BOT = [{"type": "human", "bot_type": None}, {"type": "computer", "bot_type": "SimpleBot"}]


def test_the_gui_starts_a_rule_variant_like_every_other_driver(launched):
    from reinforcetactics.app.game_loop import start_new_game

    result = start_new_game(
        mode="1v1", selected_map=BEGINNER, player_configs=HUMAN_VS_BOT, max_turns=40, engine_overrides=OVERRIDES
    )
    assert result == "main_menu"
    (game,) = launched
    assert game.unit_data["W"]["cost"] == 150 and game.player_gold[1] == 400
    assert game.to_dict()["engine_overrides"] == OVERRIDES
    assert game.map_file_used == BEGINNER and game.max_turns == 40
    assert game.player_configs == HUMAN_VS_BOT


def test_the_gui_random_map_game_records_no_map_file(launched):
    from reinforcetactics.app.game_loop import start_new_game

    start_new_game(mode="2v2", selected_map="random", num_players=4)
    (game,) = launched
    assert game.map_file_used is None and game.num_players == 4
    assert game.teams == {1: 1, 2: 2, 3: 1, 4: 2}  # the mode's teams on a map that declares none


@pytest.mark.parametrize(
    ("selected_map", "num_players", "reason"),
    [
        (THREE_SEAT_MAP, 2, "tiles belong to player 3"),
        (BEGINNER, 3, "player 3 has no headquarters"),
        ("maps/1v1/no_such_map.csv", 2, "map file not found"),
    ],
)
def test_the_gui_reports_a_map_it_cannot_start_and_returns_to_the_menu(launched, capsys, selected_map, num_players, reason):
    from reinforcetactics.app.game_loop import start_new_game

    assert start_new_game(mode="custom", selected_map=selected_map, num_players=num_players) == "main_menu"
    assert launched == []
    assert reason in capsys.readouterr().out


def test_the_model_picker_validates_on_the_selected_board(tmp_path):
    from reinforcetactics.ui.menus.game_setup.player_config_menu import PlayerConfigMenu

    pygame.init()
    pygame.display.set_mode((640, 480))
    model = tmp_path / "policy.zip"
    model.write_bytes(b"not a model")
    menu = PlayerConfigMenu.__new__(PlayerConfigMenu)
    menu.num_players, menu.fog_of_war = 2, False
    menu.selected_map = "maps/1v1/no_such_map.csv"
    assert menu._validate_model(str(model)) == {"valid": False, "error": "Could not read the selected map"}
    menu.selected_map = THREE_SEAT_MAP  # a map the two seats do not fit
    assert menu._validate_model(str(model)) == {"valid": False, "error": "Could not read the selected map"}


# ---------------------------------------------------------------------------
# The purchase menu shows the game's own prices
# ---------------------------------------------------------------------------


def _purchase_menu(game):
    from reinforcetactics.ui.menus import UnitPurchaseMenu

    pygame.init()
    screen = pygame.display.set_mode((640, 640))
    building = next((t.x, t.y) for row in game.grid.tiles for t in row if t.type == "b" and t.player == 1)
    return UnitPurchaseMenu(screen, game, building), building


def test_the_purchase_menu_prices_and_affordability_follow_engine_overrides():
    """It read the global unit table, so it offered a 300g Warrior as '200g' to a player holding 250."""
    game = new_game(
        GameSetup(map_file=BEGINNER, engine_overrides={"starting_gold": 250, "unit_data": {"W": {"cost": 300, "health": 22}}})
    )
    assert rules.UNIT_DATA["W"]["cost"] == 200
    menu, building = _purchase_menu(game)

    assert menu._item_labels_for_width()[0] == "Warrior - 300g"
    assert not menu._can_afford("W")
    assert menu._build_row_element(0, pygame.Rect(0, 0, 10, 10))["disabled"]
    assert "HP:22" in menu._format_unit_stats("W")
    assert menu._try_purchase(0) is None and game.units == []
    # The menu and the engine agree on every unit.
    offered = {a["unit_type"] for a in game.get_legal_actions(1)["create_unit"] if (a["x"], a["y"]) == building}
    assert {ut for ut in menu.unit_types if menu._can_afford(ut)} == offered
    assert offered and "W" not in offered


def test_the_purchase_menu_lists_enabled_units_in_the_canonical_order():
    game = new_game(GameSetup(map_file=BEGINNER, enabled_units=["S", "W", "A"]))
    menu, _building = _purchase_menu(game)
    assert menu.unit_types == ["W", "A", "S"]  # number keys 1-8 keep their meaning
    # Without overrides the game's table is the rules table.
    expected = [f"{rules.UNIT_DATA[ut]['name']} - {rules.UNIT_DATA[ut]['cost']}g" for ut in ("W", "A", "S")]
    assert menu._item_labels_for_width() == expected and expected[0] == "Warrior - 200g"


def test_file_io_has_one_strict_loader_and_no_gui_only_map_helper():
    assert not hasattr(FileIO, "map_for_new_game")
    grid = np.array(FileIO.read_map(REPO_ROOT / BEGINNER))
    assert grid.shape == (6, 6) and all(isinstance(code, str) and code == code.strip() for code in grid.ravel())
