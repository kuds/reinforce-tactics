"""One ``game_info`` layout for every replay, replays that start where their game did, and writers that fail loudly.

* The tournament runner wrote its own ``game_info`` (``turns``, ``map``, no
  rule options), so Watch Replay listed its replays as "0 turns" on a
  "Random Map", and a drawn GameState replay as "PNone Wins". Both writers
  now go through ``serialization.build_replay_game_info``.
* A game continued from a save that carried no action log (the bundled
  scenarios) starts with armies no action created; its replay started from
  the bare map and played back as an empty board without a warning. The
  replay now records the starting position.
* ``FileIO.save_game`` / ``save_replay`` wrote the destination in place and
  reported a failure by printing and returning None.
"""

import json
import logging
import os
from pathlib import Path

import numpy as np
import pygame
import pytest

from reinforcetactics.app import game_loop
from reinforcetactics.core import serialization
from reinforcetactics.core.game_state import GameState
from reinforcetactics.core.serialization import build_replay_game_info, structure_checksum
from reinforcetactics.game.bot import MediumBot, SimpleBot
from reinforcetactics.tournament import BotDescriptor, MapConfig, TournamentConfig, TournamentRunner
from reinforcetactics.ui.menus.in_game.game_over_menu import GameOverMenu
from reinforcetactics.ui.menus.save_load.replay_selection_menu import ReplaySelectionMenu
from reinforcetactics.ui.menus.save_load.save_game_menu import SaveGameMenu
from reinforcetactics.utils import replay_actions, video
from reinforcetactics.utils import settings as settings_module
from reinforcetactics.utils.file_io import FileIO
from reinforcetactics.utils.replay_actions import execute_replay_action, new_replay_game, replay_summary
from reinforcetactics.utils.replay_player import ReplayPlayer
from tests.helpers.structures import structure_snapshot

REPO_ROOT = Path(__file__).resolve().parents[1]
STARTER_MAP = str(REPO_ROOT / "maps" / "1v1" / "starter.csv")
SCENARIO_SAVES = sorted((REPO_ROOT / "saves").glob("*_scenario.json"))
OLD_TOURNAMENT_REPLAY = REPO_ROOT / "tests" / "data" / "replays" / "tournament_runner_starter.json"

# What the tournament runner adds to the shared layout.
TOURNAMENT_KEYS = {
    "bot1",
    "bot2",
    "bot1_player",
    "bot2_player",
    "winner_name",
    "capabilities_p1",
    "capabilities_p2",
    "turns",
    "map",
    "final_units_p1",
    "final_units_p2",
    "final_hp_total_p1",
    "final_hp_total_p2",
    "heal_hp_p1",
    "heal_gold_p1",
    "heal_hp_p2",
    "heal_gold_p2",
}


def _identity(x, y):
    return x, y


@pytest.fixture
def gui(tmp_path, monkeypatch):
    """Headless pygame in a temp working directory (the replay list also scans ./tournament_results)."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings_module, "_settings_instance", settings_module.Settings(str(tmp_path / "settings.json")))
    pygame.init()
    yield pygame.display.set_mode((900, 700))
    pygame.quit()


def _small_game(max_turns=None):
    grid = np.full((6, 6), "p", dtype=object)
    grid[0, 0], grid[0, 1], grid[5, 5], grid[5, 4], grid[2, 2] = "h_1", "b_1", "h_2", "b_2", "t"
    return GameState(grid, num_players=2, max_turns=max_turns, seed=5)


def _play_out(game, bots=None):
    bots = bots or {1: SimpleBot(game, player=1), 2: MediumBot(game, player=2)}
    while not game.game_over:
        bots[game.current_player].take_turn()
    return game


def _run_tournament(tmp_path, bots, *, max_turns, **config):
    config = TournamentConfig(
        name="replay_info",
        maps=[MapConfig(path=STARTER_MAP, max_turns=max_turns)],
        games_per_side=1,
        max_turns=max_turns,
        save_replays=True,
        replay_dir=str(tmp_path / "replays"),
        output_dir=str(tmp_path / "out"),
        rng_seed=7,
        **config,
    )
    return TournamentRunner(config).run(bots)


def _listed(screen, replays_dir):
    menu = ReplaySelectionMenu(screen, replays_dir=str(replays_dir))
    return {path: menu.replay_metadata[path] for path in menu.replay_files}


# ---------------------------------------------------------------------------
# One game_info layout
# ---------------------------------------------------------------------------


class TestTournamentReplaysInTheReplayList:
    def test_a_decisive_game_is_listed_with_its_turns_map_and_winner(self, gui, tmp_path):
        results = _run_tournament(
            tmp_path, [BotDescriptor.advanced_bot("AdvancedBot"), BotDescriptor.simple_bot("SimpleBot")], max_turns=60
        )
        decisive = [game for game in results.game_results if game.winner in (1, 2)]
        assert decisive and all(game.replay_path for game in results.game_results)

        listed = _listed(gui, tmp_path / "replays")

        assert set(listed) == {game.replay_path for game in results.game_results}
        for game in decisive:
            shown = listed[game.replay_path]
            assert shown["total_turns"] == game.turns > 0  # was 0
            assert shown["map_name"] == "Starter"  # was "Random Map"
            assert shown["winner"] == game.winner and shown["result"] == f"P{game.winner} Wins"
            assert shown["num_players"] == 2 and shown["max_turns"] == 60

    def test_a_drawn_game_is_listed_as_a_draw(self, gui, tmp_path):
        results = _run_tournament(tmp_path, [BotDescriptor.simple_bot("One"), BotDescriptor.simple_bot("Two")], max_turns=3)
        assert [game.winner for game in results.game_results] == [0, 0]

        for shown in _listed(gui, tmp_path / "replays").values():
            assert (shown["result"], shown["winner"], shown["total_turns"]) == ("Draw", None, 3)

    def test_a_replay_in_the_runners_earlier_layout_is_still_listed_correctly(self, gui, tmp_path):
        """It records ``turns`` and ``map`` only; such replays are in every earlier results folder."""
        game_info = json.loads(OLD_TOURNAMENT_REPLAY.read_text())["game_info"]
        assert "total_turns" not in game_info and "map_file" not in game_info
        (tmp_path / "replays").mkdir()
        copy = tmp_path / "replays" / "game_old_layout.json"
        copy.write_bytes(OLD_TOURNAMENT_REPLAY.read_bytes())

        shown = _listed(gui, tmp_path / "replays")[str(copy)]

        assert (shown["total_turns"], shown["map_name"], shown["result"]) == (game_info["turns"], "Starter", "P1 Wins")


class TestEngineReplaysInTheReplayList:
    def test_a_draw_is_a_draw_not_pnone_wins(self, gui, tmp_path):
        game = _small_game(max_turns=2)
        while not game.game_over:
            game.end_turn()
        assert game.winner is None
        path = game.save_replay_to_file(str(tmp_path / "replays" / "replay_draw.json"))

        shown = _listed(gui, tmp_path / "replays")[path]

        assert (shown["result"], shown["winner"], shown["total_turns"]) == ("Draw", None, 2)

    def test_an_unfinished_game_is_incomplete(self, gui, tmp_path):
        game = _small_game()
        game.end_turn()
        path = game.save_replay_to_file(str(tmp_path / "replays" / "replay_quit.json"))

        assert _listed(gui, tmp_path / "replays")[path]["result"] == "Incomplete"


@pytest.mark.parametrize(
    "game_info,expected",
    [
        ({"total_turns": 9, "map_file": "maps/a.csv", "winner": 2, "game_over": True}, (9, "maps/a.csv", True, 2)),
        ({"turns": 23, "map": "maps/b.csv", "winner": 0, "game_over": True}, (23, "maps/b.csv", True, None)),
        ({"total_turns": 4, "turns": 99, "map_file": "x.csv", "map": "y.csv", "winner": None}, (4, "x.csv", False, None)),
        ({"total_turns": 0, "map_file": None, "winner": 1, "game_over": False}, (0, None, False, 1)),
        ({}, (None, None, False, None)),
    ],
)
def test_replay_summary_reads_either_layout(game_info, expected):
    summary = replay_summary(game_info)
    assert (summary["total_turns"], summary["map_file"], summary["game_over"], summary["winner"]) == expected


class TestTheSharedLayout:
    def test_a_tournament_replay_has_every_entry_an_engine_replay_has(self, tmp_path):
        """The runner's own dict had no num_players, enabled_units, fog_of_war, engine_overrides or teams."""
        results = _run_tournament(
            tmp_path,
            [BotDescriptor.advanced_bot("AdvancedBot"), BotDescriptor.simple_bot("SimpleBot")],
            max_turns=40,
            enabled_units=["W", "A"],
        )
        game_info = json.loads(Path(results.game_results[0].replay_path).read_text())["game_info"]
        engine_keys = set(build_replay_game_info(_small_game()))

        assert set(game_info) == engine_keys | TOURNAMENT_KEYS
        # The rule options the game was played under.
        assert game_info["enabled_units"] == ["W", "A"]
        assert (game_info["num_players"], game_info["fog_of_war"], game_info["teams"]) == (2, False, {"1": 1, "2": 2})
        assert game_info["engine_overrides"] == {} and game_info["begin_first_turn"] is False
        assert (game_info["map_file"], game_info["max_turns"]) == (STARTER_MAP, 40)
        assert game_info["initial_map"] == FileIO.load_map(STARTER_MAP).values.tolist()
        # The entries the runner always wrote say the same as the shared ones.
        assert game_info["turns"] == game_info["total_turns"] == results.game_results[0].turns
        assert game_info["map"] == game_info["map_file"]
        for player in (1, 2):
            assert game_info[f"final_units_p{player}"] == game_info["final_unit_counts"].get(str(player), 0)
            assert game_info[f"final_hp_total_p{player}"] == game_info["final_hp_totals"].get(str(player), 0)
            assert game_info[f"heal_hp_p{player}"] == game_info["healing_totals"][str(player)]["hp"]
        assert [config["name"] for config in game_info["player_configs"]] == ["AdvancedBot", "SimpleBot"]

    def test_playback_is_built_with_the_recorded_rule_options(self, tmp_path):
        """A tournament restricted to two unit types used to be played back with all eight enabled."""
        results = _run_tournament(
            tmp_path,
            [BotDescriptor.advanced_bot("AdvancedBot"), BotDescriptor.simple_bot("SimpleBot")],
            max_turns=40,
            enabled_units=["W", "A"],
        )
        replay = json.loads(Path(results.game_results[0].replay_path).read_text())

        game = new_replay_game(replay["game_info"], FileIO.load_replay_map(replay["game_info"]))

        assert game.enabled_units == ["W", "A"] and game.max_turns == 40

    def test_a_draw_keeps_the_runners_winner_zero(self, tmp_path):
        """Results files and the resume scan read 0 for a draw; the engine's own record is None."""
        results = _run_tournament(tmp_path, [BotDescriptor.simple_bot("One"), BotDescriptor.simple_bot("Two")], max_turns=3)
        game_info = json.loads(Path(results.game_results[0].replay_path).read_text())["game_info"]
        assert (game_info["winner"], game_info["winner_name"], game_info["end_reason"]) == (0, "Draw", "max_turns_draw")
        assert game_info["game_over"] is True

    def test_extra_entries_win_and_map_file_can_be_given(self):
        game = _small_game()
        game.map_file_used = "maps/own.csv"

        assert build_replay_game_info(game)["map_file"] == "maps/own.csv"
        info = build_replay_game_info(game, map_file="maps/given.csv", extra={"winner": 0, "bot1": "A"})
        assert (info["map_file"], info["winner"], info["bot1"]) == ("maps/given.csv", 0, "A")
        assert info["replay_schema_version"] == replay_actions.REPLAY_SCHEMA_VERSION

    def test_a_replay_that_cannot_be_written_does_not_cost_the_game_its_result(self, tmp_path, monkeypatch, caplog):
        """The write happens inside the game's try block: a full disk must not turn a win into an errored game."""

        def full_disk(action_history, game_info, filepath=None):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(FileIO, "save_replay", staticmethod(full_disk))

        with caplog.at_level(logging.ERROR, logger="reinforcetactics.tournament.runner"):
            results = _run_tournament(
                tmp_path, [BotDescriptor.advanced_bot("AdvancedBot"), BotDescriptor.simple_bot("SimpleBot")], max_turns=60
            )

        assert len(results.game_results) == 2
        assert all(game.error is None and game.replay_path is None and game.turns > 0 for game in results.game_results)
        assert any(game.winner in (1, 2) for game in results.game_results)
        assert caplog.text.count("Could not save the replay of game") == 2 and "No space left on device" in caplog.text


class TestStructureChecksum:
    def test_playback_reaches_the_recorded_structures(self, gui, tmp_path):
        game = _play_out(_small_game(max_turns=14))
        replay = json.loads(Path(game.save_replay_to_file(str(tmp_path / "replay.json"))).read_text())
        game_info = replay["game_info"]
        assert game_info["final_structure_checksum"] == structure_checksum(game)

        plain = new_replay_game(game_info, FileIO.load_replay_map(game_info))
        for action in replay["actions"]:
            execute_replay_action(plain, action, _identity)
        # The replay viewer frames the map with ocean; the checksum has no coordinates in it.
        framed = ReplayPlayer(replay, FileIO.load_replay_map(game_info))
        while framed.current_action_index < len(framed.actions):
            framed.step_forward()

        assert framed.game_state.grid.width > game.grid.width
        assert structure_checksum(plain) == structure_checksum(framed.game_state) == game_info["final_structure_checksum"]

    @pytest.mark.parametrize("field,value", [("health", 1), ("player", 2), ("regenerating", True)])
    def test_it_changes_with_any_structure_state(self, field, value):
        game = _small_game()
        before = structure_checksum(game)
        tower = game.grid.get_tile(2, 2)
        assert tower.is_capturable() and getattr(tower, field) != value

        setattr(tower, field, value)

        assert structure_checksum(game) != before

    def test_it_ignores_units_and_terrain(self):
        game = _small_game()
        before = structure_checksum(game)
        game.place_unit("W", 3, 3, 1)
        assert structure_checksum(game) == before


# ---------------------------------------------------------------------------
# A replay starts where its game started
# ---------------------------------------------------------------------------


def _units(game, offset=(0, 0)):
    return sorted(
        (unit.unit_id, unit.type, unit.player, unit.x - offset[0], unit.y - offset[1], unit.health) for unit in game.units
    )


def _continue_scenario(path, turns=6, seed=9):
    save = json.loads(path.read_text())
    save["seed"] = seed
    game = GameState.from_dict(save)
    game.max_turns = game.turn_number + turns
    return _play_out(game)


@pytest.mark.parametrize("path", SCENARIO_SAVES, ids=lambda p: p.stem)
class TestReplayOfAGameContinuedFromAScenario:
    def test_the_save_loads_from_any_working_directory(self, path, tmp_path, monkeypatch):
        """As format 1 files they named a map by relative path and loaded only from the repository root."""
        monkeypatch.chdir(tmp_path)
        game = GameState.from_dict(json.loads(path.read_text()))
        assert game.units and game.initial_state is not None
        assert len(game.initial_state["units"]) == len(game.units)

    def test_the_replay_records_the_starting_armies(self, path, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        start = GameState.from_dict(json.loads(path.read_text()))
        game = _continue_scenario(path)

        game_info = json.loads(Path(game.save_replay_to_file(str(tmp_path / "replay.json"))).read_text())["game_info"]

        position = game_info["initial_state"]
        assert [unit["unit_id"] for unit in position["units"]] == [unit.unit_id for unit in start.units]
        assert [(u["type"], u["x"], u["y"], u["player"], u["health"]) for u in position["units"]] == [
            (u.type, u.x, u.y, u.player, u.health) for u in start.units
        ]
        assert position["turn_number"] == start.turn_number and position["current_player"] == start.current_player
        assert position["player_gold"] == {str(p): gold for p, gold in start.player_gold.items()}
        assert position["next_unit_id"] == start._next_unit_id

    def test_playback_reproduces_the_game(self, path, tmp_path, monkeypatch, caplog):
        """It used to start from the bare map: every recorded unit was missing, and nothing said so."""
        monkeypatch.chdir(tmp_path)
        game = _continue_scenario(path)
        replay = json.loads(Path(game.save_replay_to_file(str(tmp_path / "replay.json"))).read_text())
        game_info = replay["game_info"]

        playback = new_replay_game(game_info, FileIO.load_replay_map(game_info))
        assert len(playback.units) == len(game_info["initial_state"]["units"]) > 0
        with caplog.at_level(logging.WARNING, logger="reinforcetactics.utils.replay_actions"):
            for action in replay["actions"]:
                execute_replay_action(playback, action, _identity)

        assert not caplog.records
        assert _units(playback) == _units(game)
        assert structure_snapshot(playback) == structure_snapshot(game)
        assert (playback.game_over, playback.winner, playback.turn_number) == (game.game_over, game.winner, game.turn_number)
        assert playback.player_gold == game.player_gold
        assert {p: dict(t) for p, t in playback.healing_totals.items()} == {p: dict(t) for p, t in game.healing_totals.items()}

    def test_the_replay_viewer_and_video_export_reproduce_it_on_their_framed_maps(self, path, gui, tmp_path, caplog):
        game = _continue_scenario(path)
        replay = json.loads(Path(game.save_replay_to_file(str(tmp_path / "replay.json"))).read_text())
        game_info = replay["game_info"]
        filmed = {}

        class _NoWriter:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def write(self, frame):
                pass

        def _capture(frame, info, game_state):
            filmed["game"] = game_state
            return frame

        with caplog.at_level(logging.WARNING, logger="reinforcetactics.utils.replay_actions"):
            player = ReplayPlayer(replay, FileIO.load_replay_map(game_info))
            offset = (player.padding_offset_x, player.padding_offset_y)
            at_start = _units(player.game_state, offset)
            while player.current_action_index < len(player.actions):
                player.step_forward()
            at_end = _units(player.game_state, offset)
            # Stepping back rebuilds the game from action 0: the armies must be there again.
            player.restart()
            after_restart = _units(player.game_state, offset)

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(video, "_VideoWriter", _NoWriter)
                patch.setattr(video, "_overlay_game_over", _capture)
                video.record_replay_to_video(replay, str(tmp_path / "out.mp4"), fps=1)

        assert not caplog.records
        assert (
            at_start
            == after_restart
            == sorted(
                (u["unit_id"], u["type"], u["player"], u["x"], u["y"], u["health"])
                for u in game_info["initial_state"]["units"]
            )
        )
        assert at_end == _units(game)
        assert _units(filmed["game"], (2, 2)) == _units(game)  # video export adds a two-tile border
        assert structure_checksum(filmed["game"]) == game_info["final_structure_checksum"]


class TestStartingPosition:
    scenario = REPO_ROOT / "saves" / "skirmish_scenario.json"

    def test_a_game_from_the_bare_map_records_none(self, tmp_path):
        game = _small_game(max_turns=8)
        assert game.initial_state is None
        _play_out(game)

        assert "initial_state" not in game.to_dict()
        assert "initial_state" not in build_replay_game_info(game)
        # Nor does one that was saved and loaded on the way, with or without actions behind it.
        assert GameState.from_dict(json.loads(json.dumps(game.to_dict()))).initial_state is None
        assert GameState.from_dict(json.loads(json.dumps(_small_game().to_dict()))).initial_state is None

    def test_a_save_with_no_log_is_its_own_starting_position(self):
        """So the bundled saves re-save byte for byte: nothing is added until there is a log to explain."""
        save = json.loads(self.scenario.read_text())
        game = GameState.from_dict(save)

        assert game.initial_state == serialization.starting_position(game)
        assert "initial_state" not in game.to_dict()

    def test_it_survives_a_save_in_the_middle_of_the_game(self, caplog):
        save = json.loads(self.scenario.read_text())
        save["seed"] = 4
        game = GameState.from_dict(save)
        start = json.loads(json.dumps(game.initial_state))
        bots = {1: SimpleBot(game, player=1), 2: MediumBot(game, player=2)}
        for _ in range(3):
            bots[game.current_player].take_turn()

        saved = json.loads(json.dumps(game.to_dict()))
        assert saved["initial_state"] == start and saved["action_history"]
        resumed = GameState.from_dict(saved)

        assert resumed.initial_state == start
        assert json.loads(json.dumps(resumed.to_dict())) == saved
        resumed.max_turns = resumed.turn_number + 4
        _play_out(resumed)
        game_info = json.loads(json.dumps(build_replay_game_info(resumed)))
        playback = new_replay_game(game_info, FileIO.load_replay_map(game_info))
        with caplog.at_level(logging.WARNING, logger="reinforcetactics.utils.replay_actions"):
            for action in resumed.action_history:
                execute_replay_action(playback, action, _identity)
        assert not caplog.records
        assert _units(playback) == _units(resumed)
        assert structure_checksum(playback) == game_info["final_structure_checksum"]

    def test_the_record_is_not_changed_by_play_and_is_shared_with_search_clones(self):
        game = GameState.from_dict(json.loads(self.scenario.read_text()))
        before = json.loads(json.dumps(game.initial_state))
        clone = game.clone_for_search()
        SimpleBot(game, player=1).take_turn()

        assert game.initial_state == before
        assert clone.initial_state is game.initial_state  # not deep-copied on every MCTS clone

    def test_restore_moves_every_coordinate_onto_a_framed_map(self):
        game = _small_game()
        game.place_unit("A", 3, 2, 1)
        archer = game.units[0]
        archer.original_x, archer.original_y = 2, 2
        archer.visible_enemies_at_action_start = {(4, 4)}
        game.grid.get_tile(2, 2).player = 2
        game.player_gold[2] = 77
        game.turn_number, game.current_player = 5, 2
        position = json.loads(json.dumps(serialization.starting_position(game)))
        framed_map, dx, dy = FileIO.pad_for_display(game.initial_map_data, min_size=0, border_size=3)
        framed = GameState(framed_map, num_players=2)

        serialization.restore_starting_position(framed, position, lambda x, y: (x + dx, y + dy))

        (unit,) = framed.units
        assert (unit.x, unit.y, unit.original_x, unit.original_y) == (6, 5, 5, 5)
        assert unit.visible_enemies_at_action_start == {(7, 7)}
        assert unit.unit_id == archer.unit_id and framed._next_unit_id == game._next_unit_id
        assert framed.grid.get_tile(5, 5).player == 2
        assert (framed.player_gold[2], framed.turn_number, framed.current_player) == (77, 5, 2)
        assert structure_checksum(framed) == structure_checksum(game)


class TestAnActorThatCannotBeFoundIsReported:
    """``_resolve_or_warn`` stayed silent for a record with no unit id when nothing stood at its position."""

    move = {"type": "move", "player": 1, "from_x": 1, "from_y": 1, "to_x": 2, "to_y": 1}

    def test_a_record_without_an_id_and_without_a_unit_at_its_position_warns(self, caplog):
        game = _small_game()

        with caplog.at_level(logging.WARNING, logger="reinforcetactics.utils.replay_actions"):
            execute_replay_action(game, dict(self.move), _identity)

        assert len(caplog.records) == 1
        assert "move actor has no unit id and no unit stands at (1, 1)" in caplog.text
        assert "diverged" in caplog.text

    def test_one_found_by_position_does_not(self, caplog):
        game = _small_game()
        game.place_unit("W", 1, 1, 1)

        with caplog.at_level(logging.WARNING, logger="reinforcetactics.utils.replay_actions"):
            execute_replay_action(game, dict(self.move), _identity)

        assert not caplog.records
        assert (game.units[0].x, game.units[0].y) == (2, 1)

    def test_a_scenario_replay_stripped_of_its_starting_position_is_loud(self, tmp_path, caplog):
        game = _continue_scenario(REPO_ROOT / "saves" / "skirmish_scenario.json", turns=2)
        game_info = build_replay_game_info(game)
        del game_info["initial_state"]

        playback = new_replay_game(game_info, FileIO.load_replay_map(game_info))
        with caplog.at_level(logging.WARNING, logger="reinforcetactics.utils.replay_actions"):
            for action in game.action_history:
                execute_replay_action(playback, action, _identity)

        assert caplog.records


# ---------------------------------------------------------------------------
# Writers: whole file or none, and an error instead of None
# ---------------------------------------------------------------------------


class TestSaveAndReplayWriters:
    def test_they_write_what_they_wrote_before(self, tmp_path):
        game = _play_out(_small_game(max_turns=4))

        save_path = FileIO.save_game(game, str(tmp_path / "deep" / "er" / "save.json"))
        replay_path = FileIO.save_replay(game.action_history, {"winner": 1}, str(tmp_path / "replay.json"))

        assert json.loads(Path(save_path).read_text()) == json.loads(json.dumps(game.to_dict()))
        replay = json.loads(Path(replay_path).read_text())
        assert replay["game_info"] == {"winner": 1}
        assert replay["actions"] == json.loads(json.dumps(game.action_history))
        assert sorted(p.name for p in tmp_path.iterdir()) == ["deep", "replay.json"]  # no temporary file left

    def test_default_paths_are_under_saves_and_replays(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        game = _small_game()
        game.end_turn()

        assert Path(FileIO.save_game(game)).parent == Path("saves")
        assert Path(game.save_replay_to_file()).parent == Path("replays")

    @pytest.mark.parametrize("writer", ["save", "replay"])
    def test_an_interrupted_write_leaves_the_previous_file(self, tmp_path, monkeypatch, writer):
        """Both used to ``open(path, "w")`` and dump into it: a failure part-way left a truncated JSON file."""
        game = _small_game()
        game.end_turn()
        target = tmp_path / "slot.json"
        target.write_text('{"previous": true}')

        def interrupted(src, dst):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(os, "replace", interrupted)
        with pytest.raises(OSError, match="No space left on device"):
            if writer == "save":
                game.save_to_file(str(target))
            else:
                game.save_replay_to_file(str(target))

        assert json.loads(target.read_text()) == {"previous": True}
        assert [p.name for p in tmp_path.iterdir()] == ["slot.json"]

    @pytest.mark.parametrize("writer", ["save", "replay"])
    def test_a_path_that_cannot_be_written_is_an_error_not_none(self, tmp_path, writer, capsys):
        game = _small_game()
        game.end_turn()
        (tmp_path / "blocker").write_text("a file where a folder is needed")
        target = str(tmp_path / "blocker" / "out.json")

        with pytest.raises(OSError):
            if writer == "save":
                FileIO.save_game(game, target)
            else:
                FileIO.save_replay(game.action_history, {}, target)
        assert capsys.readouterr().out == ""

    def test_data_json_cannot_hold_is_refused_before_anything_is_written(self, tmp_path):
        target = tmp_path / "replay.json"
        with pytest.raises(TypeError):
            FileIO.save_replay([{"type": "end_turn"}], {"bad": object()}, str(target))
        assert list(tmp_path.iterdir()) == []


class _Unwritable:
    """A game whose save and replay cannot be written."""

    turn_number = 3
    teams = {1: 1, 2: 2}
    winner = 1

    def save_replay_to_file(self, filepath=None):
        raise OSError(30, "Read-only file system")

    def save_to_file(self, filepath=None):
        raise OSError(30, "Read-only file system")


class TestTheGuiReportsAFailedWrite:
    def test_the_autosave_logs_it_and_the_session_goes_on(self, caplog):
        with caplog.at_level(logging.ERROR, logger="reinforcetactics.app.game_loop"):
            assert game_loop._autosave_replay(_Unwritable()) is None
        assert "Could not save the replay" in caplog.text and "Read-only file system" in caplog.text

    def test_the_autosave_returns_the_path(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        game = _small_game()
        game.end_turn()
        path = game_loop._autosave_replay(game)
        assert path and Path(path).is_file()

    def test_the_game_over_screen_says_so(self, gui, caplog):
        menu = GameOverMenu(winner=1, game_state=_Unwritable(), screen=gui)

        with caplog.at_level(logging.ERROR):
            assert menu._save_replay() == "saved_replay"

        assert menu.status_message == "Could not save replay"
        assert "Read-only file system" in caplog.text

    def test_the_save_menu_shows_an_error_and_stays_open(self, gui, caplog):
        menu = SaveGameMenu(_Unwritable(), screen=gui)
        menu.name_input.text = "slot1"

        with caplog.at_level(logging.ERROR):
            assert menu._save_game() is None

        assert menu.prompt.error_message
        assert "Read-only file system" in caplog.text
