"""Every save and replay committed to the repository loads and plays in the formats the game supports.

The game loads save format 2 and plays back replay schema 3, the formats it
writes; format 1 saves and schema 1/2 replays are refused with the reason
(they used to load with defaults for what they lacked, and the two schema 1
replays that were committed no longer reproduced their games). The eight
scenario saves under ``saves/`` were format 1 files and are format 2 now;
``tests/data/replays`` holds replays from each writer
(``GameState.save_replay_to_file`` and the tournament runner): two recorded
before the writers shared one ``game_info`` layout, which must keep playing,
and two recorded since, which also carry a structure checksum and, for the
game continued from a scenario save, the position it started from. A file
added to those places in a format the game cannot open, or a change that
makes a committed one stop loading or play back differently, fails here.
"""

import json
import logging
from pathlib import Path

import pygame
import pytest

from reinforcetactics.app import game_loop
from reinforcetactics.app.bot_factory import create_bots_from_config
from reinforcetactics.core.game_state import SAVE_FORMAT_VERSION, GameState
from reinforcetactics.core.serialization import structure_checksum
from reinforcetactics.utils import replay_actions, video
from reinforcetactics.utils import settings as settings_module
from reinforcetactics.utils.file_io import FileIO
from reinforcetactics.utils.replay_player import ReplayPlayer

REPO_ROOT = Path(__file__).resolve().parents[1]

# The armies docs-site/docs/maps.mdx describes: units per scenario.
SCENARIO_UNITS = {
    "cavalry_charge_scenario.json": 16,
    "cleric_vigil_scenario.json": 12,
    "last_stand_scenario.json": 10,
    "mage_showdown_scenario.json": 14,
    "mountain_snipers_scenario.json": 16,
    "rogue_flank_scenario.json": 20,
    "skirmish_scenario.json": 8,
    "sorcerer_cabal_scenario.json": 18,
}
COMMITTED_SAVES = sorted((REPO_ROOT / "saves").glob("*.json"))


def _is_replay(path):
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and "actions" in data and "game_info" in data


COMMITTED_REPLAYS = sorted(
    path
    for folder in ("tournament_results", "tests/data")
    for path in (REPO_ROOT / folder).rglob("*.json")
    if _is_replay(path)
)


def _json(data):
    return json.loads(json.dumps(data))


def _identity(x, y):
    return x, y


@pytest.fixture
def headless_gui(tmp_path, monkeypatch):
    """Headless pygame in a temp working directory with its own settings file."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings_module, "_settings_instance", settings_module.Settings(str(tmp_path / "settings.json")))
    pygame.init()
    yield tmp_path
    pygame.quit()


# ---------------------------------------------------------------------------
# Saves
# ---------------------------------------------------------------------------


def test_the_scenario_saves_are_all_committed():
    assert {path.name for path in COMMITTED_SAVES} == set(SCENARIO_UNITS)


@pytest.mark.parametrize("path", COMMITTED_SAVES, ids=lambda p: p.name)
class TestCommittedSaves:
    def test_it_is_the_format_the_game_writes(self, path):
        """Loaded with no map argument, it re-saves as the file it was loaded from."""
        data = json.loads(path.read_text())
        assert data["save_format_version"] == SAVE_FORMAT_VERSION

        game = GameState.from_dict(_json(data))
        resaved = _json(game.to_dict())

        # A scenario records no dice: its seed and RNG position are null, so
        # each load draws a fresh seed (as loading the format 1 files did).
        assert data["seed"] is None and data["rng_state"] is None
        assert resaved["seed"] is not None and resaved["rng_state"]
        volatile = ("seed", "rng_state")
        assert {k: v for k, v in resaved.items() if k not in volatile} == {k: v for k, v in data.items() if k not in volatile}
        assert _json(GameState.from_dict(_json(resaved)).to_dict()) == resaved

    def test_its_units_have_ids_and_its_army_is_the_documented_one(self, path):
        """As format 1 files the units had no ids, so replays of games continued from them could not find them."""
        data = json.loads(path.read_text())
        game = GameState.from_dict(data)

        ids = [unit.unit_id for unit in game.units]
        assert all(isinstance(unit_id, int) for unit_id in ids) and len(set(ids)) == len(ids)
        assert game._next_unit_id > max(ids)
        assert len(game.units) == SCENARIO_UNITS[path.name]
        assert all(0 < unit.health <= unit.max_health for unit in game.units)
        assert game.current_player == 1 and not game.game_over
        assert not game.action_history

    def test_it_seats_a_human_against_simplebot(self, path, tmp_path, monkeypatch):
        """The opponent used to come from a fallback for saves with no seats recorded."""
        monkeypatch.chdir(tmp_path)  # nothing is read from the working directory
        game = GameState.from_dict(json.loads(path.read_text()))

        bots = create_bots_from_config(game, game.player_configs)

        assert [config["type"] for config in game.player_configs] == ["human", "computer"]
        assert {player: type(bot).__name__ for player, bot in bots.items()} == {2: "SimpleBot"}

    def test_a_game_continues_from_it(self, path):
        from reinforcetactics.game.bot import SimpleBot

        game = GameState.from_dict(json.loads(path.read_text()))
        game.max_turns = game.turn_number + 6
        bots = {player: SimpleBot(game, player=player) for player in (1, 2)}
        assert game.get_legal_actions(game.current_player)["end_turn"]

        while not game.game_over:
            bots[game.current_player].take_turn()

        assert game.action_history
        # Units created after the load never reuse a saved unit's id.
        ids = [unit.unit_id for unit in game.units]
        assert len(set(ids)) == len(ids)


# ---------------------------------------------------------------------------
# Replays
# ---------------------------------------------------------------------------


def _recorded_outcome(game_info):
    """The replay's own checksums: (game_over, winner, {player: units}, {player: hp}, auto-heal totals)."""
    winner = game_info.get("winner") or None  # the tournament runner records a draw as 0
    if "final_unit_counts" in game_info:  # GameState.save_replay_to_file
        counts = {int(p): n for p, n in game_info["final_unit_counts"].items()}
        hp = {int(p): n for p, n in game_info["final_hp_totals"].items()}
        healing = {int(p): dict(totals) for p, totals in game_info["healing_totals"].items()}
    else:  # tournament runner
        counts = {p: game_info[f"final_units_p{p}"] for p in (1, 2) if game_info[f"final_units_p{p}"]}
        hp = {p: game_info[f"final_hp_total_p{p}"] for p in (1, 2) if game_info[f"final_units_p{p}"]}
        healing = {p: {"hp": game_info[f"heal_hp_p{p}"], "gold": game_info[f"heal_gold_p{p}"]} for p in (1, 2)}
    return game_info["game_over"], winner, counts, hp, healing


def _assert_structures_match(game, game_info):
    """Unit counts and HP do not show a playback whose structures alone differ; replays written since record them too."""
    if "final_structure_checksum" in game_info:
        assert structure_checksum(game) == game_info["final_structure_checksum"]


def _played_outcome(game):
    counts: dict[int, int] = {}
    hp: dict[int, int] = {}
    for unit in game.units:
        counts[unit.player] = counts.get(unit.player, 0) + 1
        hp[unit.player] = hp.get(unit.player, 0) + unit.health
    return game.game_over, game.winner, counts, hp, {p: dict(totals) for p, totals in game.healing_totals.items()}


# Recorded before the writers shared serialization.build_replay_game_info, and since.
EARLIER_REPLAYS = {"engine_writer_skirmish_fog.json", "tournament_runner_starter.json"}
SHARED_LAYOUT_REPLAYS = {"engine_writer_scenario_continued.json", "tournament_runner_shared_game_info.json"}


def test_a_replay_from_each_writer_is_committed():
    by_name = {path.name: json.loads(path.read_text())["game_info"] for path in COMMITTED_REPLAYS}
    assert EARLIER_REPLAYS | SHARED_LAYOUT_REPLAYS <= set(by_name)

    # The earlier ones are the proof that a replay without the added keys still plays.
    for name in EARLIER_REPLAYS:
        assert "final_structure_checksum" not in by_name[name] and "initial_state" not in by_name[name]
    assert "total_turns" not in by_name["tournament_runner_starter.json"]
    for name in SHARED_LAYOUT_REPLAYS:
        assert by_name[name]["final_structure_checksum"]
        assert by_name[name]["replay_schema_version"] == replay_actions.REPLAY_SCHEMA_VERSION
    # A game continued from a bundled scenario: its armies are in no action, so the replay records them.
    scenario = by_name["engine_writer_scenario_continued.json"]
    assert len(scenario["initial_state"]["units"]) == SCENARIO_UNITS["last_stand_scenario.json"]
    assert "initial_state" not in by_name["tournament_runner_shared_game_info.json"]


@pytest.mark.parametrize("path", COMMITTED_REPLAYS, ids=lambda p: str(p.relative_to(REPO_ROOT)))
class TestCommittedReplays:
    def test_it_is_a_schema_playback_supports(self, path):
        game_info = json.loads(path.read_text())["game_info"]
        assert replay_actions.get_schema_version(game_info) >= replay_actions.REPLAY_SCHEMA_VERSION

    def test_it_plays_back_to_its_recorded_outcome(self, path, caplog):
        replay = json.loads(path.read_text())
        game_info = replay["game_info"]
        game = replay_actions.new_replay_game(game_info, FileIO.load_replay_map(game_info))

        with caplog.at_level(logging.WARNING, logger="reinforcetactics.utils.replay_actions"):
            for action in replay["actions"]:
                replay_actions.execute_replay_action(game, action, _identity)

        assert not caplog.records  # no action refused, no unit lost
        assert _played_outcome(game) == _recorded_outcome(game_info)
        assert game.end_reason == game_info["end_reason"]
        _assert_structures_match(game, game_info)

    def test_the_replay_viewer_plays_it_back_the_same(self, path, headless_gui, caplog):
        replay = json.loads(path.read_text())
        game_info = replay["game_info"]

        player = ReplayPlayer(replay, FileIO.load_replay_map(game_info))
        with caplog.at_level(logging.WARNING, logger="reinforcetactics.utils.replay_actions"):
            while player.current_action_index < len(player.actions):
                player.step_forward()

        assert not caplog.records
        assert _played_outcome(player.game_state) == _recorded_outcome(game_info)
        _assert_structures_match(player.game_state, game_info)

    def test_the_replay_list_shows_its_turns_map_and_result(self, path, headless_gui):
        """Tournament replays used to be listed as "0 turns" on a "Random Map", and an engine draw as "PNone Wins"."""
        from reinforcetactics.ui.menus.save_load.replay_selection_menu import ReplaySelectionMenu

        game_info = json.loads(path.read_text())["game_info"]
        replays_dir = headless_gui / "replays"
        replays_dir.mkdir()
        listed = replays_dir / f"replay_{path.name}"
        listed.write_bytes(path.read_bytes())

        menu = ReplaySelectionMenu(pygame.display.set_mode((900, 700)), replays_dir=str(replays_dir))

        assert menu.replay_files == [str(listed)]
        shown = menu.replay_metadata[str(listed)]
        turns = game_info["total_turns"] if "total_turns" in game_info else game_info["turns"]
        map_file = game_info.get("map_file") or game_info["map"]
        assert shown["total_turns"] == turns > 0
        assert shown["map_name"] == Path(map_file).stem.replace("_", " ").title()
        winner = game_info["winner"] or None
        assert shown["winner"] == winner
        assert shown["result"] == (f"P{winner} Wins" if winner else "Draw")
        assert shown["initial_map"] == game_info["initial_map"]


class TestAReplayWithAnLLMSeat:
    """Replays recorded before the LLM bots were removed name an 'llm' seat; they still load and play back."""

    LLM_SEAT = {"player_no": 2, "type": "llm", "name": "claude-3-5-sonnet", "temperature": 0.5, "max_tokens": 8000}

    @pytest.fixture
    def replay_path(self, headless_gui):
        replay = json.loads((REPO_ROOT / "tests/data/replays/tournament_runner_shared_game_info.json").read_text())
        replay["game_info"]["player_configs"][1] = dict(self.LLM_SEAT)
        replay["game_info"]["bot2"] = "ClaudeBot"
        replays_dir = headless_gui / "replays"
        replays_dir.mkdir()
        path = replays_dir / "replay_llm_seat.json"
        path.write_text(json.dumps(replay))
        return path

    def test_the_replay_viewer_plays_it_back_to_its_recorded_outcome(self, replay_path, caplog):
        replay = FileIO.load_replay(str(replay_path))
        game_info = replay["game_info"]
        assert game_info["player_configs"][1] == self.LLM_SEAT

        player = ReplayPlayer(replay, FileIO.load_replay_map(game_info))
        with caplog.at_level(logging.WARNING, logger="reinforcetactics.utils.replay_actions"):
            while player.current_action_index < len(player.actions):
                player.step_forward()

        assert not caplog.records
        assert _played_outcome(player.game_state) == _recorded_outcome(game_info)
        _assert_structures_match(player.game_state, game_info)

    def test_the_replay_list_names_the_model(self, replay_path, headless_gui):
        from reinforcetactics.ui.menus.save_load.replay_selection_menu import ReplaySelectionMenu

        menu = ReplaySelectionMenu(pygame.display.set_mode((900, 700)), replays_dir=str(replay_path.parent))

        assert menu.replay_files == [str(replay_path)]
        shown = menu.replay_metadata[str(replay_path)]
        assert (shown["player2"], shown["result"], shown["total_turns"]) == ("claude-3-5-sonnet", "P1 Wins", 8)


# ---------------------------------------------------------------------------
# Replays in a schema playback no longer supports
# ---------------------------------------------------------------------------


def _old_replay(version=None):
    """A schema 1/2 replay: units recorded by position only, no unit ids."""
    game_info = {
        "num_players": 2,
        "initial_map": [["h_1", "b_1", "p", "p"], ["p", "p", "p", "p"], ["p", "p", "b_2", "h_2"]],
        "winner": 1,
    }
    if version is not None:
        game_info["replay_schema_version"] = version
    actions = [
        {"type": "create_unit", "player": 1, "unit_type": "W", "x": 1, "y": 0},
        {"type": "move", "player": 1, "from_x": 1, "from_y": 0, "to_x": 1, "to_y": 1},
        {"type": "end_turn", "player": 1},
    ]
    return {"game_info": game_info, "actions": actions}


class TestUnsupportedReplaySchemas:
    @pytest.mark.parametrize("version", [None, 1, 2, "1"])
    def test_schema_1_and_2_are_refused_with_the_reason(self, version):
        """A game_info without the field is schema 1. Both used to be played back by re-running the engine."""
        game_info = _old_replay(version)["game_info"]
        expected = int(version or 1)

        with pytest.raises(
            ValueError, match=rf"replay schema v{expected} is no longer supported; only replays .* v3 or later"
        ):
            replay_actions.get_schema_version(game_info)

    @pytest.mark.parametrize("version", ["three", None, [3]])
    def test_a_version_that_is_not_a_number_is_refused(self, version):
        with pytest.raises(ValueError, match="replay_schema_version must be an integer"):
            replay_actions.get_schema_version({"replay_schema_version": version})

    def test_a_later_schema_is_accepted(self):
        assert replay_actions.get_schema_version({"replay_schema_version": 3}) == 3
        assert replay_actions.get_schema_version({"replay_schema_version": 4}) == 4

    def test_the_replay_viewer_refuses_it(self, headless_gui):
        replay = _old_replay()

        with pytest.raises(ValueError, match="replay schema v1 is no longer supported"):
            ReplayPlayer(replay, FileIO.load_replay_map(replay["game_info"]))

    def test_watch_replay_reports_it_and_returns_to_the_menu(self, headless_gui, capsys):
        replay_path = headless_gui / "game_old.json"
        replay_path.write_text(json.dumps(_old_replay(2)))

        assert game_loop.watch_replay(str(replay_path)) == "main_menu"

        assert "replay schema v2 is no longer supported" in capsys.readouterr().out

    def test_video_export_refuses_it_before_writing_a_file(self, tmp_path, monkeypatch):
        opened = []
        monkeypatch.setattr(video, "_VideoWriter", lambda *args, **kwargs: opened.append(args))
        output = tmp_path / "old.mp4"

        with pytest.raises(ValueError, match="replay schema v1 is no longer supported"):
            video.record_replay_to_video(_old_replay(), str(output), fps=1)

        assert not opened and not output.exists()
