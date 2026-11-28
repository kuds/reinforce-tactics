"""Scripted opponents make decisions using the board their player can see."""

import numpy as np
import pytest

from reinforcetactics.core.game_state import GameState
from reinforcetactics.game.bot import AdvancedBot, MasterBot, MediumBot, SimpleBot


def _board():
    tiles = np.full((15, 15), "p", dtype=object)
    tiles[0, 0], tiles[-1, -1] = "h_1", "h_2"
    return tiles


@pytest.mark.parametrize("tier", [SimpleBot, MediumBot, AdvancedBot, MasterBot])
def test_hidden_army_does_not_steer_the_opening_move(tier):
    destinations = []
    for enemy_pos in ((8, 0), (0, 8)):
        game = GameState(_board(), fog_of_war=True)
        game.player_gold[1] = 0
        game.place_unit("W", 0, 0, 1)
        game.place_unit("A", *enemy_pos, 2)
        assert not game.is_position_visible(*enemy_pos, 1)

        tier(game, player=1).take_turn()

        (move,) = [action for action in game.action_history if action["type"] == "move"]
        destinations.append((move["to_x"], move["to_y"]))
        assert not game.is_position_visible(*enemy_pos, 1)
    assert destinations[0] == destinations[1]


@pytest.mark.parametrize(("scouted", "purchase"), [(False, "W"), (True, "K")])
def test_medium_buys_a_counter_only_after_scouting_archers(scouted, purchase):
    tiles = _board()
    tiles[1, 0] = "b_1"
    game = GameState(tiles, fog_of_war=True)
    game.player_gold[1] = 500
    for y in range(3):
        game.place_unit("A", 8, y, 2)
    game.place_unit("A", 5 if scouted else 1, 1, 1)
    assert game.is_position_visible(8, 1, 1) == scouted

    MediumBot(game, player=1).purchase_units()

    recruit = game.get_unit_at_position(0, 1)
    assert recruit.type == purchase


def test_capture_planner_remembers_structures_as_last_seen():
    tiles = _board()
    tiles[1, 9] = "t"
    tiles[9, 1] = "b"
    game = GameState(tiles, fog_of_war=True)
    scout = game.place_unit("A", 6, 1, 1)
    tower = game.grid.get_tile(9, 1)
    tower.health = 2
    assert game.move_unit(scout, 3, 1)
    assert not game.is_position_visible(9, 1, 1)
    raider = game.place_unit("W", 9, 1, 2)
    game.end_turn()
    assert game.seize(raider)["captured"]
    game.end_turn()

    bot = MediumBot(game, player=1)
    assert (1, 9) not in {(tile.x, tile.y) for tile in bot.capturable_structures()}
    target = bot.pick_capture_target(scout)
    assert (target.x, target.y, target.player, target.health) == (9, 1, None, 2)
    assert tower.player == 2


def test_advanced_map_analysis_updates_as_terrain_is_scouted():
    tiles = _board()
    tiles[1, 1], tiles[1, 8], tiles[1, 9] = "m", "m", "f"
    game = GameState(tiles, fog_of_war=True)
    game.player_gold[1] = 0
    bot = AdvancedBot(game, player=1)

    bot.take_turn()
    assert bot.defensive_positions == [(1, 1)]
    assert not bot.forest_positions
    assert bot.hq_positions[2] == (14, 14)

    game.place_unit("A", 7, 1, 1)
    game.end_turn()
    bot.take_turn()
    assert (8, 1) in bot.defensive_positions
    assert (9, 1) in bot.forest_positions


def test_master_threat_estimate_uses_only_its_own_view():
    estimates = []
    for hidden_army in (False, True):
        tiles = _board()
        if hidden_army:
            # Beyond the HQ's sight. A true-board path planner would stop
            # the visible Warrior here, and could also count the hidden Mage.
            tiles[:, 5] = "w"
        game = GameState(tiles, fog_of_war=True)
        game.place_unit("W", 4, 1, 2)
        if hidden_army:
            game.place_unit("M", 8, 1, 2)
        assert not game.is_position_explored(5, 1, 1)
        estimates.append(MasterBot(game, player=1)._compute_threat_map())

    assert estimates[0][(3, 1)] > 0  # the visible Warrior still counts
    assert estimates[0] == estimates[1]
