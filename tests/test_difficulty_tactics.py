"""Exercise the public difficulty tactics through legal game actions."""

import numpy as np
import pytest

from reinforcetactics.core.game_state import GameState
from reinforcetactics.game.difficulty import AdvancedDifficultyBot, MasterDifficultyBot


def make_board():
    board = np.full((9, 9), "p", dtype=object)
    board[0, 0], board[-1, -1] = "h_1", "h_2"
    board[1, 1], board[-2, -2] = "b_1", "b_2"
    return board


@pytest.mark.parametrize("tier", [AdvancedDifficultyBot, MasterDifficultyBot])
def test_recruits_after_vacating_the_only_building(tier):
    board = make_board()
    board[1, 3] = "t"
    game = GameState(board, enabled_units=["W"], engine_overrides={"unit_data": {"W": {"cost": 5}}})
    game.player_gold[1] = 5
    veteran = game.place_unit("W", 1, 1, 1)
    assert not game.get_create_actions(1)

    tier(game, 1).take_turn()

    recruit = game.get_unit_at_position(1, 1)
    assert recruit is not None and recruit is not veteran
    assert (recruit.player, recruit.type, recruit.can_move, recruit.can_attack) == (1, "W", False, False)
    assert game.player_gold[1] == 0


@pytest.mark.parametrize("tier", [AdvancedDifficultyBot, MasterDifficultyBot])
def test_recruits_from_support_only_roster(tier):
    game = GameState(make_board(), enabled_units=["C"], engine_overrides={"unit_data": {"C": {"cost": 4}}})
    game.player_gold[1] = 4

    tier(game, 1).take_turn()

    recruit = game.get_unit_at_position(1, 1)
    assert recruit is not None and recruit.type == "C"
    assert game.player_gold[1] == 0


@pytest.mark.parametrize("tier", [AdvancedDifficultyBot, MasterDifficultyBot])
def test_rebuilds_the_frontline_with_an_established_army(tier):
    game = GameState(make_board())
    for x, unit_type in enumerate(["W", "M", "A", "R", "S"], start=2):
        game.place_unit(unit_type, x, 1, 1)
    game.player_gold[1] = 1000

    tier(game, 1).purchase_units_enhanced()

    assert game.get_unit_at_position(1, 1).type == "W"


@pytest.mark.parametrize("tier, prefer_warrior", [(AdvancedDifficultyBot, False), (MasterDifficultyBot, True)])
def test_two_existing_warriors_change_the_next_recruit_by_tier(tier, prefer_warrior):
    game = GameState(make_board())
    game.place_unit("W", 4, 1, 1)
    game.place_unit("W", 4, 2, 1)
    game.player_gold[1] = 1000

    tier(game, 1).purchase_units_enhanced()

    recruit = game.get_unit_at_position(1, 1)
    assert recruit is not None and (recruit.type == "W") == prefer_warrior


@pytest.mark.parametrize("tier, haste", [(AdvancedDifficultyBot, False), (MasterDifficultyBot, True)])
def test_only_master_hastes_for_a_double_capture(tier, haste):
    board = make_board()
    board[3, 4], board[2, 4] = "t", "t"
    game = GameState(board, enabled_units=["S", "W"])
    sorcerer = game.place_unit("S", 5, 4, 1)
    warrior = game.place_unit("W", 4, 4, 1)

    assert tier(game, 1).try_use_special_ability(sorcerer) is haste

    assert warrior.is_hasted is haste
    assert sorcerer.can_attack is not haste


@pytest.mark.parametrize("tier", [AdvancedDifficultyBot, MasterDifficultyBot])
def test_hq_capture_stops_recruitment_for_the_turn(tier, monkeypatch):
    game = GameState(make_board())
    enemy_hq = game.grid.get_tile(8, 8)
    enemy_hq.health = 1
    game.place_unit("W", 8, 8, 1)
    bot = tier(game, 1)
    purchase = bot.purchase_units_enhanced
    passes = []

    def track_purchase():
        passes.append(game.game_over)
        purchase()

    monkeypatch.setattr(bot, "purchase_units_enhanced", track_purchase)
    bot.take_turn()

    assert game.game_over and game.winner == 1
    assert passes == [False]


@pytest.mark.parametrize("tier", [AdvancedDifficultyBot, MasterDifficultyBot])
def test_archer_repositions_for_a_lethal_ranged_strike(tier):
    game = GameState(make_board())
    game.player_gold[1] = 0
    archer = game.place_unit("A", 4, 4, 1)
    enemy = game.place_unit("W", 4, 5, 2)
    enemy.health = 1

    tier(game, 1).take_turn()

    assert enemy not in game.units
    assert 2 <= abs(archer.x - 4) + abs(archer.y - 5) <= 3


@pytest.mark.parametrize(
    "archer_cost, mage_cost, budget, expected",
    [(250, 300, 300, "A"), (1000, 300, 300, "M"), (250, 100, 300, "M"), (250, 0, 0, "M"), (250, 300, 0, None)],
)
def test_master_fields_an_affordable_substitute_without_warriors(archer_cost, mage_cost, budget, expected):
    game = GameState(
        make_board(),
        enabled_units=["A", "M", "C"],
        engine_overrides={"unit_data": {"A": {"cost": archer_cost}, "M": {"cost": mage_cost}}},
    )
    game.player_gold[1] = budget

    MasterDifficultyBot(game, 1).purchase_units_enhanced()

    recruit = game.get_unit_at_position(1, 1)
    assert (recruit.type if recruit else None) == expected
