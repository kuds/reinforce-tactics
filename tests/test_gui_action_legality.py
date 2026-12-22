"""The GUI's unit actions follow the engine's rules.

Since the engine refuses illegal actions (review §1.2), a GUI that offers an
action the engine then refuses does nothing -- and it used to print success
and end the unit's turn anyway. The unit action menu now builds its targets
from ``get_legal_actions``, and a refused action leaves the unit's action
unspent (review pygame-9, critic-integration-2).
"""

from unittest.mock import Mock

import numpy as np
import pygame
import pytest

from reinforcetactics.app.action_executor import apply_targeted_action, run_unit_action
from reinforcetactics.app.input_handler import InputHandler
from reinforcetactics.core import legal_actions
from reinforcetactics.core.game_state import GameState
from reinforcetactics.ui.assets import TILE_SIZE
from reinforcetactics.ui.menus.in_game.unit_action_menu import UnitActionMenu
from reinforcetactics.ui.menus.in_game.unit_purchase_menu import UnitPurchaseMenu


def _plains_map(size=10):
    map_data = np.array([["p" for _ in range(size)] for _ in range(size)], dtype=object)
    map_data[0][0] = "h_1"
    map_data[size - 1][size - 1] = "h_2"
    return map_data


@pytest.fixture
def screen():
    pygame.init()
    return pygame.display.set_mode((TILE_SIZE * 10, TILE_SIZE * 10))


@pytest.fixture
def game():
    return GameState(_plains_map(), num_players=2)


def _menu_targets(screen, game, unit):
    menu = UnitActionMenu(screen, game, unit)
    return {a["type"]: a["targets"] for a in menu.actions}


def _attack_count(game):
    return sum(1 for a in game.action_history if a.get("type") == "attack")


class TestMenuTargetsComeFromTheEngine:
    def test_paralyze_offers_range_two_targets(self, screen, game):
        mage = game.place_unit("M", 2, 2, player=1)
        enemy = game.place_unit("W", 2, 4, player=2)  # Manhattan distance 2
        assert legal_actions.TARGET_RULES["paralyze"](game, mage, enemy)

        targets = _menu_targets(screen, game, mage)
        # The old menu listed only adjacent enemies for Paralyze.
        assert enemy in targets.get("paralyze", [])

    def test_paralyze_hidden_while_on_cooldown(self, screen, game):
        mage = game.place_unit("M", 2, 2, player=1)
        game.place_unit("W", 2, 3, player=2)
        mage.paralyze_cooldown = 2
        game._invalidate_cache()

        assert "paralyze" not in _menu_targets(screen, game, mage)

    def test_menu_targets_equal_legal_actions(self, screen, game):
        mage = game.place_unit("M", 4, 4, player=1)
        cleric = game.place_unit("C", 4, 5, player=1)
        ally = game.place_unit("W", 5, 4, player=1)
        ally.health = 3
        game.place_unit("W", 4, 3, player=2)
        game.place_unit("A", 6, 4, player=2)
        game._invalidate_cache()

        legal = game.get_legal_actions(player=1)
        for unit, actor_keys in (
            (mage, {"attack": "attacker", "paralyze": "paralyzer"}),
            (cleric, {"attack": "attacker", "heal": "healer", "cure": "curer"}),
        ):
            targets = _menu_targets(screen, game, unit)
            for kind, actor_key in actor_keys.items():
                expected = [a["target"] for a in legal[kind] if a[actor_key] is unit]
                assert targets.get(kind, []) == expected, (unit.type, kind)

    def test_fog_hides_attack_on_enemy_discovered_after_moving(self, screen):
        game = GameState(_plains_map(), num_players=2, fog_of_war=True)
        attacker = game.place_unit("W", 1, 1, player=1)
        target = game.place_unit("W", 6, 6, player=2)
        game.update_visibility(player=1)
        assert not game.is_position_visible(6, 6, player=1)

        # Snapshot what the unit sees when its action starts, then move it
        # next to the (still unseen) enemy, as the GUI does on selection.
        game.capture_visible_enemies_for_unit(attacker)
        attacker.x = attacker.original_x = 4
        attacker.y = attacker.original_y = 6
        assert game.move_unit(attacker, 5, 6)
        assert game.is_position_visible(6, 6, player=1)

        # Range alone would offer the attack; the engine forbids it.
        assert not game.is_enemy_attackable_by_unit(attacker, target)
        assert "attack" not in _menu_targets(screen, game, attacker)


def _selection(result):
    """Whether a target must be picked, for which action, and the unit that keeps its action."""
    return (result.target_selection_mode, result.target_selection_action, result.target_selection_unit)


class TestRefusedActionsKeepTheUnitsAction:
    def test_refused_capture_does_not_end_the_turn(self, game):
        # Standing on its own HQ: seizing is illegal.
        warrior = game.place_unit("W", 0, 0, player=1)
        result = run_unit_action(game, {"type": "capture", "targets": None}, warrior, selected_unit=warrior)

        assert _selection(result) == (False, None, warrior)
        assert warrior.can_attack and warrior.can_move

    def test_apply_targeted_action_reports_the_engines_decision(self, game):
        cleric = game.place_unit("C", 2, 2, player=1)
        healthy_ally = game.place_unit("W", 2, 3, player=1)
        hurt_ally = game.place_unit("W", 3, 2, player=1)
        hurt_ally.health = 2
        game._invalidate_cache()

        assert apply_targeted_action(game, "heal", cleric, healthy_ally) is False
        assert apply_targeted_action(game, "heal", cleric, hurt_ally) is True
        assert hurt_ally.health > 2

    def test_refused_target_click_reopens_the_menu(self, screen, game):
        warrior = game.place_unit("W", 2, 2, player=1)
        far_enemy = game.place_unit("W", 2, 7, player=2)
        renderer = Mock()
        renderer.board_rect = pygame.Rect(0, 0, 320, 320)
        renderer.screen_to_grid.side_effect = lambda pos: (pos[0] // TILE_SIZE, pos[1] // TILE_SIZE)
        renderer.screen = screen
        handler = InputHandler(game, renderer, bots={}, num_players=2)
        handler.target_selection_mode = True
        handler.target_selection_unit = warrior
        handler.target_selection_action = {"type": "attack", "targets": [far_enemy]}

        click = (far_enemy.x * TILE_SIZE + 1, far_enemy.y * TILE_SIZE + 1)
        assert handler._handle_target_selection_click(click, current_time=0) == "continue"

        assert warrior.can_attack and warrior.can_move
        assert isinstance(handler.active_menu, UnitActionMenu)
        assert handler.target_selection_mode is False
        assert far_enemy.health == far_enemy.max_health


def _press(handler, key):
    return handler.handle_keyboard_event(pygame.event.Event(pygame.KEYDOWN, key=key, mod=0))


def _click(handler, x, y):
    return handler.handle_mouse_click((x * TILE_SIZE + 1, y * TILE_SIZE + 1))


@pytest.fixture
def handler(screen, game):
    renderer = Mock()
    renderer.board_rect = pygame.Rect(0, 0, 320, 320)
    renderer.screen_to_grid.side_effect = lambda pos: (pos[0] // TILE_SIZE, pos[1] // TILE_SIZE)
    renderer.screen = screen
    renderer.end_turn_button = renderer.resign_button = pygame.Rect(-9, -9, 1, 1)
    renderer.is_unit_moving.return_value = False
    return InputHandler(game, renderer, bots={}, num_players=2)


class TestASingleTargetIsAimedAtFirst:
    """Attack with one legal target used to be carried out at once, so its forecast was never seen."""

    @staticmethod
    def _aim(handler, game, unit_type="W", key=pygame.K_a, **target):
        actor = game.place_unit(unit_type, 2, 2, player=1)
        other = game.place_unit("W", 2, 3, player=target.pop("player", 2))
        for name, value in target.items():
            setattr(other, name, value)
        game._invalidate_cache()
        _click(handler, 2, 2)  # select
        _click(handler, 2, 2)  # open the menu
        _press(handler, key)
        return actor, other

    def test_choosing_attack_changes_nothing_yet(self, handler, game):
        warrior, enemy = self._aim(handler, game)

        assert handler.active_menu is None
        assert handler.target_selection_mode is True
        assert handler.only_target is enemy
        assert (warrior.can_attack, enemy.health, _attack_count(game)) == (True, enemy.max_health, 0)

    @pytest.mark.parametrize("key", [pygame.K_RETURN, pygame.K_KP_ENTER])
    def test_enter_confirms_so_the_keyboard_alone_still_attacks(self, handler, game, key):
        warrior, enemy = self._aim(handler, game)
        _press(handler, key)

        assert enemy.health < enemy.max_health
        assert _attack_count(game) == 1
        assert not warrior.can_attack
        assert (handler.target_selection_mode, handler.only_target, handler.selected_unit) == (False, None, None)

    def test_a_click_on_the_target_confirms(self, handler, game):
        _, enemy = self._aim(handler, game)
        _click(handler, enemy.x, enemy.y)

        assert _attack_count(game) == 1
        assert handler.target_selection_mode is False

    def test_a_double_click_on_attack_only_starts_the_aiming(self, handler, game, monkeypatch):
        """The second click used to land on the board: off the target it cancelled, on it it attacked."""
        now = [10_000]
        monkeypatch.setattr(pygame.time, "get_ticks", lambda: now[0])
        _, enemy = self._aim(handler, game, key=pygame.K_F1)  # select, open the menu, choose nothing
        menu = handler.active_menu
        row = next(e["rect"] for e in menu.interactive_elements if e.get("action", {}).get("type") == "attack")

        now[0] += 500
        handler.handle_mouse_click(row.center)
        assert handler.only_target is enemy
        for second_click in (row.center, (300, 300), (enemy.x * TILE_SIZE + 1, enemy.y * TILE_SIZE + 1)):
            now[0] += 60
            handler.handle_mouse_click(second_click)
            assert handler.only_target is enemy
            assert _attack_count(game) == 0

        now[0] += 200
        _click(handler, enemy.x, enemy.y)
        assert _attack_count(game) == 1

    def test_escape_goes_back_to_the_menu(self, handler, game):
        warrior, _ = self._aim(handler, game)
        _press(handler, pygame.K_ESCAPE)

        assert isinstance(handler.active_menu, UnitActionMenu)
        assert warrior.can_attack
        assert _attack_count(game) == 0

    def test_space_does_not_end_the_turn_and_drop_the_attack(self, handler, game):
        self._aim(handler, game)
        _press(handler, pygame.K_SPACE)

        assert game.current_player == 1
        assert handler.target_selection_mode is True

        _press(handler, pygame.K_RETURN)
        _press(handler, pygame.K_SPACE)
        assert _attack_count(game) == 1
        assert game.current_player == 2

    def test_a_refused_attack_keeps_the_units_action(self, handler, game):
        warrior, enemy = self._aim(handler, game)
        enemy.x, enemy.y = 2, 7  # out of reach by the time it is confirmed
        game._invalidate_cache()
        _press(handler, pygame.K_RETURN)

        assert warrior.can_attack and warrior.can_move
        assert _attack_count(game) == 0
        assert isinstance(handler.active_menu, UnitActionMenu)

    def test_a_support_ability_is_aimed_too(self, handler, game):
        cleric, ally = self._aim(handler, game, unit_type="C", key=pygame.K_h, player=1, health=2)
        assert (handler.only_target, ally.health) == (ally, 2)

        _press(handler, pygame.K_RETURN)
        assert ally.health > 2
        assert not cleric.can_attack

    def test_enter_does_not_pick_one_of_several_targets(self, handler, game):
        game.place_unit("W", 3, 2, player=2)
        self._aim(handler, game)
        assert handler.only_target is None

        _press(handler, pygame.K_RETURN)
        assert handler.target_selection_mode is True
        assert _attack_count(game) == 0

    def test_with_several_targets_the_clicked_one_is_attacked(self, handler, game):
        game.place_unit("W", 3, 2, player=2)
        self._aim(handler, game)
        spared, clicked = handler.target_selection_action["targets"]

        _click(handler, clicked.x, clicked.y)
        assert clicked.health < clicked.max_health
        assert spared.health == spared.max_health
        assert _attack_count(game) == 1
        assert handler.target_selection_mode is False


class TestOwnBuildingsCanBeWalkedOnto:
    """A click on a reachable own building opened the shop, so no unit could step onto one."""

    @pytest.fixture
    def game(self):
        grid = _plains_map()
        grid[3][3] = "b_1"
        return GameState(grid, num_players=2)

    def test_the_selected_unit_walks_there(self, handler, game):
        warrior = game.place_unit("W", 3, 4, player=1)
        _click(handler, 3, 4)
        _click(handler, 3, 3)

        assert (warrior.x, warrior.y) == (3, 3)
        assert not isinstance(handler.active_menu, UnitPurchaseMenu)

    def test_taking_the_move_back_leaves_the_shop_one_click_away(self, handler, game):
        warrior = game.place_unit("W", 3, 4, player=1)
        _click(handler, 3, 4)
        _click(handler, 3, 3)
        handler.update(pygame.time.get_ticks())  # arrives: its menu opens
        assert isinstance(handler.active_menu, UnitActionMenu)
        _press(handler, pygame.K_ESCAPE)
        assert (warrior.x, warrior.y) == (3, 4)

        _click(handler, 3, 3)
        assert isinstance(handler.active_menu, UnitPurchaseMenu)

    @pytest.mark.parametrize("case", ["nothing selected", "out of reach", "already moved"])
    def test_the_shop_opens_when_the_selected_unit_cannot_go_there(self, handler, game, case):
        if case != "nothing selected":
            warrior = game.place_unit("W", 3, 4 if case == "already moved" else 9, player=1)
            warrior.can_move = case != "already moved"
            _click(handler, warrior.x, warrior.y)
            assert handler.selected_unit is warrior
        _click(handler, 3, 3)

        assert isinstance(handler.active_menu, UnitPurchaseMenu)
