"""Phase 3 UI polish, camera/viewport, combat forecast/VFX, QoL, palette & i18n tests."""

from __future__ import annotations

import os
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pygame
import pytest

from reinforcetactics.app.game_loop import GameSession, start_new_game
from reinforcetactics.app.input_handler import InputHandler
from reinforcetactics.core.game_state import GameState
from reinforcetactics.core.mechanics import GameMechanics
from reinforcetactics.core.unit import Unit
from reinforcetactics.core.visibility import SHROUDED, UNEXPLORED
from reinforcetactics.rules import (
    CHARGE_BONUS,
    CHARGE_MIN_DISTANCE,
    FLANK_BONUS,
    ROGUE_EVADE_CHANCE,
    ROGUE_FOREST_EVADE_BONUS,
)
from reinforcetactics.ui.menus.game_setup.player_config_menu import MAX_TURN_CHOICES, PlayerConfigMenu
from reinforcetactics.ui.menus.in_game.pause_menu import PauseMenu
from reinforcetactics.ui.menus.in_game.unit_action_menu import UnitActionMenu
from reinforcetactics.ui.menus.in_game.unit_purchase_menu import UnitPurchaseMenu
from reinforcetactics.ui.menus.main_menu import MainMenu
from reinforcetactics.ui.menus.map_editor.map_editor import MapEditor, sanitize_map_name
from reinforcetactics.ui.menus.save_load.save_game_menu import SaveGameMenu
from reinforcetactics.ui.menus.settings.settings_menu import SettingsMenu
from reinforcetactics.ui.renderer import Renderer
from reinforcetactics.ui.sprite_animator import desaturate_surface
from reinforcetactics.utils.language import Language, get_language
from reinforcetactics.utils.replay_player import ReplayPlayer
from reinforcetactics.utils.settings import Settings


@pytest.fixture(autouse=True)
def _headless_pygame():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    yield
    pygame.quit()


def _make_map(width: int = 12, height: int = 10, *, terrain: str = "p") -> pd.DataFrame:
    grid = [[terrain for _ in range(width)] for _ in range(height)]
    grid[1][1] = "h_1"
    grid[1][2] = "b_1"
    grid[height - 2][width - 2] = "h_2"
    grid[height - 2][width - 3] = "b_2"
    return pd.DataFrame(grid)


def _make_game(
    width: int = 12,
    height: int = 10,
    *,
    fog_of_war: bool = False,
    max_turns: int | None = None,
) -> GameState:
    return GameState(
        _make_map(width, height),
        num_players=2,
        fog_of_war=fog_of_war,
        max_turns=max_turns,
        enabled_units=["W", "M", "C", "A", "K", "R", "S", "B"],
    )


def _add_unit(game: GameState, unit_type: str, x: int, y: int, player: int, *, ready: bool = True) -> Unit:
    unit = Unit(unit_type, x, y, player)
    unit.unit_id = len(game.units) + 1
    unit.can_move = ready
    unit.can_attack = ready
    game.units.append(unit)
    return unit


# ---------------------------------------------------------------------------
# 1. Board camera, viewport clamping, zoom, resize & popup anchoring
# ---------------------------------------------------------------------------


class TestCameraViewportAndZoom:
    def test_large_map_clamps_viewport_and_pans(self):
        game = _make_game(50, 50)
        renderer = Renderer(game, frame_board=True)

        assert renderer.board_rect.width <= Renderer.DEFAULT_MAX_VIEWPORT[0]
        assert renderer.board_rect.height <= Renderer.DEFAULT_MAX_VIEWPORT[1]
        assert renderer.hud_rect.left == renderer.board_rect.right
        assert renderer.camera_x == 0
        assert renderer.camera_y == 0

        renderer.pan_camera(160, 128)
        assert renderer.camera_x == 160
        assert renderer.camera_y == 128

        # Round-trip grid_to_screen <-> screen_to_grid under pan
        sx, sy = renderer.grid_to_screen(10, 8)
        assert renderer.screen_to_grid((sx + 1, sy + 1)) == (10, 8)

        # Pan clamps at negative and far-edge bounds
        renderer.pan_camera(-99999, -99999)
        assert (renderer.camera_x, renderer.camera_y) == (0, 0)
        renderer.pan_camera(99999, 99999)
        assert renderer.camera_x == game.grid.width * renderer.effective_tile_size - renderer.board_rect.width
        assert renderer.camera_y == game.grid.height * renderer.effective_tile_size - renderer.board_rect.height

        # Render completes cleanly on clamped large map
        renderer.render()

    def test_zoom_preserves_anchor_tile_and_resets(self):
        game = _make_game(24, 24)
        renderer = Renderer(game, frame_board=True)
        anchor_pos = (renderer.board_rect.x + 160 + 16, renderer.board_rect.y + 128 + 16)
        tile_before = renderer.screen_to_grid(anchor_pos)
        assert tile_before == (5, 4)

        assert renderer.set_zoom(2, anchor_screen_pos=anchor_pos) == 2
        assert renderer.zoom == 2
        assert renderer.effective_tile_size == 64
        assert renderer.screen_to_grid(anchor_pos) == tile_before

        # Clamped to MAX_ZOOM and MIN_ZOOM
        renderer.set_zoom(99)
        assert renderer.zoom == Renderer.MAX_ZOOM
        renderer.set_zoom(0)
        assert renderer.zoom == Renderer.MIN_ZOOM

        renderer.set_zoom(2)
        renderer.pan_camera(64, 64)
        renderer.reset_camera()
        assert renderer.zoom == 1
        assert (renderer.camera_x, renderer.camera_y) == (0, 0)

    def test_center_on_tile_and_handle_resize_preserve_hud(self):
        game = _make_game(40, 40)
        renderer = Renderer(game, frame_board=True, resizable=True)
        renderer.center_on_tile(30, 30)
        rect = renderer.tile_rect(30, 30)
        assert renderer.board_rect.contains(rect)

        renderer.handle_resize(800, 600)
        assert renderer.screen.get_size() == (800, 600)
        assert renderer.hud_rect.right == 800
        assert renderer.board_rect.right == renderer.hud_rect.left
        assert renderer.is_point_on_board(renderer.board_rect.center) is True
        assert renderer.is_point_on_board(renderer.hud_rect.center) is False

    def test_handle_resize_in_fullscreen_keeps_the_surface_sdl_made(self):
        """``set_mode(size, get_flags() & FULLSCREEN)`` overflows, which ended every fullscreen game at its first frame."""
        renderer = Renderer(_make_game(12, 12), frame_board=True, resizable=True)
        renderer.screen = pygame.display.set_mode((1024, 768), pygame.FULLSCREEN)
        assert renderer.screen.get_flags() & pygame.FULLSCREEN
        size = renderer.screen.get_size()

        renderer.handle_resize(*size)

        assert renderer.screen is pygame.display.get_surface()
        assert renderer.screen.get_flags() & pygame.FULLSCREEN
        assert renderer.window_size == size
        assert renderer.hud_rect.right == size[0]
        renderer.render()

    def test_a_windowed_resize_asks_for_a_resizable_window_again(self, monkeypatch):
        pygame.display.quit()  # the dummy driver can't make a plain window it already has resizable
        pygame.display.init()
        renderer = Renderer(_make_game(12, 12), frame_board=True, resizable=True)
        asked = []
        set_mode = pygame.display.set_mode
        monkeypatch.setattr(
            pygame.display, "set_mode", lambda size, flags=0: asked.append((size, flags)) or set_mode(size, flags)
        )

        renderer.handle_resize(800, 600)

        assert asked == [((800, 600), pygame.RESIZABLE)]

    def test_input_handler_camera_keys_drag_and_wheel_routing(self):
        game = _make_game(40, 40)
        renderer = Renderer(game, frame_board=True)
        handler = InputHandler(game, renderer, bots={}, num_players=2)

        # Arrow pan + zoom keys + reset
        handler.handle_keyboard_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT, mod=0))
        assert renderer.camera_x > 0
        handler.handle_keyboard_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_PLUS, mod=0))
        assert renderer.zoom == 2
        handler.handle_keyboard_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_0, mod=0))
        assert renderer.zoom == 1 and renderer.camera_x == 0

        # Middle-mouse drag pans in opposite direction of mouse motion
        handler.handle_middle_click_press((200, 200))
        handler.handle_mouse_motion((140, 150))
        handler.handle_middle_click_release()
        assert renderer.camera_x == 60
        assert renderer.camera_y == 50

        # Mouse wheel zooms when no menu is open
        handler.handle_mousewheel(1, mouse_pos=renderer.board_rect.center)
        assert renderer.zoom == 2

        # When UnitPurchaseMenu is open, mouse wheel scrolls menu instead of zooming
        menu = UnitPurchaseMenu(
            renderer.screen,
            game,
            (2, 1),
            anchor_screen_rect=renderer.tile_rect(2, 1),
        )
        handler.active_menu = menu
        zoom_before = renderer.zoom
        handler.handle_mousewheel(-1, mouse_pos=menu.menu_rect.center)
        assert renderer.zoom == zoom_before

    def test_overlay_popup_anchors_to_zoomed_tile_rect(self):
        game = _make_game(24, 24)
        unit = _add_unit(game, "W", 5, 5, player=1)
        renderer = Renderer(game, frame_board=True)
        renderer.set_zoom(2)
        renderer.center_on_tile(unit.x, unit.y)
        tile_rect = renderer.tile_rect(unit.x, unit.y)

        menu = UnitActionMenu(renderer.screen, game, unit, anchor_screen_rect=tile_rect)
        # Menu must fit inside screen and sit beside the zoomed tile
        assert renderer.screen.get_rect().contains(menu.menu_rect)
        assert abs(menu.menu_rect.left - tile_rect.right) <= 12 or abs(tile_rect.left - menu.menu_rect.right) <= 12


# ---------------------------------------------------------------------------
# 2. Battle forecast, combat VFX & turn phase banner
# ---------------------------------------------------------------------------


class TestBattleForecastVFXAndTurnBanner:
    def test_preview_attack_matches_attack_unit_and_is_side_effect_free(self):
        game = _make_game(10, 10)
        w1 = _add_unit(game, "W", 3, 3, player=1)
        w2 = _add_unit(game, "W", 4, 3, player=2)
        hp1, hp2 = w1.health, w2.health

        forecast = GameMechanics.preview_attack(w1, w2, grid=game.grid, units=game.units)
        assert (w1.health, w2.health) == (hp1, hp2)  # No side effects
        actual = GameMechanics.attack_unit(w1, w2, grid=game.grid, units=game.units)
        assert forecast["damage"] == actual["damage"]
        assert forecast["counter_damage"] == actual["counter_damage"]
        assert forecast["target_hp_after"] == w2.health
        assert forecast["attacker_hp_after"] == w1.health

    def test_preview_attack_special_modifiers_lethal_and_ranged(self):
        game = _make_game(10, 10)
        game.grid.tiles[4][4].type = "f"  # Forest tile for Rogue evade check

        # Knight charge + ATK+ vs DEF+
        knight = _add_unit(game, "K", 2, 2, player=1)
        enemy = _add_unit(game, "W", 3, 2, player=2)
        knight.distance_moved = CHARGE_MIN_DISTANCE
        knight.attack_buff_turns = 2
        enemy.defence_buff_turns = 2
        f_charge = GameMechanics.preview_attack(knight, enemy, grid=game.grid, units=game.units)
        assert f_charge["charge_bonus"] is True
        assert f_charge["attack_buff"] is True
        assert f_charge["defence_buff"] is True

        # Rogue flank + forest evade probability
        rogue = _add_unit(game, "R", 4, 4, player=1)
        _add_unit(game, "W", 6, 4, player=1)
        target = _add_unit(game, "W", 5, 4, player=2)
        f_rogue = GameMechanics.preview_attack(rogue, target, grid=game.grid, units=game.units)
        assert f_rogue["flank_bonus"] is True
        assert f_rogue["evade_chance"] == pytest.approx(ROGUE_EVADE_CHANCE + ROGUE_FOREST_EVADE_BONUS)

        # Lethal hit -> zero counter damage
        target.health = 1
        f_lethal = GameMechanics.preview_attack(rogue, target, grid=game.grid, units=game.units)
        assert f_lethal["target_lethal"] is True
        assert f_lethal["counter_damage"] == 0
        assert f_lethal["target_hp_after"] == 0

        # Ranged Archer at distance 2 -> melee Warrior cannot counter
        archer = _add_unit(game, "A", 1, 7, player=1)
        distant = _add_unit(game, "W", 3, 7, player=2)
        f_ranged = GameMechanics.preview_attack(archer, distant, grid=game.grid, units=game.units)
        assert f_ranged["damage"] > 0
        assert f_ranged["counter_damage"] == 0

    def test_draw_battle_forecast_all_action_types(self):
        game = _make_game(10, 10)
        attacker = _add_unit(game, "W", 3, 3, player=1)
        target = _add_unit(game, "W", 4, 3, player=2)
        renderer = Renderer(game, frame_board=True)
        renderer.render()

        target_px = renderer.tile_rect(target.x, target.y).center
        for action_type in ("attack", "heal", "paralyze", "cure", "haste", "attack_buff", "defence_buff"):
            drawn = renderer.draw_battle_forecast(attacker, {"type": action_type, "targets": [target]}, target_px)
            assert drawn is True

        # Non-target tile and HUD return False
        assert renderer.draw_battle_forecast(attacker, {"type": "attack", "targets": [target]}, (1, 1)) is False
        assert (
            renderer.draw_battle_forecast(attacker, {"type": "attack", "targets": [target]}, renderer.hud_rect.center) is False
        )

    def test_forecast_names_the_bonuses_the_rules_give(self):
        """The card said "Flank +25%" beside damage worked out with +50%."""
        game = _make_game(10, 10)
        knight = _add_unit(game, "K", 2, 2, player=1)
        knight.distance_moved = CHARGE_MIN_DISTANCE
        charged = _add_unit(game, "W", 3, 2, player=2)
        rogue = _add_unit(game, "R", 4, 6, player=1)
        _add_unit(game, "W", 6, 6, player=1)
        flanked = _add_unit(game, "W", 5, 6, player=2)
        renderer = Renderer(game, frame_board=True)

        for attacker, target, label in (
            (knight, charged, f"Charge +{CHARGE_BONUS:.0%}"),
            (rogue, flanked, f"Flank +{FLANK_BONUS:.0%}"),
        ):
            action = {"type": "attack", "targets": [target]}
            assert renderer.draw_battle_forecast(attacker, action, renderer.tile_rect(target.x, target.y).center)
            (rows, _), _ = renderer._forecast_cache
            assert label in [text for text, _ in rows]

    def test_the_only_targets_forecast_shows_wherever_the_pointer_is(self, monkeypatch):
        game = _make_game(40, 40)
        warrior = _add_unit(game, "W", 3, 3, player=1)
        enemy = _add_unit(game, "W", 4, 3, player=2)
        renderer = Renderer(game, frame_board=True)
        session = GameSession(game, renderer, bots={}, num_players=2)
        handler = session.input_handler
        handler.target_selection_unit = warrior
        handler.target_selection_mode = True
        monkeypatch.setattr(pygame.mouse, "get_pos", lambda: renderer.hud_rect.center)
        cards = []
        boxes = []
        draw_rect = pygame.draw.rect
        monkeypatch.setattr(pygame.draw, "rect", lambda *a, **k: boxes.append(draw_rect(*a, **k)) or boxes[-1])
        draw = renderer.draw_battle_forecast
        monkeypatch.setattr(renderer, "draw_battle_forecast", lambda *a, **k: cards.append(draw(*a, **k)) or cards[-1])

        handler.target_selection_action = {"type": "attack", "targets": [enemy]}
        session._render_frame()
        tile = renderer.tile_rect(enemy.x, enemy.y)
        assert any(box.left == tile.right + 8 and box.top == tile.top for box in boxes[-2:])  # the card and its border
        renderer.center_on_tile(39, 39)  # the target is panned out of view
        session._render_frame()
        assert renderer.play_area.contains(boxes[-1])
        assert cards == [True, True]
        hint = get_language().get("forecast.confirm_hint")
        assert "Enter" in hint
        assert renderer._forecast_cache[0][0][-1][0] == hint

        # With a choice to make, it still waits for the pointer.
        other = _add_unit(game, "W", 3, 4, player=2)
        handler.target_selection_action = {"type": "attack", "targets": [enemy, other]}
        session._render_frame()
        assert cards[-1] is False
        renderer.center_on_tile(4, 3)
        assert draw(warrior, handler.target_selection_action, renderer.tile_rect(4, 3).center)
        assert hint not in [text for text, _ in renderer._forecast_cache[0][0]]

    @pytest.mark.parametrize("zoom", [1, 2, 3])
    def test_the_only_targets_card_hides_neither_unit(self, zoom):
        game = _make_game(40, 40)
        warrior = _add_unit(game, "W", 0, 0, player=2)
        archer = _add_unit(game, "A", 0, 0, player=1)
        renderer = Renderer(game, frame_board=True)
        renderer.set_zoom(zoom)
        for warrior.x, warrior.y in ((20, 20), (0, 0), (39, 0), (0, 39), (39, 39), (20, 0), (0, 20)):
            renderer.center_on_tile(warrior.x, warrior.y)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1), (3, 0), (-3, 0), (0, 3)):
                archer.x, archer.y = warrior.x + dx, warrior.y + dy
                if not (0 <= archer.x < 40 and 0 <= archer.y < 40):
                    continue
                card = pygame.Rect(renderer._pinned_card_pos((230, 125), archer, warrior), (230, 125))
                where = (warrior.x, warrior.y), (dx, dy)
                assert renderer.play_area.contains(card), where
                assert not card.colliderect(renderer.tile_rect(warrior.x, warrior.y)), where
                assert not card.colliderect(renderer.tile_rect(archer.x, archer.y)), where

    def test_emit_action_feedback_respects_fow_and_turn_banner_expires(self):
        game = _make_game(16, 16, fog_of_war=True)
        _add_unit(game, "W", 2, 2, player=1)
        game.update_visibility(1)
        renderer = Renderer(game, frame_board=True, viewing_player=1)

        # Visible tile spawns floating text & hit flash
        renderer.emit_action_feedback(
            {
                "type": "attack",
                "attacker_pos": (2, 2),
                "target_pos": (3, 2),
                "damage": 8,
                "counter_damage": 3,
                "charge_bonus": True,
            }
        )
        assert len(renderer._floating_texts) == 2
        assert len(renderer._hit_flashes) == 2

        # Unexplored non-HQ tile under FOW must NOT leak VFX
        renderer._floating_texts.clear()
        renderer._hit_flashes.clear()
        assert game.visibility_maps[1].state[10, 10] == UNEXPLORED
        renderer.emit_action_feedback(
            {
                "type": "attack",
                "attacker_pos": (9, 10),
                "target_pos": (10, 10),
                "damage": 10,
                "counter_damage": 4,
            }
        )
        assert renderer._floating_texts == []
        assert renderer._hit_flashes == []

        # Other feedback action types on visible tile
        for rec in (
            {"type": "heal", "target_pos": (2, 2), "amount": 5},
            {"type": "paralyze", "target_pos": (2, 2)},
            {"type": "cure", "target_pos": (2, 2)},
            {"type": "haste", "target_pos": (2, 2)},
            {"type": "attack_buff", "target_pos": (2, 2)},
            {"type": "defence_buff", "target_pos": (2, 2)},
            {"type": "seize", "position": (2, 2), "captured": True},
        ):
            renderer.emit_action_feedback(rec)
        assert len(renderer._floating_texts) == 7

        # Turn banner renders then clears once expired
        renderer.show_turn_banner(player=1, turn_number=2, duration_ms=1000)
        renderer.render()
        assert renderer._turn_banner is not None
        renderer._turn_banner = (1, 2, pygame.time.get_ticks() - 2000, 1000)
        renderer.render()
        assert renderer._turn_banner is None

    def test_game_session_consumes_action_history_for_vfx(self):
        game = _make_game(10, 10)
        w1 = _add_unit(game, "W", 3, 3, player=1)
        w2 = _add_unit(game, "W", 4, 3, player=2)
        renderer = Renderer(game, frame_board=True)
        session = GameSession(game, renderer, bots={}, num_players=2)

        game.attack(w1, w2)
        session._consume_action_feedback()
        assert len(renderer._floating_texts) >= 1
        # Calling again with no new history is a no-op
        count_before = len(renderer._floating_texts)
        session._consume_action_feedback()
        assert len(renderer._floating_texts) == count_before


# ---------------------------------------------------------------------------
# 3. On-unit buff/cooldown badges & FOW-safe terrain readout
# ---------------------------------------------------------------------------


class TestBuffCooldownBadgesAndTerrainReadout:
    def test_buff_and_cooldown_badges_render_pixels_on_unit_tile(self):
        game = _make_game(10, 10)
        mage = _add_unit(game, "M", 4, 4, player=1)
        renderer = Renderer(game, frame_board=True)
        renderer.render()
        bare_tile = pygame.surfarray.array3d(renderer.screen.subsurface(renderer.tile_rect(4, 4))).copy()

        mage.attack_buff_turns = 2
        mage.defence_buff_turns = 2
        mage.paralyze_cooldown = 2
        renderer.render()
        badged_tile = pygame.surfarray.array3d(renderer.screen.subsurface(renderer.tile_rect(4, 4))).copy()
        assert not np.array_equal(bare_tile, badged_tile)

        # Single ATK+ and single DEF+ states also render cleanly
        mage.defence_buff_turns = 0
        renderer.render()
        mage.attack_buff_turns = 0
        mage.defence_buff_turns = 2
        renderer.render()

    def test_terrain_readout_renders_in_hud_and_respects_fow(self, monkeypatch):
        df = _make_map(14, 14)
        df.iloc[2, 3] = "m"
        df.iloc[2, 4] = "f"
        df.iloc[2, 5] = "w"
        df.iloc[6, 6] = "b_2"
        game = GameState(
            df,
            num_players=2,
            fog_of_war=True,
            enabled_units=["W", "M", "C", "A", "K", "R", "S", "B"],
        )
        _add_unit(game, "W", 2, 2, player=1)
        game.update_visibility(1)

        renderer = Renderer(game, frame_board=True, viewing_player=1)
        renderer.render()

        # Visible tiles draw cleanly inside HUD
        for gx, gy in ((3, 2), (4, 2), (5, 2), (1, 1)):
            pos = renderer.tile_rect(gx, gy).center
            assert renderer.draw_terrain_info(pos) is True
            assert renderer.hud_rect.contains(renderer._last_terrain_info_rect)

        # Unexplored non-HQ tile returns False
        assert game.visibility_maps[1].state[10, 10] == UNEXPLORED
        assert renderer.draw_terrain_info(renderer.tile_rect(10, 10).center) is False

        # Shrouded building remembers owner P2 but must NOT leak live damaged HP
        scout = _add_unit(game, "W", 5, 6, player=1)
        game.update_visibility(1)
        game.units.remove(scout)
        game.update_visibility(1)
        game.grid.tiles[6][6].health = 10
        assert game.visibility_maps[1].state[6, 6] == SHROUDED
        rendered_texts: list[str] = []
        orig_get_font = __import__("reinforcetactics.ui.renderer", fromlist=["get_font"]).get_font

        class _SpyFont:
            def __init__(self, inner):
                self._inner = inner

            def render(self, text, antialias, color):
                rendered_texts.append(text)
                return self._inner.render(text, antialias, color)

            def __getattr__(self, name):
                return getattr(self._inner, name)

        monkeypatch.setattr("reinforcetactics.ui.renderer.get_font", lambda size: _SpyFont(orig_get_font(size)))
        assert renderer.draw_terrain_info(renderer.tile_rect(6, 6).center) is True
        assert any("P2" in t for t in rendered_texts)
        assert not any("10/40" in t for t in rendered_texts)


# ---------------------------------------------------------------------------
# 4. Turn QoL, Settings, Max Turns, Save Overwrite & Map Editor Undo/Redo + Save As
# ---------------------------------------------------------------------------


class TestTurnQoLSettingsSaveAsAndEditorUndoRedo:
    def test_tab_and_shift_tab_cycle_idle_units_and_center_camera(self):
        game = _make_game(30, 30)
        u1 = _add_unit(game, "W", 2, 2, player=1)
        u2 = _add_unit(game, "W", 20, 20, player=1)
        _add_unit(game, "W", 5, 5, player=1, ready=False)
        _add_unit(game, "W", 6, 6, player=2)

        renderer = Renderer(game, frame_board=True)
        handler = InputHandler(game, renderer, bots={}, num_players=2)

        handler.handle_keyboard_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB, mod=0))
        assert handler.selected_unit is u1

        handler.handle_keyboard_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB, mod=0))
        assert handler.selected_unit is u2
        assert renderer.board_rect.contains(renderer.tile_rect(u2.x, u2.y))

        # Shift+Tab reverses back to u1
        handler.handle_keyboard_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB, mod=pygame.KMOD_SHIFT))
        assert handler.selected_unit is u1

        # When no idle units remain, shows notice
        u1.can_move = u1.can_attack = False
        u2.can_move = u2.can_attack = False
        handler.handle_keyboard_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB, mod=0))
        assert handler.notice_text is not None

    def test_confirm_end_turn_setting_opt_in(self, tmp_path, monkeypatch):
        settings = Settings(str(tmp_path / "settings.json"))
        monkeypatch.setattr("reinforcetactics.utils.settings.get_settings", lambda: settings)

        game = _make_game(10, 10)
        _add_unit(game, "W", 2, 2, player=1)
        renderer = Renderer(game, frame_board=True)
        handler = InputHandler(game, renderer, bots={}, num_players=2)

        # Opt-in enabled + dialog cancelled -> turn does NOT end
        settings.set("game.confirm_end_turn", True)
        monkeypatch.setattr(
            "reinforcetactics.app.input_handler.ConfirmationDialog.run",
            lambda self: False,
        )
        handler.handle_keyboard_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE, mod=0))
        assert game.current_player == 1

        # Dialog confirmed -> turn ends
        monkeypatch.setattr(
            "reinforcetactics.app.input_handler.ConfirmationDialog.run",
            lambda self: True,
        )
        handler.handle_keyboard_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE, mod=0))
        assert game.current_player == 2

    def test_settings_menu_persists_fullscreen_and_confirm_end_turn(self, tmp_path, monkeypatch):
        settings = Settings(str(tmp_path / "settings.json"))
        monkeypatch.setattr("reinforcetactics.ui.menus.settings.settings_menu.get_settings", lambda: settings)
        monkeypatch.setattr("reinforcetactics.utils.settings.get_settings", lambda: settings)
        monkeypatch.setattr(pygame.display, "toggle_fullscreen", lambda: 1)

        screen = pygame.display.set_mode((900, 700))
        menu = SettingsMenu(screen)
        assert menu._fullscreen is False
        assert menu._confirm_end_turn is False

        menu._toggle_fullscreen()
        assert settings.get("video.fullscreen") is True
        menu._toggle_confirm_end_turn()
        assert settings.get("game.confirm_end_turn") is True

    def test_player_config_max_turns_cycles_and_plumbs_to_game_state(self, monkeypatch):
        screen = pygame.display.set_mode((900, 700))
        menu = PlayerConfigMenu(screen, game_mode="1v1", selected_map="random")
        menu.draw()

        toggle = next(el for el in menu.interactive_elements if el["type"] == "max_turns_toggle")
        seen = [menu.max_turns]
        for _ in range(len(MAX_TURN_CHOICES)):
            menu.handle_input(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=toggle["rect"].center))
            seen.append(menu.max_turns)
        assert tuple(seen[:-1]) == MAX_TURN_CHOICES
        assert seen[-1] == MAX_TURN_CHOICES[0]

        # Select 25 and confirm start result contains max_turns
        menu.handle_input(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=toggle["rect"].center))
        assert menu.max_turns == 25
        start_btn = next(el for el in menu.interactive_elements if el["type"] == "start_button")
        result = menu.handle_input(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=start_btn["rect"].center))
        assert result is not None
        assert result["max_turns"] == 25

        # Verify start_new_game plumbs max_turns into GameState
        captured_game: list[GameState] = []

        def _fake_session_run(self):
            captured_game.append(self.game)
            return "main_menu"

        monkeypatch.setattr(GameSession, "run", _fake_session_run)
        start_new_game(mode="human_vs_human", selected_map="random", max_turns=25)
        assert len(captured_game) == 1
        assert captured_game[0].max_turns == 25

    def test_save_game_menu_prompts_overwrite_confirmation(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        saves_dir = tmp_path / "saves"
        saves_dir.mkdir()
        existing = saves_dir / "slot1.json"
        existing.write_text('{"old": true}', encoding="utf-8")

        game = MagicMock()
        game.save_to_file.side_effect = lambda path: path
        screen = pygame.display.set_mode((900, 700))
        menu = SaveGameMenu(game, screen=screen)
        menu.name_input.text = "slot1"

        # Cancel overwrite -> save_to_file not called
        monkeypatch.setattr(
            "reinforcetactics.ui.menus.in_game.confirmation_dialog.ConfirmationDialog.run",
            lambda self: False,
        )
        assert menu._save_game() is None
        assert game.save_to_file.call_count == 0

        # Confirm overwrite -> save_to_file called
        monkeypatch.setattr(
            "reinforcetactics.ui.menus.in_game.confirmation_dialog.ConfirmationDialog.run",
            lambda self: True,
        )
        saved = menu._save_game()
        assert saved == str(existing.relative_to(tmp_path))
        assert game.save_to_file.call_count == 1

    def test_map_editor_undo_redo_toolbar_and_save_as(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert sanitize_map_name("arena.csv") == "arena"
        assert sanitize_map_name("  my_map  ") == "my_map"
        assert sanitize_map_name("../escape") is None
        assert sanitize_map_name("dir/file") is None
        assert sanitize_map_name("") is None

        screen = pygame.display.set_mode((1200, 800))
        # Undersized map is blocked by validation on Save As
        small_editor = MapEditor(screen=screen, map_data=_make_map(8, 8), num_players=2)
        small_editor._handle_event(
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_s, mod=pygame.KMOD_CTRL | pygame.KMOD_SHIFT)
        )
        assert small_editor._save_as_prompt is None
        assert small_editor.status_message is not None

        df = _make_map(20, 20)
        editor = MapEditor(screen=screen, map_data=df.copy(), num_players=2)
        editor.draw()

        # Hover then paint a tile via canvas click (pushes undo snapshot)
        editor.palette.selected_tile = "m"
        tile_pos = (editor.canvas.x + 12, editor.canvas.y + 12)
        assert editor.map_data.iloc[0, 0] == "p"
        editor._handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=tile_pos))
        editor._handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=tile_pos))
        editor._handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=tile_pos))
        assert editor.map_data.iloc[0, 0] == "m"
        assert len(editor._undo_stack) == 1

        # Ctrl+Z undoes the edit and syncs canvas.map_data
        editor._handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_z, mod=pygame.KMOD_CTRL))
        assert editor.map_data.iloc[0, 0] == "p"
        assert editor.canvas.map_data.iloc[0, 0] == "p"

        # Ctrl+Y redoes the edit
        editor._handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_y, mod=pygame.KMOD_CTRL))
        assert editor.map_data.iloc[0, 0] == "m"

        # Click Undo toolbar button -> reverts again
        undo_btn = editor.toolbar_buttons["undo"]
        editor._handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=undo_btn.rect.center))
        assert editor.map_data.iloc[0, 0] == "p"

        # Ctrl+Shift+S opens Save As prompt and saves under maps/1v1/<name>.csv
        editor._handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_s, mod=pygame.KMOD_CTRL | pygame.KMOD_SHIFT))
        assert editor._save_as_prompt is not None
        assert editor._save_as_input is not None
        editor.draw()  # Renders Save As prompt cleanly

        editor._save_as_input.text = "phase3_custom"
        editor._handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r"))
        expected_path = tmp_path / "maps" / "1v1" / "phase3_custom.csv"
        assert expected_path.exists()
        assert editor._save_as_prompt is None
        assert editor.modified is False


# ---------------------------------------------------------------------------
# 5. Unified sprite team palettes & visual styling
# ---------------------------------------------------------------------------


class TestSpritePalettesAndVisualCohesion:
    @pytest.mark.parametrize("unit_type", ["W", "M", "C", "A", "K", "R", "S", "B"])
    def test_all_unit_sprite_sheets_recolor_for_teams_without_mutating_base(self, unit_type):
        game = _make_game(8, 8)
        renderer = Renderer(game, frame_board=True)
        animator = renderer.animator
        assert animator is not None and animator.has_animations(unit_type)
        base_frame = animator.sprite_sheets[unit_type]["idle"][0]
        base_rgb = pygame.surfarray.array3d(base_frame).copy()

        # Team 1 (Red) must visibly differ from base blue frame on every unit type
        red_frame = animator.team_sheets[(unit_type, 1)]["idle"][0]
        red_rgb = pygame.surfarray.array3d(red_frame)
        changed_pixels = int(np.any(red_rgb != base_rgb, axis=-1).sum())
        min_expected = 2 if unit_type == "B" else 20
        assert changed_pixels >= min_expected, f"{unit_type} team 1 frame barely recolored ({changed_pixels} px)"

        # Base frame remains bit-identical
        assert np.array_equal(pygame.surfarray.array3d(animator.sprite_sheets[unit_type]["idle"][0]), base_rgb)

    def test_desaturate_surface_preserves_alpha_and_immutability(self):
        surf = pygame.Surface((16, 16), pygame.SRCALPHA)
        surf.fill((0, 0, 0, 0))
        surf.fill((220, 40, 40, 200), pygame.Rect(4, 4, 8, 8))
        before_rgb = pygame.surfarray.array3d(surf).copy()
        before_alpha = pygame.surfarray.array_alpha(surf).copy()

        desat = desaturate_surface(surf)
        assert np.array_equal(pygame.surfarray.array3d(surf), before_rgb)
        assert np.array_equal(pygame.surfarray.array_alpha(desat), before_alpha)

        # Red pixel becomes significantly less saturated and dimmer
        r, g, b, a = desat.get_at((6, 6))
        assert a == 200
        assert (r - g) < (220 - 40) // 2
        assert r < 220

    def test_pause_menu_backdrop_and_main_menu_emblem_render_cleanly(self):
        game = _make_game(10, 10)
        for size in ((320, 320), (900, 700)):
            screen = pygame.display.set_mode(size)
            screen.fill((20, 120, 40))
            pause = PauseMenu(screen, game)
            assert pause._backdrop is not None
            pause.draw()
            # Outer corner retains dimmed green tint from live backdrop rather than flat theme.BG
            corner = screen.get_at((2, 2))
            assert corner[1] > corner[0]

        main_menu = MainMenu()
        main_menu.draw()
        # Also verify geometric fallback when SVG emblem is unavailable
        main_menu._logo_emblem = None
        main_menu.draw()

    def test_player_config_2v2_swatches_and_team_badges_in_french(self, monkeypatch):
        monkeypatch.setattr("reinforcetactics.utils.language._language_instance", Language("french"))
        screen = pygame.display.set_mode((900, 700))
        menu = PlayerConfigMenu(screen, game_mode="2v2", selected_map="maps/2v2/arena.csv")
        menu.draw()
        assert len(menu.interactive_elements) >= 6
        # Ensure rendered interactive elements stay inside screen bounds
        screen_rect = screen.get_rect()
        for el in menu.interactive_elements:
            assert screen_rect.contains(el["rect"]), f"Element {el['type']} out of bounds: {el['rect']}"


# ---------------------------------------------------------------------------
# 6. Localized Phase 3 UI across menus, renderer, editor & replay player
# ---------------------------------------------------------------------------


class TestLocalizedPhase3UI:
    def test_french_localization_renders_across_phase3_surfaces(self, monkeypatch):
        fr = Language("french")
        monkeypatch.setattr("reinforcetactics.utils.language._language_instance", fr)

        game = _make_game(10, 10)
        u1 = _add_unit(game, "W", 3, 3, player=1)
        u2 = _add_unit(game, "W", 4, 3, player=2)
        renderer = Renderer(game, frame_board=True)
        renderer.render()

        # UnitActionMenu & UnitPurchaseMenu use French labels
        action_menu = UnitActionMenu(renderer.screen, game, u1, anchor_screen_rect=renderer.tile_rect(3, 3))
        assert action_menu.title == fr.get("unit_action.title")
        assert any(act["name"] == fr.get("unit_action.attack") for act in action_menu.actions)
        action_menu.draw(renderer.screen)

        purchase_menu = UnitPurchaseMenu(renderer.screen, game, (2, 1), anchor_screen_rect=renderer.tile_rect(2, 1))
        assert purchase_menu.title == fr.get("unit_purchase.title")
        purchase_menu.draw(renderer.screen)

        # Tooltip, forecast & terrain readout render cleanly in French
        renderer.draw_unit_tooltip(renderer.tile_rect(3, 3).center)
        assert renderer.draw_battle_forecast(u1, {"type": "attack", "targets": [u2]}, renderer.tile_rect(4, 3).center)
        assert renderer.draw_terrain_info(renderer.tile_rect(3, 3).center)

        # MapEditor toolbar uses French labels
        editor = MapEditor(screen=pygame.display.set_mode((1200, 800)), map_data=_make_map(8, 8))
        assert editor.toolbar_buttons["undo"].text == fr.get("map_editor.toolbar.undo")
        assert editor.toolbar_buttons["save_as"].text == fr.get("map_editor.toolbar.save_as")
        editor.draw()

        # ReplayPlayer tooltips & notifications use French labels
        replay_data = {
            "actions": [{"type": "end_turn", "player": 1, "turn": 0}],
            "game_info": {"replay_schema_version": 3, "num_players": 2, "total_turns": 1, "fog_of_war": False},
        }
        player = ReplayPlayer(replay_data, _make_map(8, 8))
        tooltip_labels = [lbl for _, lbl in player._control_tooltips]
        assert fr.get("replay_player.tip_play_pause") in tooltip_labels
        player.restart()
        assert player.notification_text == fr.get("replay_player.restarted")
        player.draw((10, 10))


class TestVisualPolishLayoutGuards:
    def test_four_corner_status_badges_do_not_overlap_at_1x_and_2x_zoom(self):
        game = _make_game(10, 10)
        unit = _add_unit(game, "S", 4, 4, player=1)
        unit.attack_buff_turns = 2
        unit.defence_buff_turns = 2
        unit.paralyzed_turns = 2
        unit.is_hasted = True
        unit.paralyze_cooldown = 3

        renderer = Renderer(game, frame_board=True)
        heights_by_zoom: dict[int, int] = {}
        for zoom in (1, 2):
            renderer.set_zoom(zoom)
            renderer.center_on_tile(unit.x, unit.y)
            tile_rect = renderer.tile_rect(unit.x, unit.y)
            bar_top = tile_rect.bottom - 6  # HEALTH_BAR_UNIT_HEIGHT(4) + HEALTH_BAR_MARGIN(2)

            rects = [
                renderer._draw_buff_indicators(unit),
                renderer._draw_paralysis_indicator(unit),
                renderer._draw_haste_indicator(unit),
                renderer._draw_cooldown_indicator(unit),
            ]
            assert all(isinstance(r, pygame.Rect) for r in rects)
            badge_rects: list[pygame.Rect] = [r for r in rects if r is not None]
            heights_by_zoom[zoom] = badge_rects[0].height

            for r in badge_rects:
                assert tile_rect.contains(r), f"Badge {r} escaped tile {tile_rect} at zoom {zoom}"
                assert r.bottom <= bar_top, f"Badge {r} overlapped health bar (y={bar_top}) at zoom {zoom}"
            for i, r1 in enumerate(badge_rects):
                for r2 in badge_rects[i + 1 :]:
                    assert not r1.colliderect(r2), f"Badges {r1} and {r2} overlapped at zoom {zoom}"

        assert heights_by_zoom[2] > heights_by_zoom[1]

    def test_map_editor_header_ellipsizes_long_filename_and_dedupes_shortcuts(self):
        screen = pygame.display.set_mode((1000, 700))
        editor = MapEditor(
            screen=screen,
            map_data=_make_map(20, 20),
            map_filename="maps/1v1/very_long_tournament_river_crossing_arena_map.csv",
            num_players=2,
        )
        editor.modified = True

        rendered_title: list[str] = []
        rendered_shortcuts: list[str] = []
        orig_title_font = editor.title_font
        orig_shortcut_font = editor.shortcut_font

        class _SpyFont:
            def __init__(self, inner, bucket: list[str]):
                self._inner = inner
                self._bucket = bucket

            def render(self, text, antialias, color):
                self._bucket.append(text)
                return self._inner.render(text, antialias, color)

            def __getattr__(self, name):
                return getattr(self._inner, name)

        editor.title_font = _SpyFont(orig_title_font, rendered_title)
        editor.shortcut_font = _SpyFont(orig_shortcut_font, rendered_shortcuts)
        editor.draw()

        undo_btn = editor.toolbar_buttons["undo"]
        assert editor._last_title_rect.right <= undo_btn.rect.left - 8
        assert rendered_title and rendered_title[-1].endswith(" *")
        assert rendered_shortcuts
        assert not any("[Ctrl+S] Ctrl+S:" in s for s in rendered_shortcuts)
        assert not any("[G] G:" in s for s in rendered_shortcuts)
        assert not any("[Esc] Esc:" in s for s in rendered_shortcuts)
        assert any("Ctrl+S:" in s for s in rendered_shortcuts)
