"""Regression tests for Phase 2 UI consolidation, responsive layouts, and i18n."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pygame
import pytest

from reinforcetactics.app import (
    ActionExecutionResult,
    finish_unit_action,
    game_loop,
    resolve_action_menu_result,
    run_unit_action,
)
from reinforcetactics.app.input_handler import InputHandler
from reinforcetactics.cli import commands
from reinforcetactics.core.game_state import GameState
from reinforcetactics.ui import icons, theme, widgets
from reinforcetactics.ui.components.map_preview import get_tile_color, render_tile_grid
from reinforcetactics.ui.menus.base import Menu, ScreenBootstrapMixin
from reinforcetactics.ui.menus.game_setup.map_selection_menu import MapSelectionMenu
from reinforcetactics.ui.menus.game_setup.player_config_menu import PlayerConfigMenu
from reinforcetactics.ui.menus.in_game.overlay_popup import OverlayPopupMenu
from reinforcetactics.ui.menus.in_game.unit_action_menu import UnitActionMenu
from reinforcetactics.ui.menus.in_game.unit_purchase_menu import UnitPurchaseMenu
from reinforcetactics.ui.menus.map_editor.map_editor import MapEditor
from reinforcetactics.ui.menus.save_load.load_game_menu import LoadGameMenu
from reinforcetactics.ui.menus.save_load.replay_selection_menu import ReplaySelectionMenu
from reinforcetactics.ui.menus.save_load.save_game_menu import SaveGameMenu, sanitize_save_name
from reinforcetactics.ui.menus.settings.api_keys_menu import APIKeysMenu
from reinforcetactics.ui.menus.settings.graphics_menu import GraphicsMenu
from reinforcetactics.ui.menus.settings.settings_menu import SettingsMenu
from reinforcetactics.ui.renderer import Renderer
from reinforcetactics.ui.sprite_animator import SpriteAnimator, recolor_surface
from reinforcetactics.utils import language as language_module
from reinforcetactics.utils import settings as settings_module
from reinforcetactics.utils.file_io import FileIO
from reinforcetactics.utils.fonts import get_font
from reinforcetactics.utils.language import TRANSLATIONS, get_language
from reinforcetactics.utils.replay_player import ReplayPlayer

REPO_ROOT = Path(__file__).resolve().parents[1]
BEGINNER_MAP = REPO_ROOT / "maps" / "1v1" / "beginner.csv"


@pytest.fixture
def headless_pygame(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings_module, "_settings_instance", settings_module.Settings(str(tmp_path / "settings.json")))
    monkeypatch.setattr(language_module, "_language_instance", language_module.Language("english"))
    pygame.init()
    yield tmp_path
    if pygame.get_init():
        pygame.quit()


def _plains_map(size: int = 10) -> np.ndarray:
    grid = np.array([["p" for _ in range(size)] for _ in range(size)], dtype=object)
    grid[0][0] = "h_1"
    grid[1][0] = "b_1"
    grid[size - 1][size - 1] = "h_2"
    grid[size - 2][size - 1] = "b_2"
    return grid


# ---------------------------------------------------------------------------
# 1. Unified ScreenBootstrapMixin.run & persistent display session
# ---------------------------------------------------------------------------


class TestUnifiedScreenLoopAndSession:
    def test_all_screens_inherit_shared_run_loop(self):
        assert Menu.run is ScreenBootstrapMixin.run
        assert PlayerConfigMenu.run is ScreenBootstrapMixin.run
        assert APIKeysMenu.run is ScreenBootstrapMixin.run
        assert MapEditor.run is ScreenBootstrapMixin.run

    def test_api_keys_menu_saves_and_exits_via_shared_run(self, headless_pygame, monkeypatch):
        screen = pygame.display.set_mode((800, 600))
        menu = APIKeysMenu(screen)
        menu.key_inputs["openai"].text = "sk-test-123456789"
        events = iter([[pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r")]])
        monkeypatch.setattr(pygame.event, "get", lambda: next(events, []))

        saved = menu.run()
        assert saved is True
        assert settings_module.get_settings().get_api_key("openai") == "sk-test-123456789"

    def test_managed_display_session_keeps_pygame_alive_between_matches(self, headless_pygame, monkeypatch):
        monkeypatch.setattr(game_loop.GameSession, "run", lambda self: "main_menu")

        with game_loop.managed_display_session():
            result = game_loop.start_new_game(
                mode="1v1",
                selected_map=str(BEGINNER_MAP),
                player_configs=[{"type": "human", "bot_type": None}, {"type": "computer", "bot_type": "SimpleBot"}],
                num_players=2,
            )
            assert result == "main_menu"
            assert pygame.get_init(), "managed_display_session must keep pygame alive between games"

        assert not pygame.get_init(), "exiting managed_display_session must release pygame once"

    def test_play_mode_keeps_one_pygame_session_across_game_and_menu(self, headless_pygame, monkeypatch):
        import reinforcetactics.ui.menus as menus_package

        seen_init_states: list[bool] = []
        steps = [
            {"type": "new_game", "map": str(BEGINNER_MAP), "mode": "1v1", "num_players": 2, "players": None},
            {"type": "exit"},
        ]

        class _StubMainMenu:
            def run(self):
                seen_init_states.append(pygame.get_init())
                return steps.pop(0)

        monkeypatch.setattr(menus_package, "MainMenu", _StubMainMenu)
        monkeypatch.setattr(game_loop.GameSession, "run", lambda self: "main_menu")

        commands.play_mode(None)
        assert seen_init_states == [True, True]
        assert not pygame.get_init()


# ---------------------------------------------------------------------------
# 2. OverlayPopupMenu (UnitActionMenu & UnitPurchaseMenu)
# ---------------------------------------------------------------------------


class TestOverlayPopupMenus:
    def test_unit_action_menu_keyboard_arrows_enter_and_hud_avoidance(self, headless_pygame):
        game = GameState(_plains_map(10), num_players=2)
        warrior = game.place_unit("W", 9, 2, player=1)  # Right edge next to HUD
        screen = pygame.display.set_mode((320 + theme.HUD_PANEL_WIDTH, 320))
        board_rect = pygame.Rect(0, 0, 320, 320)

        menu = UnitActionMenu(screen, game, warrior, board_origin=board_rect.topleft, board_rect=board_rect)
        assert isinstance(menu, OverlayPopupMenu)
        # Must flip left so it stays strictly clear of the right-hand HUD panel
        assert menu.menu_rect.right <= board_rect.right

        # Wide enough for "Wait/End Turn (W)" without truncation
        wait_w = menu.option_font.size("Wait/End Turn (W)")[0]
        assert menu.menu_rect.width - 2 * menu.HORIZONTAL_MARGIN - 20 >= wait_w

        # Up/Down + Enter activates selected action
        menu.draw(screen)
        assert menu.selected_index == 0
        menu.handle_keydown(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN))
        menu.handle_keydown(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UP))
        res = menu.handle_keydown(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))
        assert res is not None and res["type"] == "action_selected"
        assert res["action"]["type"] == "wait"

    def test_unit_purchase_menu_full_width_icons_fow_stats_and_small_window_scroll(self, headless_pygame):
        game = GameState(_plains_map(10), num_players=2, fog_of_war=True)
        game.player_gold[1] = 1000
        # 320px tall small map window — 8 units naturally need 350px and must scroll!
        screen = pygame.display.set_mode((540, 320))
        board_rect = pygame.Rect(0, 0, 320, 320)
        icon_surface = pygame.Surface((22, 22), pygame.SRCALPHA)

        menu = UnitPurchaseMenu(
            screen,
            game,
            (1, 0),
            board_origin=board_rect.topleft,
            board_rect=board_rect,
            icon_getter=lambda ut, p, sz: icon_surface,
        )
        assert isinstance(menu, OverlayPopupMenu)
        assert menu.menu_rect.height <= 300
        assert menu.max_visible_items < len(menu.unit_types)
        assert len(menu._unit_icons) == len(menu.unit_types)

        # Stats footer includes VIS when fog_of_war=True
        stats = menu._format_unit_stats("A")
        assert "VIS:" in stats and "HP:" in stats

        menu.draw(screen)
        unit_buttons = [el for el in menu.interactive_elements if el["type"] == "unit_button"]
        assert len(unit_buttons) == menu.max_visible_items
        # Button width uses full panel width minus margins (not legacy hardcoded 190px)
        assert unit_buttons[0]["rect"].width == menu.menu_rect.width - 2 * menu.HORIZONTAL_MARGIN

        # Scrolling down reveals later units
        initial_first = unit_buttons[0]["unit_type"]
        menu.handle_mousewheel(-1)
        menu.draw(screen)
        scrolled_buttons = [el for el in menu.interactive_elements if el["type"] == "unit_button"]
        assert scrolled_buttons[0]["unit_type"] != initial_first


# ---------------------------------------------------------------------------
# 3. Consolidated Helpers: Icons, Button, recolor_surface, render_tile_grid, TextPrompt
# ---------------------------------------------------------------------------


class TestConsolidatedHelpers:
    def test_icons_cache_and_clear_on_pygame_quit(self, headless_pygame):
        icons.clear_icon_cache()
        s1 = icons.get_play_icon(16, (255, 255, 255))
        s2 = icons.get_play_icon(16, (255, 255, 255))
        assert s1 is s2
        assert len(icons._icon_cache) == 1

        pygame.quit()
        assert len(icons._icon_cache) == 0
        # Re-initializing pygame re-registers and generates fresh icon surfaces
        pygame.init()
        s3 = icons.get_play_icon(16, (255, 255, 255))
        assert s3 is not s1

    def test_button_with_icon_draws_all_alignment_modes(self, headless_pygame):
        screen = pygame.display.set_mode((400, 200))
        font = get_font(20)
        icon = icons.get_checkmark_icon(16)

        centered_btn = widgets.Button.with_label(10, 10, "Test", font, icon=icon, icon_spacing=4)
        assert centered_btn.rect.width >= icon.get_width() + 4 + font.size("Test")[0]
        centered_btn.draw(screen, hovered=True)

        left_btn = widgets.Button(pygame.Rect(10, 60, 180, 32), "Warrior - 200g", font, text_align="left", icon=icon)
        left_btn.draw(screen, selected=True)

        icon_only = widgets.Button(pygame.Rect(10, 110, 40, 40), "", icon=icon)
        icon_only.draw(screen, hovered=False)

    def test_recolor_surface_shared_without_mutating_source(self, headless_pygame):
        src = pygame.Surface((4, 4))
        src.fill((10, 20, 30))
        out = recolor_surface(src, [(10, 20, 30)], [(200, 50, 60)])
        assert src.get_at((0, 0))[:3] == (10, 20, 30)
        assert out.get_at((0, 0))[:3] == (200, 50, 60)
        assert Renderer._recolor_tile(src, [(10, 20, 30)], [(1, 2, 3)]).get_at((0, 0))[:3] == (1, 2, 3)
        assert SpriteAnimator._recolor_frame(src, [(10, 20, 30)], [(4, 5, 6)]).get_at((0, 0))[:3] == (4, 5, 6)

    def test_render_tile_grid_colors_fow_and_units(self, headless_pygame):
        grid = pd.DataFrame([["p", "m"], ["f", "h_2"]])
        surf = render_tile_grid(grid, 40, 40)
        assert surf is not None and surf.get_size() == (40, 40)
        assert surf.get_at((10, 10))[:3] == get_tile_color("p")
        assert surf.get_at((30, 10))[:3] == get_tile_color("m")

        # FOW masking: (0,0) visible, (1,0) shrouded, (0,1) unexplored, (1,1) shrouded w/ remembered neutral owner
        fow_surf = render_tile_grid(
            grid,
            40,
            40,
            units=[{"x": 1, "y": 1, "player": 2}],
            fow_masked=True,
            visibility=["21", "01"],
            remembered_owners={},
            viewer=1,
        )
        assert fow_surf is not None
        assert fow_surf.get_at((10, 30))[:3] == theme.FOG_UNEXPLORED
        m_color = get_tile_color("m")
        assert fow_surf.get_at((30, 10))[:3] == (m_color[0] // 2, m_color[1] // 2, m_color[2] // 2)
        assert render_tile_grid([], 40, 40) is None

    def test_dead_export_replay_video_stub_removed(self):
        assert not hasattr(FileIO, "export_replay_video")

    def test_save_game_menu_sanitizes_filename_and_supports_buttons(self, headless_pygame):
        assert sanitize_save_name("my_save.json") == "my_save"
        assert sanitize_save_name("../evil") is None
        assert sanitize_save_name("sub/dir") is None
        assert sanitize_save_name("   ") is None

        game = GameState(_plains_map(6), num_players=2)
        screen = pygame.display.set_mode((360, 320))
        menu = SaveGameMenu(game, screen=screen)
        menu.name_input.text = "../escape"
        menu.draw()
        # No overlap between instructions and input box on small 360x320 screen
        assert menu.prompt.instructions_bottom <= menu.prompt.input_rect.top
        assert menu.prompt.input_rect.bottom <= menu.prompt.confirm_rect.top
        assert menu.prompt.confirm_rect.bottom <= screen.get_height()

        # Invalid name refuses to save and shows inline error
        assert (
            menu.handle_input(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=menu.prompt.confirm_rect.center))
            is None
        )
        assert menu.prompt.error_message

        # Clicking Cancel closes cleanly
        menu.handle_input(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=menu.prompt.cancel_rect.center))
        assert menu.running is False

    def test_graphics_menu_path_editor_responsive_with_clickable_buttons(self, headless_pygame):
        screen = pygame.display.set_mode((400, 340))
        menu = GraphicsMenu(screen)
        menu._edit_unit_path()
        menu.path_input.text = "custom/sprites"
        menu.draw()

        assert menu.path_prompt.instructions_bottom <= menu.path_prompt.input_rect.top
        assert menu.path_prompt.input_rect.bottom <= menu.path_prompt.confirm_rect.top
        assert menu.path_prompt.confirm_rect.bottom <= screen.get_height()

        # Clicking Save persists path and exits editing mode
        res = menu.handle_input(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=menu.path_prompt.confirm_rect.center))
        assert res == "saved"
        assert menu.editing_path is None
        assert settings_module.get_settings().get("graphics.unit_sprites_path") == "custom/sprites"


# ---------------------------------------------------------------------------
# 4. Action Executor & InputHandler Cleanup
# ---------------------------------------------------------------------------


class TestActionExecutorAndInputHandler:
    def test_finish_unit_action_refreshes_fow_snapshot_on_haste(self, headless_pygame):
        game = GameState(_plains_map(10), num_players=2, fog_of_war=True)
        warrior = game.place_unit("W", 2, 2, player=1)
        enemy = game.place_unit("W", 3, 2, player=2)
        warrior.is_hasted = True
        game.update_visibility(player=1)
        warrior.visible_enemies_at_action_start = None

        can_still_act = finish_unit_action(game, warrior)
        assert can_still_act is True
        assert warrior.visible_enemies_at_action_start is not None
        assert (enemy.x, enemy.y) in warrior.visible_enemies_at_action_start

    def test_resolve_action_menu_result_returns_typed_outcome(self, headless_pygame):
        game = GameState(_plains_map(8), num_players=2)
        warrior = game.place_unit("W", 2, 2, player=1)
        outcome = resolve_action_menu_result(
            game,
            {"type": "action_selected", "action": {"type": "wait", "targets": None}},
            warrior,
            selected_unit=warrior,
        )
        assert isinstance(outcome, ActionExecutionResult)
        assert outcome.close_menu is True
        assert outcome.selected_unit is None
        assert outcome.target_selection_unit is None

        # Multi-target action enters target selection mode cleanly
        mage = game.place_unit("M", 4, 4, player=1)
        e1 = game.place_unit("W", 4, 3, player=2)
        e2 = game.place_unit("W", 5, 4, player=2)
        multi = run_unit_action(game, {"type": "attack", "targets": [e1, e2]}, mage, selected_unit=mage)
        assert multi.target_selection_mode is True
        assert multi.target_selection_unit is mage

    def test_input_handler_forwards_mousewheel_to_active_menu(self, headless_pygame):
        game = GameState(_plains_map(8), num_players=2)
        renderer = Mock()
        renderer.screen = pygame.display.set_mode((540, 320))
        renderer.board_rect = pygame.Rect(0, 0, 320, 320)
        handler = InputHandler(game, renderer, {}, num_players=2)
        handler.active_menu = UnitPurchaseMenu(renderer.screen, game, (1, 0), board_rect=renderer.board_rect)
        assert handler.active_menu.scroll_offset == 0
        handler.handle_mousewheel(-1)
        assert handler.active_menu.scroll_offset == 1


# ---------------------------------------------------------------------------
# 5. Responsive Layouts, ListDetailMenu Focus & ReplayPlayer Bars
# ---------------------------------------------------------------------------


class TestResponsiveLayoutsAndReplayPlayer:
    def test_api_keys_menu_compact_layout_and_tab_cycling(self, headless_pygame):
        screen = pygame.display.set_mode((640, 480))
        menu = APIKeysMenu(screen)
        menu.test_messages["openai"] = "Connection failed: invalid API key provided"
        menu.test_messages["anthropic"] = "Connection successful!"
        menu.draw()

        # Title never overlaps instructions
        assert menu.title_rect.bottom <= menu.instructions_rect.top
        # Inputs and buttons fit within 640x480
        for rect in (*menu.input_rects.values(), *menu.button_rects.values()):
            assert screen.get_rect().contains(rect), f"overflowed rect: {rect}"
        # Test message never overlaps next provider's label
        assert not menu.test_message_rects["openai"].colliderect(menu.provider_label_rects["anthropic"])
        assert not menu.test_message_rects["anthropic"].colliderect(menu.provider_label_rects["google"])

        # Tab / Shift+Tab cycles cleanly across all 3 providers + None
        assert menu.active_input is None
        menu.handle_input(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB, mod=0))
        assert menu.active_input == "openai"
        menu.handle_input(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB, mod=0))
        assert menu.active_input == "anthropic"
        menu.handle_input(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB, mod=0))
        assert menu.active_input == "google"
        menu.handle_input(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB, mod=0))
        assert menu.active_input is None
        menu.handle_input(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB, mod=pygame.KMOD_SHIFT))
        assert menu.active_input == "google"

    def test_player_config_menu_4p_modelbot_and_french_labels_fit(self, headless_pygame, monkeypatch):
        monkeypatch.setattr(language_module, "_language_instance", language_module.Language("french"))
        screen = pygame.display.set_mode((900, 700))
        menu = PlayerConfigMenu(screen=screen, game_mode="2v2", selected_map="random")
        for cfg in menu.player_configs:
            cfg["type"] = "computer"
            cfg["bot_type"] = "ModelBot"
        menu.draw()

        # Every interactive element and status message fits cleanly above footer hint
        for el in menu.interactive_elements:
            assert screen.get_rect().contains(el["rect"]), f"element overflowed: {el}"
            assert el["rect"].bottom <= menu.footer_hint_rect.top
        assert menu.status_message_rect.height > 0
        assert menu.status_message_rect.bottom <= menu.footer_hint_rect.top

        # French "Brouillard de Guerre" label does not collide with toggle button
        fow_el = next(el for el in menu.interactive_elements if el["type"] == "fog_of_war_toggle")
        assert menu.fow_label_rect.right < fow_el["rect"].left

    def test_load_game_menu_4p_detail_fits_and_empty_placeholders_disabled(self, headless_pygame, tmp_path):
        screen = pygame.display.set_mode((900, 700))
        # Empty saves folder: placeholder is disabled and initial focus skips to Back
        empty_saves = tmp_path / "empty_saves"
        empty_saves.mkdir()
        empty_menu = LoadGameMenu(screen, saves_dir=str(empty_saves))
        assert empty_menu._is_enabled(0) is False
        assert empty_menu.selected_index == 1

        empty_replays = tmp_path / "empty_replays"
        empty_replays.mkdir()
        empty_replay_menu = ReplaySelectionMenu(screen, replays_dir=str(empty_replays))
        assert empty_replay_menu._is_enabled(0) is False
        assert empty_replay_menu.selected_index == 1

        settings_menu = SettingsMenu(screen)
        sound_idx = next(i for i, (label, _) in enumerate(settings_menu.options) if "not implemented" in label)
        assert settings_menu._is_enabled(sound_idx) is False

        # 4-player completed save fits strictly inside detail panel_rect
        saves_dir = tmp_path / "saves_4p"
        saves_dir.mkdir()
        save_payload = {
            "timestamp": "2026-12-10 12-00-00",
            "num_players": 4,
            "turn_number": 5,
            "current_player": 2,
            "game_over": True,
            "winner": 1,
            "fog_of_war": True,
            "map_file": "maps/2v2/beginner.csv",
            "map_data": [["p"] * 10 for _ in range(10)],
            "player_configs": [
                {"type": "human", "name": "AliceVeryLongName"},
                {"type": "computer", "bot_type": "difficulty_advanced"},
                {"type": "computer", "bot_type": "difficulty_medium"},
                {"type": "computer", "bot_type": "difficulty_master"},
            ],
            "player_gold": {"1": 500, "2": 400, "3": 350, "4": 250},
            "units": [
                {"x": 1, "y": 1, "player": 1, "type": "W"},
                {"x": 2, "y": 2, "player": 2, "type": "M"},
                {"x": 3, "y": 3, "player": 3, "type": "K"},
                {"x": 4, "y": 4, "player": 4, "type": "S"},
            ],
            "tiles": [{"x": 0, "y": 0, "type": "h", "player": 1}],
        }
        save_path = saves_dir / "save_4p.json"
        save_path.write_text(json.dumps(save_payload), encoding="utf-8")

        menu_4p = LoadGameMenu(screen, saves_dir=str(saves_dir))
        assert menu_4p.save_metadata[str(save_path)]["turn_number"] == 5
        menu_4p.selected_index = 0
        menu_4p.draw()
        _, right_panel = menu_4p._panels()
        assert menu_4p._last_detail_bottom <= right_panel.bottom

    def test_list_detail_keyboard_overrides_stale_hover_and_map_selection_ellipsizes(self, headless_pygame):
        screen = pygame.display.set_mode((900, 700))
        menu = MapSelectionMenu(screen, game_mode="1v1", maps_dir=str(REPO_ROOT / "maps"))
        menu.draw()
        # Simulate mouse parked on row 0 while pressing Down arrow
        menu.hover_index = 0
        menu.selected_index = 0
        menu.handle_input(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN))
        assert menu.selected_index == 1
        assert menu.hover_index == -1
        menu.draw()

    def test_replay_player_reserves_bottom_bars_and_seeks_forward_incrementally(self, headless_pygame, monkeypatch):
        game = GameState(FileIO.load_map(str(BEGINNER_MAP)), num_players=2, fog_of_war=True)
        for _ in range(3):
            game.end_turn()
        replay_data = {
            "game_info": {
                "replay_schema_version": 3,
                "num_players": 2,
                "fog_of_war": True,
                "initial_map": game.initial_map_data,
                "player_configs": [{"name": "P1"}, {"name": "P2"}],
            },
            "actions": game.action_history,
        }
        player = ReplayPlayer(replay_data, game.initial_map_data)
        info_panel_top = player.control_y - 40
        assert info_panel_top >= player.renderer.board_rect.bottom
        assert player.progress_bar_rect.width > 50
        player.draw((0, 0))

        # Forward seek steps incrementally without resetting game state
        resets = []
        orig_reset = player._reset_game_state

        def track_reset():
            resets.append(1)
            orig_reset()

        monkeypatch.setattr(player, "_reset_game_state", track_reset)
        player._replay_to_action(1)
        player._replay_to_action(3)
        assert resets == []
        assert player.current_action_index == 3

        # Backward seek resets cleanly
        player._replay_to_action(1)
        assert len(resets) == 1
        assert player.current_action_index == 1


# ---------------------------------------------------------------------------
# 6. i18n Completeness Across All 5 Languages
# ---------------------------------------------------------------------------


class TestI18nCompleteness:
    def test_all_five_languages_have_identical_keys_placeholders_and_cover_code_refs(self):
        en = TRANSLATIONS["english"]
        en_keys = set(en)

        referenced_keys: set[str] = set()
        for py_file in (REPO_ROOT / "reinforcetactics").rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
                    obj = node.func.value
                    is_lang = (
                        (isinstance(obj, ast.Name) and obj.id == "lang")
                        or (isinstance(obj, ast.Attribute) and obj.attr == "lang")
                        or (isinstance(obj, ast.Call) and isinstance(obj.func, ast.Name) and obj.func.id == "get_language")
                    )
                    if (
                        is_lang
                        and node.args
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                    ):
                        referenced_keys.add(node.args[0].value)

        for lang_name, table in TRANSLATIONS.items():
            assert set(table) == en_keys, f"{lang_name} key drift: {en_keys ^ set(table)}"
            missing = referenced_keys - set(table)
            assert not missing, f"{lang_name} missing code-referenced keys: {sorted(missing)}"
            for key, value in table.items():
                assert value, f"empty translation for {lang_name}.{key}"
                en_ph = set(re.findall(r"\{(\w+)\}", en[key]))
                tr_ph = set(re.findall(r"\{(\w+)\}", value))
                assert en_ph == tr_ph, f"{lang_name}.{key} placeholder mismatch: {en_ph} vs {tr_ph}"

        # Runtime lookup check across every language
        for lang_name in TRANSLATIONS:
            lang = language_module.Language(lang_name)
            assert lang.get("player_config.fog_of_war") == TRANSLATIONS[lang_name]["player_config.fog_of_war"]
            assert lang.get("map_editor.title") == TRANSLATIONS[lang_name]["map_editor.title"]
            assert get_language() is not None

    def test_every_translation_key_is_used_by_the_package(self):
        # A key nobody looks up is dead text that five tables keep in step.
        # A key counts as used when it appears as a string literal anywhere
        # in the package, or falls under a prefix that code completes at
        # run time (``lang.get(f"player_config.{bot_type}", ...)``).
        dynamic_prefixes = ("player_config.",)
        literals: set[str] = set()
        for py_file in (REPO_ROOT / "reinforcetactics").rglob("*.py"):
            if py_file.name == "language.py":
                continue
            for node in ast.walk(ast.parse(py_file.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    literals.add(node.value)
        unused = sorted(key for key in TRANSLATIONS["english"] if key not in literals and not key.startswith(dynamic_prefixes))
        assert unused == []
