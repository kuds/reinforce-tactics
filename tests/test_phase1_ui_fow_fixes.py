"""Regression tests for Phase 1 Pygame UI, navigation, Map Editor, and Fog of War fixes."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pygame
import pytest

from reinforcetactics.app import game_loop
from reinforcetactics.app.game_loop import GameSession
from reinforcetactics.app.input_handler import InputHandler
from reinforcetactics.cli import commands
from reinforcetactics.constants import MIN_MAP_SIZE
from reinforcetactics.core.game_state import GameState
from reinforcetactics.core.visibility import SHROUDED, UNEXPLORED, VISIBLE
from reinforcetactics.ui import theme
from reinforcetactics.ui.menus.base import Menu
from reinforcetactics.ui.menus.game_setup.map_selection_menu import MapSelectionMenu
from reinforcetactics.ui.menus.game_setup.player_config_menu import PlayerConfigMenu
from reinforcetactics.ui.menus.in_game.confirmation_dialog import ConfirmationDialog
from reinforcetactics.ui.menus.in_game.game_over_menu import GameOverMenu
from reinforcetactics.ui.menus.in_game.pause_menu import PauseMenu
from reinforcetactics.ui.menus.main_menu import MainMenu
from reinforcetactics.ui.menus.map_editor.editor_canvas import EditorCanvas
from reinforcetactics.ui.menus.map_editor.map_editor import MapEditor
from reinforcetactics.ui.menus.map_editor.map_editor_menu import MapEditorMenu
from reinforcetactics.ui.menus.map_editor.new_map_dialog import NewMapDialog
from reinforcetactics.ui.menus.save_load.load_game_menu import LoadGameMenu
from reinforcetactics.ui.menus.settings.language_menu import LanguageMenu
from reinforcetactics.ui.renderer import FOW_OMNISCIENT, Renderer
from reinforcetactics.utils import fonts as fonts_module
from reinforcetactics.utils import settings as settings_module
from reinforcetactics.utils import video as video_module
from reinforcetactics.utils.file_io import FileIO
from reinforcetactics.utils.language import reset_language
from reinforcetactics.utils.replay_player import ReplayPlayer


@pytest.fixture
def headless_env(tmp_path, monkeypatch):
    """Isolated headless Pygame display, temp cwd, and fresh settings/language."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings_module, "_settings_instance", settings_module.Settings(str(tmp_path / "settings.json")))
    reset_language("en")
    pygame.init()
    screen = pygame.display.set_mode((900, 700))
    yield screen, tmp_path
    reset_language("en")
    pygame.quit()


def _open_map(size: int = 16, num_players: int = 2, teams: bool = False) -> list[list[str]]:
    grid = [["p"] * size for _ in range(size)]
    if num_players == 2:
        grid[1][1] = "h_1"
        grid[1][2] = "b_1"
        grid[size - 2][size - 2] = "h_2"
        grid[size - 2][size - 3] = "b_2"
    elif num_players == 3:
        grid[1][1] = "h_1"
        grid[1][2] = "b_1"
        grid[1][size - 2] = "h_2"
        grid[1][size - 3] = "b_2"
        grid[size - 2][size // 2] = "h_3"
        grid[size - 2][size // 2 - 1] = "b_3"
    else:
        grid[1][1] = "h_1_1" if teams else "h_1"
        grid[1][2] = "b_1"
        grid[1][size - 2] = "h_2_2" if teams else "h_2"
        grid[1][size - 3] = "b_2"
        grid[size - 2][1] = "h_3_1" if teams else "h_3"
        grid[size - 2][2] = "b_3"
        grid[size - 2][size - 2] = "h_4_2" if teams else "h_4"
        grid[size - 2][size - 3] = "b_4"
    return grid


# ---------------------------------------------------------------------------
# 1. Fog of War Core, Replay, Renderer, Hotseat, and Load Menu
# ---------------------------------------------------------------------------


class TestFogOfWarFixes:
    def test_elimination_immediately_refreshes_fog_of_war(self):
        game = GameState(_open_map(14, num_players=3), num_players=3, fog_of_war=True)
        game.place_unit("W", 12, 2, player=2)
        assert game.visibility_maps[2].get_visibility_state(12, 1) == VISIBLE

        # Resign P2 in a 3-player game: P2's units and structures are cleared,
        # so P2 must immediately lose live vision from them.
        game.resign(2)
        assert game.is_eliminated(2)
        assert not game.game_over
        assert game.visibility_maps[2].get_visibility_state(12, 1) != VISIBLE
        assert game.visibility_maps[2].get_visibility_state(12, 2) != VISIBLE

    def test_fow_replay_preserves_fog_updates_visibility_and_toggles_perspective(self, headless_env):
        _screen, tmp_path = headless_env
        game = GameState(_open_map(12, num_players=2), num_players=2, fog_of_war=True)
        unit = game.create_unit("W", 2, 1, player=1)
        assert unit is not None
        game.end_turn()
        game.end_turn()
        assert game.move_unit(unit, 5, 1)
        game.end_turn()

        replay_path = game.save_replay_to_file(str(tmp_path / "fow_replay.json"))
        replay_data = FileIO.load_replay(replay_path)
        map_df = pd.DataFrame(replay_data["game_info"]["initial_map"])

        player = ReplayPlayer(replay_data, map_df)
        assert player.game_state.fog_of_war is True
        assert player.renderer.viewing_player == FOW_OMNISCIENT
        assert player.renderer._get_fow_player() is None
        assert player.fow_button is not None

        # Cycle FOW perspective: All -> P1 -> P2 -> All
        player.toggle_fow_view()
        assert player.renderer.viewing_player == 1
        assert player.renderer._get_fow_player() == 1
        assert player.renderer.get_fow_perspective_label() == "P1"

        player.toggle_fow_view()
        assert player.renderer.viewing_player == 2
        assert player.renderer._get_fow_player() == 2

        player.toggle_fow_view()
        assert player.renderer.viewing_player == FOW_OMNISCIENT
        assert player.renderer._get_fow_player() is None
        assert player.renderer.get_fow_perspective_label() == "All"

        # Step through the entire replay and verify P1's fog updated at the destination (5, 1)
        px, py = player._translate_coords(5, 1)
        assert player.game_state.visibility_maps[1].get_visibility_state(px + 3, py) == UNEXPLORED
        while player.current_action_index < len(player.actions):
            player.step_forward()
        assert player.current_action_description != ""
        assert player.game_state.visibility_maps[1].get_visibility_state(px + 3, py) == VISIBLE

    def test_renderer_shows_allied_units_shrouded_ghosts_and_rich_tooltips(self, headless_env):
        game = GameState(_open_map(16, num_players=4, teams=True), num_players=4, fog_of_war=True)
        # P3 is on Team 1 (ally of P1), placed far outside P1's vision radius.
        ally = game.place_unit("W", 2, 13, player=3)
        enemy_hidden = game.place_unit("W", 14, 13, player=2)
        assert game.are_allies(1, 3)
        assert game.visibility_maps[1].get_visibility_state(ally.x, ally.y) == UNEXPLORED

        renderer = Renderer(game, headless=True, pixel_art=False, viewing_player=1)
        renderer.render()
        ally_rect = renderer.tile_rect(ally.x, ally.y)
        hidden_rect = renderer.tile_rect(enemy_hidden.x, enemy_hidden.y)
        ally_pixels = pygame.surfarray.array3d(renderer.screen.subsurface(ally_rect)).copy()
        hidden_pixels = pygame.surfarray.array3d(renderer.screen.subsurface(hidden_rect)).copy()
        # Allied unit is rendered even outside P1's vision; hidden enemy stays pure unexplored fog.
        assert not np.array_equal(ally_pixels, hidden_pixels)
        assert np.all(hidden_pixels == np.array(theme.FOG_UNEXPLORED))

        # Scout an enemy, then move away so it leaves sight and becomes a shrouded ghost.
        scout = game.place_unit("A", 6, 6, player=1)
        game.place_unit("K", 9, 6, player=2)
        game.fog.update(1)
        assert (9, 6) in game.visibility_maps[1].last_seen_units
        # Move scout away and refresh P1 vision so (9, 6) becomes SHROUDED with a ghost
        scout.x, scout.y = 1, 2
        game.fog.update(1)
        assert game.visibility_maps[1].get_visibility_state(9, 6) == SHROUDED
        assert (9, 6) in game.visibility_maps[1].last_seen_units

        renderer.render()
        ghost_center = renderer.tile_rect(9, 6).center
        renderer.draw_unit_tooltip(ghost_center)
        assert renderer._tooltip_cache is not None
        ghost_lines = renderer._tooltip_cache[0][0]
        assert any("[Last Seen]" in line for line in ghost_lines)

        # Tooltip on a visible buffed/hasted unit with cooldown shows VIS, buffs, and CD.
        scout.is_hasted = True
        scout.attack_buff_turns = 2
        scout.defence_buff_turns = 1
        scout.paralyze_cooldown = 2
        renderer.draw_unit_tooltip(renderer.tile_rect(scout.x, scout.y).center)
        lines = renderer._tooltip_cache[0][0]
        assert any("VIS:" in line for line in lines)
        assert any("Hasted" in line and "ATK+ (2)" in line and "DEF+ (1)" in line for line in lines)
        assert any("CD: Paralyze 2t" in line for line in lines)

    def test_right_click_attack_preview_respects_fow_action_snapshot(self, headless_env):
        game = GameState(_open_map(12, num_players=2), num_players=2, fog_of_war=True)
        attacker = game.place_unit("W", 2, 6, player=1)
        # Place enemy outside P1's vision radius (distance 4 from W at (2, 6), which has VIS=3)
        enemy = game.place_unit("W", 6, 6, player=2)
        game.fog.update()
        assert not game.is_position_visible(enemy.x, enemy.y, player=1)

        renderer = Renderer(game, headless=True, pixel_art=False, viewing_player=1)
        handler = InputHandler(game, renderer, bots={}, num_players=2)

        # Select attacker (snapshots visible enemies: empty), then move adjacent to enemy
        game.capture_visible_enemies_for_unit(attacker)
        assert game.move_unit(attacker, 5, 6)
        assert game.is_position_visible(enemy.x, enemy.y, player=1)

        # Right-clicking attacker must NOT highlight the newly-revealed enemy as attackable
        handler.handle_right_click_press(renderer.tile_rect(attacker.x, attacker.y).center)
        assert (enemy.x, enemy.y) not in handler.preview_positions

    def test_hotseat_fow_turn_handoff_masks_board_until_revealed(self, headless_env, monkeypatch):
        screen, _ = headless_env
        game = GameState(_open_map(10, num_players=2), num_players=2, fog_of_war=True)
        renderer = Mock(screen=screen)
        session = GameSession(game, renderer, bots={}, num_players=2)

        # Player 1 starts revealed
        session._check_hotseat_handoff()
        assert session._handoff_player is None

        # Handing turn to Player 2 triggers the privacy overlay; renderer.render() must NOT run
        game.end_turn()
        session._render_frame()
        assert session._handoff_player == 2
        assert renderer.render.call_count == 0

        # Pressing SPACE inside the loop dismisses handoff and renders P2's board
        events = iter([[pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)]])

        def fake_get():
            try:
                return next(events)
            except StopIteration:
                session.running = False
                return []

        monkeypatch.setattr(pygame.event, "get", fake_get)
        session.run()
        assert session._handoff_player is None
        assert session._last_revealed_human == 2
        assert renderer.render.call_count >= 1

    def test_spectate_all_bot_fow_f_key_cycles_perspective_and_persists(self, headless_env):
        game = GameState(_open_map(10, num_players=2), num_players=2, fog_of_war=True)
        renderer = Renderer(game, headless=True, pixel_art=False)
        session = GameSession(game, renderer, bots={1: Mock(), 2: Mock()}, num_players=2)

        # Default all-bot view follows active bot
        session._update_view()
        assert renderer._get_fow_player() == 1

        # Pressing F toggles perspective and persists across _update_view()
        session._spectate_fow_view = renderer.toggle_fow_perspective()
        assert session._spectate_fow_view == 1
        game.end_turn()
        session._update_view()
        assert renderer._get_fow_player() == 1

        session._spectate_fow_view = renderer.toggle_fow_perspective()
        session._spectate_fow_view = renderer.toggle_fow_perspective()
        assert session._spectate_fow_view == FOW_OMNISCIENT
        session._update_view()
        assert renderer._get_fow_player() is None

    def test_load_game_menu_masks_in_progress_fow_saves(self, headless_env):
        screen, tmp_path = headless_env
        saves_dir = tmp_path / "saves"
        saves_dir.mkdir()

        # Create an in-progress 4-player FOW save with enemy unit far away in unexplored area
        game = GameState(_open_map(14, num_players=4, teams=True), num_players=4, fog_of_war=True)
        game.player_configs = [
            {"type": "human", "name": "Human"},
            {"type": "computer", "bot_type": "SimpleBot"},
            {"type": "computer", "bot_type": "MediumBot"},
            {"type": "llm", "name": "ClaudeBot"},
        ]
        enemy = game.place_unit("W", 10, 10, player=4)
        game.fog.update()
        assert game.visibility_maps[1].get_visibility_state(enemy.x, enemy.y) == UNEXPLORED
        in_progress_path = game.save_to_file(str(saves_dir / "fow_live.json"))

        # Also save a completed FOW game
        game.game_over = True
        game.winner = 1
        completed_path = game.save_to_file(str(saves_dir / "fow_done.json"))

        menu = LoadGameMenu(screen, saves_dir=str(saves_dir))
        live_meta = menu.save_metadata[in_progress_path]
        done_meta = menu.save_metadata[completed_path]

        assert live_meta["fog_of_war"] is True
        assert live_meta["player3"] == "MediumBot"
        assert live_meta["player4"] == "ClaudeBot"
        assert menu._is_fow_masked(live_meta) is True
        assert menu._is_fow_masked(done_meta) is False
        assert "[FOW]" in menu._get_display_name(in_progress_path)

        # In-progress FOW preview must mask unexplored tiles (where enemy stands) as FOG_UNEXPLORED
        preview = menu._generate_save_map_preview(in_progress_path, 140, 140)
        assert preview is not None
        enemy_px = (int((enemy.x + 0.5) * 10), int((enemy.y + 0.5) * 10))
        assert preview.get_at(enemy_px)[:3] == theme.FOG_UNEXPLORED

        # Drawing detail panel for both saves must succeed without crashing
        for idx in range(len(menu.save_files)):
            menu.selected_index = idx
            menu.draw()


# ---------------------------------------------------------------------------
# 2. Menu & Dialog Navigation Fixes
# ---------------------------------------------------------------------------


class TestMenuAndDialogNavigation:
    def test_confirmation_dialog_respects_focused_cancel_on_enter(self, headless_env):
        screen, _ = headless_env
        dialog = ConfirmationDialog(screen, "Resign", "Sure?")

        # Unfocused Enter must not confirm
        assert dialog.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN)) is None
        assert dialog.running is True

        # Tab focuses index 0 (Cancel); pressing Enter must return False, not True
        dialog.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB))
        assert dialog.selected_index == 0
        assert dialog.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN)) is False
        assert dialog.running is False

        # Tab twice focuses index 1 (Confirm); pressing Enter returns True
        dialog2 = ConfirmationDialog(screen, "Resign", "Sure?")
        dialog2.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB))
        dialog2.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB))
        assert dialog2.selected_index == 1
        assert dialog2.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN)) is True

    def test_new_map_dialog_cancel_tab_focus_and_pre_draw_rects(self, headless_env):
        screen, _ = headless_env
        dialog = NewMapDialog(screen)
        dialog._populate_option_rects()
        pre_draw = list(dialog.option_rects)
        dialog.draw()
        assert pre_draw == dialog.option_rects

        # Clicking Cancel closes the dialog
        cancel_rect = dialog.option_rects[1]
        result = dialog.handle_input(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=cancel_rect.center))
        assert result is None
        assert dialog.running is False

        # Tab cycles width -> height -> players -> buttons; Down + Enter activates Cancel
        dialog2 = NewMapDialog(screen)
        for _ in range(3):
            dialog2.handle_input(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB, mod=0))
        assert dialog2.active_field == "buttons"
        dialog2.handle_input(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN, mod=0))
        assert dialog2.selected_index == 1
        dialog2.handle_input(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0))
        assert dialog2.running is False

        # Clicking + stepper increments width
        dialog3 = NewMapDialog(screen)
        dialog3.draw()
        start_w = dialog3.width_value
        plus_width_rect = next(r for f, d, r in dialog3.stepper_rects if f == "width" and d == 1)
        dialog3.handle_input(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=plus_width_rect.center))
        assert dialog3.width_value == start_w + 1

    def test_quit_preserved_in_menu_run_and_new_game_wizard(self, headless_env, monkeypatch):
        screen, _ = headless_env
        menu = Menu(screen, "Test")
        menu.add_option("OK", lambda: "ok")
        pygame.event.clear()
        pygame.event.post(pygame.event.Event(pygame.QUIT))
        assert menu.run() is None
        assert pygame.event.peek(pygame.QUIT)
        pygame.event.clear()

        # Window close on Step 3 of MainMenu._new_game() must not reopen Step 2
        main = MainMenu()
        step2_calls = [0]

        class _FakeMode:
            def __init__(self, _s):
                pass

            def run(self):
                return "1v1"

        class _FakeMap:
            def __init__(self, _s, **_kw):
                pass

            def run(self):
                step2_calls[0] += 1
                return "random"

        class _FakeConfigQuit:
            def __init__(self, _s, **_kw):
                pass

            def run(self):
                pygame.event.post(pygame.event.Event(pygame.QUIT))
                return None

        import reinforcetactics.ui.menus.main_menu as main_menu_mod

        monkeypatch.setattr(main_menu_mod, "GameModeMenu", _FakeMode)
        monkeypatch.setattr(main_menu_mod, "MapSelectionMenu", _FakeMap)
        monkeypatch.setattr(main_menu_mod, "PlayerConfigMenu", _FakeConfigQuit)

        assert main._new_game() is None
        assert step2_calls[0] == 1  # exited immediately without looping back to MapSelectionMenu
        assert pygame.event.peek(pygame.QUIT)

    def test_game_over_menu_draw_team_inline_save_replay_and_esc(self, headless_env, tmp_path, monkeypatch):
        screen, _ = headless_env

        class _DrawState:
            turn_number = 9
            teams = {1: 1, 2: 2}

            def save_replay_to_file(self):
                return str(tmp_path / "saved.json")

        draw_menu = GameOverMenu(winner=None, game_state=_DrawState(), screen=screen)
        assert "None" not in draw_menu.winner_text
        assert draw_menu.winner_color == theme.RESULT_DRAW
        draw_menu.draw()

        # Save Replay keeps menu open and displays status message
        res = draw_menu._save_replay()
        stop, _ = draw_menu._on_result(res)
        assert stop is False
        assert draw_menu.status_message and "saved.json" in draw_menu.status_message

        # Esc exits to main_menu rather than quit
        esc_events = iter([[pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)]])
        monkeypatch.setattr(pygame.event, "get", lambda: next(esc_events, []))
        assert draw_menu.run() == "main_menu"

        # 2v2 Team win banner names the team
        class _TeamState:
            turn_number = 4
            teams = {1: 1, 2: 2, 3: 1, 4: 2}

        team_menu = GameOverMenu(winner=1, game_state=_TeamState(), screen=screen)
        assert "Team 1" in team_menu.winner_text
        assert "P1" in team_menu.winner_text and "P3" in team_menu.winner_text
        team_menu.draw()

    def test_play_mode_launches_new_game_wizard_directly_on_new_game_result(self, headless_env, monkeypatch):
        import reinforcetactics.ui.menus as menus_package

        events_seen = []

        class _StubMainMenu:
            call_num = 0

            def run(self):
                _StubMainMenu.call_num += 1
                events_seen.append(("run", _StubMainMenu.call_num))
                if _StubMainMenu.call_num == 1:
                    return {"type": "new_game", "map": "random", "mode": "1v1", "players": [{}, {}]}
                return {"type": "exit"}

            def _new_game(self):
                events_seen.append(("direct_new_game",))
                return {"type": "new_game", "map": "random", "mode": "1v1", "players": [{}, {}]}

        results = iter(["new_game", "quit"])
        monkeypatch.setattr(menus_package, "MainMenu", _StubMainMenu)
        monkeypatch.setattr(game_loop, "start_new_game", lambda **_kw: next(results))

        commands.play_mode(None)
        assert ("direct_new_game",) in events_seen

    def test_pause_menu_cancel_quit_stays_paused_and_resuming_refreshes_ui(self, headless_env, monkeypatch):
        screen, _ = headless_env
        game = GameState(_open_map(8, num_players=2), num_players=2)
        pause = PauseMenu(screen, game)
        monkeypatch.setattr(pause, "_handle_quit_option", lambda: "cancel")

        stop, val = pause._on_quit_event()
        assert stop is False and val is None
        assert pause.running is True

        # Resuming from PauseMenu refreshes renderer UI (sprites + HUD labels)
        renderer = Mock(screen=screen)
        session = GameSession(game, renderer, bots={}, num_players=2)
        monkeypatch.setattr(game_loop, "PauseMenu", lambda _s, _g: Mock(run=lambda: "resume"))
        assert session._handle_pause() is None
        renderer.refresh_ui.assert_called_once()


# ---------------------------------------------------------------------------
# 3. Bot Turn Flow, Video Export, LLM Env Vars, and CJK Fonts
# ---------------------------------------------------------------------------


class TestBotFlowVideoLlmAndFonts:
    def test_end_turn_debounce_before_bot_turn_hook_and_stale_event_drain(self, headless_env):
        game = GameState(_open_map(8, num_players=2), num_players=2)
        renderer = Renderer(game, pixel_art=False)
        order = []

        def bot_turn():
            order.append("bot")
            # Simulate stray click + ESC arriving while bot thinks
            pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(5, 5)))
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
            game.end_turn()

        bot = Mock(take_turn=Mock(side_effect=bot_turn))
        handler = InputHandler(game, renderer, bots={2: bot}, num_players=2, before_bot_turn=lambda: order.append("render"))

        # First End Turn click renders before bot turn, runs bot, drains stray click, preserves ESC
        btn = renderer.end_turn_button.center
        handler.handle_mouse_click(btn)
        assert order == ["render", "bot"]
        assert game.turn_number == 1 and game.current_player == 1
        remaining = pygame.event.get()
        assert all(e.type != pygame.MOUSEBUTTONDOWN for e in remaining)
        assert any(e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE for e in remaining)

        # Immediate second End Turn click within debounce window is ignored
        handler.handle_mouse_click(btn)
        assert game.turn_number == 1 and game.current_player == 1

    def test_video_and_headless_renderer_do_not_leak_sdl_videodriver(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(settings_module, "_settings_instance", settings_module.Settings(str(tmp_path / "settings.json")))
        monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
        pygame.init()
        pygame.display.set_mode((200, 200))
        try:
            # Remove SDL_VIDEODRIVER while a display already exists (simulating live GUI)
            monkeypatch.delenv("SDL_VIDEODRIVER", raising=False)
            assert "SDL_VIDEODRIVER" not in os.environ

            video_module._ensure_headless_pygame()
            assert "SDL_VIDEODRIVER" not in os.environ

            game = GameState(_open_map(6, num_players=2), num_players=2)
            Renderer(game, headless=True, pixel_art=False)
            assert "SDL_VIDEODRIVER" not in os.environ
        finally:
            pygame.quit()

    def test_player_config_detects_llm_keys_from_environment(self, headless_env, monkeypatch):
        screen, _ = headless_env
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-test")
        monkeypatch.setenv("GOOGLE_API_KEY", "goog-test")

        menu = PlayerConfigMenu(screen, game_mode="1v1", selected_map="random")
        assert menu.available_llm_bots == {"OpenAIBot": True, "ClaudeBot": True, "GeminiBot": True}

    def test_cjk_font_ordering_helpers_and_locale_refresh(self, headless_env):
        candidates = fonts_module.CJK_FONT_CANDIDATES
        first_latin_idx = min(candidates.index(name) for name in ("DejaVu Sans", "Helvetica Neue", "Helvetica", "FreeSans"))
        for cjk_font in (
            "Noto Sans CJK",
            "Noto Sans CJK KR",
            "Noto Sans CJK SC",
            "Apple SD Gothic Neo",
            "PingFang SC",
            "Malgun Gothic",
            "Microsoft YaHei",
            "Arial Unicode MS",
        ):
            assert candidates.index(cjk_font) < first_latin_idx, cjk_font

        assert fonts_module.contains_cjk("한국어") is True
        assert fonts_module.contains_cjk("中文") is True
        assert fonts_module.contains_cjk("English") is False
        assert fonts_module.contains_cjk("Français") is False

        screen, _ = headless_env
        menu = LanguageMenu(screen)
        menu.draw()  # Renders mixed Latin + Korean + Chinese labels cleanly
        menu._set_language("ko")
        assert menu.title == "언어 선택"
        menu.draw()


# ---------------------------------------------------------------------------
# 4. Map Editor Fixes
# ---------------------------------------------------------------------------


class TestMapEditorFixes:
    def test_validates_team_tagged_2v2_hqs_and_rejects_neutral_or_extra_hqs(self, headless_env, tmp_path):
        screen, _ = headless_env
        grid = pd.DataFrame(np.full((MIN_MAP_SIZE, MIN_MAP_SIZE), "p", dtype=object))
        grid.iloc[1, 1] = "h_1_1"
        grid.iloc[1, MIN_MAP_SIZE - 2] = "h_2_2"
        grid.iloc[MIN_MAP_SIZE - 2, 1] = "h_3_1"
        grid.iloc[MIN_MAP_SIZE - 2, MIN_MAP_SIZE - 2] = "h_4_2"

        editor = MapEditor(screen, grid, str(tmp_path / "team2v2.csv"), num_players=4)
        assert editor._validate_map() == []
        assert editor._save_map() is True
        assert editor.status_message and "team2v2.csv" in editor.status_message
        assert editor.status_color == theme.STATUS_VALID

        # Bare neutral HQ 'h' must be rejected
        grid.iloc[5, 5] = "h"
        errors = editor._validate_map()
        assert any("Neutral" in e for e in errors)
        assert editor._save_map() is False
        assert editor.status_color == theme.STATUS_INVALID

        # Out-of-range player HQ on a 2-player map must be rejected
        grid2 = pd.DataFrame(np.full((MIN_MAP_SIZE, MIN_MAP_SIZE), "p", dtype=object))
        grid2.iloc[1, 1] = "h_1"
        grid2.iloc[MIN_MAP_SIZE - 2, MIN_MAP_SIZE - 2] = "h_2"
        grid2.iloc[1, MIN_MAP_SIZE - 2] = "h_3"
        editor2 = MapEditor(screen, grid2, None, num_players=2)
        assert any("Player 3" in e for e in editor2._validate_map())

    def test_unsaved_exit_confirmation_blocks_on_cancel_or_failed_save(self, headless_env, monkeypatch):
        screen, _ = headless_env
        # Invalid map (missing P2 HQ) with unsaved edits
        grid = pd.DataFrame(np.full((MIN_MAP_SIZE, MIN_MAP_SIZE), "p", dtype=object))
        grid.iloc[1, 1] = "h_1"
        editor = MapEditor(screen, grid, None, num_players=2)
        editor.modified = True

        import reinforcetactics.ui.menus.in_game.quit_confirm_dialog as qcd_mod

        # Cancel keeps editor open
        monkeypatch.setattr(qcd_mod, "QuitConfirmDialog", lambda _s: Mock(run=lambda: "cancel"))
        editor._handle_keydown(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, mod=0))
        assert editor.running is True

        # Save & Quit on invalid map fails validation and keeps editor open with error banner
        monkeypatch.setattr(qcd_mod, "QuitConfirmDialog", lambda _s: Mock(run=lambda: "save_quit"))
        editor._handle_keydown(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, mod=0))
        assert editor.running is True
        assert editor.status_message and editor.status_color == theme.STATUS_INVALID

        # Quit discards and exits
        monkeypatch.setattr(qcd_mod, "QuitConfirmDialog", lambda _s: Mock(run=lambda: "quit"))
        editor._handle_keydown(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, mod=0))
        assert editor.running is False

    def test_horizontal_panning_ctrl_mod_save_and_canvas_clipping(self, headless_env, tmp_path):
        screen, _ = headless_env
        large = pd.DataFrame(np.full((60, 60), "p", dtype=object))
        large.iloc[1, 1] = "h_1"
        large.iloc[58, 58] = "h_2"
        editor = MapEditor(screen, large, str(tmp_path / "large.csv"), num_players=2)

        # Horizontal panning via Right arrow, D key, MOUSEWHEEL, and middle-mouse drag
        assert editor.canvas.offset_x == 0
        editor._handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT, mod=0))
        assert editor.canvas.offset_x == 32
        editor._handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_d, mod=0))
        assert editor.canvas.offset_x == 64
        editor._handle_event(pygame.event.Event(pygame.MOUSEWHEEL, x=1, y=0))
        assert editor.canvas.offset_x == 96

        # Middle-mouse drag pans horizontally and vertically
        c_pos = (editor.canvas.x + 50, editor.canvas.y + 50)
        editor._handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=2, pos=c_pos))
        editor._handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=(c_pos[0] - 20, c_pos[1] - 15), buttons=(0, 1, 0)))
        editor._handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=2, pos=(c_pos[0] - 20, c_pos[1] - 15)))
        assert editor.canvas.offset_x == 116
        assert editor.canvas.offset_y == 15

        # Zooming out clamps offsets to the new max bounds
        editor.canvas.tile_size = 64
        editor.canvas._update_visible_area()
        editor.canvas.offset_x = 99999
        editor.canvas.zoom_out()
        max_x = max(0, 60 * editor.canvas.tile_size - editor.canvas.width)
        assert editor.canvas.offset_x == max_x

        # Ctrl+S (via event.mod) saves without relying on sticky LCTRL state
        editor.modified = True
        editor._handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_s, mod=pygame.KMOD_CTRL))
        assert editor.modified is False
        assert (tmp_path / "large.csv").exists()

        # Canvas clipping leaves outside pixels untouched and restores clip rect
        sentinel = (12, 34, 56)
        screen.fill(sentinel)
        canvas = EditorCanvas(20, 100, 100, 100, large)
        canvas.tile_size = 48
        canvas._update_visible_area()
        canvas.draw(screen)
        assert screen.get_clip() == screen.get_rect()
        assert screen.get_at((150, 150))[:3] == sentinel

    def test_map_editor_menu_lists_all_modes_without_random_and_loads_raw(self, headless_env, monkeypatch):
        screen, tmp_path = headless_env
        repo_maps = Path(__file__).resolve().parents[1] / "maps"

        picker = MapSelectionMenu(screen, maps_dir=str(repo_maps), game_mode=None, for_editor=True)
        assert "random" not in picker.available_maps
        assert any("1v1v1" in p for p in picker.available_maps)
        assert any("1v1" in p and "1v1v1" not in p for p in picker.available_maps)
        assert any("2v2" in p for p in picker.available_maps)

        # Verify MapEditorMenu._edit_map loads raw CSV (for_ui=False) without injecting borders
        csv_path = tmp_path / "raw_map.csv"
        raw_df = pd.DataFrame(np.full((MIN_MAP_SIZE, MIN_MAP_SIZE), "p", dtype=object))
        raw_df.iloc[0, 0] = "h_1"
        raw_df.iloc[MIN_MAP_SIZE - 1, MIN_MAP_SIZE - 1] = "h_2"
        raw_df.to_csv(csv_path, header=False, index=False)

        captured_shape = {}

        class _FakePicker:
            def __init__(self, _s, **_kw):
                pass

            def run(self):
                return str(csv_path)

        class _FakeEditor:
            def __init__(self, _s, map_data, _filename, num_players):
                captured_shape["shape"] = map_data.shape
                captured_shape["num_players"] = num_players

            def run(self):
                return None

        import reinforcetactics.ui.menus.map_editor.map_editor_menu as mem_mod

        monkeypatch.setattr(mem_mod, "MapSelectionMenu", _FakePicker)
        monkeypatch.setattr(mem_mod, "MapEditor", _FakeEditor)

        menu = MapEditorMenu(screen)
        menu._edit_map()
        assert captured_shape["shape"] == (MIN_MAP_SIZE, MIN_MAP_SIZE)
        assert captured_shape["num_players"] == 2
