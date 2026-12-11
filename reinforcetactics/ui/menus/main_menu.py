"""Main menu for the game."""

from pathlib import Path
from typing import Any

import pygame

from reinforcetactics.ui import theme
from reinforcetactics.ui.menus.base import Menu, drain_events
from reinforcetactics.ui.menus.credits_menu import CreditsMenu
from reinforcetactics.ui.menus.game_setup.game_mode_menu import GameModeMenu
from reinforcetactics.ui.menus.game_setup.map_selection_menu import MapSelectionMenu
from reinforcetactics.ui.menus.game_setup.player_config_menu import PlayerConfigMenu
from reinforcetactics.ui.menus.in_game.confirmation_dialog import ConfirmationDialog
from reinforcetactics.ui.menus.map_editor.map_editor_menu import MapEditorMenu
from reinforcetactics.ui.menus.save_load.load_game_menu import LoadGameMenu
from reinforcetactics.ui.menus.save_load.replay_selection_menu import ReplaySelectionMenu
from reinforcetactics.ui.menus.settings.settings_menu import SettingsMenu
from reinforcetactics.utils.language import get_language


def _load_logo_emblem(size: int = 44) -> pygame.Surface | None:
    """Attempt to load ``images/reinforce_tactics_logo.svg`` scaled to ``size``; None if unsupported."""
    here = Path(__file__).resolve()
    candidates = [Path.cwd() / "images" / "reinforce_tactics_logo.svg"]
    candidates.extend(parent / "images" / "reinforce_tactics_logo.svg" for parent in here.parents)
    for path in candidates:
        if path.is_file():
            try:
                surf = pygame.image.load(str(path))
                return pygame.transform.smoothscale(surf, (size, size))
            except (pygame.error, OSError, ValueError):
                return None
    return None


class MainMenu(Menu):
    """Main menu for the game. Handles navigation to sub-menus internally."""

    def __init__(self) -> None:
        """Initialize main menu with self-managed screen."""
        super().__init__(None, self._get_title())
        # ESC quits from here rather than going "back", so say so.
        self.footer_hint = get_language().get("main_menu.menu_hint", "Arrows: Move   Enter: Select   Esc: Quit")
        self._logo_emblem: pygame.Surface | None = _load_logo_emblem(44)
        self._setup_options()

    def _draw_background(self) -> None:
        """Draw background, logo crest beside the title, and a framed panel behind the menu buttons."""
        super()._draw_background()
        screen_w = self.screen.get_width()

        if self.title:
            title_w = self.title_font.size(self.title)[0]
            emblem_size = 44
            title_cy = theme.TITLE_MARGIN_Y + self.title_font.get_height() // 2
            emblem_x = max(theme.SCREEN_MARGIN_X, (screen_w - title_w) // 2 - emblem_size - 14)
            emblem_rect = pygame.Rect(emblem_x, title_cy - emblem_size // 2, emblem_size, emblem_size)
            if emblem_rect.right < (screen_w - title_w) // 2 - 4:
                if self._logo_emblem is not None:
                    self.screen.blit(self._logo_emblem, emblem_rect.topleft)
                else:
                    # Crisp geometric tactical crest fallback when SVG loader is unavailable
                    cx, cy = emblem_rect.center
                    shield = [
                        (cx, emblem_rect.top + 3),
                        (emblem_rect.right - 5, emblem_rect.top + 10),
                        (emblem_rect.right - 7, cy + 8),
                        (cx, emblem_rect.bottom - 3),
                        (emblem_rect.left + 7, cy + 8),
                        (emblem_rect.left + 5, emblem_rect.top + 10),
                    ]
                    pygame.draw.polygon(self.screen, theme.PANEL_BG, shield)
                    pygame.draw.polygon(self.screen, theme.TITLE, shield, width=2)
                    pygame.draw.line(self.screen, theme.SELECTED, (cx, emblem_rect.top + 10), (cx, emblem_rect.bottom - 10), 2)
                    pygame.draw.line(self.screen, theme.SELECTED, (cx - 8, cy), (cx + 8, cy), 2)

        option_rects = [rect for _, _, rect in self._layout_visible_options()]
        if option_rects:
            min_x = min(r.left for r in option_rects)
            max_x = max(r.right for r in option_rects)
            min_y = min(r.top for r in option_rects)
            max_y = max(r.bottom for r in option_rects)
            card = pygame.Rect(min_x - 18, min_y - 14, (max_x - min_x) + 36, (max_y - min_y) + 28)
            pygame.draw.rect(self.screen, theme.PANEL_BG, card, border_radius=theme.BORDER_RADIUS_DIALOG)
            pygame.draw.rect(self.screen, theme.PANEL_BORDER, card, width=1, border_radius=theme.BORDER_RADIUS_DIALOG)

    def _get_title(self) -> str:
        return get_language().get("main_menu.title", "Reinforce Tactics")

    def _setup_options(self) -> None:
        lang = get_language()
        self.add_option(lang.get("main_menu.new_game", "New Game"), self._new_game)
        self.add_option(lang.get("main_menu.load_game", "Load Game"), self._load_game)
        self.add_option(lang.get("main_menu.watch_replay", "Watch Replay"), self._watch_replay)
        self.add_option(lang.get("map_editor.title", "Map Editor"), self._map_editor)
        self.add_option(lang.get("main_menu.credits", "Credits"), self._credits)
        self.add_option(lang.get("main_menu.settings", "Settings"), self._settings)
        self.add_option(lang.get("main_menu.quit", "Quit"), self._quit)

    def _refresh_options(self) -> None:
        """Rebuild options, fonts, and hints with current language strings."""
        self.refresh_locale()
        self.footer_hint = get_language().get("main_menu.menu_hint", "Arrows: Move   Enter: Select   Esc: Quit")
        self.clear_options()
        self.title = self._get_title()
        self._setup_options()

    def _new_game(self) -> dict[str, Any] | None:
        """Handle new game - show game mode selection, map selection, and player configuration.

        Supports back-navigation: cancelling a step returns to the previous step
        instead of exiting all the way to the main menu. A queued QUIT exits
        immediately so closing the window on a nested step closes the app.
        """
        step = 1
        selected_mode = None
        selected_map = None

        while step > 0:
            if pygame.event.peek(pygame.QUIT):
                return None

            if step == 1:
                # Select game mode
                mode_menu = GameModeMenu(self.screen)
                selected_mode = mode_menu.run()
                drain_events()
                if not selected_mode or pygame.event.peek(pygame.QUIT):
                    return None  # Back to main menu or window closed
                step = 2

            elif step == 2:
                # Select map from chosen mode
                map_menu = MapSelectionMenu(self.screen, game_mode=selected_mode)
                selected_map = map_menu.run()
                drain_events()
                if pygame.event.peek(pygame.QUIT):
                    return None
                if not selected_map:
                    step = 1  # Back to mode selection
                else:
                    step = 3

            elif step == 3:
                # Configure players
                assert selected_mode is not None and selected_map is not None
                player_config_menu = PlayerConfigMenu(self.screen, game_mode=selected_mode, selected_map=selected_map)
                player_config_result = player_config_menu.run()
                drain_events()
                if pygame.event.peek(pygame.QUIT):
                    return None
                if player_config_result:
                    return {
                        "type": "new_game",
                        "map": selected_map,
                        "mode": selected_mode,
                        "num_players": player_config_result.get("num_players", len(player_config_result["players"])),
                        "players": player_config_result["players"],
                        "fog_of_war": player_config_result.get("fog_of_war", False),
                        "max_turns": player_config_result.get("max_turns"),
                    }
                step = 2  # Back to map selection

        return None

    def _load_game(self) -> dict[str, Any] | None:
        """Handle load game - show load menu and return result."""
        load_menu = LoadGameMenu(self.screen)
        save_data = load_menu.run()
        drain_events()

        if save_data:
            # LoadGameMenu returns the parsed save, not its path. It is
            # handed straight to load_saved_game so the player isn't asked to
            # pick the same save again from a second LoadGameMenu.
            return {"type": "load_game", "save_data": save_data}
        return None  # Cancelled

    def _watch_replay(self) -> dict[str, Any] | None:
        """Handle watch replay - show replay menu and return result."""
        replay_menu = ReplaySelectionMenu(self.screen)
        replay_path = replay_menu.run()
        drain_events()

        if replay_path:
            return {"type": "watch_replay", "replay_path": replay_path}
        return None  # Cancelled

    def _map_editor(self) -> None:
        """Handle map editor - show map editor menu."""
        map_editor_menu = MapEditorMenu(self.screen)
        map_editor_menu.run()
        drain_events()
        # Return to main menu after map editor

    def _settings(self) -> None:
        """Handle settings - show settings menu."""
        settings_menu = SettingsMenu(self.screen)
        settings_menu.run()
        drain_events()
        # Refresh options in case language was changed in settings
        self._refresh_options()
        self._populate_option_rects()

    def _credits(self) -> None:
        """Handle credits - show credits menu."""
        credits_menu = CreditsMenu(self.screen)
        credits_menu.run()
        drain_events()
        # Return to main menu after credits

    def _quit(self) -> dict[str, Any] | None:
        """Handle quit, confirming first so a stray click can't end the app.

        Returns None when the player backs out, which the menu loop reads as
        "no result" and stays on the menu.
        """
        if self._confirm_quit():
            return {"type": "exit"}
        return None

    def _confirm_quit(self) -> bool:
        """Ask the player to confirm closing the game."""
        lang = get_language()
        dialog = ConfirmationDialog(
            self.screen,
            lang.get("main_menu.quit_confirm_title", "Quit Reinforce Tactics"),
            lang.get("main_menu.quit_confirm_msg", "Close the game?"),
            confirm_text=lang.get("main_menu.quit", "Quit"),
            cancel_text=lang.get("common.cancel", "Cancel"),
        )
        confirmed = dialog.run()
        drain_events()
        return confirmed

    def handle_input(self, event: pygame.event.Event) -> Any | None:
        """Route ESC through the same confirmation as the Quit option.

        The base class treats ESC as "leave this screen", but the main menu
        is the last screen — leaving it closes the game, which is too
        destructive to happen on a single keypress.
        """
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            return self._quit()
        return super().handle_input(event)

    def _on_quit_event(self) -> tuple[bool, dict[str, Any]]:
        """A window-close on the main menu exits the application."""
        return True, {"type": "exit"}

    def _on_result(self, result: Any) -> tuple[bool, dict[str, Any] | None]:
        """Only a dict (a navigation command) ends the main menu."""
        if isinstance(result, dict):
            return True, result
        # A cancelled sub-flow or a declined quit: stay on the menu.
        return False, None

    def run(self) -> dict[str, Any] | None:
        """
        Run the main menu loop with internal navigation.

        Returns:
            Dict with 'type' key indicating action, or None if cancelled
        """
        result = super().run()
        return result if isinstance(result, dict) else {"type": "exit"}
