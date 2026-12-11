"""In-game pause menu with sub-menu navigation."""

from typing import Any

import pygame

from reinforcetactics.ui import theme
from reinforcetactics.ui.menus.base import Menu, drain_events
from reinforcetactics.utils.language import get_language


class PauseMenu(Menu):
    """
    In-game pause menu that provides access to Resume, Save, Settings,
    Main Menu, and Quit options.

    Sub-menus (Save, Settings) are opened inline and return to the pause
    menu when closed. Main Menu and Quit show confirmation dialogs.
    """

    def __init__(self, screen: pygame.Surface, game: Any) -> None:
        """
        Initialize pause menu.

        Args:
            screen: Pygame surface to draw on (the game screen).
            game: The GameState instance (needed for saving).
        """
        self._backdrop: pygame.Surface | None = screen.copy() if screen is not None else None
        self._dim_overlay: pygame.Surface | None = None
        super().__init__(screen, get_language().get("pause.title", "Paused"))
        self.game = game
        self._setup_options()

    def _draw_background(self) -> None:
        """Draw dimmed live-board backdrop and a framed modal panel behind pause options."""
        screen_w, screen_h = self.screen.get_size()
        if self._backdrop is not None:
            if self._backdrop.get_size() == (screen_w, screen_h):
                self.screen.blit(self._backdrop, (0, 0))
            else:
                self.screen.blit(pygame.transform.smoothscale(self._backdrop, (screen_w, screen_h)), (0, 0))
            if self._dim_overlay is None or self._dim_overlay.get_size() != (screen_w, screen_h):
                self._dim_overlay = pygame.Surface((screen_w, screen_h), pygame.SRCALPHA)
                self._dim_overlay.fill(theme.DIALOG_OVERLAY_COLOR)
            self.screen.blit(self._dim_overlay, (0, 0))
        else:
            self.screen.fill(self.bg_color)

        # Framed modal panel centered behind title and options
        layout = self._layout_visible_options()
        option_rects = [rect for _, _, rect in layout]
        content_w = max((r.width for r in option_rects), default=220)
        title_w = self.title_font.size(self.title)[0] if self.title else 0
        panel_w = min(screen_w - 20, max(content_w, title_w) + 56)
        top_y = max(8, theme.TITLE_MARGIN_Y - 14)
        bottom_y = (
            min(screen_h - 32, max(r.bottom for r in option_rects) + 22) if option_rects else min(screen_h - 32, top_y + 220)
        )
        panel_rect = pygame.Rect((screen_w - panel_w) // 2, top_y, panel_w, max(120, bottom_y - top_y))
        pygame.draw.rect(self.screen, theme.PANEL_BG, panel_rect, border_radius=theme.BORDER_RADIUS_DIALOG)
        pygame.draw.rect(
            self.screen,
            theme.BORDER,
            panel_rect,
            width=theme.BORDER_WIDTH_HOVER,
            border_radius=theme.BORDER_RADIUS_DIALOG,
        )

    def _setup_options(self) -> None:
        lang = get_language()
        self.add_option(lang.get("pause.resume", "Resume"), lambda: "resume")
        self.add_option(lang.get("pause.save", "Save Game"), lambda: "save")
        self.add_option(lang.get("pause.settings", "Settings"), lambda: "settings")
        self.add_option(lang.get("pause.main_menu", "Main Menu"), lambda: "main_menu")
        self.add_option(lang.get("pause.quit", "Quit"), lambda: "quit")

    def _on_quit_event(self) -> tuple[bool, str | None]:
        """Window close button -> ask Save & Quit / Quit / Cancel; stay paused on Cancel."""
        quit_result = self._handle_quit_option()
        if quit_result in ("save_quit", "quit"):
            return True, quit_result
        self.running = True
        return False, None

    def _on_result(self, result: str) -> tuple[bool, str | None]:
        """Resolve a pause-menu option, opening sub-menus/dialogs inline."""
        if result == "resume":
            return True, "resume"

        if result == "save":
            self._handle_save_option()
            return False, None

        if result == "settings":
            self._handle_settings_option()
            return False, None

        if result == "main_menu":
            if self._handle_main_menu_option():
                return True, "main_menu"
            # Cancelled -> the dialog's ESC must not also close the pause menu.
            self.running = True
            return False, None

        if result == "quit":
            quit_result = self._handle_quit_option()
            if quit_result in ("save_quit", "quit"):
                return True, quit_result
            self.running = True
            return False, None

        return False, None

    def run(self) -> str:
        """
        Run the pause menu loop with sub-menu handling.

        Returns:
            'resume'    - Player wants to continue playing
            'main_menu' - Player wants to return to the main menu
            'save_quit' - Player wants to save and then quit the application
            'quit'      - Player wants to quit without saving
        """
        result = super().run()
        # Loop exited via ESC (base class sets self.running = False)
        return result if result else "resume"

    def _handle_save_option(self) -> None:
        """Open the SaveGameMenu as a sub-menu."""
        from reinforcetactics.ui.menus.save_load.save_game_menu import SaveGameMenu

        save_menu = SaveGameMenu(self.game, self.screen)
        save_result = save_menu.run()
        drain_events()

        if save_result:
            print(f"Game saved to {save_result}")

    def _handle_settings_option(self) -> None:
        """Open the SettingsMenu as a sub-menu and refresh localized labels and fonts."""
        from reinforcetactics.ui.menus.settings.settings_menu import SettingsMenu

        settings_menu = SettingsMenu(self.screen)
        settings_menu.run()
        drain_events()
        self.refresh_locale()
        self.title = get_language().get("pause.title", "Paused")
        self.clear_options()
        self._setup_options()

    def _handle_main_menu_option(self) -> bool:
        """
        Show a confirmation dialog before returning to the main menu.

        Returns:
            True if the user confirmed, False if cancelled.
        """
        from reinforcetactics.ui.menus.in_game.confirmation_dialog import ConfirmationDialog

        lang = get_language()
        dialog = ConfirmationDialog(
            self.screen,
            lang.get("pause.main_menu_confirm_title", "Return to Main Menu"),
            lang.get("pause.main_menu_confirm_msg", "Unsaved progress will be lost. Continue?"),
            confirm_text=lang.get("common.confirm", "Confirm"),
            cancel_text=lang.get("common.cancel", "Cancel"),
        )
        confirmed = dialog.run()
        drain_events()
        return confirmed

    def _handle_quit_option(self) -> str:
        """
        Show the quit confirmation dialog (Save & Quit / Quit / Cancel).

        Returns:
            'save_quit', 'quit', or 'cancel'
        """
        from reinforcetactics.ui.menus.in_game.quit_confirm_dialog import QuitConfirmDialog

        dialog = QuitConfirmDialog(self.screen)
        quit_result = dialog.run()
        drain_events()
        return quit_result
