"""Menu for saving the game."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import pygame

from reinforcetactics.ui.menus.base import Menu
from reinforcetactics.ui.menus.text_prompt import TextPromptView
from reinforcetactics.ui.widgets import TextInput
from reinforcetactics.utils.language import get_language

logger = logging.getLogger(__name__)


def sanitize_save_name(raw_name: str) -> str | None:
    """Validate and normalize a save filename stem.

    Rejects empty strings, path separators (``/``, ``\\``), parent-directory
    traversal (``..``), and null bytes so user input cannot write outside
    ``saves/``. Strips a trailing ``.json`` extension if entered.
    """
    name = raw_name.strip()
    if name.lower().endswith(".json"):
        name = name[:-5].strip()
    if not name or name in (".", "..") or "/" in name or "\\" in name or ".." in name or "\x00" in name:
        return None
    return name


class SaveGameMenu(Menu):
    """Menu for saving the game."""

    def __init__(self, game: Any, screen: pygame.Surface | None = None) -> None:
        """
        Initialize save game menu.

        Args:
            game: Game state object to save
            screen: Optional pygame surface. If None, creates its own.
        """
        super().__init__(screen, get_language().get("save_game.title", "Save Game"))
        self.game = game
        self.name_input = TextInput(text=f"save_{datetime.now().strftime('%Y%m%d_%H%M%S')}", max_length=50)
        self.prompt = TextPromptView(self.name_input, max_input_width=500)

    @property
    def input_text(self) -> str:
        """Current save-name text (kept for backward compatibility)."""
        return self.name_input.text

    def _prepare_run(self) -> None:
        """Render once so Save/Cancel button rects exist before event handling."""
        self.draw()

    def handle_input(self, event: pygame.event.Event) -> str | None:
        """Handle keyboard and mouse input for filename entry."""
        action = self.prompt.handle_event(event)
        if action == "confirm":
            return self._save_game()
        if action == "cancel":
            self.running = False
        return None

    def _save_game(self) -> str | None:
        """Save the game with current filename (after sanitizing and overwrite confirmation)."""
        lang = get_language()
        safe_name = sanitize_save_name(self.input_text)
        if safe_name is None:
            self.prompt.error_message = lang.get("save_game.invalid_name", "Invalid save name")
            return None

        saves_dir = Path("saves")
        saves_dir.mkdir(exist_ok=True)
        target = saves_dir / f"{safe_name}.json"
        if target.exists():
            from reinforcetactics.ui.menus.base import drain_events
            from reinforcetactics.ui.menus.in_game.confirmation_dialog import ConfirmationDialog

            dialog = ConfirmationDialog(
                self.screen,
                lang.get("save_game.overwrite_title", "Overwrite Save"),
                lang.get("save_game.overwrite_msg", "Overwrite existing save '{name}'?").format(name=target.name),
                confirm_text=lang.get("common.save", "Save"),
                cancel_text=lang.get("common.cancel", "Cancel"),
            )
            confirmed = dialog.run()
            drain_events()
            if not confirmed:
                return None

        try:
            return self.game.save_to_file(str(target))
        except OSError as e:
            logger.error("Could not save the game to %s: %s", target, e)
            self.prompt.error_message = lang.get("error", "Error")
            return None

    def run(self) -> str | None:
        """
        Run save game menu.

        Returns:
            Path to saved file, or None if cancelled
        """
        return super().run()

    def draw(self) -> None:
        lang = get_language()
        self.prompt.draw(
            self.screen,
            title=self.title,
            title_font=self.title_font,
            instructions=(
                lang.get("save_game.enter_name", "Enter save name:"),
                lang.get("save_game.instructions", "Press ENTER to save, ESC to cancel"),
            ),
            confirm_label=lang.get("common.save", "Save"),
            cancel_label=lang.get("common.cancel", "Cancel"),
            bg_color=self.bg_color,
            title_color=self.title_color,
        )
        pygame.display.flip()
