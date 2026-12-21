"""Game over screen."""

import logging
from pathlib import Path
from typing import Any

import pygame

from reinforcetactics.ui import theme
from reinforcetactics.ui.assets import PLAYER_COLORS
from reinforcetactics.ui.menus.base import Menu
from reinforcetactics.ui.widgets.text import ellipsize
from reinforcetactics.utils.fonts import get_font
from reinforcetactics.utils.language import get_language

logger = logging.getLogger(__name__)


class GameOverMenu(Menu):
    """Game over screen."""

    def __init__(
        self,
        winner: int | None,
        game_state: Any,
        screen: pygame.Surface | None = None,
        auto_saved_replay_path: str | None = None,
    ) -> None:
        """
        Initialize game over menu.

        Args:
            winner: Winning player number, or None for a draw
            game_state: Game state object
            screen: Optional pygame surface. If None, creates its own.
            auto_saved_replay_path: Optional path of replay already auto-saved at game end.
        """
        lang = get_language()
        title = lang.get("game_over.title", "Game Over")
        super().__init__(screen, title)

        self.winner = winner
        self.game_state = game_state
        self.winner_text, self.winner_color = self._resolve_winner_banner()
        self.label_font = get_font(20)
        self.status_font = get_font(theme.FONT_SIZE_HINT)
        self.status_message: str | None = (
            f"Replay auto-saved: {Path(auto_saved_replay_path).name}" if auto_saved_replay_path else None
        )
        self._status_color = theme.TEXT_MUTED
        self.footer_hint = lang.get("game_over.menu_hint", "Arrows: Move   Enter: Select   Esc: Main Menu")
        self._setup_options()

    def _resolve_winner_banner(self) -> tuple[str, tuple[int, int, int]]:
        """Return ``(headline, color)`` for draws, team wins, and solo wins."""
        lang = get_language()
        if self.winner is None:
            return lang.get("game_over.draw", "Draw!"), theme.RESULT_DRAW

        color = PLAYER_COLORS.get(self.winner, self.selected_color)
        teams = getattr(self.game_state, "teams", None)
        if isinstance(teams, dict) and self.winner in teams:
            team = teams[self.winner]
            teammates = [p for p in sorted(teams) if teams[p] == team]
            if len(teammates) > 1:
                members = " & ".join(f"P{p}" for p in teammates)
                return f"Team {team} ({members}) Wins!", color

        winner_template = lang.get("game_over.winner", "Player {player} Wins!")
        return winner_template.format(player=self.winner), color

    def _setup_options(self) -> None:
        lang = get_language()
        self.add_option(lang.get("game_over.save_replay", "Save Replay"), self._save_replay)
        self.add_option(lang.get("game_over.new_game", "New Game"), lambda: "new_game")
        self.add_option(lang.get("game_over.main_menu", "Main Menu"), lambda: "main_menu")
        self.add_option(lang.get("game_over.quit", "Quit"), lambda: "quit")

    def _save_replay(self) -> str:
        """Save game replay and stay on the game-over screen with inline status feedback."""
        try:
            path = self.game_state.save_replay_to_file()
        except OSError as e:
            logger.error("Could not save the replay: %s", e)
            self.status_message = "Could not save replay"
            self._status_color = theme.STATUS_INVALID
        else:
            self.status_message = f"Replay saved: {Path(path).name}"
            self._status_color = theme.STATUS_VALID
        return "saved_replay"

    def _on_quit_event(self) -> tuple[bool, str]:
        """Window close button quits the application."""
        self.running = False
        return True, "quit"

    def _on_result(self, result: Any) -> tuple[bool, Any]:
        """Stay on the game-over screen after Save Replay; exit for navigation actions."""
        if result == "saved_replay":
            return False, None
        return True, result

    def run(self) -> str:
        """Run the game-over menu. ESC returns ``'main_menu'`` rather than quitting."""
        result = super().run()
        return result if result else "main_menu"

    def _options_min_top(self) -> int:
        # Keep the options clear of the winner banner + underline + turn
        # count stack drawn above them, whatever the window height. This is
        # a floor rather than a preference: the banner is painted over the
        # options, so a short window must scroll the list, not overlap it.
        extra = 104 if (self.status_message and not self._is_compact()) else 80
        return theme.TITLE_MARGIN_Y + self.title_font.get_height() * 2 + extra

    def _draw_content(self) -> None:
        super()._draw_content()

        screen_width = self.screen.get_width()
        screen_cx = screen_width // 2
        max_w = max(1, screen_width - 2 * theme.SCREEN_MARGIN_X)

        # Draw winner / draw announcement with appropriate color
        lang = get_language()
        winner_text = ellipsize(self.winner_text, self.title_font, max_w)

        # Position below the base-class title instead of a hardcoded y that
        # collides with tall display-font titles.
        winner_surface = self.title_font.render(winner_text, True, self.winner_color)
        winner_rect = winner_surface.get_rect(centerx=screen_cx, y=theme.TITLE_MARGIN_Y + self.title_font.get_height() + 16)
        self.screen.blit(winner_surface, winner_rect)

        # Draw decorative underline in a dimmed player color. (draw.line
        # ignores alpha on the opaque display surface, so dim by blending
        # toward the background instead.)
        line_y = winner_rect.bottom + 6
        line_half = min(winner_rect.width // 2 + 20, max_w // 2)
        underline_color = tuple((c + bg) // 2 for c, bg in zip(self.winner_color[:3], theme.BG))
        pygame.draw.line(
            self.screen,
            underline_color,
            (screen_cx - line_half, line_y),
            (screen_cx + line_half, line_y),
            2,
        )

        # Draw turn count (1-based, matching the in-game HUD). The game
        # state exposes ``turn_number``; the old ``turn`` lookup always
        # returned None, so the count never showed.
        next_y = line_y + 12
        turn_number = getattr(self.game_state, "turn_number", None)
        if turn_number is not None:
            turn_label = lang.get("game_over.turns", "Turns: {turns}").format(turns=turn_number + 1)
            turn_surface = self.label_font.render(turn_label, True, theme.TEXT_MUTED)
            turn_rect = turn_surface.get_rect(centerx=screen_cx, y=next_y)
            self.screen.blit(turn_surface, turn_rect)
            next_y = turn_rect.bottom + 6

        if self.status_message and not self._is_compact():
            status_text = ellipsize(self.status_message, self.status_font, max_w)
            status_surface = self.status_font.render(status_text, True, self._status_color)
            status_rect = status_surface.get_rect(centerx=screen_cx, y=next_y)
            self.screen.blit(status_surface, status_rect)
