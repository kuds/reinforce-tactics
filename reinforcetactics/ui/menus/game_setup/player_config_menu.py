"""Menu for configuring players."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pygame

from reinforcetactics.game.bot_registry import DEFAULT_DIFFICULTY, DIFFICULTY_BOTS
from reinforcetactics.ui import theme, widgets
from reinforcetactics.ui.menus.base import ScreenBootstrapMixin
from reinforcetactics.ui.menus.game_setup.modes import players_for_mode
from reinforcetactics.ui.widgets.text import ellipsize
from reinforcetactics.utils.fonts import get_display_font, get_font
from reinforcetactics.utils.language import get_language

# Horizontal gap between the buttons that make up one player's row.
BUTTON_GAP = 16

# Import tkinter optionally for file dialog
try:
    import tkinter as tk
    from tkinter import filedialog

    TKINTER_AVAILABLE = True
except ImportError:
    TKINTER_AVAILABLE = False


class PlayerConfigMenu(ScreenBootstrapMixin):
    """Menu for configuring players (Human vs Computer) with difficulty settings."""

    def __init__(self, screen: pygame.Surface | None = None, game_mode: str = "1v1", selected_map: str = "random") -> None:
        """
        Initialize player configuration menu.

        Args:
            screen: Optional pygame surface. If None, creates its own.
            game_mode: Game mode ("1v1", "1v1v1" or "2v2")
            selected_map: Map path or "random", as passed to start_new_game.

        Raises:
            ValueError: If game_mode is not a mode in GAME_MODE_PLAYER_COUNTS
        """
        # Validate game_mode before touching the display. The seat count
        # comes from the same table GameModeMenu offers modes from, so every
        # mode the player can pick has a configuration screen.
        num_players = players_for_mode(game_mode)

        self._init_screen(screen)

        self.selected_map = selected_map
        self.game_mode = game_mode
        self.num_players = num_players

        # Colors (from shared theme)
        self.bg_color = theme.BG
        self.text_color = theme.TEXT
        self.selected_color = theme.SELECTED
        self.hover_color = theme.HOVER
        self.title_color = theme.TITLE
        self.option_bg_color = theme.OPTION_BG
        self.option_bg_hover_color = theme.OPTION_BG_HOVER
        self.option_bg_selected_color = theme.OPTION_BG_SELECTED
        self.disabled_color = theme.DISABLED

        # Fonts
        self.title_font = get_display_font(theme.FONT_SIZE_TITLE)
        self.label_font = get_font(theme.FONT_SIZE_HEADING)
        self.option_font = get_font(theme.FONT_SIZE_SUBHEADING)

        # Player configurations
        # Default: Player 1 is Human, others are Beginner computer players
        self.player_configs: list[dict[str, Any]] = []
        for i in range(self.num_players):
            self.player_configs.append(
                {
                    "type": "human" if i == 0 else "computer",
                    "bot_type": None if i == 0 else DEFAULT_DIFFICULTY,
                    "model_path": None,
                }
            )

        # Game options
        self.fog_of_war = False  # Fog of war toggle

        # Model validation state: {player_idx: {'valid': bool, 'error': str}}
        self.model_validation: dict[int, dict[str, Any]] = {}

        # UI interaction tracking
        self.hover_element: dict[str, Any] | None = None
        self.selected_element: dict[str, Any] | None = None
        self.interactive_elements: list[dict[str, Any]] = []
        # Keyboard focus into ``interactive_elements``. -1 means "nothing
        # focused", which keeps Enter meaning "start the game" until the
        # player actually tabs into a control.
        self.focus_index = -1
        self._focused_rect: pygame.Rect | None = None
        # Message shown under the buttons instead of printing to stdout,
        # which a player running the GUI never sees.
        self.status_message: str | None = None
        self.status_message_rect = pygame.Rect(0, 0, 0, 0)
        self.footer_hint_rect = pygame.Rect(0, 0, 0, 0)
        self.fow_label_rect = pygame.Rect(0, 0, 0, 0)

        # Get language instance
        self.lang = get_language()

        # Check which LLM providers have API keys configured (settings.json or env vars)
        import os

        from reinforcetactics.utils.settings import get_settings

        settings = get_settings()
        self.available_llm_bots = {
            "OpenAIBot": bool(settings.get_api_key("openai") or os.getenv("OPENAI_API_KEY")),
            "ClaudeBot": bool(settings.get_api_key("anthropic") or os.getenv("ANTHROPIC_API_KEY")),
            "GeminiBot": bool(settings.get_api_key("google") or os.getenv("GOOGLE_API_KEY")),
        }

        # Check if stable-baselines3 is available for ModelBot
        self.modelbot_available = self._check_modelbot_available()

    def _check_modelbot_available(self) -> bool:
        """Check if ModelBot dependencies are available."""
        try:
            # pylint: disable=unused-import,import-outside-toplevel
            import stable_baselines3  # noqa: F401

            return True
        except ImportError:
            return False

    def _validate_model(self, model_path: str) -> dict[str, Any]:
        """
        Validate that a model file is compatible.

        Args:
            model_path: Path to the model .zip file

        Returns:
            Dict with 'valid' (bool) and 'error' (str or None)
        """
        try:
            model_file = Path(model_path)
            if not model_file.exists():
                return {"valid": False, "error": "File not found"}

            if not model_file.suffix == ".zip":
                return {"valid": False, "error": "Must be a .zip file"}

            # Try to load the model with ModelBot
            from reinforcetactics.core.game_state import GameState
            from reinforcetactics.game.model_bot import ModelBot
            from reinforcetactics.utils.file_io import FileIO

            # Validation uses the selected board shape and visibility channels.
            # A local seed for a random map leaves the real game's RNG alone.
            terrain = FileIO.map_for_new_game(self.selected_map, self.num_players, seed=0)
            if terrain is None:
                return {"valid": False, "error": "Could not read the selected map"}
            game = GameState(terrain, num_players=self.num_players, fog_of_war=self.fog_of_war)
            bot = ModelBot(game, player=2, model_path=str(model_path))

            if bot.model is None:
                return {"valid": False, "error": "Failed to load model"}

            return {"valid": True, "error": None}

        except ImportError as e:
            return {"valid": False, "error": f"Missing dependency: {e}"}
        except Exception as e:
            return {"valid": False, "error": f"Load error: {str(e)[:50]}"}

    def _open_file_dialog(self) -> str | None:
        """
        Open a native OS file dialog to select a model file.

        Returns:
            Selected file path or None if cancelled
        """
        if not TKINTER_AVAILABLE:
            print("⚠️  tkinter not available - cannot open file dialog")
            return None

        try:
            # Create a hidden tkinter root window
            root = tk.Tk()
            root.withdraw()

            # Open file dialog
            file_path = filedialog.askopenfilename(
                title="Select Model File", filetypes=[("Model files", "*.zip"), ("All files", "*.*")], initialdir="."
            )

            # Clean up
            root.destroy()

            # Return the path or None if cancelled
            return file_path if file_path else None

        except Exception as e:
            print(f"Error opening file dialog: {e}")
            return None

    def handle_input(self, event: pygame.event.Event) -> dict[str, Any] | None:
        """
        Handle input events.

        Args:
            event: Pygame event

        Returns:
            Result dict with player configurations, or None
        """
        if event.type == pygame.KEYDOWN:
            return self._handle_keydown(event)

        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:  # Left mouse button
                mouse_pos = event.pos
                for i, element in enumerate(self.interactive_elements):
                    if element["rect"].collidepoint(mouse_pos):
                        if element.get("disabled"):
                            self.status_message = self._blocking_reason()
                            return None
                        # Clicking also moves keyboard focus, so switching
                        # between mouse and keyboard doesn't lose your place.
                        self.focus_index = i
                        return self._activate(element)

        elif event.type == pygame.MOUSEMOTION:
            # Update hover state
            mouse_pos = event.pos
            self.hover_element = None
            for element in self.interactive_elements:
                if element["rect"].collidepoint(mouse_pos):
                    self.hover_element = element
                    break

        return None

    def _handle_keydown(self, event: pygame.event.Event) -> dict[str, Any] | None:
        """Handle keyboard navigation and activation.

        Every control on this screen used to be mouse-only; arrow keys and
        Tab now walk the same element list the mouse hit-tests against.
        """
        if event.key == pygame.K_ESCAPE:
            self.running = False
            return None

        focusable = [i for i, e in enumerate(self.interactive_elements) if not e.get("disabled")]

        if event.key in (pygame.K_DOWN, pygame.K_RIGHT, pygame.K_TAB):
            self._move_focus(focusable, 1)
            return None
        if event.key in (pygame.K_UP, pygame.K_LEFT):
            self._move_focus(focusable, -1)
            return None

        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
            if 0 <= self.focus_index < len(self.interactive_elements):
                element = self.interactive_elements[self.focus_index]
                if element.get("disabled"):
                    self.status_message = self._blocking_reason()
                    return None
                return self._activate(element)
            # Nothing focused: Enter still means "start with these settings".
            return self._get_result()

        return None

    def _move_focus(self, focusable: list[int], step: int) -> None:
        """Move keyboard focus to the next/previous enabled element."""
        if not focusable:
            self.focus_index = -1
            return
        if self.focus_index not in focusable:
            self.focus_index = focusable[0] if step > 0 else focusable[-1]
            return
        position = focusable.index(self.focus_index)
        self.focus_index = focusable[(position + step) % len(focusable)]

    def _activate(self, element: dict[str, Any]) -> dict[str, Any] | None:
        """Apply an element's action. Shared by mouse clicks and Enter."""
        element_type = element["type"]
        player_idx = element["player_idx"]

        if element_type == "type_toggle":
            config = self.player_configs[player_idx]
            if config["type"] == "human":
                config["type"] = "computer"
                config["bot_type"] = DEFAULT_DIFFICULTY
                config["model_path"] = None
            else:
                config["type"] = "human"
                config["bot_type"] = None
                config["model_path"] = None
                self.model_validation.pop(player_idx, None)
            self.status_message = None

        elif element_type == "difficulty_select":
            config = self.player_configs[player_idx]
            if config["type"] == "computer":
                bot_types = self._available_bot_types()
                current_bot = config["bot_type"]
                if current_bot in bot_types:
                    next_bot = bot_types[(bot_types.index(current_bot) + 1) % len(bot_types)]
                    config["bot_type"] = next_bot
                    # Clear model path if switching away from ModelBot
                    if next_bot != "ModelBot":
                        config["model_path"] = None
                        self.model_validation.pop(player_idx, None)
                else:
                    # Unknown bot type (e.g. an LLM whose key was removed).
                    config["bot_type"] = DEFAULT_DIFFICULTY
            self.status_message = None

        elif element_type == "browse_model":
            config = self.player_configs[player_idx]
            file_path = self._open_file_dialog()
            if file_path:
                config["model_path"] = file_path
                validation = self._validate_model(file_path)
                self.model_validation[player_idx] = validation
                self.status_message = None if validation.get("valid") else validation.get("error")

        elif element_type == "fog_of_war_toggle":
            self.fog_of_war = not self.fog_of_war
            for idx, config in enumerate(self.player_configs):
                model_path = config.get("model_path")
                if config.get("bot_type") == "ModelBot" and isinstance(model_path, str) and model_path:
                    self.model_validation[idx] = self._validate_model(model_path)
            self.status_message = self._blocking_reason()

        elif element_type == "start_button":
            result = self._get_result()
            if result is None:
                self.status_message = self._blocking_reason()
            return result

        elif element_type == "back_button":
            self.running = False
            return None

        return None

    def _is_focused(self, rect: pygame.Rect) -> bool:
        """Whether ``rect`` belongs to the keyboard-focused element.

        Compared against the rect snapshotted at the start of :meth:`draw`,
        since the element list is being rebuilt while buttons are drawn.
        """
        return self._focused_rect is not None and self._focused_rect == rect

    def _available_bot_types(self) -> list[str]:
        """Bot types the player can cycle through, in display order."""
        # All built-in bots are always available; LLM bots need an API key
        # and ModelBot needs stable-baselines3.
        bot_types = list(DIFFICULTY_BOTS)
        bot_types.extend(name for name, available in self.available_llm_bots.items() if available)
        if self.modelbot_available:
            bot_types.append("ModelBot")
        return bot_types

    def _blocking_reason(self) -> str | None:
        """Why the game can't start yet, phrased for the player."""
        for i, config in enumerate(self.player_configs):
            if config["type"] != "computer" or config["bot_type"] != "ModelBot":
                continue
            if not config.get("model_path"):
                return f"Player {i + 1}: choose a model file (Browse...)"
            validation = self.model_validation.get(i, {})
            if not validation.get("valid", False):
                return f"Player {i + 1}: {validation.get('error', 'model could not be loaded')}"
        return None

    def _get_result(self) -> dict[str, Any] | None:
        """
        Get the configured player settings as a result dict.

        Returns:
            Dict with player configurations, or None if validation fails
        """
        # Refuse to start while any ModelBot is missing a usable model. The
        # reason is surfaced on screen by ``_blocking_reason`` rather than
        # printed, which a player running the GUI would never see.
        if self._blocking_reason() is not None:
            return None

        # num_players travels with the result so the game loop sizes the
        # GameState from the chosen mode instead of guessing it from the
        # mode name (it used to special-case only "2v2").
        return {"players": self.player_configs, "fog_of_war": self.fog_of_war, "num_players": self.num_players}

    def draw(self) -> None:
        """Draw the player configuration menu."""
        self.screen.fill(self.bg_color)
        # Remember which rect has focus before the element list is rebuilt:
        # buttons are drawn as they are appended, so mid-rebuild the list
        # can't answer "is this the focused one?" for itself.
        self._focused_rect = (
            self.interactive_elements[self.focus_index]["rect"]
            if 0 <= self.focus_index < len(self.interactive_elements)
            else None
        )
        self.interactive_elements = []

        screen_width, screen_height = self.screen.get_size()
        self.status_message_rect = pygame.Rect(0, 0, 0, 0)
        self.footer_hint_rect = pygame.Rect(0, 0, 0, 0)
        self.fow_label_rect = pygame.Rect(0, 0, 0, 0)

        # Draw title
        title = self.lang.get("player_config.title", "Configure Players")
        title_surface = self.title_font.render(title, True, self.title_color)
        title_rect = title_surface.get_rect(centerx=screen_width // 2, y=20 if self.num_players > 2 else 24)
        self.screen.blit(title_surface, title_rect)

        # Pre-render player labels so the type toggle column clears longer
        # translated strings (e.g. French/Spanish) instead of colliding at x=200.
        player_label_surfaces = [
            self.label_font.render(
                self.lang.get("player_config.player", "Player {number}").format(number=i + 1),
                True,
                self.text_color,
            )
            for i in range(self.num_players)
        ]
        max_player_label_w = max((s.get_width() for s in player_label_surfaces), default=0)
        type_x = max(200, 50 + max_player_label_w + BUTTON_GAP)

        # Reserve guaranteed room at the bottom for Game Options, Start/Back
        # buttons, status/blocking message, and the footer hint so 4-player
        # 2v2 with ModelBot never clips off the 900x700 window.
        hint_font = get_font(theme.FONT_SIZE_HINT)
        footer_top = screen_height - hint_font.get_height() - 12
        has_modelbot = any(c["bot_type"] == "ModelBot" for c in self.player_configs)
        compact_actions = self.num_players > 2 or screen_height < 640

        start_y = title_rect.bottom + (12 if self.num_players > 2 else 16)
        btn_row_h = self.option_font.get_height() + 20
        status_reserve = hint_font.get_height() + 14
        actions_height = btn_row_h if compact_actions else (btn_row_h + 60)
        # Game Options section: divider(10) + header(38) + FOW row(46) + gap(18)
        options_block_h = 112
        available_players_h = max(
            self.num_players * 68,
            footer_top - status_reserve - actions_height - options_block_h - start_y - 12,
        )
        default_spacing = (78 if has_modelbot else 72) if self.num_players > 2 else 100
        spacing_y = min(default_spacing, available_players_h // max(1, self.num_players))

        # Draw each player's configuration
        last_row_bottom = start_y
        for i in range(self.num_players):
            config = self.player_configs[i]
            y_pos = start_y + i * spacing_y

            # Player label
            label_surface = player_label_surfaces[i]
            label_rect = label_surface.get_rect(x=50, y=y_pos)
            self.screen.blit(label_surface, label_rect)

            # Type toggle button (Human/Computer)
            if config["type"] == "human":
                type_text = self.lang.get("player_config.type_human", "Human")
            else:
                type_text = self.lang.get("player_config.type_computer", "Computer")
            type_rect = self._draw_button(type_x, y_pos, type_text, "type_toggle", i)
            row_bottom = type_rect.bottom

            # Difficulty selection (only shown if computer)
            if config["type"] == "computer":
                # Buttons are sized to their labels, so the row is laid out
                # left to right from the previous button's edge. The old
                # fixed x positions (400, 590) made a long bot name overlap
                # the Browse button next to it.
                diff_x = type_rect.right + BUTTON_GAP
                bot_type = config.get("bot_type") or "SimpleBot"
                # Get display text for bot type
                bot_display_names = {
                    "SimpleBot": "Simple Bot",
                    "MediumBot": "Medium Bot",
                    "AdvancedBot": "Advanced Bot",
                    "OpenAIBot": "OpenAI (GPT)",
                    "ClaudeBot": "Claude",
                    "GeminiBot": "Gemini",
                    "ModelBot": "Custom Model",
                }
                diff_text = (
                    self.lang.get(f"player_config.{bot_type}")
                    if bot_type in DIFFICULTY_BOTS
                    else bot_display_names.get(bot_type, bot_type)
                )

                # Add indicator if bot is unavailable (no API key)
                if bot_type in self.available_llm_bots and not self.available_llm_bots[bot_type]:
                    diff_text += " (No API Key)"

                diff_rect = self._draw_button(diff_x, y_pos, diff_text, "difficulty_select", i, disabled=False)

                # If ModelBot is selected, show browse button and model status
                if bot_type == "ModelBot":
                    browse_x = diff_rect.right + BUTTON_GAP
                    browse_rect = self._draw_button(browse_x, y_pos, "Browse...", "browse_model", i, disabled=False)

                    # Show model status below
                    model_path = config.get("model_path")
                    if model_path:
                        # Show filename
                        filename = Path(model_path).name
                        # Truncate if too long
                        if len(filename) > 30:
                            filename = filename[:27] + "..."

                        # Check validation status
                        validation = self.model_validation.get(i, {})
                        if validation.get("valid"):
                            status_text = f"✓ {filename}"
                            status_color = theme.STATUS_VALID
                        else:
                            error = validation.get("error", "Invalid")
                            status_text = f"✗ {error}"
                            status_color = theme.STATUS_INVALID
                    else:
                        status_text = "No model selected"
                        status_color = theme.STATUS_WARNING

                    # Status goes on its own line under the row (it used to
                    # be drawn at the row's own height, on top of Browse),
                    # and is ellipsized so a long error can't run off screen.
                    status_font = get_font(theme.FONT_SIZE_LABEL)
                    status_x = type_rect.x
                    status_text = ellipsize(status_text, status_font, screen_width - status_x - 50)
                    status_surface = status_font.render(status_text, True, status_color)
                    status_y = browse_rect.bottom + 4
                    self.screen.blit(status_surface, (status_x, status_y))
                    row_bottom = status_y + status_surface.get_height()

            last_row_bottom = max(last_row_bottom, row_bottom)

        # Draw Game Options section strictly below the last player row (and ModelBot status)
        divider_y = max(start_y + self.num_players * spacing_y + 6, last_row_bottom + 10)
        pygame.draw.line(self.screen, theme.PANEL_BUTTON_BORDER, (50, divider_y), (screen_width - 50, divider_y), 2)

        # Game Options label
        options_label = self.lang.get("player_config.game_options", "Game Options")
        options_surface = self.label_font.render(options_label, True, self.title_color)
        options_rect = options_surface.get_rect(x=50, y=divider_y + 8)
        self.screen.blit(options_surface, options_rect)

        # Fog of War toggle — positioned past the rendered label so long translations never overlap
        fow_y = options_rect.bottom + 10
        fow_label = self.lang.get("player_config.fog_of_war", "Fog of War")
        fow_label_surface = self.option_font.render(fow_label, True, self.text_color)
        self.fow_label_rect = fow_label_surface.get_rect(x=50, y=fow_y)
        self.screen.blit(fow_label_surface, self.fow_label_rect)

        fow_status = (
            self.lang.get("common.enabled", "Enabled") if self.fog_of_war else self.lang.get("common.disabled", "Disabled")
        )
        fow_color = theme.STATUS_VALID if self.fog_of_war else theme.TEXT_PLACEHOLDER
        fow_toggle_x = max(type_x, self.fow_label_rect.right + BUTTON_GAP)
        fow_btn_rect = self._draw_toggle_button(fow_toggle_x, fow_y - 5, fow_status, "fog_of_war_toggle", fow_color)

        # Draw Start Game and Back buttons cleanly above status message & footer hint
        start_text = self.lang.get("player_config.start_game", "Start Game")
        back_text = self.lang.get("common.back", "Back")
        blocking_reason = self._blocking_reason()

        max_buttons_top = footer_top - status_reserve - actions_height - 6
        start_y_pos = min(fow_btn_rect.bottom + 18, max_buttons_top)
        if compact_actions:
            # Side-by-side buttons save ~60px vertically for 3-4 player configs
            start_w = self.option_font.size(start_text)[0] + 40
            back_w = self.option_font.size(back_text)[0] + 40
            pair_gap = 24
            pair_x = (screen_width - (start_w + pair_gap + back_w)) // 2
            start_rect = self._draw_button(
                pair_x,
                start_y_pos,
                start_text,
                "start_button",
                centered=False,
                disabled=blocking_reason is not None,
            )
            back_rect = self._draw_button(
                start_rect.right + pair_gap,
                start_y_pos,
                back_text,
                "back_button",
                centered=False,
            )
            buttons_bottom = max(start_rect.bottom, back_rect.bottom)
        else:
            start_rect = self._draw_button(
                screen_width // 2 - 100,
                start_y_pos,
                start_text,
                "start_button",
                centered=True,
                disabled=blocking_reason is not None,
            )
            back_rect = self._draw_button(
                screen_width // 2 - 100,
                start_rect.bottom + 14,
                back_text,
                "back_button",
                centered=True,
            )
            buttons_bottom = back_rect.bottom

        # Explain a blocked start (or report the last failed action) on screen,
        # ellipsized to window width and placed cleanly above the footer hint.
        message = self.status_message or blocking_reason
        if message:
            max_msg_w = max(80, screen_width - 2 * theme.SCREEN_MARGIN_X)
            msg_label = ellipsize(message, hint_font, max_msg_w)
            hint_surface = hint_font.render(msg_label, True, theme.STATUS_WARNING)
            msg_y = min(buttons_bottom + 10, footer_top - hint_surface.get_height() - 4)
            self.status_message_rect = hint_surface.get_rect(centerx=screen_width // 2, y=msg_y)
            self.screen.blit(hint_surface, self.status_message_rect)

        # Keep keyboard focus valid after the element list is rebuilt.
        if self.focus_index >= len(self.interactive_elements):
            self.focus_index = -1

        self._draw_footer_hint()

        pygame.display.flip()

    def _draw_footer_hint(self) -> None:
        """Draw the shared control hint along the bottom of the screen."""
        hint = self.lang.get("common.menu_hint", "Arrows: Move   Enter: Select   Esc: Back")
        hint_font = get_font(theme.FONT_SIZE_HINT)
        hint_surface = hint_font.render(hint, True, theme.TEXT_MUTED)
        self.footer_hint_rect = hint_surface.get_rect(x=theme.SCREEN_MARGIN_X, bottom=self.screen.get_height() - 8)
        self.screen.blit(hint_surface, self.footer_hint_rect)

    def _draw_button(
        self,
        x: int,
        y: int,
        text: str,
        element_type: str,
        player_idx: int = -1,
        centered: bool = False,
        disabled: bool = False,
    ) -> pygame.Rect:
        """
        Draw a button and register it as an interactive element.

        Args:
            x: X position
            y: Y position
            text: Button text
            element_type: Type of element ('type_toggle', 'difficulty_select',
                         'browse_model', 'start_button', 'back_button')
            player_idx: Player index for player-specific buttons
            centered: Whether to center the button at x position
            disabled: Whether the button is disabled

        Returns:
            Button rect
        """
        # Container width for centered buttons
        button_container_width = 200

        button = widgets.Button.with_label(x, y, text, self.option_font, enabled=not disabled)
        if centered:
            button.rect.x = x + (button_container_width - button.rect.width) // 2

        is_hovered = bool(self.hover_element and self.hover_element.get("rect") == button.rect and not disabled)
        is_focused = self._is_focused(button.rect)
        button.draw(self.screen, hovered=is_hovered, selected=is_focused)

        # Registered even when disabled so a disabled Start can still be
        # clicked/focused to learn *why* it is disabled, and so the element
        # ordering keyboard focus walks stays stable.
        self.interactive_elements.append(
            {"type": element_type, "rect": button.rect, "player_idx": player_idx, "disabled": disabled}
        )

        return button.rect

    def _draw_toggle_button(self, x: int, y: int, text: str, element_type: str, text_color: tuple = theme.TEXT) -> pygame.Rect:
        """
        Draw a toggle button for game options.

        Args:
            x: X position
            y: Y position
            text: Button text (current state)
            element_type: Type of element for click handling
            text_color: Color of the text

        Returns:
            Button rect
        """
        style = replace(widgets.PANEL_BUTTON, text_color=text_color, text_hover_color=text_color)
        button = widgets.Button.with_label(x, y, text, self.option_font, padding_x=15, padding_y=8, style=style)

        is_hovered = bool(self.hover_element and self.hover_element.get("rect") == button.rect)
        button.draw(self.screen, hovered=is_hovered, selected=self._is_focused(button.rect))

        # Register as interactive element
        self.interactive_elements.append({"type": element_type, "rect": button.rect, "player_idx": -1, "disabled": False})

        return button.rect

    def _prepare_run(self) -> None:
        """Draw once before draining events so interactive_elements are populated."""
        self.draw()
