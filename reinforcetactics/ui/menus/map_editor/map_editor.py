"""Main map editor class that coordinates all components."""

from pathlib import Path
from typing import Any

import pandas as pd
import pygame

from reinforcetactics.rules import MIN_MAP_SIZE
from reinforcetactics.ui import theme, widgets
from reinforcetactics.ui.menus.base import ScreenBootstrapMixin, drain_events
from reinforcetactics.ui.menus.game_setup.modes import mode_for_player_count
from reinforcetactics.ui.menus.map_editor.editor_canvas import EditorCanvas
from reinforcetactics.ui.menus.map_editor.tile_palette import TilePalette
from reinforcetactics.ui.menus.text_prompt import TextPromptView
from reinforcetactics.ui.widgets import TextInput
from reinforcetactics.ui.widgets.text import ellipsize
from reinforcetactics.utils.file_io import FileIO
from reinforcetactics.utils.fonts import get_display_font, get_font
from reinforcetactics.utils.language import get_language

_STATUS_DURATION_MS = 5000
_MAX_UNDO_HISTORY = 50


def sanitize_map_name(raw_name: str) -> str | None:
    """Validate and normalize a custom map filename stem (rejects path traversal/separators)."""
    name = raw_name.strip()
    if name.lower().endswith(".csv"):
        name = name[:-4].strip()
    if not name or name in (".", "..") or "/" in name or "\\" in name or ".." in name or "\x00" in name:
        return None
    return name


class MapEditor(ScreenBootstrapMixin):
    """Main map editor class."""

    WINDOW_SIZE = (1500, 1000)
    CAPTION = "Map Editor - Reinforce Tactics"

    def __init__(
        self,
        screen: pygame.Surface | None = None,
        map_data: pd.DataFrame | None = None,
        map_filename: str | None = None,
        num_players: int = 2,
    ) -> None:
        """
        Initialize the map editor.

        Args:
            screen: Optional pygame surface. If None, creates its own.
            map_data: Optional map data to edit. If None, creates empty map.
            map_filename: Optional filename for the map being edited
            num_players: Number of players (2-4)
        """
        self._init_screen(screen)

        self.map_data = map_data
        self.map_filename = map_filename
        self.num_players = num_players
        self.modified = False

        # Undo / Redo snapshot stacks (each entry is a DataFrame copy)
        self._undo_stack: list[pd.DataFrame] = []
        self._redo_stack: list[pd.DataFrame] = []

        # Initialize components
        screen_width = self.screen.get_width()
        screen_height = self.screen.get_height()

        # Tile palette on the right side
        palette_width = 250
        palette_height = screen_height - 150
        self.palette = TilePalette(screen_width - palette_width - 20, 100, palette_width, palette_height, num_players)

        # Canvas on the left side
        canvas_width = screen_width - palette_width - 60
        canvas_height = screen_height - 150
        self.canvas = EditorCanvas(20, 100, canvas_width, canvas_height, self.map_data)

        # Fonts
        self.title_font = get_font(theme.FONT_SIZE_SUBHEADING)
        self.info_font = get_font(theme.FONT_SIZE_HINT)
        self.shortcut_font = get_font(theme.FONT_SIZE_MICRO)
        self.toolbar_font = get_font(theme.FONT_SIZE_CAPTION)

        # Colors
        self.bg_color = theme.BG
        self.text_color = theme.TEXT
        self.title_color = theme.TITLE

        # Middle-mouse drag pan state
        self._is_panning = False
        self._pan_last_pos: tuple[int, int] | None = None

        # On-screen feedback banner for saves and validation errors
        self.status_message: str | None = None
        self.status_color = theme.STATUS_VALID
        self.status_expires_at = 0

        # Clickable header toolbar buttons (id -> Button)
        self.toolbar_buttons: dict[str, widgets.Button] = {}
        self._last_title_rect: pygame.Rect = pygame.Rect(0, 0, 0, 0)
        self._mouse_pos: tuple[int, int] = (0, 0)
        self._layout_toolbar()

        # Optional inline Save As prompt state (non-None while entering custom filename)
        self._save_as_prompt: TextPromptView | None = None
        self._save_as_input: TextInput | None = None

    def _layout_toolbar(self) -> None:
        """Compute clickable header toolbar button rects so clicks work even before first draw()."""
        lang = get_language()
        screen_width = self.screen.get_width()
        specs = [
            ("undo", lang.get("map_editor.toolbar.undo", "Undo"), bool(self._undo_stack)),
            ("redo", lang.get("map_editor.toolbar.redo", "Redo"), bool(self._redo_stack)),
            ("save", lang.get("common.save", "Save"), True),
            ("save_as", lang.get("map_editor.toolbar.save_as", "Save As"), True),
            ("grid", lang.get("map_editor.toolbar.grid", "Grid"), True),
            ("exit", lang.get("map_editor.toolbar.exit", "Exit"), True),
        ]
        btn_h = 28
        gap = 8
        y = 18
        right_edge = screen_width - 285
        buttons: dict[str, widgets.Button] = {}
        widths = [(key, label, enabled, max(54, self.toolbar_font.size(label)[0] + 18)) for key, label, enabled in specs]
        total_w = sum(w for _, _, _, w in widths) + gap * (len(widths) - 1)
        x = max(280, right_edge - total_w)
        for key, label, enabled, w in widths:
            if x + w > screen_width - 20:
                break
            style = widgets.CANCEL if key == "exit" else widgets.MENU_OPTION_SMALL
            buttons[key] = widgets.Button(
                pygame.Rect(x, y, w, btn_h),
                label,
                self.toolbar_font,
                style=style,
                enabled=enabled,
                text_padding=6,
            )
            x += w + gap
        self.toolbar_buttons = buttons

    def _push_undo_snapshot(self, snapshot: pd.DataFrame) -> None:
        """Record a pre-edit map snapshot and clear the redo stack."""
        self._undo_stack.append(snapshot)
        if len(self._undo_stack) > _MAX_UNDO_HISTORY:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self._layout_toolbar()

    def undo(self) -> bool:
        """Restore the previous map state from the undo stack."""
        if not self._undo_stack or self.map_data is None:
            return False
        self._redo_stack.append(self.map_data.copy())
        self.map_data = self._undo_stack.pop()
        self.canvas.map_data = self.map_data
        self.modified = True
        self._layout_toolbar()
        self._show_status("Undid last edit", theme.TEXT_SECONDARY, duration_ms=2000)
        return True

    def redo(self) -> bool:
        """Re-apply the most recently undone map state."""
        if not self._redo_stack or self.map_data is None:
            return False
        self._undo_stack.append(self.map_data.copy())
        self.map_data = self._redo_stack.pop()
        self.canvas.map_data = self.map_data
        self.modified = True
        self._layout_toolbar()
        self._show_status("Redid edit", theme.TEXT_SECONDARY, duration_ms=2000)
        return True

    def _show_status(self, message: str, color: tuple[int, int, int], duration_ms: int = _STATUS_DURATION_MS) -> None:
        """Display a transient status/validation banner in the editor."""
        self.status_message = message
        self.status_color = color
        self.status_expires_at = pygame.time.get_ticks() + duration_ms

    def _confirm_exit(self) -> bool:
        """Ask Save & Quit / Quit / Cancel when unsaved edits exist.

        Returns:
            True if the editor should exit, False to stay open.
        """
        if not self.modified:
            return True

        from reinforcetactics.ui.menus.in_game.quit_confirm_dialog import QuitConfirmDialog

        dialog = QuitConfirmDialog(self.screen)
        choice = dialog.run()
        drain_events()
        if choice == "save_quit":
            return self._save_map()
        if choice == "quit":
            return True
        return False

    def _on_quit_event(self) -> tuple[bool, Any]:
        """Prompt to save unsaved changes before closing the map editor."""
        if self._confirm_exit():
            self.running = False
            self._repost_quit_if_borrowed()
            return True, {"type": "exit"}
        return False, None

    def _on_loop_exit(self, result: Any) -> dict[str, Any] | None:
        return None

    def handle_input(self, event: pygame.event.Event) -> None:
        """Dispatch a single pygame event through the editor handler."""
        self._handle_event(event)
        return None

    def _handle_event(self, event: pygame.event.Event) -> None:
        """
        Handle pygame event.

        Args:
            event: Pygame event
        """
        if self._save_as_prompt is not None:
            self._handle_save_as_event(event)
            return

        if event.type == pygame.KEYDOWN:
            self._handle_keydown(event)
        elif event.type == pygame.MOUSEMOTION:
            self._handle_mouse_motion(event)
        elif event.type == pygame.MOUSEBUTTONDOWN:
            self._handle_mouse_down(event)
        elif event.type == pygame.MOUSEBUTTONUP:
            self._handle_mouse_up(event)
        elif event.type == pygame.MOUSEWHEEL:
            self._handle_mouse_wheel(event)

    def _open_save_as_prompt(self) -> None:
        """Open the inline Save As prompt using TextPromptView (after validating the map)."""
        validation_errors = self._validate_map()
        if validation_errors:
            self._show_status("Cannot save: " + "; ".join(validation_errors), theme.STATUS_INVALID)
            return
        default_stem = Path(self.map_filename).stem if self.map_filename else "custom_map"
        self._save_as_input = TextInput(text=default_stem, max_length=60)
        self._save_as_prompt = TextPromptView(self._save_as_input, max_input_width=520)

    def _handle_save_as_event(self, event: pygame.event.Event) -> None:
        """Route input while the inline Save As TextPromptView is active."""
        assert self._save_as_prompt is not None and self._save_as_input is not None
        lang = get_language()
        action = self._save_as_prompt.handle_event(event)
        if action == "cancel":
            self._save_as_prompt = None
            self._save_as_input = None
            return
        if action == "confirm":
            stem = sanitize_map_name(self._save_as_input.text)
            if stem is None:
                self._save_as_prompt.error_message = lang.get("map_editor.save_as.invalid_name", "Invalid map name")
                return
            map_type = mode_for_player_count(self.num_players) or "1v1"
            save_dir = Path(f"maps/{map_type}")
            save_dir.mkdir(parents=True, exist_ok=True)
            target = save_dir / f"{stem}.csv"
            if target.exists():
                from reinforcetactics.ui.menus.in_game.confirmation_dialog import ConfirmationDialog

                dialog = ConfirmationDialog(
                    self.screen,
                    lang.get("map_editor.save_as.overwrite_title", "Overwrite Map"),
                    lang.get("map_editor.save_as.overwrite_msg", "Overwrite existing map '{name}'?").format(name=target.name),
                    confirm_text=lang.get("common.save", "Save"),
                    cancel_text=lang.get("common.cancel", "Cancel"),
                )
                confirmed = dialog.run()
                drain_events()
                if not confirmed:
                    return
            self.map_filename = str(target)
            self._save_as_prompt = None
            self._save_as_input = None
            self._save_map()

    def _handle_keydown(self, event: pygame.event.Event) -> None:
        """
        Handle key down event.

        Args:
            event: Pygame event
        """
        mod = getattr(event, "mod", 0)
        ctrl_or_meta = bool(mod & (pygame.KMOD_CTRL | pygame.KMOD_META))
        shift = bool(mod & pygame.KMOD_SHIFT)

        # Handle Ctrl/Cmd shortcuts (using event.mod so Alt-Tab never leaves Ctrl stuck)
        if ctrl_or_meta:
            if event.key == pygame.K_s:
                if shift:
                    self._open_save_as_prompt()
                else:
                    self._save_map()
            elif event.key == pygame.K_z:
                if shift:
                    self.redo()
                else:
                    self.undo()
            elif event.key == pygame.K_y:
                self.redo()
            return

        if event.key == pygame.K_ESCAPE:
            if self._confirm_exit():
                self.running = False
        elif event.key == pygame.K_g:
            self.canvas.toggle_grid()
        elif event.key in (pygame.K_PLUS, pygame.K_EQUALS):
            self.canvas.zoom_in()
        elif event.key == pygame.K_MINUS:
            self.canvas.zoom_out()
        # Pan canvas with arrow keys or WASD
        elif event.key in (pygame.K_LEFT, pygame.K_a):
            self.canvas.handle_scroll(-32, 0)
        elif event.key in (pygame.K_RIGHT, pygame.K_d):
            self.canvas.handle_scroll(32, 0)
        elif event.key in (pygame.K_UP, pygame.K_w):
            self.canvas.handle_scroll(0, -32)
        elif event.key in (pygame.K_DOWN, pygame.K_s):
            self.canvas.handle_scroll(0, 32)
        # Quick tile selection with number keys
        elif event.key == pygame.K_1:
            self.palette.selected_tile = "p"  # Grass
        elif event.key == pygame.K_2:
            self.palette.selected_tile = "o"  # Ocean
        elif event.key == pygame.K_3:
            self.palette.selected_tile = "w"  # Water
        elif event.key == pygame.K_4:
            self.palette.selected_tile = "m"  # Mountain
        elif event.key == pygame.K_5:
            self.palette.selected_tile = "f"  # Forest
        elif event.key == pygame.K_6:
            self.palette.selected_tile = "r"  # Road
        elif event.key == pygame.K_7:
            self.palette.selected_tile = "t"  # Tower
        elif event.key == pygame.K_8:
            self.palette.selected_tile = "b"  # Building
        elif event.key == pygame.K_9:
            self.palette.selected_tile = "h"  # Headquarters

    def _handle_mouse_wheel(self, event: pygame.event.Event) -> None:
        """Pan horizontally and vertically via mouse wheel / trackpad scroll."""
        dx = getattr(event, "x", 0)
        dy = getattr(event, "y", 0)
        if pygame.key.get_mods() & pygame.KMOD_SHIFT:
            self.canvas.handle_scroll(-dy * 32, 0)
        else:
            self.canvas.handle_scroll(dx * 32, -dy * 32)

    def _handle_mouse_motion(self, event: pygame.event.Event) -> None:
        """
        Handle mouse motion event.

        Args:
            event: Pygame event
        """
        self._mouse_pos = event.pos
        if self._is_panning and self._pan_last_pos is not None:
            dx = self._pan_last_pos[0] - event.pos[0]
            dy = self._pan_last_pos[1] - event.pos[1]
            self.canvas.handle_scroll(dx, dy)
            self._pan_last_pos = event.pos
            return

        self.canvas.handle_mouse_move(event.pos)

        # If painting and mouse is down, continue painting (part of the same undo stroke)
        if self.canvas.is_painting and event.buttons[0]:  # Left button
            tile_code = self.palette.get_selected_tile()
            if self.canvas.handle_mouse_click(event.pos, tile_code):
                self.modified = True

    def _handle_toolbar_click(self, pos: tuple[int, int]) -> bool:
        """Dispatch a left-click on a header toolbar button. Returns True if handled."""
        for key, btn in self.toolbar_buttons.items():
            if btn.collidepoint(pos):
                if not btn.enabled:
                    return True
                if key == "undo":
                    self.undo()
                elif key == "redo":
                    self.redo()
                elif key == "save":
                    self._save_map()
                elif key == "save_as":
                    self._open_save_as_prompt()
                elif key == "grid":
                    self.canvas.toggle_grid()
                elif key == "exit":
                    if self._confirm_exit():
                        self.running = False
                return True
        return False

    def _handle_mouse_down(self, event: pygame.event.Event) -> None:
        """
        Handle mouse button down event.

        Args:
            event: Pygame event
        """
        if event.button == 1:  # Left click
            # Check header toolbar buttons first
            if self._handle_toolbar_click(event.pos):
                return

            # Check palette next
            if self.palette.handle_click(event.pos):
                return

            # Then check canvas for painting (capture pre-stroke snapshot for Undo)
            pre_snapshot = self.map_data.copy() if self.map_data is not None else None
            tile_code = self.palette.get_selected_tile()
            if self.canvas.handle_mouse_click(event.pos, tile_code):
                if pre_snapshot is not None:
                    self._push_undo_snapshot(pre_snapshot)
                self.modified = True

        elif event.button == 2:  # Middle click - drag pan
            if self.canvas._is_over_canvas(event.pos):
                self._is_panning = True
                self._pan_last_pos = event.pos

        elif event.button == 3:  # Right click - erase
            pre_snapshot = self.map_data.copy() if self.map_data is not None else None
            if self.canvas.handle_mouse_click(event.pos, "p"):  # Replace with grass
                if pre_snapshot is not None:
                    self._push_undo_snapshot(pre_snapshot)
                self.modified = True

        elif event.button == 4:  # Mouse wheel up (Shift = pan left)
            if pygame.key.get_mods() & pygame.KMOD_SHIFT:
                self.canvas.handle_scroll(-32, 0)
            else:
                self.canvas.handle_scroll(0, -32)

        elif event.button == 5:  # Mouse wheel down (Shift = pan right)
            if pygame.key.get_mods() & pygame.KMOD_SHIFT:
                self.canvas.handle_scroll(32, 0)
            else:
                self.canvas.handle_scroll(0, 32)

    def _handle_mouse_up(self, event: pygame.event.Event) -> None:
        """
        Handle mouse button up event.

        Args:
            event: Pygame event
        """
        if event.button == 1:  # Left click
            self.canvas.handle_mouse_release()
        elif event.button == 2:  # Middle click
            self._is_panning = False
            self._pan_last_pos = None

    def _save_map(self) -> bool:
        """
        Save the current map.

        Returns:
            True if saved successfully, False otherwise
        """
        # Validate map before saving
        validation_errors = self._validate_map()
        if validation_errors:
            print("Map validation failed:")
            for error in validation_errors:
                print(f"  - {error}")
            self._show_status("Cannot save: " + "; ".join(validation_errors), theme.STATUS_INVALID)
            return False

        # Determine save path
        if self.map_filename:
            save_path = Path(self.map_filename)
        else:
            # File the map under the mode folder for its player count, so a
            # 3-player map lands in 1v1v1 (it used to go to 2v2, where the
            # New Game flow would seat four players on it).
            map_type = mode_for_player_count(self.num_players) or "1v1"
            save_dir = Path(f"maps/{map_type}")
            save_dir.mkdir(parents=True, exist_ok=True)

            # Generate filename
            import datetime

            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = save_dir / f"custom_map_{timestamp}.csv"

        # Save the map
        result = FileIO.save_map(self.map_data, str(save_path))
        if result:
            self.modified = False
            self.map_filename = str(save_path)
            print(f"✅ Map saved: {save_path}")
            self._show_status(f"Saved: {save_path.name}", theme.STATUS_VALID)
            return True
        else:
            print("❌ Failed to save map")
            self._show_status("Failed to save map", theme.STATUS_INVALID)
            return False

    def _validate_map(self) -> list:
        """
        Validate the map.

        Accepts both ``h_<player>`` and team-tagged ``h_<player>_<team>`` HQ codes,
        and rejects bare neutral ``h`` or HQs for players outside ``1..num_players``.

        Returns:
            List of validation errors (empty if valid)
        """
        lang = get_language()
        errors = []

        if self.map_data is None:
            return ["No map data loaded"]

        # Check minimum size. It is a rule for new maps only: most of the maps
        # the game ships are smaller, and saving strips an all-ocean border, so
        # a map that was big enough when new can be smaller once saved.
        height, width = self.map_data.shape
        if self.map_filename is None and (width < MIN_MAP_SIZE or height < MIN_MAP_SIZE):
            errors.append(
                lang.get("map_editor.validation.min_size", "Map must be at least {size}x{size}").format(size=MIN_MAP_SIZE)
            )

        # Count HQs by player (accepting h_<player> and h_<player>_<team>)
        hq_counts: dict[int, int] = {p: 0 for p in range(1, self.num_players + 1)}
        neutral_hqs = 0
        invalid_hq_players: set[int] = set()

        for row in range(height):
            for col in range(width):
                cell = str(self.map_data.iloc[row, col]).strip()
                parts = cell.split("_")
                if parts[0] != "h":
                    continue
                if len(parts) == 1:
                    neutral_hqs += 1
                elif len(parts) >= 2 and parts[1].isdigit():
                    player_num = int(parts[1])
                    if player_num in hq_counts:
                        hq_counts[player_num] += 1
                    else:
                        invalid_hq_players.add(player_num)

        if neutral_hqs > 0:
            errors.append("Neutral Headquarters ('h') is not allowed; assign a player")

        for extra_player in sorted(invalid_hq_players):
            errors.append(
                f"Headquarters found for Player {extra_player}, but map is configured for {self.num_players} players"
            )

        for player_num in range(1, self.num_players + 1):
            if hq_counts[player_num] != 1:
                errors.append(
                    lang.get("map_editor.validation.invalid_hq", "Player {player} needs exactly one Headquarters").format(
                        player=player_num
                    )
                )

        return errors

    def draw(self) -> None:
        """Draw the map editor."""
        if self._save_as_prompt is not None:
            lang = get_language()
            self._save_as_prompt.draw(
                self.screen,
                title=lang.get("map_editor.save_as.title", "Save Map As"),
                title_font=get_display_font(theme.FONT_SIZE_TITLE),
                instructions=(
                    lang.get("map_editor.save_as.hint", "Enter map filename (.csv added automatically):"),
                    lang.get("save_game.instructions", "Press ENTER to save, ESC to cancel"),
                ),
                confirm_label=lang.get("common.save", "Save"),
                cancel_label=lang.get("common.cancel", "Cancel"),
                bg_color=self.bg_color,
                title_color=self.title_color,
            )
            pygame.display.flip()
            return

        self.screen.fill(self.bg_color)

        lang = get_language()
        screen_width = self.screen.get_width()

        # Layout clickable header toolbar first so the title knows its horizontal budget
        self._layout_toolbar()
        toolbar_left = (
            min(btn.rect.left for btn in self.toolbar_buttons.values()) if self.toolbar_buttons else screen_width - 285
        )

        # Draw title (ellipsized before the toolbar while keeping the unsaved '*' indicator)
        base_title = lang.get("map_editor.title", "Map Editor")
        if self.map_filename:
            base_title += f" - {Path(self.map_filename).name}"
        max_title_w = max(80, toolbar_left - 20 - 16)
        if self.modified:
            suffix = " *"
            suffix_w = self.title_font.size(suffix)[0]
            title_text = ellipsize(base_title, self.title_font, max(40, max_title_w - suffix_w)) + suffix
        else:
            title_text = ellipsize(base_title, self.title_font, max_title_w)

        title_surface = self.title_font.render(title_text, True, self.title_color)
        title_rect = title_surface.get_rect(x=20, y=20)
        self._last_title_rect = title_rect
        self.screen.blit(title_surface, title_rect)

        for btn in self.toolbar_buttons.values():
            btn.draw(self.screen, hovered=btn.collidepoint(self._mouse_pos))

        # Draw keyboard shortcuts (localized strings already include key prefixes)
        shortcuts_x = 20
        shortcuts_y = 60
        shortcuts = [
            lang.get("map_editor.shortcuts.save", "Ctrl+S: Save"),
            f"Ctrl+Shift+S: {lang.get('map_editor.toolbar.save_as', 'Save As')}",
            f"Ctrl+Z/Y: {lang.get('map_editor.toolbar.undo', 'Undo')}/{lang.get('map_editor.toolbar.redo', 'Redo')}",
            lang.get("map_editor.shortcuts.grid", "G: Toggle Grid"),
            lang.get("map_editor.shortcuts.esc", "Esc: Exit"),
            "1-9: Tile",
            "+/-: Zoom",
            "Arrows/WASD/Wheel: Pan",
        ]

        current_x = shortcuts_x
        for shortcut in shortcuts:
            shortcut_surface = self.shortcut_font.render(shortcut, True, theme.TEXT_INSTRUCTION)
            if current_x + shortcut_surface.get_width() > screen_width - 20:
                break
            self.screen.blit(shortcut_surface, (current_x, shortcuts_y))
            current_x += shortcut_surface.get_width() + 18

        # Draw canvas
        self.canvas.draw(self.screen)

        # Draw palette
        self.palette.draw(self.screen)

        # Draw selected tile info (ellipsized to stay inside the right margin)
        selected_tile = self.palette.get_selected_tile()
        info_text = ellipsize(f"Selected: {selected_tile}", self.info_font, 250)
        info_surface = self.info_font.render(info_text, True, self.text_color)
        info_rect = info_surface.get_rect(x=screen_width - 270, y=20)
        self.screen.blit(info_surface, info_rect)

        # Draw transient save/validation status banner at bottom
        if self.status_message:
            if pygame.time.get_ticks() >= self.status_expires_at:
                self.status_message = None
            else:
                max_w = max(100, screen_width - 60)
                text = ellipsize(self.status_message, self.info_font, max_w)
                surf = self.info_font.render(text, True, self.status_color)
                banner_rect = surf.get_rect(x=20, bottom=self.screen.get_height() - 12)
                bg_rect = banner_rect.inflate(16, 8)
                pygame.draw.rect(self.screen, theme.PANEL_BG, bg_rect, border_radius=theme.BORDER_RADIUS_SMALL)
                pygame.draw.rect(self.screen, self.status_color, bg_rect, width=1, border_radius=theme.BORDER_RADIUS_SMALL)
                self.screen.blit(surf, banner_rect)

        pygame.display.flip()
