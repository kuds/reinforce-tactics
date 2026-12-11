"""Main map editor class that coordinates all components."""

from pathlib import Path
from typing import Any

import pandas as pd
import pygame

from reinforcetactics.rules import MIN_MAP_SIZE
from reinforcetactics.ui import theme
from reinforcetactics.ui.menus.base import ScreenBootstrapMixin, drain_events
from reinforcetactics.ui.menus.game_setup.modes import mode_for_player_count
from reinforcetactics.ui.menus.map_editor.editor_canvas import EditorCanvas
from reinforcetactics.ui.menus.map_editor.tile_palette import TilePalette
from reinforcetactics.ui.widgets.text import ellipsize
from reinforcetactics.utils.file_io import FileIO
from reinforcetactics.utils.fonts import get_font
from reinforcetactics.utils.language import get_language

_STATUS_DURATION_MS = 5000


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

    def run(self) -> dict[str, Any] | None:
        """
        Run the map editor loop.

        Returns:
            Result dict or None
        """
        clock = pygame.time.Clock()

        # Clear any residual events (preserving QUIT)
        drain_events()

        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    if self._confirm_exit():
                        self._repost_quit_if_borrowed()
                        return {"type": "exit"}
                    continue

                self._handle_event(event)

            self.draw()
            clock.tick(theme.MENU_FRAMERATE)

        return None

    def _handle_event(self, event: pygame.event.Event) -> None:
        """
        Handle pygame event.

        Args:
            event: Pygame event
        """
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

    def _handle_keydown(self, event: pygame.event.Event) -> None:
        """
        Handle key down event.

        Args:
            event: Pygame event
        """
        mod = getattr(event, "mod", 0)
        ctrl_or_meta = bool(mod & (pygame.KMOD_CTRL | pygame.KMOD_META))

        # Handle Ctrl/Cmd shortcuts (using event.mod so Alt-Tab never leaves Ctrl stuck)
        if ctrl_or_meta:
            if event.key == pygame.K_s:
                self._save_map()
            elif event.key == pygame.K_n:
                # TODO: New map with confirmation if modified
                pass
            elif event.key == pygame.K_o:
                # TODO: Open map with confirmation if modified
                pass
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
        if self._is_panning and self._pan_last_pos is not None:
            dx = self._pan_last_pos[0] - event.pos[0]
            dy = self._pan_last_pos[1] - event.pos[1]
            self.canvas.handle_scroll(dx, dy)
            self._pan_last_pos = event.pos
            return

        self.canvas.handle_mouse_move(event.pos)

        # If painting and mouse is down, continue painting
        if self.canvas.is_painting and event.buttons[0]:  # Left button
            tile_code = self.palette.get_selected_tile()
            if self.canvas.handle_mouse_click(event.pos, tile_code):
                self.modified = True

    def _handle_mouse_down(self, event: pygame.event.Event) -> None:
        """
        Handle mouse button down event.

        Args:
            event: Pygame event
        """
        if event.button == 1:  # Left click
            # Check palette first
            if self.palette.handle_click(event.pos):
                return

            # Then check canvas for painting
            tile_code = self.palette.get_selected_tile()
            if self.canvas.handle_mouse_click(event.pos, tile_code):
                self.modified = True

        elif event.button == 2:  # Middle click - drag pan
            if self.canvas._is_over_canvas(event.pos):
                self._is_panning = True
                self._pan_last_pos = event.pos

        elif event.button == 3:  # Right click - erase
            if self.canvas.handle_mouse_click(event.pos, "p"):  # Replace with grass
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
            # Ask for filename (for now, use a default)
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

        # Check minimum size
        height, width = self.map_data.shape
        if width < MIN_MAP_SIZE or height < MIN_MAP_SIZE:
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
        self.screen.fill(self.bg_color)

        lang = get_language()
        screen_width = self.screen.get_width()

        # Draw title
        title_text = lang.get("map_editor.title", "Map Editor")
        if self.map_filename:
            title_text += f" - {Path(self.map_filename).name}"
        if self.modified:
            title_text += " *"

        title_surface = self.title_font.render(title_text, True, self.title_color)
        title_rect = title_surface.get_rect(x=20, y=20)
        self.screen.blit(title_surface, title_rect)

        # Draw keyboard shortcuts
        shortcuts_x = 20
        shortcuts_y = 60
        shortcuts = [
            f"[Ctrl+S] {lang.get('map_editor.shortcuts.save', 'Save')}",
            f"[G] {lang.get('map_editor.shortcuts.grid', 'Toggle Grid')}",
            f"[Esc] {lang.get('map_editor.shortcuts.esc', 'Exit')}",
            "[1-9] Quick tile select",
            "[+/-] Zoom",
            "[Arrows/WASD/Wheel] Pan",
        ]

        current_x = shortcuts_x
        for shortcut in shortcuts:
            shortcut_surface = self.shortcut_font.render(shortcut, True, theme.TEXT_INSTRUCTION)
            self.screen.blit(shortcut_surface, (current_x, shortcuts_y))
            current_x += shortcut_surface.get_width() + 20

        # Draw canvas
        self.canvas.draw(self.screen)

        # Draw palette
        self.palette.draw(self.screen)

        # Draw selected tile info
        selected_tile = self.palette.get_selected_tile()
        info_text = f"Selected: {selected_tile}"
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
