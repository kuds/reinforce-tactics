"""Menu for loading saved games with enhanced preview and info."""

import json
import logging
import os
from typing import Any

import pygame

from reinforcetactics.ui import theme
from reinforcetactics.ui.assets import PLAYER_COLORS
from reinforcetactics.ui.components.map_preview import render_tile_grid
from reinforcetactics.ui.menus.in_game.confirmation_dialog import ConfirmationDialog
from reinforcetactics.ui.menus.list_detail import ListDetailMenu, draw_preview_or_placeholder
from reinforcetactics.ui.menus.save_load.utils import (
    as_dict,
    as_int,
    as_list,
    as_optional_int,
    as_player_count,
    extract_date_from_filename,
    map_display_name,
    mtime_or_zero,
    safe_player_display_name,
)
from reinforcetactics.ui.widgets.text import ellipsize
from reinforcetactics.utils.fonts import get_font
from reinforcetactics.utils.language import get_language

logger = logging.getLogger(__name__)


class LoadGameMenu(ListDetailMenu):
    """Menu for loading saved games with visual previews and info."""

    LIST_FRACTION = 0.55
    ITEM_HEIGHT = 50
    EMPTY_HINT = "Select a save to preview"

    def __init__(self, screen: pygame.Surface | None = None, saves_dir: str = "saves") -> None:
        """
        Initialize load game menu.

        Args:
            screen: Optional pygame surface. If None, creates its own.
            saves_dir: Directory containing save files
        """
        super().__init__(screen, get_language().get("load_game.title", "Load Game"))
        self.saves_dir = saves_dir
        self.save_files: list[str] = []
        self.save_metadata: dict[str, dict[str, Any]] = {}
        self._load_saves()
        self._setup_options()

        # Cache for map previews
        self._preview_cache: dict[str, pygame.Surface] = {}

    def _load_saves(self) -> None:
        """Load available save files and their metadata."""
        if os.path.exists(self.saves_dir):
            all_saves = []
            for f in os.listdir(self.saves_dir):
                if f.endswith(".json"):
                    filepath = os.path.join(self.saves_dir, f)
                    all_saves.append(filepath)

            # Sort by modification time (newest first)
            all_saves.sort(key=mtime_or_zero, reverse=True)
            self.save_files = all_saves

            # Load metadata for each save
            for filepath in self.save_files:
                self._load_save_metadata(filepath)

    def _load_save_metadata(self, filepath: str) -> None:
        """Load metadata from a save file.

        Never raises for a bad file. This runs for every file when the menu
        opens, so one save the menu can't parse (a JSON list, a list where
        a dict belongs, ...) used to crash Load Game; such a file now gets
        minimal "Unknown" metadata instead.
        """
        try:
            with open(filepath, encoding="utf-8") as f:
                data = json.load(f)
            self.save_metadata[filepath] = self._parse_save_metadata(data)
        except Exception as e:
            logger.warning("Could not read save metadata from %s: %s", filepath, e)
            self.save_metadata[filepath] = self._minimal_metadata(filepath)

    @staticmethod
    def _parse_save_metadata(data: Any) -> dict[str, Any]:
        """Extract the fields the menu draws, coerced to the types it expects."""
        if not isinstance(data, dict):
            raise ValueError(f"expected a JSON object, got {type(data).__name__}")

        # Parse timestamp (our format is "YYYY-MM-DD HH-MM-SS")
        timestamp_str = data.get("timestamp", "")
        if not isinstance(timestamp_str, str):
            timestamp_str = ""
        date_str = timestamp_str.split(" ")[0] if timestamp_str else "Unknown"

        # Get player info
        num_players = as_player_count(data.get("num_players"))
        player_configs = as_list(data.get("player_configs"))
        player_names = {f"player{i + 1}": safe_player_display_name(player_configs, i) for i in range(max(2, num_players))}

        # Get turn info
        turn_number = as_int(data.get("turn_number"), 0)
        current_player = as_int(data.get("current_player"), 1)

        # Get gold for each player. JSON serializes dict keys as strings, so
        # convert them back to ints, skipping any that aren't numbers.
        player_gold: dict[int, int | float] = {}
        for key, gold in as_dict(data.get("player_gold")).items():
            try:
                player_num = int(key)
            except (TypeError, ValueError):
                continue
            is_number = isinstance(gold, (int, float)) and not isinstance(gold, bool)
            player_gold[player_num] = gold if is_number else 0

        # Get map info ("map_file": null means a random map)
        map_file = data.get("map_file")
        map_name = map_display_name(map_file)

        # Count units per player
        units = [unit for unit in as_list(data.get("units")) if isinstance(unit, dict)]
        unit_counts: dict[int, int] = {}
        unit_types_per_player: dict[int, dict[str, int]] = {}
        total_health_per_player: dict[int, int] = {}

        for unit in units:
            player = as_int(unit.get("player"), 0)
            unit_type = unit.get("type", "W")
            if not isinstance(unit_type, str):
                unit_type = "?"
            health = as_int(unit.get("health"), 0)

            unit_counts[player] = unit_counts.get(player, 0) + 1

            if player not in unit_types_per_player:
                unit_types_per_player[player] = {}
            unit_types_per_player[player][unit_type] = unit_types_per_player[player].get(unit_type, 0) + 1

            if player not in total_health_per_player:
                total_health_per_player[player] = 0
            total_health_per_player[player] += health

        # Get tile data for preview
        tiles = [tile for tile in as_list(data.get("tiles")) if isinstance(tile, dict)]

        # Prefer full map_data grid when present so dimensions match fog_of_war_state
        raw_map_data = data.get("map_data")
        map_data: list[list[str]] = []
        if isinstance(raw_map_data, list) and raw_map_data and all(isinstance(row, list) for row in raw_map_data):
            map_data = [[str(cell) for cell in row] for row in raw_map_data]

        # Determine map dimensions from map_data if available, else from tiles
        if map_data:
            map_height = len(map_data)
            map_width = max((len(row) for row in map_data), default=0)
        else:
            map_width = 0
            map_height = 0
            for tile in tiles:
                map_width = max(map_width, as_int(tile.get("x"), 0) + 1)
                map_height = max(map_height, as_int(tile.get("y"), 0) + 1)

        fog_of_war = bool(data.get("fog_of_war", False))
        fog_of_war_state = as_dict(data.get("fog_of_war_state")) if fog_of_war else {}

        return {
            "date": date_str,
            "timestamp": timestamp_str,
            **player_names,
            "turn_number": turn_number,
            "current_player": current_player,
            "player_gold": player_gold,
            "map_name": map_name,
            "map_file": map_file if isinstance(map_file, str) else "",
            "map_data": map_data,
            "tiles": tiles,
            "units": units,
            "unit_counts": unit_counts,
            "unit_types_per_player": unit_types_per_player,
            "total_health_per_player": total_health_per_player,
            "map_width": map_width,
            "map_height": map_height,
            "game_over": bool(data.get("game_over", False)),
            "winner": as_optional_int(data.get("winner")),
            "num_players": num_players,
            "fog_of_war": fog_of_war,
            "fog_of_war_state": fog_of_war_state,
        }

    @staticmethod
    def _minimal_metadata(filepath: str) -> dict[str, Any]:
        """Metadata for a save file that couldn't be read."""
        return {
            "date": extract_date_from_filename(os.path.basename(filepath)),
            "timestamp": "",
            "player1": "Player 1",
            "player2": "Player 2",
            "turn_number": 0,
            "current_player": 1,
            "player_gold": {},
            "map_name": "Unknown",
            "map_file": "",
            "tiles": [],
            "units": [],
            "unit_counts": {},
            "unit_types_per_player": {},
            "total_health_per_player": {},
            "map_width": 0,
            "map_height": 0,
            "game_over": False,
            "winner": None,
            "num_players": 2,
            "fog_of_war": False,
            "fog_of_war_state": {},
        }

    @staticmethod
    def _is_fow_masked(metadata: dict[str, Any]) -> bool:
        """Whether this save's preview and opponent stats must be hidden under Fog of War."""
        return bool(metadata.get("fog_of_war", False) and not metadata.get("game_over", False))

    def _get_display_name(self, filepath: str) -> str:
        """Get user-friendly display name for a save."""
        metadata = self.save_metadata.get(filepath, {})
        date = metadata.get("date", "Unknown")
        p1 = metadata.get("player1", "P1")
        p2 = metadata.get("player2", "P2")

        # Truncate long player names
        max_name_len = 12
        if len(p1) > max_name_len:
            p1 = p1[: max_name_len - 2] + ".."
        if len(p2) > max_name_len:
            p2 = p2[: max_name_len - 2] + ".."

        game_over = metadata.get("game_over", False)
        base = f"{date} - {p1} vs {p2}"
        if metadata.get("fog_of_war", False):
            base += " [FOW]"
        if game_over:
            base += " [END]"
        return base

    def _setup_options(self) -> None:
        """Setup menu options for available save files."""
        if not self.save_files:
            lang = get_language()
            self.add_option(lang.get("load_game.no_saves", "No saved games found"), lambda: None, enabled=False)
        else:
            for save_file in self.save_files:
                display_name = self._get_display_name(save_file)

                def make_callback(p: str = save_file) -> str:
                    return p

                self.add_option(display_name, make_callback)

        self.add_option(get_language().get("common.back", "Back"), lambda: None)

    def _detail_items(self) -> list:
        """The saves backing the detail panel (Back has no detail)."""
        return self.save_files

    @staticmethod
    def _parse_viewer_visibility(
        metadata: dict[str, Any], viewer: int, map_width: int, map_height: int
    ) -> tuple[list[str] | None, dict[tuple[int, int], int | None]]:
        """Extract visibility rows and remembered structure owners for ``viewer`` safely."""
        fow_state = as_dict(metadata.get("fog_of_war_state"))
        viewer_state = as_dict(fow_state.get(str(viewer)))
        raw_rows = viewer_state.get("state")
        rows: list[str] | None = None
        if (
            isinstance(raw_rows, list)
            and len(raw_rows) == map_height
            and all(isinstance(r, str) and len(r) == map_width for r in raw_rows)
        ):
            rows = raw_rows

        remembered_owners: dict[tuple[int, int], int | None] = {}
        for entry in as_list(viewer_state.get("last_seen_structures")):
            if not isinstance(entry, dict):
                continue
            sx = as_optional_int(entry.get("x"))
            sy = as_optional_int(entry.get("y"))
            if sx is not None and sy is not None:
                remembered_owners[(sx, sy)] = as_optional_int(entry.get("owner"))

        return rows, remembered_owners

    def _generate_save_map_preview(self, filepath: str, width: int, height: int) -> pygame.Surface | None:
        """Generate a map preview from save's tile data."""
        cache_key = f"{filepath}_{width}_{height}"
        if cache_key in self._preview_cache:
            return self._preview_cache[cache_key]

        metadata = self.save_metadata.get(filepath, {})
        tiles = metadata.get("tiles", [])
        map_data = metadata.get("map_data", [])
        units = metadata.get("units", [])
        map_width = metadata.get("map_width", 0)
        map_height = metadata.get("map_height", 0)

        if (not tiles and not map_data) or map_width == 0 or map_height == 0:
            return None

        try:
            fow_masked = self._is_fow_masked(metadata)
            viewer = metadata.get("current_player", 1)
            vis_rows: list[str] | None = None
            remembered_owners: dict[tuple[int, int], int | None] = {}
            if fow_masked:
                vis_rows, remembered_owners = self._parse_viewer_visibility(metadata, viewer, map_width, map_height)

            tile_grid: dict[tuple[int, int], dict[str, Any]] = {}
            for tile in tiles:
                x, y = as_int(tile.get("x"), 0), as_int(tile.get("y"), 0)
                tile_grid[(x, y)] = tile

            grid_codes: list[list[str]] = []
            for y in range(map_height):
                row_codes: list[str] = []
                for x in range(map_width):
                    tile_data = tile_grid.get((x, y))
                    if tile_data is not None:
                        tile_type = tile_data.get("type", "p")
                        tile_player = tile_data.get("player")
                    elif map_data and y < len(map_data) and x < len(map_data[y]):
                        raw_code = str(map_data[y][x])
                        tile_type = raw_code.split("_", 1)[0] if "_" in raw_code else raw_code
                        tile_player = None
                    else:
                        tile_type = "p"
                        tile_player = None
                    row_codes.append(f"{tile_type}_{tile_player}" if tile_player else str(tile_type))
                grid_codes.append(row_codes)

            normalized_units = [
                {"x": as_int(u.get("x"), 0), "y": as_int(u.get("y"), 0), "player": as_int(u.get("player"), 1)}
                for u in units
                if isinstance(u, dict)
            ]

            preview = render_tile_grid(
                grid_codes,
                width,
                height,
                units=normalized_units,
                fow_masked=fow_masked,
                visibility=vis_rows,
                remembered_owners=remembered_owners,
                viewer=viewer,
            )
            if preview is None:
                return None

            self._preview_cache[cache_key] = preview
            return preview

        except Exception:
            return None

    def _draw_row_content(self, index: int, item_rect, text: str, text_color) -> None:
        """A single ellipsized label line."""
        text_font = get_font(theme.FONT_SIZE_BODY)
        # Ellipsize rather than hard-clipping: a chopped glyph reads as a
        # rendering glitch, "..." reads as "there is more".
        label = ellipsize(text, text_font, item_rect.width - 20)
        text_surface = text_font.render(label, True, text_color)
        text_rect = text_surface.get_rect(midleft=(item_rect.x + 10, item_rect.centery))
        self.screen.blit(text_surface, text_rect)

    def _draw_detail_content(self, panel_rect, active_index: int) -> None:
        """Draw the preview and details panel (compact layout for 3-4 player saves)."""
        filepath = self.save_files[active_index]
        metadata = self.save_metadata.get(filepath, {})
        num_players = metadata.get("num_players", 2)
        compact = num_players > 2 or panel_rect.height < 520

        # Generate and draw map preview (scaled down for 3-4 player saves so
        # every player's stats and the Saved date stay inside panel_rect).
        max_preview = 145 if compact else 220
        height_cap = panel_rect.height // 4 if compact else panel_rect.height // 3
        preview_size = max(72, min(max_preview, panel_rect.width - 40, height_cap))
        preview = self._generate_save_map_preview(filepath, preview_size, preview_size)

        preview_x = panel_rect.x + (panel_rect.width - preview_size) // 2
        preview_y = panel_rect.y + (10 if compact else 15)

        draw_preview_or_placeholder(self.screen, preview, preview_x, preview_y, preview_size)

        # Draw metadata below preview
        info_y = preview_y + preview_size + (12 if compact else 20)
        info_x = panel_rect.x + 20
        max_w = max(60, panel_rect.width - 40)
        line_spacing = 20 if compact else 26

        # Title: Map Name
        title_font = get_font(theme.FONT_SIZE_LABEL if compact else theme.FONT_SIZE_BODY)
        map_name = ellipsize(str(metadata.get("map_name", "Unknown Map")), title_font, max_w)
        title_surface = title_font.render(map_name, True, self.title_color)
        self.screen.blit(title_surface, (info_x, info_y))
        info_y += title_font.get_height() + (4 if compact else 8)

        # Info lines
        info_font = get_font(theme.FONT_SIZE_CAPTION if compact else theme.FONT_SIZE_LABEL)
        small_font = get_font(theme.FONT_SIZE_CAPTION)
        label_color = theme.TEXT_INSTRUCTION
        value_color = theme.TEXT

        # Game status
        lang = get_language()
        game_over = metadata.get("game_over", False)
        winner = metadata.get("winner")

        status_label = info_font.render("Status: ", True, label_color)
        self.screen.blit(status_label, (info_x, info_y))

        if game_over:
            status_text = lang.get("load_game.status_completed", "Completed")
            status_color = theme.STATUS_INVALID
            status_value = info_font.render(status_text, True, status_color)
            self.screen.blit(status_value, (info_x + status_label.get_width(), info_y))
            info_y += line_spacing

            if winner:
                winner_label = info_font.render("Winner: ", True, label_color)
                winner_value = info_font.render(f"Player {winner}", True, PLAYER_COLORS.get(winner, value_color))
                self.screen.blit(winner_label, (info_x, info_y))
                self.screen.blit(winner_value, (info_x + winner_label.get_width(), info_y))
            else:
                draw_text = info_font.render(lang.get("game_over.draw", "Draw"), True, theme.RESULT_DRAW)
                self.screen.blit(draw_text, (info_x, info_y))
            info_y += line_spacing
        else:
            status_text = lang.get("load_game.status_in_progress", "In Progress")
            status_color = theme.STATUS_VALID
            status_value = info_font.render(status_text, True, status_color)
            self.screen.blit(status_value, (info_x + status_label.get_width(), info_y))
            info_y += line_spacing

        # Turn info (display 1-based to match HUD, GameOverMenu, and ReplayPlayer)
        turn_number = metadata.get("turn_number", 0)
        current_player = metadata.get("current_player", 1)
        turn_label = info_font.render("Turn: ", True, label_color)
        turn_value = info_font.render(f"{turn_number + 1}", True, value_color)
        current_label = info_font.render(f"  (P{current_player}'s turn)", True, PLAYER_COLORS.get(current_player, value_color))
        self.screen.blit(turn_label, (info_x, info_y))
        self.screen.blit(turn_value, (info_x + turn_label.get_width(), info_y))
        self.screen.blit(current_label, (info_x + turn_label.get_width() + turn_value.get_width(), info_y))
        info_y += line_spacing

        # Number of players (+ Fog of War badge when enabled)
        players_label = info_font.render("Players: ", True, label_color)
        players_value = info_font.render(str(num_players), True, value_color)
        self.screen.blit(players_label, (info_x, info_y))
        self.screen.blit(players_value, (info_x + players_label.get_width(), info_y))
        if metadata.get("fog_of_war", False):
            fow_text = lang.get("player_config.fog_of_war", "Fog of War")
            fow_surf = info_font.render(fow_text, True, theme.HUD_FOW_TEXT)
            fow_x = info_x + players_label.get_width() + players_value.get_width() + 14
            fow_rect = fow_surf.get_rect(topleft=(fow_x, info_y))
            fow_bg = fow_rect.inflate(8, 2)
            pygame.draw.rect(self.screen, theme.HUD_FOW_BG, fow_bg, border_radius=theme.BORDER_RADIUS_SMALL)
            pygame.draw.rect(self.screen, theme.HUD_FOW_BORDER, fow_bg, width=1, border_radius=theme.BORDER_RADIUS_SMALL)
            self.screen.blit(fow_surf, fow_rect)
        info_y += line_spacing

        # Draw separator
        sep_pad = 3 if compact else 5
        info_y += sep_pad
        pygame.draw.line(self.screen, theme.PANEL_BORDER, (info_x, info_y), (panel_rect.right - 20, info_y), 1)
        info_y += 6 if compact else 10

        # Player info with units and gold (hide opponent stats on in-progress FOW saves)
        player_gold = metadata.get("player_gold", {})
        unit_counts = metadata.get("unit_counts", {})
        unit_types_per_player = metadata.get("unit_types_per_player", {})
        fow_masked = self._is_fow_masked(metadata)

        for player_num in range(1, num_players + 1):
            player_color = PLAYER_COLORS.get(player_num, theme.TEXT_NEUTRAL)
            hide_stats = fow_masked and player_num != current_player

            # Player header
            player_name = str(metadata.get(f"player{player_num}", f"Player {player_num}"))
            p_label = info_font.render(f"P{player_num}: ", True, player_color)
            name_max = max(20, max_w - p_label.get_width())
            p_name = info_font.render(ellipsize(player_name, info_font, name_max), True, value_color)
            self.screen.blit(p_label, (info_x, info_y))
            self.screen.blit(p_name, (info_x + p_label.get_width(), info_y))
            info_y += line_spacing

            gold_str = "?" if hide_stats else f"{player_gold.get(player_num, 0)}"
            units_str = "?" if hide_stats else f"{unit_counts.get(player_num, 0)}"
            unit_types = {} if hide_stats else unit_types_per_player.get(player_num, {})
            breakdown_text = " ".join(f"{count}{utype}" for utype, count in sorted(unit_types.items()))

            if compact:
                # Combined single stat row for 3-4 player saves so all players + date fit
                gold_label = info_font.render("  Gold: ", True, label_color)
                gold_value = info_font.render(gold_str, True, theme.HUD_GOLD_TEXT)
                units_label = info_font.render("  Units: ", True, label_color)
                units_value = info_font.render(units_str, True, value_color)
                cursor_x = info_x
                for surf in (gold_label, gold_value, units_label, units_value):
                    self.screen.blit(surf, (cursor_x, info_y))
                    cursor_x += surf.get_width()
                if breakdown_text:
                    rem_w = panel_rect.right - 20 - (cursor_x + 6)
                    if rem_w > 24:
                        b_label = ellipsize(f"({breakdown_text})", small_font, rem_w)
                        b_surf = small_font.render(b_label, True, theme.TEXT_SUBTLE)
                        self.screen.blit(b_surf, (cursor_x + 6, info_y))
                info_y += line_spacing + 2
            else:
                # Gold
                gold_label = info_font.render("  Gold: ", True, label_color)
                gold_value = info_font.render(gold_str, True, theme.HUD_GOLD_TEXT)
                self.screen.blit(gold_label, (info_x, info_y))
                self.screen.blit(gold_value, (info_x + gold_label.get_width(), info_y))
                info_y += line_spacing

                # Unit count with breakdown
                units_label = info_font.render("  Units: ", True, label_color)
                units_value = info_font.render(units_str, True, value_color)
                self.screen.blit(units_label, (info_x, info_y))
                self.screen.blit(units_value, (info_x + units_label.get_width(), info_y))

                if breakdown_text:
                    bx = info_x + units_label.get_width() + units_value.get_width() + 10
                    rem_w = panel_rect.right - 20 - bx
                    if rem_w > 24:
                        b_label = ellipsize(f"({breakdown_text})", small_font, rem_w)
                        breakdown_surf = small_font.render(b_label, True, theme.TEXT_SUBTLE)
                        self.screen.blit(breakdown_surf, (bx, info_y + 2))

                info_y += line_spacing

        # Draw separator before date
        info_y += sep_pad
        pygame.draw.line(self.screen, theme.PANEL_BORDER, (info_x, info_y), (panel_rect.right - 20, info_y), 1)
        info_y += 6 if compact else 10

        # Date
        date = str(metadata.get("date", "Unknown"))
        date_label = info_font.render("Saved: ", True, label_color)
        date_max = max(20, max_w - date_label.get_width())
        date_value = info_font.render(ellipsize(date, info_font, date_max), True, value_color)
        self.screen.blit(date_label, (info_x, info_y))
        self.screen.blit(date_value, (info_x + date_label.get_width(), info_y))
        self._last_detail_bottom = info_y + date_value.get_height()

    def run(self) -> dict[str, Any] | None:
        """
        Run load game menu.

        Returns:
            Dict with loaded save data, or None if cancelled
        """
        while True:
            selected_path = super().run()

            if not selected_path:
                return None

            # Check if this is a completed game and warn the user
            metadata = self.save_metadata.get(selected_path, {})
            if metadata.get("game_over", False):
                lang = get_language()
                winner = metadata.get("winner")
                if winner:
                    message = f"Player {winner} won. Load anyway?"
                else:
                    message = "Game ended in a draw. Load anyway?"

                dialog = ConfirmationDialog(
                    self.screen,
                    lang.get("load_game.completed_title", "Completed Game"),
                    message,
                    confirm_text=lang.get("common.confirm", "Confirm"),
                    cancel_text=lang.get("common.cancel", "Cancel"),
                )
                if not dialog.run():
                    # User cancelled — reset and let them pick again
                    self.running = True
                    continue

            # Load the actual save data from the file. ValueError covers
            # JSONDecodeError and a non-UTF-8 file's UnicodeDecodeError.
            try:
                with open(selected_path, encoding="utf-8") as f:
                    save_data = json.load(f)
            except (OSError, ValueError) as e:
                print(f"Error loading save file: {e}")
                return None
            if not isinstance(save_data, dict):
                print(f"Error loading save file: {selected_path} is not a saved game")
                return None
            return save_data
