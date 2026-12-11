"""Map preview generator for creating thumbnails of maps."""

import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pygame

from reinforcetactics.rules import TileType
from reinforcetactics.ui import theme
from reinforcetactics.ui.assets import PLAYER_COLORS, TILE_COLORS
from reinforcetactics.utils.file_io import FileIO
from reinforcetactics.utils.fonts import get_font

# Mapping of terrain codes to display names
TERRAIN_DISPLAY_NAMES = {
    "p": "Plains",
    "o": "Ocean",
    "w": "Water",
    "m": "Mountain",
    "f": "Forest",
    "r": "Road",
    "t": "Tower",
    "h": "HQ",
    "b": "Building",
}


def get_tile_color(tile: str) -> tuple[int, int, int]:
    """
    Get the display color for a tile type code.

    Handles plain tiles (e.g., "p") and player-owned structures (e.g., "h_1", "b_2").

    Args:
        tile: Tile code (e.g., "p", "h_1", "b_2")

    Returns:
        RGB color tuple
    """
    if "_" in tile:
        parts = tile.split("_")
        base_type = parts[0]

        if len(parts) > 1 and parts[1].isdigit():
            player_num = int(parts[1])
            return PLAYER_COLORS.get(player_num, TILE_COLORS.get(base_type, (128, 128, 128)))

    return TILE_COLORS.get(tile, (128, 128, 128))


def render_tile_grid(
    grid: pd.DataFrame | np.ndarray | Sequence[Sequence[Any]],
    width: int,
    height: int,
    *,
    units: Sequence[Mapping[str, Any]] | None = None,
    fow_masked: bool = False,
    visibility: Sequence[str] | None = None,
    remembered_owners: Mapping[tuple[int, int], int | None] | None = None,
    viewer: int | None = None,
    fog_unexplored_color: tuple[int, int, int] = theme.FOG_UNEXPLORED,
) -> pygame.Surface | None:
    """Render a 2D tile-code grid into a ``(width, height)`` minimap surface.

    Shared by ``MapPreviewGenerator``, ``LoadGameMenu``, and
    ``ReplaySelectionMenu``. Uses a ``(H, W, 3)`` uint8 numpy buffer plus
    ``pygame.surfarray.make_surface`` and ``pygame.transform.scale`` instead of
    per-tile ``pygame.draw.rect`` / ``DataFrame.iloc`` loops.

    Args:
        grid: 2D grid of tile codes (DataFrame, ndarray, or nested sequence).
        width: Target surface width in pixels.
        height: Target surface height in pixels.
        units: Optional iterable of unit dicts with ``x``, ``y``, ``player``.
        fow_masked: When True, apply Fog of War masking using ``visibility``.
        visibility: Optional list of per-row visibility strings (``'0'``/``'1'``/``'2'``).
        remembered_owners: Optional ``(x, y) -> owner`` map for shrouded structures.
        viewer: Player number viewing a FOW-masked preview (units of this player stay visible).
        fog_unexplored_color: RGB color for unexplored tiles.

    Returns:
        Rendered ``pygame.Surface``, or ``None`` if the grid or target size is empty.
    """
    if width <= 0 or height <= 0:
        return None

    rows = grid.to_numpy() if isinstance(grid, pd.DataFrame) else grid
    map_height = len(rows)
    map_width = len(rows[0]) if map_height > 0 else 0
    if map_width <= 0 or map_height <= 0:
        return None

    rgb = np.empty((map_height, map_width, 3), dtype=np.uint8)
    color_cache: dict[str, tuple[int, int, int]] = {}
    remembered = remembered_owners or {}

    for y in range(map_height):
        row = rows[y]
        vis_row = visibility[y] if (fow_masked and visibility is not None and y < len(visibility)) else None
        for x in range(map_width):
            if fow_masked:
                vis_char = vis_row[x] if (vis_row is not None and x < len(vis_row)) else "0"
                if vis_char == "0":
                    rgb[y, x] = fog_unexplored_color
                    continue
            else:
                vis_char = "2"

            tile_code = str(row[x]) if x < len(row) else "p"
            if fow_masked and vis_char == "1":
                base_type = tile_code.split("_", 1)[0] if "_" in tile_code else tile_code
                if base_type in ("h", "b", "t"):
                    owner = remembered.get((x, y))
                    tile_code = f"{base_type}_{owner}" if owner else base_type

            color = color_cache.get(tile_code)
            if color is None:
                color = get_tile_color(tile_code)
                color_cache[tile_code] = color

            if fow_masked and vis_char == "1":
                rgb[y, x] = (color[0] // 2, color[1] // 2, color[2] // 2)
            else:
                rgb[y, x] = color

    # surfarray expects (width, height, 3) axis order
    base_surface = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
    preview = pygame.transform.scale(base_surface, (width, height))

    if units:
        tile_width = width / map_width
        tile_height = height / map_height
        radius = max(2, int(min(tile_width, tile_height) * 0.35))
        for unit in units:
            ux = int(unit.get("x", 0))
            uy = int(unit.get("y", 0))
            player = int(unit.get("player", 1))
            if fow_masked and player != viewer:
                is_visible = (
                    visibility is not None
                    and 0 <= uy < len(visibility)
                    and 0 <= ux < len(visibility[uy])
                    and visibility[uy][ux] == "2"
                )
                if not is_visible:
                    continue
            center_x = int((ux + 0.5) * tile_width)
            center_y = int((uy + 0.5) * tile_height)
            unit_color = PLAYER_COLORS.get(player, (255, 255, 255))
            pygame.draw.circle(preview, unit_color, (center_x, center_y), radius)
            pygame.draw.circle(preview, theme.PREVIEW_UNIT_OUTLINE, (center_x, center_y), radius, 1)

    return preview


class MapPreviewGenerator:
    """Generates visual previews and metadata for map files."""

    def __init__(self):
        """Initialize the map preview generator."""
        self._cache: dict[str, tuple[pygame.Surface, dict]] = {}

    def generate_preview(
        self, map_path: str, width: int = 150, height: int = 150, force_regenerate: bool = False
    ) -> tuple[pygame.Surface | None, dict]:
        """
        Generate a preview thumbnail and metadata for a map.

        Args:
            map_path: Path to the map CSV file
            width: Target width for the preview
            height: Target height for the preview
            force_regenerate: If True, regenerate even if cached

        Returns:
            Tuple of (pygame.Surface with preview, dict with metadata)
            Surface is None if generation fails
        """
        # Check cache
        cache_key = f"{map_path}_{width}_{height}"
        if not force_regenerate and cache_key in self._cache:
            return self._cache[cache_key]

        # Handle random map case
        if map_path == "random":
            metadata = {
                "name": "Random Map",
                "width": 0,
                "height": 0,
                "player_count": 0,
                "terrain_breakdown": {},
                "difficulty": "N/A",
            }
            # Create a simple preview for random map
            preview = pygame.Surface((width, height))
            preview.fill((50, 50, 50))

            # Draw question mark pattern
            font = get_font(int(height * 0.6))
            text = font.render("?", True, (200, 200, 200))
            text_rect = text.get_rect(center=(width // 2, height // 2))
            preview.blit(text, text_rect)

            self._cache[cache_key] = (preview, metadata)
            return preview, metadata

        # Load the raw (unpadded) map: UI padding inflates small maps to
        # the 20x20 minimum, which made the metadata report padded
        # dimensions/difficulty and left thumbnails mostly ocean.
        map_data = FileIO.load_map(map_path, for_ui=False)
        if map_data is None:
            return None, {}

        # Extract metadata
        metadata = self._extract_metadata(map_data, map_path)

        # Generate preview surface
        preview = self._render_preview(map_data, width, height)

        # Cache result
        self._cache[cache_key] = (preview, metadata)

        return preview, metadata

    def _extract_metadata(self, map_data: pd.DataFrame, map_path: str) -> dict:
        """
        Extract metadata from map data.

        Args:
            map_data: DataFrame containing map data
            map_path: Path to the map file (for name extraction)

        Returns:
            Dictionary with metadata
        """
        values = map_data.to_numpy()
        map_height, map_width = values.shape

        # Count terrain types and player structures
        terrain_counts: dict[str, int] = {}
        player_count = 0
        players_with_buildings: set[int] = set()

        for row in values:
            for cell in row:
                tile = str(cell)

                # Handle player structures (e.g., "h_1", "b_2")
                if "_" in tile:
                    parts = tile.split("_")
                    base_type = parts[0].strip()
                    if len(parts) > 1 and parts[1].strip().isdigit():
                        player_num = int(parts[1])
                        player_count = max(player_count, player_num)
                        if base_type == TileType.BUILDING.value:
                            players_with_buildings.add(player_num)

                        # Count as the base type with player prefix
                        terrain_name = TERRAIN_DISPLAY_NAMES.get(base_type, "Unknown")
                        terrain_counts[terrain_name] = terrain_counts.get(terrain_name, 0) + 1
                else:
                    # Map terrain codes to readable names
                    terrain_name = TERRAIN_DISPLAY_NAMES.get(tile, "Unknown")
                    terrain_counts[terrain_name] = terrain_counts.get(terrain_name, 0) + 1

        # Calculate percentages
        total_tiles = map_width * map_height
        terrain_breakdown = {}
        for terrain, count in terrain_counts.items():
            percentage = (count / total_tiles) * 100
            terrain_breakdown[terrain] = {"count": count, "percentage": percentage}

        # Calculate difficulty based on map complexity
        difficulty = self._calculate_difficulty(map_width, map_height, terrain_breakdown)

        # Format friendly name from filename
        filename = os.path.basename(map_path)
        friendly_name = self._format_display_name(filename)

        return {
            "name": friendly_name,
            "width": map_width,
            "height": map_height,
            "player_count": player_count,
            "players_with_buildings": sorted(players_with_buildings),
            "terrain_breakdown": terrain_breakdown,
            "difficulty": difficulty,
        }

    def _calculate_difficulty(self, width: int, height: int, terrain_breakdown: dict) -> str:
        """
        Calculate difficulty indicator based on map complexity.

        Args:
            width: Map width
            height: Map height
            terrain_breakdown: Terrain composition data

        Returns:
            Difficulty string: "Beginner", "Easy", "Medium", "Hard", "Expert"
        """
        # Base difficulty on map size
        total_tiles = width * height

        if total_tiles < 100:  # < 10x10
            return "Beginner"
        elif total_tiles < 150:  # < ~12x12
            return "Easy"
        elif total_tiles < 800:  # < ~28x28
            return "Medium"
        elif total_tiles < 1024:  # < 32x32
            return "Hard"
        else:
            return "Expert"

    def _format_display_name(self, filename: str) -> str:
        """
        Format a friendly display name from a filename.

        Args:
            filename: Original filename (e.g., "6x6_beginner.csv")

        Returns:
            Formatted name (e.g., "6×6 Beginner")
        """
        # Remove .csv extension
        name = os.path.splitext(filename)[0]

        # Replace underscores with spaces
        name = name.replace("_", " ")

        # Replace lowercase x with multiplication symbol in dimensions
        # Match patterns like "6x6" or "10x10"
        name = re.sub(r"(\d+)x(\d+)", r"\1×\2", name)

        # Capitalize each word
        name = " ".join(word.capitalize() for word in name.split())

        return name

    def _render_preview(self, map_data: pd.DataFrame, width: int, height: int) -> pygame.Surface:
        """
        Render a visual preview of the map.

        Args:
            map_data: DataFrame containing map data
            width: Target width for preview
            height: Target height for preview

        Returns:
            pygame.Surface with rendered preview
        """
        preview = render_tile_grid(map_data, width, height)
        if preview is None:
            fallback = pygame.Surface((width, height))
            fallback.fill((0, 0, 0))
            return fallback
        return preview

    def _get_tile_color(self, tile: str) -> tuple[int, int, int]:
        """Get the color for a tile type."""
        return get_tile_color(tile)

    def clear_cache(self):
        """Clear the preview cache."""
        self._cache.clear()
