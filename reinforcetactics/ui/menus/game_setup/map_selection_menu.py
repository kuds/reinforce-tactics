"""Menu for selecting a map when starting a new game."""

from pathlib import Path

import pygame

from reinforcetactics.core.setup import is_startable_map
from reinforcetactics.ui import theme
from reinforcetactics.ui.components.list_panel import ScrollList
from reinforcetactics.ui.components.map_preview import MapPreviewGenerator
from reinforcetactics.ui.menus.game_setup.modes import GAME_MODE_PLAYER_COUNTS
from reinforcetactics.ui.menus.list_detail import ListDetailMenu
from reinforcetactics.ui.widgets.text import ellipsize
from reinforcetactics.utils.file_io import FileIO
from reinforcetactics.utils.fonts import get_font
from reinforcetactics.utils.language import get_language

# Row/preview metrics for this screen.
THUMBNAIL_SIZE = 45
PREVIEW_SIZE = 300


class MapSelectionMenu(ListDetailMenu):
    """Menu for selecting a map when starting a new game with visual previews."""

    LIST_FRACTION = 0.4
    ITEM_HEIGHT = 60
    EMPTY_HINT = "Select a map to preview"
    EMPTY_HINT_FONT_SIZE = theme.FONT_SIZE_HEADING

    def __init__(
        self,
        screen: pygame.Surface | None = None,
        maps_dir: str = "maps",
        game_mode: str | None = None,
        *,
        for_editor: bool = False,
    ) -> None:
        """
        Initialize map selection menu.

        Args:
            screen: Optional pygame surface. If None, creates its own.
            maps_dir: Directory containing map files
            game_mode: Optional game mode to filter maps (e.g., "1v1", "2v2")
            for_editor: Include unfinished layouts and terrain for saved scenarios.
        """
        super().__init__(screen, get_language().get("new_game.title", "Select Map"))
        self.maps_dir = maps_dir
        self.game_mode = game_mode
        self.available_maps: list[str] = []
        self.preview_generator = MapPreviewGenerator()
        self._load_maps(for_editor)
        self._setup_options()

        # Preload previews for better responsiveness
        self._preload_previews()

    def _load_maps(self, for_editor: bool) -> None:
        """List layouts on which every New Game seat can recruit its first unit."""
        self.available_maps = [] if for_editor else ["random"]
        modes = (self.game_mode,) if self.game_mode else tuple(GAME_MODE_PLAYER_COUNTS)
        for mode in modes:
            num_players = GAME_MODE_PLAYER_COUNTS.get(mode, 2)
            mode_dir = Path(self.maps_dir) / mode
            if not mode_dir.is_dir():
                continue
            for path in sorted(mode_dir.glob("*.csv")):
                map_file = str(path)
                if not for_editor:
                    # New Game starts with an empty board, so the map must fit
                    # the mode's seats and let each of them recruit. Saved
                    # scenarios can supply armies even on a layout with no
                    # production; those layouts stay editable.
                    map_data = FileIO.load_map(map_file)
                    if map_data is None or not is_startable_map(map_data, num_players):
                        continue
                self.available_maps.append(map_file)

    def _setup_options(self) -> None:
        """Setup menu options for available maps."""
        for map_file in self.available_maps:
            # Use MapPreviewGenerator to format display names
            if map_file == "random":
                display_name = get_language().get("new_game.random_map", "Random Map")
            else:
                _, metadata = self.preview_generator.generate_preview(map_file, THUMBNAIL_SIZE, THUMBNAIL_SIZE)
                display_name = metadata.get("name", Path(map_file).name)
                if self.game_mode is None:
                    mode_tag = Path(map_file).parent.name
                    if mode_tag in GAME_MODE_PLAYER_COUNTS:
                        display_name = f"[{mode_tag}] {display_name}"

            def make_callback(m: str = map_file) -> str:
                return m

            self.add_option(display_name, make_callback)

        self.add_option(get_language().get("common.back", "Back"), lambda: None)

    def _preload_previews(self) -> None:
        """Preload map previews for better responsiveness."""
        for map_file in self.available_maps:
            if map_file != "random":
                # The option already loaded the thumbnail. Cache the detail panel too.
                self.preview_generator.generate_preview(map_file, PREVIEW_SIZE, PREVIEW_SIZE)

    def _detail_items(self) -> list:
        """The maps backing the detail panel (Back has no detail)."""
        return self.available_maps

    def _draw_row_content(self, index: int, item_rect: pygame.Rect, text: str, text_color) -> None:
        """Thumbnail plus label; the Back row has no corresponding map."""
        map_file = self.available_maps[index] if index < len(self.available_maps) else None

        if map_file and map_file != "random":
            thumbnail, _ = self.preview_generator.generate_preview(map_file, THUMBNAIL_SIZE, THUMBNAIL_SIZE)
            if thumbnail:
                thumb_x = item_rect.x + 5
                thumb_y = item_rect.y + (item_rect.height - THUMBNAIL_SIZE) // 2
                self.screen.blit(thumbnail, (thumb_x, thumb_y))
                thumb_rect = pygame.Rect(thumb_x, thumb_y, THUMBNAIL_SIZE, THUMBNAIL_SIZE)
                pygame.draw.rect(self.screen, theme.FRAME_BORDER, thumb_rect, width=1)

        # Offset the label past the thumbnail column so every row's text
        # starts on the same vertical line, ellipsizing so long names cannot
        # spill past the left panel border into the detail panel.
        text_font = get_font(theme.FONT_SIZE_SUBHEADING)
        text_x = item_rect.x + THUMBNAIL_SIZE + 15
        max_label_width = max(20, item_rect.right - text_x - 10)
        label = ellipsize(text, text_font, max_label_width)
        text_surface = text_font.render(label, True, text_color)
        text_rect = text_surface.get_rect(midleft=(text_x, item_rect.centery))
        self.screen.blit(text_surface, text_rect)

    def _draw_detail_content(self, panel_rect: pygame.Rect, active_index: int) -> None:
        """Draw the preview and details panel."""
        map_file = self.available_maps[active_index]

        preview, metadata = self.preview_generator.generate_preview(map_file, PREVIEW_SIZE, PREVIEW_SIZE)

        if not preview or not metadata:
            # "Random Map" has nothing to render; say so rather than leaving
            # the panel blank.
            placeholder_font = get_font(theme.FONT_SIZE_HEADING)
            ScrollList.draw_empty_hint(self.screen, panel_rect, "No preview available", placeholder_font)
            return

        # Draw preview image (clamped to panel width/height on compact screens)
        preview_size = min(PREVIEW_SIZE, panel_rect.width - 40, max(120, panel_rect.height - 170))
        if preview.get_size() != (preview_size, preview_size):
            preview = pygame.transform.scale(preview, (preview_size, preview_size))
        preview_x = panel_rect.x + (panel_rect.width - preview_size) // 2
        preview_y = panel_rect.y + 20
        self.screen.blit(preview, (preview_x, preview_y))

        # Draw border around preview
        preview_rect = pygame.Rect(preview_x, preview_y, preview_size, preview_size)
        pygame.draw.rect(self.screen, theme.FRAME_BORDER, preview_rect, width=theme.BORDER_WIDTH_HOVER)

        # Draw metadata below preview
        info_y = preview_y + preview_size + 20
        info_x = panel_rect.x + 20
        max_detail_width = max(40, panel_rect.width - 40)

        info_font = get_font(theme.FONT_SIZE_SUBHEADING)
        label_font = get_font(theme.FONT_SIZE_BODY)

        # Map name
        name_text = ellipsize(str(metadata["name"]), info_font, max_detail_width)
        name_surface = info_font.render(name_text, True, self.title_color)
        self.screen.blit(name_surface, (info_x, info_y))
        info_y += 35

        # Dimensions
        if metadata["width"] > 0:
            dim_text = f"Size: {metadata['width']}×{metadata['height']}"
            dim_surface = label_font.render(dim_text, True, self.text_color)
            self.screen.blit(dim_surface, (info_x, info_y))
            info_y += 28

        # Player count
        if metadata["player_count"] > 0:
            player_text = f"Players: {metadata['player_count']}"
            player_surface = label_font.render(player_text, True, self.text_color)
            self.screen.blit(player_surface, (info_x, info_y))
            info_y += 28

        # Difficulty
        if metadata.get("difficulty"):
            diff_text = f"Difficulty: {metadata['difficulty']}"
            diff_surface = label_font.render(diff_text, True, self.text_color)
            self.screen.blit(diff_surface, (info_x, info_y))
            info_y += 30

    def run(self) -> str | None:
        """
        Run map selection menu.

        Returns:
            Selected map path string, or None if cancelled
        """
        return super().run()
