"""Dialog for creating a new map with custom dimensions."""

from typing import Any

import pygame

from reinforcetactics.rules import MIN_MAP_SIZE
from reinforcetactics.ui import theme
from reinforcetactics.ui.menus.base import Menu
from reinforcetactics.utils.fonts import get_font
from reinforcetactics.utils.language import get_language


class NewMapDialog(Menu):
    """Dialog for creating a new map with custom dimensions."""

    def __init__(self, screen: pygame.Surface | None = None) -> None:
        """
        Initialize the new map dialog.

        Args:
            screen: Optional pygame surface. If None, creates its own.
        """
        lang = get_language()
        super().__init__(screen, lang.get("map_editor.new_map_dialog.title", "Create New Map"))

        # Input fields ('width', 'height', 'players', or 'buttons')
        self.width_value = MIN_MAP_SIZE
        self.height_value = MIN_MAP_SIZE
        self.num_players = 2
        self.active_field = "width"
        self.field_rects: dict[str, pygame.Rect] = {}
        self.stepper_rects: list[tuple[str, int, pygame.Rect]] = []

        # Fonts
        self.label_font = get_font(theme.FONT_SIZE_HEADING)
        self.value_font = get_font(theme.FONT_SIZE_HEADING)
        self.info_font = get_font(theme.FONT_SIZE_BODY)

        # Colors
        self.active_color = theme.SELECTED
        self.inactive_color = theme.TEXT_PLACEHOLDER

        # Setup options
        self._setup_options()

    def _setup_options(self) -> None:
        """Setup menu options."""
        lang = get_language()
        self.add_option(lang.get("map_editor.new_map_dialog.create", "Create"), self._create)
        self.add_option(lang.get("common.cancel", "Cancel"), self._cancel)

    def _create(self) -> dict[str, Any]:
        """Create a new map with specified dimensions."""
        return {
            "width": max(self.width_value, MIN_MAP_SIZE),
            "height": max(self.height_value, MIN_MAP_SIZE),
            "num_players": self.num_players,
        }

    def _cancel(self) -> None:
        """Close the dialog without creating a map."""
        self.running = False
        return None

    def _adjust_field(self, field: str, delta: int) -> None:
        """Adjust one numeric field by ``delta`` within its legal bounds."""
        if field == "width":
            self.width_value = max(MIN_MAP_SIZE, min(100, self.width_value + delta))
        elif field == "height":
            self.height_value = max(MIN_MAP_SIZE, min(100, self.height_value + delta))
        elif field == "players":
            self.num_players = max(2, min(4, self.num_players + delta))

    def _options_y(self) -> int:
        """Y coordinate where the Create / Cancel buttons start."""
        return 180 + 80 * 3 + 60

    def _compute_option_rects(self) -> list[pygame.Rect]:
        """Compute Create / Cancel button rectangles using the same geometry as draw()."""
        screen_width = self.screen.get_width()
        start_y = self._options_y()
        spacing = 60
        padding_x = 40
        padding_y = 10

        max_text_width = 0
        row_height = self.option_font.get_height()
        for text, _ in self.options:
            text_surface = self.option_font.render(text, True, self.text_color)
            max_text_width = max(max_text_width, text_surface.get_width())
            row_height = max(row_height, text_surface.get_height())

        uniform_width = max_text_width + 2 * padding_x
        rects: list[pygame.Rect] = []
        for i in range(len(self.options)):
            row_y = start_y + i * spacing
            rects.append(
                pygame.Rect(
                    (screen_width - uniform_width) // 2,
                    row_y - padding_y,
                    uniform_width,
                    row_height + 2 * padding_y,
                )
            )
        return rects

    def _populate_option_rects(self) -> None:
        """Populate option_rects before the event loop starts."""
        self.option_rects = self._compute_option_rects()

    def handle_input(self, event: pygame.event.Event) -> Any | None:
        """
        Handle input events.

        Args:
            event: Pygame event

        Returns:
            Result of selected option callback, if any
        """
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_TAB:
                order = ("width", "height", "players", "buttons")
                idx = order.index(self.active_field) if self.active_field in order else 0
                step = -1 if (event.mod & pygame.KMOD_SHIFT) else 1
                self.active_field = order[(idx + step) % len(order)]
                return None

            if self.active_field in ("width", "height", "players"):
                if event.key in (pygame.K_UP, pygame.K_RIGHT):
                    self._adjust_field(self.active_field, 1)
                    return None
                if event.key in (pygame.K_DOWN, pygame.K_LEFT):
                    self._adjust_field(self.active_field, -1)
                    return None
                if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    return self._create()
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                # Trigger the currently selected button (Create or Cancel)
                if self.options and self._is_enabled(self.selected_index):
                    _, callback = self.options[self.selected_index]
                    return callback()

        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for field, delta, rect in self.stepper_rects:
                if rect.collidepoint(event.pos):
                    self.active_field = field
                    self._adjust_field(field, delta)
                    return None
            for field, rect in self.field_rects.items():
                if rect.collidepoint(event.pos):
                    self.active_field = field
                    return None

        # Handle menu navigation and mouse clicks for buttons
        return super().handle_input(event)

    def draw(self) -> None:
        """Draw the dialog."""
        self.screen.fill(self.bg_color)

        screen_width = self.screen.get_width()
        lang = get_language()

        # Draw title
        title_surface = self.title_font.render(self.title, True, self.title_color)
        title_rect = title_surface.get_rect(centerx=screen_width // 2, y=50)
        self.screen.blit(title_surface, title_rect)

        # Draw info text
        info_text = lang.get("map_editor.new_map_dialog.min_size", "Minimum size: {size}x{size}").format(size=MIN_MAP_SIZE)
        info_surface = self.info_font.render(info_text, True, self.text_color)
        info_rect = info_surface.get_rect(centerx=screen_width // 2, y=120)
        self.screen.blit(info_surface, info_rect)

        # Draw input fields
        start_y = 180
        spacing = 80
        self.field_rects = {}
        self.stepper_rects = []

        fields = [
            ("width", lang.get("map_editor.new_map_dialog.width", "Width:"), str(self.width_value)),
            ("height", lang.get("map_editor.new_map_dialog.height", "Height:"), str(self.height_value)),
            ("players", lang.get("map_editor.new_map_dialog.players", "Players:"), str(self.num_players)),
        ]
        for idx, (field_key, label, value) in enumerate(fields):
            self._draw_field(
                field_key,
                label,
                value,
                screen_width // 2,
                start_y + spacing * idx,
                self.active_field == field_key,
            )

        # Draw controls hint
        hint_text = "UP/DOWN or +/- to adjust, TAB to switch fields/buttons, ENTER to confirm, ESC to cancel"
        hint_surface = self.info_font.render(hint_text, True, theme.TEXT_INSTRUCTION)
        hint_rect = hint_surface.get_rect(centerx=screen_width // 2, y=start_y + spacing * 3)
        self.screen.blit(hint_surface, hint_rect)

        # Draw options (buttons)
        self._draw_options(self._options_y())

        pygame.display.flip()

    def _draw_field(self, field_key: str, label: str, value: str, center_x: int, y: int, is_active: bool) -> None:
        """
        Draw an input field with clickable - / + steppers.

        Args:
            field_key: Field identifier ('width', 'height', 'players')
            label: Field label
            value: Field value
            center_x: Center X position
            y: Y position
            is_active: Whether this field is active
        """
        color = self.active_color if is_active else self.inactive_color

        # Draw label
        label_surface = self.label_font.render(label, True, color)
        label_rect = label_surface.get_rect(right=center_x - 20, centery=y)
        self.screen.blit(label_surface, label_rect)

        # Minus stepper button
        btn_size = 34
        minus_rect = pygame.Rect(center_x + 12, y - btn_size // 2, btn_size, btn_size)
        pygame.draw.rect(self.screen, self.option_bg_color, minus_rect, border_radius=theme.BORDER_RADIUS_SMALL)
        pygame.draw.rect(self.screen, theme.PANEL_BORDER, minus_rect, 1, border_radius=theme.BORDER_RADIUS_SMALL)
        minus_surf = self.value_font.render("-", True, self.text_color)
        self.screen.blit(minus_surf, minus_surf.get_rect(center=minus_rect.center))
        self.stepper_rects.append((field_key, -1, minus_rect))

        # Draw value with background
        value_surface = self.value_font.render(value, True, self.text_color)
        bg_rect = pygame.Rect(
            minus_rect.right + 8, y - (value_surface.get_height() + 10) // 2, 72, value_surface.get_height() + 10
        )
        bg_color = self.option_bg_selected_color if is_active else self.option_bg_color
        pygame.draw.rect(self.screen, bg_color, bg_rect, border_radius=theme.BORDER_RADIUS_SMALL)

        if is_active:
            pygame.draw.rect(
                self.screen, color, bg_rect, width=theme.BORDER_WIDTH_HOVER, border_radius=theme.BORDER_RADIUS_SMALL
            )

        self.screen.blit(value_surface, value_surface.get_rect(center=bg_rect.center))
        self.field_rects[field_key] = bg_rect.union(label_rect)

        # Plus stepper button
        plus_rect = pygame.Rect(bg_rect.right + 8, y - btn_size // 2, btn_size, btn_size)
        pygame.draw.rect(self.screen, self.option_bg_color, plus_rect, border_radius=theme.BORDER_RADIUS_SMALL)
        pygame.draw.rect(self.screen, theme.PANEL_BORDER, plus_rect, 1, border_radius=theme.BORDER_RADIUS_SMALL)
        plus_surf = self.value_font.render("+", True, self.text_color)
        self.screen.blit(plus_surf, plus_surf.get_rect(center=plus_rect.center))
        self.stepper_rects.append((field_key, 1, plus_rect))

    def _draw_options(self, start_y: int) -> None:
        """
        Draw menu options (buttons).

        Args:
            start_y: Starting Y position for options
        """
        self.option_rects = self._compute_option_rects()
        buttons_focused = self.active_field == "buttons"

        for i, ((text, _), bg_rect) in enumerate(zip(self.options, self.option_rects)):
            is_selected = buttons_focused and i == self.selected_index
            is_hovered = i == self.hover_index

            # Choose colors
            if is_selected:
                text_color = self.selected_color
                bg_color = self.option_bg_selected_color
            elif is_hovered:
                text_color = self.hover_color
                bg_color = self.option_bg_hover_color
            else:
                text_color = self.text_color
                bg_color = self.option_bg_color

            pygame.draw.rect(self.screen, bg_color, bg_rect, border_radius=theme.BORDER_RADIUS)

            if is_selected or is_hovered:
                border_color = self.selected_color if is_selected else self.hover_color
                pygame.draw.rect(
                    self.screen, border_color, bg_rect, width=theme.BORDER_WIDTH_HOVER, border_radius=theme.BORDER_RADIUS
                )

            text_surface = self.option_font.render(text, True, text_color)
            self.screen.blit(text_surface, text_surface.get_rect(center=bg_rect.center))
