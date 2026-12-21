"""Shared base class for in-game tile-anchored overlay popup menus.

``UnitActionMenu`` and ``UnitPurchaseMenu`` draw the same modal chrome
(dimmed backdrop, framed panel anchored beside a map tile without covering
the right-hand HUD, title, close button, hover/keyboard selection, and
scrolling when a small map window cannot fit all rows). :class:`OverlayPopupMenu`
owns that shell once so both popups stay in sync.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pygame

from reinforcetactics.ui import theme, widgets
from reinforcetactics.ui.assets import TILE_SIZE
from reinforcetactics.ui.icons import get_arrow_down_icon, get_arrow_up_icon
from reinforcetactics.utils.fonts import get_display_font, get_font


class OverlayPopupMenu:
    """Base class for in-game tile-anchored overlay popups."""

    HEADER_HEIGHT = 50
    ITEM_HEIGHT = 35
    BUTTON_HEIGHT = 28
    BOTTOM_PADDING = 20
    MIN_WIDTH = 240
    HORIZONTAL_MARGIN = 15
    CLOSE_RESULT: dict[str, Any] = {"type": "close"}

    def __init__(
        self,
        screen: pygame.Surface,
        game_state: Any,
        anchor_tile: tuple[int, int],
        *,
        board_origin: tuple[int, int] = (0, 0),
        board_rect: pygame.Rect | None = None,
        anchor_screen_rect: pygame.Rect | None = None,
        title: str = "",
    ) -> None:
        self.screen = screen
        self.game_state = game_state
        self.anchor_tile = anchor_tile
        self.board_origin = board_origin
        self.board_rect = board_rect
        self.anchor_screen_rect = anchor_screen_rect
        self.title = title
        self.running = True

        # Colors (from shared theme)
        self.bg_color = theme.PANEL_BG
        self.text_color = theme.TEXT
        self.border_color = theme.BORDER

        # Fonts
        self.title_font = get_display_font(24)
        self.option_font = get_font(24)
        self.footer_font = get_font(theme.FONT_SIZE_HINT)

        # Navigation & hit-testing state
        self.interactive_elements: list[dict[str, Any]] = []
        self.hover_element: dict[str, Any] | None = None
        self.selected_index = 0
        self.scroll_offset = 0
        self.max_visible_items = 0
        self.menu_rect = pygame.Rect(0, 0, self.MIN_WIDTH, self.HEADER_HEIGHT + self.BOTTOM_PADDING)

        # Cached overlay surface to avoid per-frame allocation
        self._overlay = pygame.Surface((screen.get_width(), screen.get_height()), pygame.SRCALPHA)
        self._overlay.fill((0, 0, 0, 100))

    # -- subclass hooks ----------------------------------------------------

    def _item_count(self) -> int:
        """Total number of selectable rows."""
        raise NotImplementedError

    def _item_labels_for_width(self) -> Sequence[str]:
        """Row labels used to size the popup wide enough to avoid truncation."""
        return ()

    def _row_icon_width(self) -> int:
        """Extra horizontal space reserved inside each row button for an icon."""
        return 0

    def _build_row_element(self, index: int, button_rect: pygame.Rect) -> dict[str, Any]:
        """Return the ``interactive_elements`` entry for item ``index``."""
        raise NotImplementedError

    def _draw_row(self, screen: pygame.Surface, index: int, button_rect: pygame.Rect, is_hovered: bool) -> None:
        """Draw a single row button at ``button_rect``."""
        raise NotImplementedError

    def _activate_index(self, index: int) -> dict[str, Any] | None:
        """Handle Enter/click activation of item ``index``."""
        raise NotImplementedError

    def _on_element_clicked(self, element: dict[str, Any]) -> dict[str, Any] | None:
        """Handle clicking a non-close interactive element."""
        raise NotImplementedError

    def _handle_shortcut_key(self, event: pygame.event.Event) -> dict[str, Any] | None:
        """Optional subclass key shortcuts (letters, numbers, etc.)."""
        return None

    def _draw_footer(self, screen: pygame.Surface) -> None:
        """Optional compact footer drawn inside the bottom padding strip."""

    # -- geometry & layout -------------------------------------------------

    def _bounds_right(self) -> int:
        """Right boundary that the popup should stay left of (avoids covering HUD)."""
        if self.board_rect is not None and self.board_rect.width > 0:
            return min(self.screen.get_width(), self.board_rect.right)
        return self.screen.get_width()

    def _compute_menu_width(self) -> int:
        """Compute popup width so title and all row labels fit without truncation."""
        title_w = self.title_font.size(self.title)[0] if self.title else 0
        # Reserve space on both sides of centered title for the close button.
        needed_for_title = title_w + 2 * (widgets.CloseButton.SIZE + 18)

        max_label_w = 0
        for label in self._item_labels_for_width():
            max_label_w = max(max_label_w, self.option_font.size(label)[0])
        icon_extra = self._row_icon_width()
        # Button padding (2 * 10) + outer margins (2 * 15) + small safety margin
        needed_for_rows = max_label_w + icon_extra + 20 + 2 * self.HORIZONTAL_MARGIN + 8

        bounds_right = self._bounds_right()
        max_allowed = max(self.MIN_WIDTH, bounds_right - 20)
        return min(max(self.MIN_WIDTH, needed_for_title, needed_for_rows), max_allowed)

    def _calculate_menu_rect(self) -> None:
        """Calculate popup position, size, scroll capacity, and frame-0 hit rects."""
        item_count = self._item_count()
        menu_width = self._compute_menu_width()
        natural_height = self.HEADER_HEIGHT + item_count * self.ITEM_HEIGHT + self.BOTTOM_PADDING

        screen_height = self.screen.get_height()
        bounds_right = self._bounds_right()
        max_height = max(self.HEADER_HEIGHT + self.ITEM_HEIGHT + self.BOTTOM_PADDING, screen_height - 20)

        if natural_height <= max_height:
            menu_height = natural_height
            self.max_visible_items = item_count
        else:
            visible = max(1, (max_height - self.HEADER_HEIGHT - self.BOTTOM_PADDING) // self.ITEM_HEIGHT)
            self.max_visible_items = min(item_count, visible)
            menu_height = self.HEADER_HEIGHT + self.max_visible_items * self.ITEM_HEIGHT + self.BOTTOM_PADDING

        # Convert anchor tile to screen coordinates (supports zoomed/panned camera)
        if self.anchor_screen_rect is not None:
            anchor_screen_x = self.anchor_screen_rect.x
            anchor_screen_y = self.anchor_screen_rect.y
            anchor_tile_w = self.anchor_screen_rect.width
        else:
            anchor_screen_x = self.board_origin[0] + self.anchor_tile[0] * TILE_SIZE
            anchor_screen_y = self.board_origin[1] + self.anchor_tile[1] * TILE_SIZE
            anchor_tile_w = TILE_SIZE

        # Position menu to the right of the tile; flip left if it would cross bounds_right
        menu_x = anchor_screen_x + anchor_tile_w + 10
        menu_y = anchor_screen_y

        if menu_x + menu_width > bounds_right:
            menu_x = anchor_screen_x - menu_width - 10

        if menu_x + menu_width > bounds_right:
            menu_x = bounds_right - menu_width - 10

        if menu_y + menu_height > screen_height:
            menu_y = screen_height - menu_height - 10

        menu_x = max(10, menu_x)
        menu_y = max(10, menu_y)

        self.menu_rect = pygame.Rect(menu_x, menu_y, menu_width, menu_height)
        self._clamp_scroll()
        self._rebuild_interactive_elements()

    def _clamp_scroll(self) -> None:
        max_scroll = max(0, self._item_count() - self.max_visible_items)
        self.scroll_offset = max(0, min(self.scroll_offset, max_scroll))

    def _ensure_selected_visible(self) -> None:
        if self.max_visible_items <= 0:
            return
        if self.selected_index < self.scroll_offset:
            self.scroll_offset = self.selected_index
        elif self.selected_index >= self.scroll_offset + self.max_visible_items:
            self.scroll_offset = self.selected_index - self.max_visible_items + 1
        self._clamp_scroll()

    def _visible_range(self) -> tuple[int, int]:
        total = self._item_count()
        count = min(total, self.max_visible_items) if self.max_visible_items > 0 else total
        start = self.scroll_offset
        return start, min(total, start + count)

    def _close_button_rect(self) -> pygame.Rect:
        return pygame.Rect(
            self.menu_rect.right - widgets.CloseButton.SIZE - 10,
            self.menu_rect.y + 10,
            widgets.CloseButton.SIZE,
            widgets.CloseButton.SIZE,
        )

    def _row_rect(self, display_idx: int) -> pygame.Rect:
        return pygame.Rect(
            self.menu_rect.x + self.HORIZONTAL_MARGIN,
            self.menu_rect.y + self.HEADER_HEIGHT + display_idx * self.ITEM_HEIGHT,
            self.menu_rect.width - 2 * self.HORIZONTAL_MARGIN,
            self.BUTTON_HEIGHT,
        )

    def _rebuild_interactive_elements(self) -> None:
        """Populate ``self.interactive_elements`` for the current scroll window."""
        elements: list[dict[str, Any]] = [{"type": "close_button", "rect": self._close_button_rect()}]
        start, end = self._visible_range()
        for display_idx, item_idx in enumerate(range(start, end)):
            elements.append(self._build_row_element(item_idx, self._row_rect(display_idx)))
        self.interactive_elements = elements

    # -- input handling ----------------------------------------------------

    def handle_click(self, mouse_pos: tuple[int, int]) -> dict[str, Any] | None:
        """Handle mouse clicks; outside-panel or close-button returns ``CLOSE_RESULT``."""
        if not self.menu_rect.collidepoint(mouse_pos):
            return dict(self.CLOSE_RESULT)

        for element in self.interactive_elements:
            if element["rect"].collidepoint(mouse_pos):
                if element["type"] == "close_button":
                    return dict(self.CLOSE_RESULT)
                return self._on_element_clicked(element)

        return None

    def handle_mouse_motion(self, mouse_pos: tuple[int, int]) -> None:
        """Update hover state for buttons inside the popup."""
        self.hover_element = None
        for element in self.interactive_elements:
            if element["rect"].collidepoint(mouse_pos):
                self.hover_element = element
                break

    def handle_mousewheel(self, delta_y: int) -> None:
        """Scroll rows vertically when the popup overflows small windows."""
        if self._item_count() <= self.max_visible_items:
            return
        max_scroll = max(0, self._item_count() - self.max_visible_items)
        self.scroll_offset = max(0, min(max_scroll, self.scroll_offset - delta_y))
        self._rebuild_interactive_elements()

    def handle_keydown(self, event: pygame.event.Event) -> dict[str, Any] | None:
        """Handle Escape, Up/Down/Enter navigation, and subclass shortcuts."""
        if event.key == pygame.K_ESCAPE:
            return dict(self.CLOSE_RESULT)

        total = self._item_count()
        if event.key == pygame.K_UP and total > 0:
            self.selected_index = (self.selected_index - 1) % total
            self._ensure_selected_visible()
            self._rebuild_interactive_elements()
            return None
        if event.key == pygame.K_DOWN and total > 0:
            self.selected_index = (self.selected_index + 1) % total
            self._ensure_selected_visible()
            self._rebuild_interactive_elements()
            return None
        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            if 0 <= self.selected_index < total:
                return self._activate_index(self.selected_index)
            return None

        return self._handle_shortcut_key(event)

    # -- rendering ---------------------------------------------------------

    def draw(self, screen: pygame.Surface) -> None:
        """Draw modal backdrop, framed popup panel, rows, scroll cues, and footer."""
        # Keep overlay matched to surface size in case screen changed
        if self._overlay.get_size() != screen.get_size():
            self._overlay = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
            self._overlay.fill((0, 0, 0, 100))

        screen.blit(self._overlay, (0, 0))

        pygame.draw.rect(screen, self.bg_color, self.menu_rect, border_radius=10)
        pygame.draw.rect(screen, self.border_color, self.menu_rect, width=2, border_radius=10)

        if self.title:
            title_surface = self.title_font.render(self.title, True, self.text_color)
            close_left = self.menu_rect.right - widgets.CloseButton.SIZE - 14
            title_rect = title_surface.get_rect(centerx=self.menu_rect.centerx, y=self.menu_rect.y + 10)
            if title_rect.right > close_left:
                title_rect.left = self.menu_rect.x + self.HORIZONTAL_MARGIN
            screen.blit(title_surface, title_rect)

        close_rect = self._close_button_rect()
        close_button = widgets.CloseButton(close_rect.x, close_rect.y)
        is_close_hover = bool(self.hover_element and self.hover_element.get("type") == "close_button")
        close_button.draw(screen, hovered=is_close_hover)

        elements: list[dict[str, Any]] = [{"type": "close_button", "rect": close_button.rect}]
        start, end = self._visible_range()
        for display_idx, item_idx in enumerate(range(start, end)):
            button_rect = self._row_rect(display_idx)
            is_hovered = bool(self.hover_element and self.hover_element.get("rect") == button_rect)
            self._draw_row(screen, item_idx, button_rect, is_hovered)
            elements.append(self._build_row_element(item_idx, button_rect))

        self.interactive_elements = elements

        # Scroll indicators when rows overflow
        total = self._item_count()
        if start > 0:
            up_icon = get_arrow_up_icon(size=12, color=theme.HOVER)
            screen.blit(up_icon, (self.menu_rect.centerx - 6, self.menu_rect.y + self.HEADER_HEIGHT - 13))
        if end < total:
            down_icon = get_arrow_down_icon(size=12, color=theme.HOVER)
            screen.blit(down_icon, (self.menu_rect.centerx - 6, self.menu_rect.bottom - 14))

        self._draw_footer(screen)
