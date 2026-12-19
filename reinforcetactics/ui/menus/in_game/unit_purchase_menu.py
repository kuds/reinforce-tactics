"""In-game overlay menu for purchasing units on buildings."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

import pygame

from reinforcetactics.core.visibility import calculate_vision_radius
from reinforcetactics.rules import ALL_UNIT_TYPES
from reinforcetactics.ui import theme, widgets
from reinforcetactics.ui.menus.in_game.overlay_popup import OverlayPopupMenu
from reinforcetactics.ui.widgets.text import ellipsize
from reinforcetactics.utils.language import get_language

logger = logging.getLogger(__name__)


class UnitPurchaseMenu(OverlayPopupMenu):
    """In-game overlay menu for purchasing units on buildings."""

    CLOSE_RESULT = {"type": "close"}
    ICON_SIZE = 22
    ICON_SPACING = 6

    def __init__(
        self,
        screen: pygame.Surface,
        game_state: Any,
        building_pos: tuple[int, int],
        board_origin: tuple[int, int] = (0, 0),
        board_rect: pygame.Rect | None = None,
        icon_getter: Callable[[str, int, int], pygame.Surface | None] | None = None,
        anchor_screen_rect: pygame.Rect | None = None,
    ) -> None:
        """
        Initialize unit purchase menu.

        Args:
            screen: Pygame surface to draw on
            game_state: Game state object
            building_pos: (x, y) tuple of building position in grid coordinates
            board_origin: Top-left pixel offset of the logical board
            board_rect: Optional board rectangle used to avoid covering the HUD panel
            icon_getter: Optional ``(unit_type, player, size) -> Surface | None`` lookup
            anchor_screen_rect: Optional on-screen rect of the anchor tile (for camera/zoom)
        """
        self.building_pos = building_pos
        self._icon_getter = icon_getter

        # Unit types to display (filtered by enabled units)
        # Basic: Warrior, Mage, Cleric, Archer
        # Advanced: Knight, Rogue, Sorcerer, Barbarian
        self.unit_types = [ut for ut in ALL_UNIT_TYPES if ut in game_state.enabled_units]
        self._unit_icons: dict[str, pygame.Surface] = {}

        super().__init__(
            screen,
            game_state,
            building_pos,
            board_origin=board_origin,
            board_rect=board_rect,
            anchor_screen_rect=anchor_screen_rect,
            title=get_language().get("unit_purchase.title", "Purchase Unit"),
        )

        self._load_unit_icons()
        self._calculate_menu_rect()

    def _load_unit_icons(self) -> None:
        """Cache team-colored idle sprite icons for each available unit type."""
        if self._icon_getter is None:
            return
        current_player = self.game_state.current_player
        for unit_type in self.unit_types:
            try:
                icon = self._icon_getter(unit_type, current_player, self.ICON_SIZE)
            except Exception:
                icon = None
            if isinstance(icon, pygame.Surface):
                self._unit_icons[unit_type] = icon

    def _item_count(self) -> int:
        return len(self.unit_types)

    def _item_labels_for_width(self) -> Sequence[str]:
        return [self._row_label(ut) for ut in self.unit_types]

    def _row_label(self, unit_type: str) -> str:
        # Names, prices and stats are the game's own (engine_overrides can
        # change them), so the menu agrees with what create_unit charges.
        unit_data = self.game_state.unit_data[unit_type]
        return f"{unit_data['name']} - {unit_data['cost']}g"

    def _row_icon_width(self) -> int:
        return (self.ICON_SIZE + self.ICON_SPACING) if self._unit_icons else 0

    def _can_afford(self, unit_type: str) -> bool:
        current_player = self.game_state.current_player
        player_gold = self.game_state.player_gold[current_player]
        return bool(player_gold >= self.game_state.unit_data[unit_type]["cost"])

    def _build_row_element(self, index: int, button_rect: pygame.Rect) -> dict[str, Any]:
        unit_type = self.unit_types[index]
        return {
            "type": "unit_button",
            "rect": button_rect,
            "unit_type": unit_type,
            "disabled": not self._can_afford(unit_type),
        }

    def _draw_row(self, screen: pygame.Surface, index: int, button_rect: pygame.Rect, is_hovered: bool) -> None:
        unit_type = self.unit_types[index]
        can_afford = self._can_afford(unit_type)
        icon = self._unit_icons.get(unit_type)
        button = widgets.Button(
            button_rect,
            self._row_label(unit_type),
            self.option_font,
            style=widgets.MENU_OPTION_SMALL,
            enabled=can_afford,
            text_align="left",
            icon=icon,
            icon_spacing=self.ICON_SPACING,
        )
        button.draw(screen, hovered=is_hovered, selected=index == self.selected_index)

    def _focused_unit_type(self) -> str | None:
        if self.hover_element and self.hover_element.get("type") == "unit_button":
            return str(self.hover_element["unit_type"])
        if 0 <= self.selected_index < len(self.unit_types):
            return self.unit_types[self.selected_index]
        return None

    def _format_unit_stats(self, unit_type: str) -> str:
        data = self.game_state.unit_data[unit_type]
        atk = data["attack"]
        atk_text = f"{atk['adjacent']}/{atk['range']}" if isinstance(atk, dict) else str(atk)
        parts = [
            f"HP:{data['health']}",
            f"ATK:{atk_text}",
            f"DEF:{data['defence']}",
            f"MOV:{data['movement']}",
        ]
        if getattr(self.game_state, "fog_of_war", False):
            parts.append(f"VIS:{calculate_vision_radius(unit_type)}")
        return "  ".join(parts)

    def _draw_footer(self, screen: pygame.Surface) -> None:
        """Show a compact stat summary for the hovered/selected unit in the bottom strip."""
        # Don't collide with the scroll-down arrow when scrolled above the bottom.
        _start, end = self._visible_range()
        if end < len(self.unit_types):
            return
        unit_type = self._focused_unit_type()
        if not unit_type:
            return
        summary = self._format_unit_stats(unit_type)
        max_w = self.menu_rect.width - 2 * self.HORIZONTAL_MARGIN
        label = ellipsize(summary, self.footer_font, max_w)
        surface = self.footer_font.render(label, True, theme.TEXT_MUTED)
        rect = surface.get_rect(centerx=self.menu_rect.centerx, bottom=self.menu_rect.bottom - 4)
        screen.blit(surface, rect)

    def _activate_index(self, index: int) -> dict[str, Any] | None:
        return self._try_purchase(index)

    def _on_element_clicked(self, element: dict[str, Any]) -> dict[str, Any] | None:
        if element.get("type") == "unit_button" and not element.get("disabled"):
            unit_type = element["unit_type"]
            unit = self.game_state.create_unit(unit_type, self.building_pos[0], self.building_pos[1])
            if unit:
                return {"type": "unit_created", "unit": unit}
            logger.warning("Failed to create unit %s at %s", unit_type, self.building_pos)
        return None

    def _handle_shortcut_key(self, event: pygame.event.Event) -> dict[str, Any] | None:
        number_keys = (
            pygame.K_1,
            pygame.K_2,
            pygame.K_3,
            pygame.K_4,
            pygame.K_5,
            pygame.K_6,
            pygame.K_7,
            pygame.K_8,
        )
        for i, key in enumerate(number_keys):
            if event.key == key and i < len(self.unit_types):
                return self._try_purchase(i)
        return None

    def _try_purchase(self, index: int) -> dict[str, Any] | None:
        """
        Attempt to purchase a unit at the given index.

        Args:
            index: Index into self.unit_types

        Returns:
            Dict with action result, or None if purchase failed
        """
        unit_type = self.unit_types[index]
        if not self._can_afford(unit_type):
            return None

        unit = self.game_state.create_unit(unit_type, self.building_pos[0], self.building_pos[1])
        if unit:
            return {"type": "unit_created", "unit": unit}
        return None
