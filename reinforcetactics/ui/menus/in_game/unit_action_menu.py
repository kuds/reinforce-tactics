"""In-game overlay menu for unit actions during gameplay."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pygame

from reinforcetactics.ui import widgets
from reinforcetactics.ui.menus.in_game.overlay_popup import OverlayPopupMenu
from reinforcetactics.utils.language import get_language


class UnitActionMenu(OverlayPopupMenu):
    """In-game overlay menu for unit actions."""

    CLOSE_RESULT = {"type": "cancel"}

    def __init__(
        self,
        screen: pygame.Surface,
        game_state: Any,
        unit: Any,
        board_origin: tuple[int, int] = (0, 0),
        board_rect: pygame.Rect | None = None,
        anchor_screen_rect: pygame.Rect | None = None,
    ) -> None:
        """
        Initialize unit action menu.

        Args:
            screen: Pygame surface to draw on
            game_state: Game state object
            unit: The unit to show actions for
            board_origin: Top-left pixel offset of the logical board
            board_rect: Optional board rectangle used to avoid covering the HUD panel
            anchor_screen_rect: Optional on-screen rect of the anchor tile (for camera/zoom)
        """
        self.unit = unit
        super().__init__(
            screen,
            game_state,
            (unit.x, unit.y),
            board_origin=board_origin,
            board_rect=board_rect,
            anchor_screen_rect=anchor_screen_rect,
            title=get_language().get("unit_action.title", "Unit Actions"),
        )
        self.actions = self._calculate_available_actions()
        self._calculate_menu_rect()

    def _calculate_available_actions(self) -> list[dict[str, Any]]:
        """
        Calculate which actions are available for this unit.

        Returns:
            List of action dictionaries with 'name', 'key', 'type', and optionally 'targets'
        """
        actions: list[dict[str, Any]] = []
        lang = get_language()

        # Targets come from the engine's legal-action set, filtered to this
        # unit, so the menu offers exactly what GameState will carry out:
        # fog-of-war attackability, paralyze range and cooldown, and the
        # heal/cure/buff rules all live in one place. Hand-built target lists
        # drifted from the engine (review pygame-9, critic-integration-2),
        # and once the engine started refusing illegal actions the drift
        # meant offered options that did nothing.
        legal = self.game_state.get_legal_actions(player=self.unit.player)

        def targets_for(kind: str, actor_key: str) -> list[Any]:
            return [a["target"] for a in legal.get(kind, []) if a[actor_key] is self.unit]

        for kind, actor_key, i18n_key, fallback, key in (
            ("attack", "attacker", "unit_action.attack", "Attack (A)", "a"),
            ("paralyze", "paralyzer", "unit_action.paralyze", "Paralyze (P)", "p"),
            ("heal", "healer", "unit_action.heal", "Heal (H)", "h"),
            ("cure", "curer", "unit_action.cure", "Cure (C)", "c"),
            ("haste", "sorcerer", "unit_action.haste", "Haste (T)", "t"),
            ("defence_buff", "sorcerer", "unit_action.defence_buff", "Defence Buff (D)", "d"),
            ("attack_buff", "sorcerer", "unit_action.attack_buff", "Attack Buff (B)", "b"),
        ):
            targets = targets_for(kind, actor_key)
            if targets:
                actions.append({"name": lang.get(i18n_key, fallback), "key": key, "type": kind, "targets": targets})

        # Capture - only if the engine would accept a seize here
        if any(a["unit"] is self.unit for a in legal.get("seize", [])):
            actions.append(
                {"name": lang.get("unit_action.capture", "Capture (S)"), "key": "s", "type": "capture", "targets": None}
            )

        # Cancel Move - only if the unit has moved this action and the engine
        # would undo it (a fog-of-war ambush spends the move for good)
        if self.game_state.can_cancel_move(self.unit):
            actions.append(
                {
                    "name": lang.get("unit_action.cancel_move", "Cancel Move (M)"),
                    "key": "m",
                    "type": "cancel_move",
                    "targets": None,
                }
            )

        # Wait/End Turn - always available
        actions.append(
            {"name": lang.get("unit_action.wait", "Wait/End Turn (W)"), "key": "w", "type": "wait", "targets": None}
        )

        return actions

    def _item_count(self) -> int:
        return len(self.actions)

    def _item_labels_for_width(self) -> Sequence[str]:
        return [a["name"] for a in self.actions]

    def _build_row_element(self, index: int, button_rect: pygame.Rect) -> dict[str, Any]:
        return {"type": "action_button", "rect": button_rect, "action": self.actions[index]}

    def _draw_row(self, screen: pygame.Surface, index: int, button_rect: pygame.Rect, is_hovered: bool) -> None:
        action = self.actions[index]
        button = widgets.Button(
            button_rect,
            action["name"],
            self.option_font,
            style=widgets.MENU_OPTION_SMALL,
            text_align="left",
        )
        button.draw(screen, hovered=is_hovered, selected=index == self.selected_index)

    def _activate_index(self, index: int) -> dict[str, Any] | None:
        return {"type": "action_selected", "action": self.actions[index]}

    def _on_element_clicked(self, element: dict[str, Any]) -> dict[str, Any] | None:
        if element.get("type") == "action_button":
            return {"type": "action_selected", "action": element["action"]}
        return None

    def _handle_shortcut_key(self, event: pygame.event.Event) -> dict[str, Any] | None:
        key_char = pygame.key.name(event.key).lower()
        for action in self.actions:
            if action["key"] == key_char:
                return {"type": "action_selected", "action": action}
        return None
