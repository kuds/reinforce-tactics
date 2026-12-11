"""Reusable button widgets.

A :class:`Button` owns its rect, label, and a :class:`ButtonStyle`, and
renders all visual states (normal / hovered / selected / disabled) the same
way on every screen. Menus remain in charge of input: they decide when a
button is hovered or clicked (usually via ``rect.collidepoint``) and pass
the state into :meth:`Button.draw`.
"""

from dataclasses import dataclass
from typing import Any, Self

import pygame

from reinforcetactics.ui import theme
from reinforcetactics.ui.widgets.text import ellipsize

Color = tuple[int, int, int]


@dataclass(frozen=True)
class ButtonStyle:
    """Visual style for a button. Instances are shared and immutable."""

    bg: Color = theme.OPTION_BG
    bg_hover: Color = theme.OPTION_BG_HOVER
    bg_disabled: Color = theme.OPTION_BG_DISABLED
    text_color: Color = theme.TEXT
    text_hover_color: Color = theme.TEXT
    text_disabled_color: Color = theme.TEXT_DISABLED
    border_color: Color | None = None
    border_hover_color: Color | None = theme.HOVER
    border_radius: int = theme.BORDER_RADIUS
    border_width: int = 1
    border_hover_width: int = theme.BORDER_WIDTH_HOVER


# Shared styles. Dialog action buttons use the theme's semantic colors;
# MENU_OPTION is the neutral style used by overlay menus and config screens.
MENU_OPTION = ButtonStyle(text_hover_color=theme.HOVER)
MENU_OPTION_SMALL = ButtonStyle(text_hover_color=theme.HOVER, border_radius=theme.BORDER_RADIUS_SMALL)
PANEL_BUTTON = ButtonStyle(border_color=theme.PANEL_BUTTON_BORDER)
CONFIRM = ButtonStyle(
    bg=theme.BTN_CONFIRM,
    bg_hover=theme.BTN_CONFIRM_HOVER,
    border_hover_color=theme.BTN_CONFIRM_BORDER_HOVER,
)
CANCEL = ButtonStyle(
    bg=theme.BTN_CANCEL,
    bg_hover=theme.BTN_CANCEL_HOVER,
    border_hover_color=theme.BTN_CANCEL_BORDER_HOVER,
)
QUIT = ButtonStyle(
    bg=theme.BTN_QUIT,
    bg_hover=theme.BTN_QUIT_HOVER,
    border_hover_color=theme.BTN_QUIT_BORDER_HOVER,
)


class Button:
    """A rectangular button with a text label.

    Attributes:
        rect: Screen-space rectangle of the button.
        text: Button label.
        enabled: Disabled buttons render grayed out; menus should also skip
            them in hit-testing.
        payload: Optional caller data (e.g. an action dict) carried by the
            button for convenience.
    """

    def __init__(
        self,
        rect: pygame.Rect,
        text: str,
        font: pygame.font.Font | None = None,
        *,
        style: ButtonStyle = MENU_OPTION,
        enabled: bool = True,
        text_align: str = "center",
        text_padding: int = 10,
        icon: pygame.Surface | None = None,
        icon_spacing: int = 6,
        payload: Any = None,
    ) -> None:
        """
        Args:
            rect: Button rectangle.
            text: Label text (may be empty for icon-only buttons).
            font: Font used to render the label (optional when text is empty).
            style: Visual style.
            enabled: Whether the button is interactive.
            text_align: "center" or "left" label alignment.
            text_padding: Horizontal padding used for left alignment.
            icon: Optional icon surface drawn to the left of the label (or centered alone).
            icon_spacing: Gap in pixels between the icon and label.
            payload: Optional caller data attached to this button.
        """
        self.rect = pygame.Rect(rect)
        self.text = text
        self.font = font
        self.style = style
        self.enabled = enabled
        self.text_align = text_align
        self.text_padding = text_padding
        self.icon = icon
        self.icon_spacing = icon_spacing
        self.payload = payload

    @classmethod
    def with_label(
        cls,
        x: int,
        y: int,
        text: str,
        font: pygame.font.Font,
        *,
        padding_x: int = 20,
        padding_y: int = 10,
        icon: pygame.Surface | None = None,
        icon_spacing: int = 6,
        **kwargs: Any,
    ) -> Self:
        """Create a button sized to fit its optional icon and label plus padding at (x, y)."""
        text_width, text_height = font.size(text) if text else (0, 0)
        icon_width = icon.get_width() if icon is not None else 0
        icon_height = icon.get_height() if icon is not None else 0
        gap = icon_spacing if (icon is not None and text) else 0
        width = icon_width + gap + text_width + 2 * padding_x
        height = max(text_height, icon_height) + 2 * padding_y
        rect = pygame.Rect(x, y, width, height)
        return cls(rect, text, font, icon=icon, icon_spacing=icon_spacing, **kwargs)

    def collidepoint(self, pos: tuple[int, int]) -> bool:
        """Whether ``pos`` is inside the button (regardless of enabled state)."""
        return self.rect.collidepoint(pos)

    def draw(self, screen: pygame.Surface, *, hovered: bool = False, selected: bool = False) -> None:
        """Draw the button.

        Args:
            screen: Target surface.
            hovered: Mouse-hover state (highlights like selection).
            selected: Keyboard-selection state (same highlight as hover, so
                keyboard users get identical visual feedback).
        """
        style = self.style
        highlighted = (hovered or selected) and self.enabled

        if not self.enabled:
            bg = style.bg_disabled
            text_color = style.text_disabled_color
        elif highlighted:
            bg = style.bg_hover
            text_color = style.text_hover_color
        else:
            bg = style.bg
            text_color = style.text_color

        pygame.draw.rect(screen, bg, self.rect, border_radius=style.border_radius)

        if highlighted and style.border_hover_color is not None:
            pygame.draw.rect(
                screen,
                style.border_hover_color,
                self.rect,
                width=style.border_hover_width,
                border_radius=style.border_radius,
            )
        elif style.border_color is not None:
            # Disabled buttons keep their resting border so they still read
            # as buttons (just grayed out) instead of losing their outline.
            pygame.draw.rect(
                screen,
                style.border_color,
                self.rect,
                width=style.border_width,
                border_radius=style.border_radius,
            )

        icon = self.icon
        if icon is not None and not self.text:
            screen.blit(icon, icon.get_rect(center=self.rect.center))
            return

        if not self.text or self.font is None:
            return

        icon_span = (icon.get_width() + self.icon_spacing) if icon is not None else 0
        # Ellipsize labels that don't fit (e.g. long translated strings in
        # fixed-width buttons) instead of letting them spill past the rect.
        max_label_width = self.rect.width - 2 * self.text_padding - icon_span
        label = ellipsize(self.text, self.font, max_label_width) if max_label_width > 0 else self.text
        text_surface = self.font.render(label, True, text_color)

        if icon is not None:
            if self.text_align == "left":
                start_x = self.rect.left + self.text_padding
            else:
                total_width = icon_span + text_surface.get_width()
                start_x = self.rect.centerx - total_width // 2
            icon_rect = icon.get_rect(left=start_x, centery=self.rect.centery)
            text_rect = text_surface.get_rect(left=icon_rect.right + self.icon_spacing, centery=self.rect.centery)
            screen.blit(icon, icon_rect)
            screen.blit(text_surface, text_rect)
        elif self.text_align == "left":
            text_rect = text_surface.get_rect(left=self.rect.left + self.text_padding, centery=self.rect.centery)
            screen.blit(text_surface, text_rect)
        else:
            text_rect = text_surface.get_rect(center=self.rect.center)
            screen.blit(text_surface, text_rect)


class CloseButton:
    """The small red "X" button used by in-game overlay menus."""

    SIZE = 20

    def __init__(self, x: int, y: int, size: int = SIZE) -> None:
        """
        Args:
            x: Left edge.
            y: Top edge.
            size: Square size in pixels.
        """
        self.rect = pygame.Rect(x, y, size, size)

    def collidepoint(self, pos: tuple[int, int]) -> bool:
        """Whether ``pos`` is inside the button."""
        return self.rect.collidepoint(pos)

    def draw(self, screen: pygame.Surface, *, hovered: bool = False) -> None:
        """Draw the close button."""
        color = theme.BTN_CLOSE_HOVER if hovered else theme.BTN_CLOSE
        pygame.draw.rect(screen, color, self.rect, border_radius=theme.BORDER_RADIUS_SMALL)

        margin = 4
        pygame.draw.line(
            screen,
            theme.TEXT,
            (self.rect.left + margin, self.rect.top + margin),
            (self.rect.right - margin, self.rect.bottom - margin),
            2,
        )
        pygame.draw.line(
            screen,
            theme.TEXT,
            (self.rect.right - margin, self.rect.top + margin),
            (self.rect.left + margin, self.rect.bottom - margin),
            2,
        )
