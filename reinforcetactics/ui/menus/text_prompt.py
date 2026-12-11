"""Reusable responsive text-entry view for Save Game, Graphics paths, and Map Editor."""

from __future__ import annotations

from collections.abc import Sequence

import pygame

from reinforcetactics.ui import theme, widgets
from reinforcetactics.ui.widgets import TextInput
from reinforcetactics.ui.widgets.text import ellipsize
from reinforcetactics.utils.fonts import get_font


def wrap_text(text: str, font: pygame.font.Font, max_width: int) -> list[str]:
    """Word-wrap ``text`` into lines that each fit within ``max_width`` pixels."""
    if not text:
        return [""]
    if max_width <= 0 or font.size(text)[0] <= max_width:
        return [text]

    words = text.split(" ")
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip() if current else word
        if font.size(candidate)[0] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            if font.size(word)[0] <= max_width:
                current = word
            else:
                lines.append(ellipsize(word, font, max_width))
                current = ""
    if current:
        lines.append(current)
    return lines or [""]


class TextPromptView:
    """Responsive single-field text prompt with wrapped hints and Save/Cancel buttons.

    Shared by ``SaveGameMenu`` and ``GraphicsMenu``'s path editor so both adapt
    cleanly down to compact in-game windows (e.g. 320x320) without overlapping
    instructions, input box, or buttons, and both offer clickable Save/Cancel
    buttons alongside Enter/Esc.
    """

    def __init__(self, text_input: TextInput, *, max_input_width: int = 560) -> None:
        self.text_input = text_input
        self.max_input_width = max_input_width
        self.input_rect = pygame.Rect(0, 0, 0, 0)
        self.confirm_rect = pygame.Rect(0, 0, 0, 0)
        self.cancel_rect = pygame.Rect(0, 0, 0, 0)
        self.hover_button: str | None = None
        self.error_message: str = ""
        # Last rendered bounds (handy for layout assertions in tests)
        self.title_rect = pygame.Rect(0, 0, 0, 0)
        self.instructions_bottom: int = 0

    def handle_event(self, event: pygame.event.Event) -> str | None:
        """Process a pygame event.

        Returns:
            ``"confirm"``, ``"cancel"``, or ``None`` if still editing.
        """
        if event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                return "confirm"
            if event.key == pygame.K_ESCAPE:
                return "cancel"
            self.error_message = ""
            self.text_input.handle_key(event)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.confirm_rect.collidepoint(event.pos):
                return "confirm"
            if self.cancel_rect.collidepoint(event.pos):
                return "cancel"
        elif event.type == pygame.MOUSEMOTION:
            if self.confirm_rect.collidepoint(event.pos):
                self.hover_button = "confirm"
            elif self.cancel_rect.collidepoint(event.pos):
                self.hover_button = "cancel"
            else:
                self.hover_button = None
        return None

    def draw(
        self,
        screen: pygame.Surface,
        *,
        title: str,
        title_font: pygame.font.Font,
        instructions: Sequence[str],
        confirm_label: str = "Save",
        cancel_label: str = "Cancel",
        bg_color: tuple[int, int, int] = theme.BG,
        title_color: tuple[int, int, int] = theme.TITLE,
    ) -> None:
        """Render the prompt onto ``screen`` (does not call ``pygame.display.flip``)."""
        screen.fill(bg_color)
        screen_width, screen_height = screen.get_size()
        compact = screen_height < 480 or screen_width < 520
        margin_x = 16 if compact else 32
        max_text_width = max(80, screen_width - 2 * margin_x)

        # Title
        effective_title_font = get_font(28) if compact else title_font
        title_label = ellipsize(title, effective_title_font, max_text_width)
        title_surface = effective_title_font.render(title_label, True, title_color)
        title_y = 16 if compact else 44
        self.title_rect = title_surface.get_rect(centerx=screen_width // 2, y=title_y)
        screen.blit(title_surface, self.title_rect)

        # Fonts & vertical budget
        inst_font = get_font(theme.FONT_SIZE_LABEL if compact else theme.FONT_SIZE_BODY)
        input_font = get_font(theme.FONT_SIZE_BODY if compact else theme.FONT_SIZE_SUBHEADING)
        btn_font = get_font(theme.FONT_SIZE_BODY if compact else theme.FONT_SIZE_SUBHEADING)
        error_font = get_font(theme.FONT_SIZE_LABEL)

        input_height = 38 if compact else 46
        btn_pad_x = 16 if compact else 24
        btn_pad_y = 6 if compact else 10
        btn_height = btn_font.get_height() + 2 * btn_pad_y
        error_height = (error_font.get_height() + 8) if self.error_message else 0
        bottom_margin = 14 if compact else 28
        gap = 10 if compact else 16

        # Reserve guaranteed room for input + optional error + buttons so
        # instructions can never collide with the input box.
        controls_height = input_height + gap + error_height + btn_height + bottom_margin
        max_inst_bottom = max(self.title_rect.bottom + gap, screen_height - controls_height - gap)

        wrapped_lines: list[str] = []
        for raw_line in instructions:
            if not raw_line:
                if wrapped_lines and wrapped_lines[-1] != "":
                    wrapped_lines.append("")
                continue
            wrapped_lines.extend(wrap_text(raw_line, inst_font, max_text_width))

        line_step = inst_font.get_height() + (4 if compact else 6)
        y_cursor = self.title_rect.bottom + (10 if compact else 20)
        for line in wrapped_lines:
            if not line:
                if y_cursor + line_step // 2 <= max_inst_bottom:
                    y_cursor += line_step // 2
                continue
            if y_cursor + inst_font.get_height() > max_inst_bottom:
                break
            surf = inst_font.render(line, True, theme.TEXT_INSTRUCTION)
            rect = surf.get_rect(centerx=screen_width // 2, y=y_cursor)
            screen.blit(surf, rect)
            y_cursor += line_step
        self.instructions_bottom = y_cursor

        # Place input box strictly below instructions, centered in remaining space when tall
        min_input_y = self.instructions_bottom + gap
        ideal_input_y = (self.instructions_bottom + (screen_height - controls_height + input_height)) // 2 - input_height // 2
        max_input_y = screen_height - controls_height
        input_y = max(min_input_y, min(ideal_input_y, max_input_y))
        input_width = min(self.max_input_width, max_text_width)
        self.input_rect = pygame.Rect((screen_width - input_width) // 2, input_y, input_width, input_height)
        self.text_input.draw(screen, self.input_rect, input_font)

        next_y = self.input_rect.bottom + gap
        if self.error_message:
            err_label = ellipsize(self.error_message, error_font, max_text_width)
            err_surf = error_font.render(err_label, True, theme.STATUS_INVALID)
            err_rect = err_surf.get_rect(centerx=screen_width // 2, y=next_y)
            screen.blit(err_surf, err_rect)
            next_y = err_rect.bottom + (8 if compact else 12)

        # Save / Cancel buttons side by side
        btn_gap = 14 if compact else 20
        confirm_btn = widgets.Button.with_label(
            0, next_y, confirm_label, btn_font, padding_x=btn_pad_x, padding_y=btn_pad_y, style=widgets.CONFIRM
        )
        cancel_btn = widgets.Button.with_label(
            0, next_y, cancel_label, btn_font, padding_x=btn_pad_x, padding_y=btn_pad_y, style=widgets.CANCEL
        )
        total_btn_w = confirm_btn.rect.width + btn_gap + cancel_btn.rect.width
        start_x = max(margin_x, (screen_width - total_btn_w) // 2)
        confirm_btn.rect.x = start_x
        cancel_btn.rect.x = confirm_btn.rect.right + btn_gap

        self.confirm_rect = confirm_btn.rect
        self.cancel_rect = cancel_btn.rect
        confirm_btn.draw(screen, hovered=self.hover_button == "confirm")
        cancel_btn.draw(screen, hovered=self.hover_button == "cancel")
