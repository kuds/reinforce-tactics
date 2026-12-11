"""Menu for configuring LLM API keys."""

from __future__ import annotations

import pygame

from reinforcetactics.ui import theme, widgets
from reinforcetactics.ui.icons import get_checkmark_icon, get_x_icon
from reinforcetactics.ui.menus.base import ScreenBootstrapMixin
from reinforcetactics.ui.menus.text_prompt import wrap_text
from reinforcetactics.ui.widgets import TextInput
from reinforcetactics.ui.widgets.text import ellipsize
from reinforcetactics.utils.fonts import get_display_font, get_font
from reinforcetactics.utils.language import get_language


class APIKeysMenu(ScreenBootstrapMixin):
    """Menu for configuring LLM API keys."""

    CAPTION = "Reinforce Tactics - API Keys"
    INIT_CLIPBOARD = True
    PROVIDERS: tuple[tuple[str, str], ...] = (
        ("openai", "OpenAI API Key (GPT)"),
        ("anthropic", "Anthropic API Key (Claude)"),
        ("google", "Google API Key (Gemini)"),
    )

    def __init__(self, screen: pygame.Surface | None = None) -> None:
        """
        Initialize API keys configuration menu.

        Args:
            screen: Optional pygame surface. If None, creates its own.
        """
        self._init_screen(screen)

        # Colors (from shared theme)
        self.bg_color = theme.BG
        self.text_color = theme.TEXT
        self.title_color = theme.TITLE
        self.button_color = theme.BTN_NEUTRAL

        # Fonts
        self.title_font = get_display_font(theme.FONT_SIZE_TITLE)
        self.label_font = get_font(theme.FONT_SIZE_SUBHEADING)
        self.input_font = get_font(theme.FONT_SIZE_BODY)

        # Get language instance
        self.lang = get_language()

        # Load current API keys from settings
        from reinforcetactics.utils.settings import get_settings

        self.settings = get_settings()

        self.key_inputs: dict[str, TextInput] = {
            "openai": TextInput(text=self.settings.get_api_key("openai")),
            "anthropic": TextInput(text=self.settings.get_api_key("anthropic")),
            "google": TextInput(text=self.settings.get_api_key("google")),
        }

        # Input tracking
        self.active_input: str | None = None
        self.input_rects: dict[str, pygame.Rect] = {}
        self.button_rects: dict[str, pygame.Rect] = {}
        self.hover_element: str | None = None
        # Layout bounds recorded on draw() for responsive-layout checks
        self.title_rect = pygame.Rect(0, 0, 0, 0)
        self.instructions_rect = pygame.Rect(0, 0, 0, 0)
        self.provider_label_rects: dict[str, pygame.Rect] = {}
        self.test_message_rects: dict[str, pygame.Rect] = {}

        # Test connection status
        self.test_status: dict[str, str | None] = {
            "openai": None,  # None, 'testing', 'success', 'failed'
            "anthropic": None,
            "google": None,
        }
        self.test_messages: dict[str, str] = {"openai": "", "anthropic": "", "google": ""}

    def _cycle_active_input(self, reverse: bool = False) -> None:
        """Cycle ``self.active_input`` across providers (and None) on Tab / Shift+Tab."""
        order: list[str | None] = [key for key, _ in self.PROVIDERS] + [None]
        try:
            idx = order.index(self.active_input)
        except ValueError:
            idx = len(order) - 1
        step = -1 if reverse else 1
        self.active_input = order[(idx + step) % len(order)]

    def handle_input(self, event: pygame.event.Event) -> bool | None:
        """
        Handle input events.

        Args:
            event: Pygame event

        Returns:
            True if settings were saved, False if cancelled, None to continue
        """
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.running = False
                return False
            if event.key == pygame.K_TAB:
                reverse = bool(event.mod & pygame.KMOD_SHIFT)
                self._cycle_active_input(reverse=reverse)
                return None
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                if self.active_input is None:
                    return True
                self.active_input = None
                return None
            if self.active_input is not None:
                self.key_inputs[self.active_input].handle_key(event)

        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:  # Left mouse button
                mouse_pos = event.pos

                # Check input fields
                for key, rect in self.input_rects.items():
                    if rect.collidepoint(mouse_pos):
                        self.active_input = key
                        return None

                # Check buttons
                if "save" in self.button_rects and self.button_rects["save"].collidepoint(mouse_pos):
                    return True
                if "back" in self.button_rects and self.button_rects["back"].collidepoint(mouse_pos):
                    self.running = False
                    return False

                # Check test buttons
                for provider, _ in self.PROVIDERS:
                    test_button_key = f"test_{provider}"
                    if test_button_key in self.button_rects and self.button_rects[test_button_key].collidepoint(mouse_pos):
                        self._test_connection(provider)
                        return None

                # Clicked outside any input
                self.active_input = None

        elif event.type == pygame.MOUSEMOTION:
            # Update hover state
            mouse_pos = event.pos
            self.hover_element = None
            for name, rect in self.button_rects.items():
                if rect.collidepoint(mouse_pos):
                    self.hover_element = name
                    break

        return None

    def draw(self) -> None:
        """Draw the API keys configuration menu with responsive layout."""
        self.screen.fill(self.bg_color)
        self.input_rects = {}
        self.button_rects = {}
        self.provider_label_rects = {}
        self.test_message_rects = {}

        screen_width, screen_height = self.screen.get_size()
        compact = screen_height < 580 or screen_width < 700
        margin_x = 20 if compact else 50
        max_content_w = max(160, screen_width - 2 * margin_x)

        title_font = get_display_font(32) if compact else self.title_font
        label_font = get_font(theme.FONT_SIZE_BODY if compact else theme.FONT_SIZE_SUBHEADING)
        input_font = get_font(theme.FONT_SIZE_LABEL if compact else theme.FONT_SIZE_BODY)
        msg_font = get_font(theme.FONT_SIZE_CAPTION if compact else theme.FONT_SIZE_LABEL)

        # Draw title
        title = self.lang.get("api_keys.title", "LLM API Keys Configuration")
        title_surface = title_font.render(ellipsize(title, title_font, max_content_w), True, self.title_color)
        self.title_rect = title_surface.get_rect(centerx=screen_width // 2, y=14 if compact else 24)
        self.screen.blit(title_surface, self.title_rect)

        # Wrapped instructions placed strictly below title
        instructions = self.lang.get(
            "api_keys.instructions", "Enter your API keys for LLM providers (leave blank to use environment variables)"
        )
        inst_font = get_font(theme.FONT_SIZE_CAPTION if compact else theme.FONT_SIZE_BODY)
        inst_lines = wrap_text(instructions, inst_font, max_content_w)
        inst_y = self.title_rect.bottom + (6 if compact else 10)
        inst_top = inst_y
        inst_step = inst_font.get_height() + (2 if compact else 4)
        for line in inst_lines[:2]:
            surf = inst_font.render(line, True, theme.TEXT_INSTRUCTION)
            self.screen.blit(surf, surf.get_rect(centerx=screen_width // 2, y=inst_y))
            inst_y += inst_step
        self.instructions_rect = pygame.Rect(margin_x, inst_top, max_content_w, max(0, inst_y - inst_top))

        # Compute bottom buttons reservation and evenly distribute the 3 provider rows
        btn_pad_y = 6 if compact else 10
        btn_height = label_font.get_height() + 2 * btn_pad_y
        bottom_margin = 12 if compact else 24
        buttons_y = screen_height - bottom_margin - btn_height

        start_y = inst_y + (8 if compact else 16)
        available_for_rows = max(210, buttons_y - start_y - (8 if compact else 14))
        row_step = min(115, available_for_rows // len(self.PROVIDERS))
        input_height = 28 if compact else 35
        input_width = min(700, max_content_w)
        input_x = (screen_width - input_width) // 2

        y_pos = start_y
        for provider_key, provider_label in self.PROVIDERS:
            # Provider label
            label_text = ellipsize(provider_label, label_font, input_width)
            label_surface = label_font.render(label_text, True, self.text_color)
            label_rect = label_surface.get_rect(x=input_x, y=y_pos)
            self.provider_label_rects[provider_key] = label_rect
            self.screen.blit(label_surface, label_rect)

            # Input field
            input_y = label_rect.bottom + (3 if compact else 6)
            input_rect = pygame.Rect(input_x, input_y, input_width, input_height)
            self.input_rects[provider_key] = input_rect

            # Display masked key (show only last 4 chars) when not editing
            key_input = self.key_inputs[provider_key]
            is_active = self.active_input == provider_key
            display_text = None
            if len(key_input.text) > 8 and not is_active:
                display_text = "*" * (len(key_input.text) - 4) + key_input.text[-4:]

            key_input.draw(self.screen, input_rect, input_font, active=is_active, display_text=display_text)

            # Test Connection button right-aligned beneath the input field
            test_button_y = input_rect.bottom + (3 if compact else 5)
            test_button_key = f"test_{provider_key}"
            status = self.test_status[provider_key]
            test_icon: pygame.Surface | None = None
            if status == "testing":
                test_text = "Testing..."
                test_color = theme.TEXT_PLACEHOLDER
            elif status == "success":
                test_text = "Test"
                test_color = theme.BTN_TEST_OK
                test_icon = get_checkmark_icon(size=14 if compact else 16, color=theme.TEXT)
            elif status == "failed":
                test_text = "Test"
                test_color = theme.BTN_TEST_FAIL
                test_icon = get_x_icon(size=14 if compact else 16, color=theme.TEXT)
            else:
                test_text = "Test"
                test_color = self.button_color

            test_rect = self._draw_test_button(
                input_x + input_width,
                test_button_y,
                test_text,
                test_button_key,
                test_color,
                test_icon,
                font=input_font,
                compact=compact,
            )
            self.button_rects[test_button_key] = test_rect

            # Place test status message inline to the left of the Test button so
            # it never collides with the next provider's label.
            if self.test_messages[provider_key]:
                max_msg_w = max(20, test_rect.left - input_x - 10)
                msg_text = ellipsize(self.test_messages[provider_key], msg_font, max_msg_w)
                status_surface = msg_font.render(msg_text, True, self.text_color)
                status_rect = status_surface.get_rect(left=input_x, centery=test_rect.centery)
                self.test_message_rects[provider_key] = status_rect
                self.screen.blit(status_surface, status_rect)

            y_pos += row_step

        # Save and Back buttons centered horizontally along the bottom
        save_text = self.lang.get("common.save", "Save")
        back_text = self.lang.get("common.back", "Back")
        save_btn = widgets.Button.with_label(
            0, buttons_y, save_text, label_font, padding_x=18 if compact else 22, padding_y=btn_pad_y, style=widgets.CONFIRM
        )
        back_btn = widgets.Button.with_label(
            0, buttons_y, back_text, label_font, padding_x=18 if compact else 22, padding_y=btn_pad_y, style=widgets.CANCEL
        )
        btn_gap = 20
        total_w = save_btn.rect.width + btn_gap + back_btn.rect.width
        save_btn.rect.x = (screen_width - total_w) // 2
        back_btn.rect.x = save_btn.rect.right + btn_gap

        save_btn.draw(self.screen, hovered=self.hover_element == "save")
        back_btn.draw(self.screen, hovered=self.hover_element == "back")
        self.button_rects["save"] = save_btn.rect
        self.button_rects["back"] = back_btn.rect

        pygame.display.flip()

    def _draw_test_button(
        self,
        right_x: int,
        y: int,
        text: str,
        button_name: str,
        bg_color: tuple[int, int, int],
        icon: pygame.Surface | None = None,
        *,
        font: pygame.font.Font | None = None,
        compact: bool = False,
    ) -> pygame.Rect:
        """Draw a right-aligned test button via ``widgets.Button`` and return its rect."""
        hover_color = (min(bg_color[0] + 30, 255), min(bg_color[1] + 30, 255), min(bg_color[2] + 30, 255))
        style = widgets.ButtonStyle(
            bg=bg_color,
            bg_hover=hover_color,
            text_color=self.text_color,
            text_hover_color=self.text_color,
            border_color=None,
            border_hover_color=None,
            border_radius=theme.BORDER_RADIUS_SMALL,
        )
        button = widgets.Button.with_label(
            0,
            y,
            text,
            font or self.input_font,
            padding_x=10 if compact else 15,
            padding_y=3 if compact else 6,
            icon=icon,
            icon_spacing=4,
            style=style,
        )
        button.rect.right = right_x
        button.draw(self.screen, hovered=self.hover_element == button_name)
        return button.rect

    def _test_connection(self, provider: str) -> None:
        """
        Test connection to an LLM provider.

        Args:
            provider: Provider name ('openai', 'anthropic', 'google')
        """
        api_key = self.key_inputs[provider].text
        if not api_key:
            self.test_status[provider] = "failed"
            self.test_messages[provider] = "No API key provided"
            return

        self.test_status[provider] = "testing"
        self.test_messages[provider] = "Testing..."
        self.draw()  # Redraw to show testing status

        try:
            if provider == "openai":
                self._test_openai(api_key)
            elif provider == "anthropic":
                self._test_anthropic(api_key)
            elif provider == "google":
                self._test_google(api_key)

            self.test_status[provider] = "success"
            self.test_messages[provider] = "Connection successful!"
        except Exception as e:
            self.test_status[provider] = "failed"
            error_msg = str(e)
            # Truncate long error messages
            if len(error_msg) > 50:
                error_msg = error_msg[:47] + "..."
            self.test_messages[provider] = f"Error: {error_msg}"

    def _test_openai(self, api_key: str) -> None:
        """Test OpenAI API connection."""
        try:
            import openai
        except ImportError as exc:
            raise ImportError("openai package not installed") from exc

        client = openai.OpenAI(api_key=api_key)
        # Make a minimal API call to test the connection. Uses the same
        # default model as OpenAIBot so the test can't pass/fail against a
        # different model than actual games use.
        response = client.chat.completions.create(
            model="gpt-5-mini-2025-08-07", messages=[{"role": "user", "content": "Hello"}], max_completion_tokens=5
        )
        if not response.choices:
            raise ValueError("Invalid response from OpenAI")

    def _test_anthropic(self, api_key: str) -> None:
        """Test Anthropic API connection."""
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError("anthropic package not installed") from exc

        client = anthropic.Anthropic(api_key=api_key)
        # Minimal call on the current cheapest model (the previous
        # claude-3-haiku-20240307 is deprecated and slated for retirement,
        # which made the test fail with valid keys).
        response = client.messages.create(
            model="claude-haiku-4-5", max_tokens=5, messages=[{"role": "user", "content": "Hello"}]
        )
        if not response.content:
            raise ValueError("Invalid response from Anthropic")

    def _test_google(self, api_key: str) -> None:
        """Test Google Gemini API connection."""
        # The legacy google.generativeai SDK is not installed by the [llm]
        # extra -- GeminiBot uses the google-genai SDK, so test with the
        # same package and default model.
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ImportError("google-genai package not installed") from exc

        client = genai.Client(api_key=api_key)
        # Make a minimal API call to test the connection
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents="Hello",
            config=types.GenerateContentConfig(max_output_tokens=5),
        )
        if response.text is None and not response.candidates:
            raise ValueError("Invalid response from Google")

    def _prepare_run(self) -> None:
        """Draw once before draining events so input and button rects are populated."""
        self.draw()

    def _on_quit_event(self) -> tuple[bool, bool]:
        self.running = False
        self._repost_quit_if_borrowed()
        return True, False

    def _on_result(self, result: object) -> tuple[bool, bool]:
        saved = bool(result)
        if saved:
            for provider, key_input in self.key_inputs.items():
                self.settings.set_api_key(provider, key_input.text)
            print("✅ API keys saved")
        self.running = False
        return True, saved

    def _on_loop_exit(self, result: object) -> bool:
        return bool(result)
