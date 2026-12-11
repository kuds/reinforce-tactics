"""Settings menu."""

from collections.abc import Callable
from typing import Any, Protocol

import pygame

from reinforcetactics.ui.menus.base import Menu, drain_events
from reinforcetactics.ui.menus.settings.api_keys_menu import APIKeysMenu
from reinforcetactics.ui.menus.settings.graphics_menu import GraphicsMenu
from reinforcetactics.ui.menus.settings.language_menu import LanguageMenu
from reinforcetactics.ui.menus.settings.units_menu import UnitsMenu
from reinforcetactics.utils.language import get_language
from reinforcetactics.utils.settings import get_settings


class _SubMenu(Protocol):
    """What the settings screen needs from a sub-menu: a loop it can run."""

    def run(self) -> Any: ...


class SettingsMenu(Menu):
    """Settings menu."""

    def __init__(self, screen: pygame.Surface | None = None) -> None:
        """
        Initialize settings menu.

        Args:
            screen: Optional pygame surface. If None, creates its own.
        """
        super().__init__(screen, get_language().get("settings.title", "Settings"))
        settings = get_settings()
        surface = pygame.display.get_surface()
        self._fullscreen = bool(
            (surface and surface.get_flags() & pygame.FULLSCREEN) or settings.get("video.fullscreen", False)
        )
        self._confirm_end_turn = bool(settings.get("game.confirm_end_turn", False))
        self._setup_options()

    def _setup_options(self) -> None:
        lang = get_language()
        self.add_option(lang.get("settings.language", "Language"), self._change_language)
        self.add_option(lang.get("settings.graphics", "Graphics"), self._configure_graphics)
        self.add_option(lang.get("settings.units", "Unit Settings"), self._configure_units)
        self.add_option(f"{lang.get('settings.sound', 'Sound')} (not implemented)", self._toggle_sound, enabled=False)
        fullscreen_status = "ON" if self._fullscreen else "OFF"
        self.add_option(f"{lang.get('settings.fullscreen', 'Fullscreen')}: {fullscreen_status}", self._toggle_fullscreen)
        confirm_status = "ON" if self._confirm_end_turn else "OFF"
        self.add_option(
            f"{lang.get('settings.confirm_end_turn', 'Confirm End Turn')}: {confirm_status}",
            self._toggle_confirm_end_turn,
        )
        self.add_option(lang.get("settings.api_keys", "LLM API Keys"), self._configure_api_keys)
        self.add_option(lang.get("common.back", "Back"), lambda: None)

    def _refresh_options(self) -> None:
        """Rebuild options, fonts, and hints with current language strings."""
        self.refresh_locale()
        self.clear_options()
        self.title = get_language().get("settings.title", "Settings")
        self._setup_options()

    def _change_language(self) -> str:
        """Open language selection menu."""
        return "language_menu"

    def _configure_graphics(self) -> str:
        """Open graphics configuration menu."""
        return "graphics_menu"

    def _configure_units(self) -> str:
        """Open unit settings menu."""
        return "units_menu"

    def _toggle_sound(self) -> str:
        """Toggle sound on/off. Currently not implemented."""
        return "toggled"

    def _toggle_fullscreen(self) -> str:
        """Toggle fullscreen mode and persist to settings.json."""
        pygame.display.toggle_fullscreen()
        self._fullscreen = not self._fullscreen
        get_settings().set("video.fullscreen", self._fullscreen)
        self._refresh_options()
        return "toggled"

    def _toggle_confirm_end_turn(self) -> str:
        """Toggle confirmation dialog when ending turn with idle units."""
        self._confirm_end_turn = not self._confirm_end_turn
        get_settings().set("game.confirm_end_turn", self._confirm_end_turn)
        self._refresh_options()
        return "toggled"

    def _configure_api_keys(self) -> str:
        """Open API keys configuration menu."""
        return "api_keys_menu"

    # Sentinel returned by an option -> sub-menu class to open for it.
    # Typed as a factory rather than ``type[Menu]`` because APIKeysMenu is a
    # standalone screen, not a Menu subclass; all four share only the
    # "construct with a screen, then run()" shape.
    _SUBMENUS: dict[str, Callable[[pygame.Surface], _SubMenu]] = {
        "language_menu": LanguageMenu,
        "graphics_menu": GraphicsMenu,
        "units_menu": UnitsMenu,
        "api_keys_menu": APIKeysMenu,
    }

    def _on_result(self, result: Any) -> tuple[bool, Any]:
        """Open the requested sub-menu (or absorb a toggle) and stay put."""
        if result == "toggled":
            return False, None

        submenu_cls = self._SUBMENUS.get(result)
        if submenu_cls is None:
            # Anything else (e.g. Back) is the caller's answer.
            return True, result

        submenu_cls(self.screen).run()
        drain_events()
        if result == "language_menu":
            # Rebuild with the newly selected language's strings.
            self._refresh_options()
        return False, None
