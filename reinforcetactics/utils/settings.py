"""
Settings manager for game configuration
"""

import copy
import json
import os
from pathlib import Path


class Settings:
    """Manages game settings with persistence."""

    DEFAULT_SETTINGS = {
        "language": "english",
        "paths": {"maps": "maps", "videos": "videos", "replays": "replays", "saves": "saves", "models": "models"},
        "video": {"fullscreen": False, "resolution": [900, 700], "fps": 60},
        "audio": {"music_volume": 0.7, "sfx_volume": 0.8, "enabled": True},
        "graphics": {
            # Master switch: False draws coloured tiles and unit letters
            # instead of sprites.
            "pixel_art": True,
            # Single base path – units/ and tiles/ subdirectories are
            # discovered automatically.  The per-category paths below
            # override the auto-discovered subdirectory when set.  Left
            # empty, the renderer uses the bundled assets/sprites/.
            "sprites_path": "",
            "unit_sprites_path": "",
            "tile_sprites_path": "",
            "use_tile_sprites": True,
            "animation_sprites_path": "",
            # Disable flags (False = enabled, True = disabled)
            "disable_animations": False,
            "disable_unit_sprites": False,
        },
        "llm_api_keys": {"openai": "", "anthropic": "", "google": ""},
        "game": {
            # All 8 unit types enabled by default
            "enabled_units": ["W", "M", "C", "A", "K", "R", "S", "B"],
            # Ask before ending a turn while own units can still move or act
            "confirm_end_turn": False,
        },
    }

    def __init__(self, settings_file="settings.json"):
        """Initialize settings manager."""
        self.settings_file = settings_file
        self.settings = self.load()

    def load(self):
        """Load settings from file or create defaults."""
        if os.path.exists(self.settings_file):
            try:
                with open(self.settings_file, encoding="utf-8") as f:
                    loaded_settings = json.load(f)
                    # Merge with defaults to ensure all keys exist
                    return self._merge_with_defaults(loaded_settings)
            except Exception as e:
                print(f"⚠️  Error loading settings: {e}")
                print("Using default settings")
                return copy.deepcopy(self.DEFAULT_SETTINGS)
        else:
            print("No settings file found, creating defaults...")
            settings = copy.deepcopy(self.DEFAULT_SETTINGS)
            self.save(settings)
            return settings

    def _merge_with_defaults(self, loaded):
        """Merge loaded settings with defaults to ensure all keys exist."""
        result = copy.deepcopy(self.DEFAULT_SETTINGS)

        # Files saved before the bundled art became the default carry the old
        # ``use_tile_sprites: false`` default. With no sprites path set it had
        # no visible effect (there were no tiles to load), so drop it and let
        # the new default apply. Newer files carry the ``pixel_art`` key.
        graphics = loaded.get("graphics")
        if (
            isinstance(graphics, dict)
            and "pixel_art" not in graphics
            and not graphics.get("sprites_path")
            and not graphics.get("tile_sprites_path")
        ):
            loaded = {**loaded, "graphics": {k: v for k, v in graphics.items() if k != "use_tile_sprites"}}

        for key, value in loaded.items():
            if key in result and isinstance(result[key], dict):
                # Merge nested dicts
                result[key].update(value)
            else:
                result[key] = value

        return result

    def save(self, settings=None):
        """Save settings to file."""
        if settings is not None:
            self.settings = settings

        try:
            # Restrict to owner read/write (0o600) on POSIX because
            # settings.json may contain plaintext LLM API keys.
            if os.name == "posix":
                fd = os.open(self.settings_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    try:
                        os.fchmod(f.fileno(), 0o600)
                    except OSError:
                        pass
                    json.dump(self.settings, f, indent=2)
            else:
                with open(self.settings_file, "w", encoding="utf-8") as f:
                    json.dump(self.settings, f, indent=2)
            print(f"✅ Settings saved to {self.settings_file}")
            return True
        except Exception as e:
            print(f"❌ Error saving settings: {e}")
            return False

    def get(self, key, default=None):
        """Get a setting value."""
        keys = key.split(".")
        value = self.settings

        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default

        return value

    def set(self, key, value):
        """Set a setting value."""
        keys = key.split(".")
        settings = self.settings

        for k in keys[:-1]:
            if k not in settings:
                settings[k] = {}
            settings = settings[k]

        settings[keys[-1]] = value
        self.save()

    def get_language(self):
        """Get current language."""
        return self.settings.get("language", "english")

    def set_language(self, language):
        """Set language."""
        self.settings["language"] = language.lower()
        self.save()

    def get_path(self, path_type):
        """Get a configured path."""
        return self.settings["paths"].get(path_type, path_type)

    def set_path(self, path_type, path):
        """Set a configured path."""
        if "paths" not in self.settings:
            self.settings["paths"] = {}
        self.settings["paths"][path_type] = path
        self.save()

    def get_sprites_path(self, category):
        """Resolve the effective directory for a sprite category.

        Categories: ``'units'``, ``'tiles'``, ``'animation'``.

        Resolution order:
        1. The per-category override (e.g. ``graphics.unit_sprites_path``).
        2. ``{graphics.sprites_path}/{category}/`` if the base path is set.
        3. Empty string (not configured; the renderer then falls back to
           the bundled ``assets/sprites/``).
        """
        key_map = {
            "units": "graphics.unit_sprites_path",
            "tiles": "graphics.tile_sprites_path",
            "animation": "graphics.animation_sprites_path",
        }
        subdir_map = {
            "units": "units",
            "tiles": "tiles",
            "animation": "units",  # animation sheets live alongside unit sprites
        }

        # 1. Explicit per-category override
        override = self.get(key_map.get(category, ""), "")
        if override:
            return override

        # 2. Base sprites_path + well-known subdirectory
        base = self.get("graphics.sprites_path", "")
        if base:
            candidate = os.path.join(base, subdir_map.get(category, category))
            if os.path.isdir(candidate):
                return candidate
            # For animation, also check the base path directly
            if category == "animation":
                return base

        return ""

    def ensure_directories(self):
        """Create all configured directories if they don't exist."""
        for _path_type, path in self.settings["paths"].items():
            Path(path).mkdir(parents=True, exist_ok=True)
        print("✅ All configured directories created")

    def reset_to_defaults(self):
        """Reset all settings to defaults."""
        self.settings = copy.deepcopy(self.DEFAULT_SETTINGS)
        self.save()
        print("✅ Settings reset to defaults")

    def get_api_key(self, provider):
        """
        Get API key for a specific LLM provider.

        Args:
            provider: Provider name ('openai', 'anthropic', 'google')

        Returns:
            API key string or empty string if not set
        """
        if "llm_api_keys" not in self.settings:
            self.settings["llm_api_keys"] = {}
        return self.settings["llm_api_keys"].get(provider, "")

    def set_api_key(self, provider, api_key):
        """
        Set API key for a specific LLM provider.

        Args:
            provider: Provider name ('openai', 'anthropic', 'google')
            api_key: API key string
        """
        if "llm_api_keys" not in self.settings:
            self.settings["llm_api_keys"] = {}
        self.settings["llm_api_keys"][provider] = api_key
        self.save()

    def get_enabled_units(self):
        """
        Get list of enabled unit types.

        Returns:
            List of enabled unit type codes (e.g., ['W', 'M', 'C', 'A', 'K', 'R', 'S', 'B'])
        """
        if "game" not in self.settings:
            self.settings["game"] = {"enabled_units": ["W", "M", "C", "A", "K", "R", "S", "B"]}
        return self.settings["game"].get("enabled_units", ["W", "M", "C", "A", "K", "R", "S", "B"])

    def set_enabled_units(self, unit_types):
        """
        Set list of enabled unit types.

        Args:
            unit_types: List of unit type codes to enable (e.g., ['W', 'M', 'C'])
        """
        if "game" not in self.settings:
            self.settings["game"] = {}
        self.settings["game"]["enabled_units"] = unit_types
        self.save()

    def is_unit_enabled(self, unit_type):
        """
        Check if a specific unit type is enabled.

        Args:
            unit_type: Unit type code (e.g., 'W', 'M', 'C')

        Returns:
            True if unit is enabled, False otherwise
        """
        return unit_type in self.get_enabled_units()

    def toggle_unit(self, unit_type):
        """
        Toggle a unit type on/off.

        Args:
            unit_type: Unit type code (e.g., 'W', 'M', 'C')

        Returns:
            True if unit is now enabled, False if now disabled
        """
        enabled = self.get_enabled_units()
        if unit_type in enabled:
            enabled.remove(unit_type)
            result = False
        else:
            enabled.append(unit_type)
            result = True
        self.set_enabled_units(enabled)
        return result


# Global settings instance
_settings_instance = None  # pylint: disable=invalid-name


def get_settings():
    """Get global settings instance."""
    global _settings_instance
    if _settings_instance is None:
        _settings_instance = Settings()
    return _settings_instance
