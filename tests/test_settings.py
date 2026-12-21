"""Tests for Settings manager."""

import json
import os
import sys
import tempfile

import pytest

from reinforcetactics.utils.settings import Settings


class TestSettingsBasics:
    """Tests for basic Settings functionality."""

    def test_defaults_without_a_file_and_reading_writes_nothing(self):
        """With no file the defaults apply, and only a setter creates the file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            s = Settings(settings_file=path)
            assert s.settings == Settings.DEFAULT_SETTINGS
            assert s.settings is not Settings.DEFAULT_SETTINGS
            assert s.get("language") == "english"
            assert s.get_enabled_units() == ["W", "M", "C", "A", "K", "R", "S", "B"]
            assert os.listdir(tmpdir) == []  # reading never writes

            s.set("language", "french")
            assert os.listdir(tmpdir) == ["settings.json"]
            assert Settings(settings_file=path).get("language") == "french"

    def test_unused_sections_are_gone_from_the_defaults(self):
        """Nothing reads file paths, audio or a resolution, so none is offered."""
        assert "paths" not in Settings.DEFAULT_SETTINGS
        assert "audio" not in Settings.DEFAULT_SETTINGS
        assert Settings.DEFAULT_SETTINGS["video"] == {"fullscreen": False, "fps": 60}

    def test_load_existing_settings(self):
        """Settings loads from existing file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            data = {"language": "korean", "paths": {"maps": "custom_maps"}}
            with open(path, "w") as f:
                json.dump(data, f)
            s = Settings(settings_file=path)
            assert s.get("language") == "korean"
            assert s.get("paths.maps") == "custom_maps"

    def test_load_corrupt_file_falls_back_to_defaults(self):
        """Settings uses defaults when file is corrupt."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            with open(path, "w") as f:
                f.write("{invalid json")
            s = Settings(settings_file=path)
            assert s.get("language") == "english"

    def test_merge_with_defaults(self):
        """Loaded settings are merged with defaults to fill missing keys."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            data = {"language": "spanish"}
            with open(path, "w") as f:
                json.dump(data, f)
            s = Settings(settings_file=path)
            # Custom value preserved
            assert s.get("language") == "spanish"
            # Default values filled in
            assert s.get("video.fullscreen") is False
            assert s.get("game.confirm_end_turn") is False


class TestSettingsGetSet:
    """Tests for get/set operations."""

    def test_get_nested_key(self):
        """get() supports dotted key paths."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            s = Settings(settings_file=path)
            assert s.get("video.fps") == 60
            assert s.get("graphics.pixel_art") is True

    def test_get_nonexistent_key_returns_default(self):
        """get() returns default for missing keys."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            s = Settings(settings_file=path)
            assert s.get("nonexistent.key") is None
            assert s.get("nonexistent.key", "fallback") == "fallback"

    def test_set_creates_nested_keys(self):
        """set() creates nested dictionaries as needed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            s = Settings(settings_file=path)
            s.set("custom.nested.key", "value")
            assert s.get("custom.nested.key") == "value"

    def test_set_persists_to_file(self):
        """set() saves changes to disk."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            s = Settings(settings_file=path)
            s.set("language", "french")
            # Re-load from file
            with open(path) as f:
                data = json.load(f)
            assert data["language"] == "french"


class TestSettingsLanguage:
    """Tests for language get/set."""

    def test_get_language(self):
        """get_language returns current language."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            s = Settings(settings_file=path)
            assert s.get_language() == "english"

    def test_set_language(self):
        """set_language normalizes to lowercase."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            s = Settings(settings_file=path)
            s.set_language("Korean")
            assert s.get_language() == "korean"


class TestRetiredSettings:
    """Keys an older settings.json holds that nothing reads any more."""

    OLD_KEYS = {"openai": "sk-old-openai", "anthropic": "sk-ant-old", "google": "AIza-old"}

    def _write_old_file(self, path):
        with open(path, "w") as f:
            json.dump({"language": "french", "llm_api_keys": self.OLD_KEYS}, f)

    def test_an_old_file_with_llm_api_keys_loads_without_them(self):
        """The file loads, its other values apply, and the keys are not offered."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            self._write_old_file(path)
            s = Settings(settings_file=path)
            assert s.get("language") == "french"
            assert "llm_api_keys" not in s.settings
            assert s.get("llm_api_keys") is None
            assert not hasattr(s, "get_api_key") and not hasattr(s, "set_api_key")

    def test_the_next_save_drops_the_old_keys_from_the_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            self._write_old_file(path)
            s = Settings(settings_file=path)
            with open(path) as f:
                assert "llm_api_keys" in json.load(f)  # loading alone writes nothing

            s.set("game.confirm_end_turn", True)
            with open(path) as f:
                text = f.read()
            saved = json.loads(text)
            assert "llm_api_keys" not in saved
            assert not any(value in text for value in self.OLD_KEYS.values())
            assert saved["language"] == "french"
            assert saved["game"]["confirm_end_turn"] is True
            assert Settings(settings_file=path).settings == s.settings


class TestSettingsUnits:
    """Tests for unit enable/disable management."""

    def test_get_enabled_units_default(self):
        """All units enabled by default."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            s = Settings(settings_file=path)
            units = s.get_enabled_units()
            assert set(units) == {"W", "M", "C", "A", "K", "R", "S", "B"}

    def test_set_enabled_units(self):
        """set_enabled_units updates the list."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            s = Settings(settings_file=path)
            s.set_enabled_units(["W", "M"])
            assert s.get_enabled_units() == ["W", "M"]

    def test_is_unit_enabled(self):
        """is_unit_enabled checks unit status."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            s = Settings(settings_file=path)
            assert s.is_unit_enabled("W") is True
            s.set_enabled_units(["W"])
            assert s.is_unit_enabled("M") is False

    def test_toggle_unit_off(self):
        """toggle_unit disables an enabled unit."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            s = Settings(settings_file=path)
            result = s.toggle_unit("W")
            assert result is False
            assert "W" not in s.get_enabled_units()

    def test_toggle_unit_on(self):
        """toggle_unit enables a disabled unit."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            s = Settings(settings_file=path)
            s.set_enabled_units(["M"])
            result = s.toggle_unit("W")
            assert result is True
            assert "W" in s.get_enabled_units()

    def test_get_enabled_units_creates_game_dict(self):
        """get_enabled_units creates game dict if missing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            s = Settings(settings_file=path)
            del s.settings["game"]
            units = s.get_enabled_units()
            assert len(units) == 8

    def test_set_enabled_units_creates_game_dict(self):
        """set_enabled_units creates game dict if missing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            s = Settings(settings_file=path)
            del s.settings["game"]
            s.set_enabled_units(["W"])
            assert s.get_enabled_units() == ["W"]


class TestSettingsSpritePaths:
    """Tests for sprite path resolution."""

    def test_get_sprites_path_empty_default(self):
        """get_sprites_path returns empty string when not configured."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            s = Settings(settings_file=path)
            assert s.get_sprites_path("units") == ""

    def test_get_sprites_path_override(self):
        """get_sprites_path returns per-category override when set."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            s = Settings(settings_file=path)
            s.settings["graphics"]["unit_sprites_path"] = "/custom/units"
            assert s.get_sprites_path("units") == "/custom/units"
            # Clean up: restore default to avoid mutating shared DEFAULT_SETTINGS
            s.settings["graphics"]["unit_sprites_path"] = ""

    def test_get_sprites_path_from_base(self):
        """get_sprites_path discovers subdirectory from base path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            s = Settings(settings_file=path)
            # Ensure override is empty
            s.settings["graphics"]["unit_sprites_path"] = ""
            # Create base/units/ directory
            base = os.path.join(tmpdir, "sprites")
            units_dir = os.path.join(base, "units")
            os.makedirs(units_dir)
            s.settings["graphics"]["sprites_path"] = base
            assert s.get_sprites_path("units") == units_dir
            # Clean up
            s.settings["graphics"]["sprites_path"] = ""

    def test_get_sprites_path_animation_fallback_to_base(self):
        """get_sprites_path falls back to base for animation when no subdir."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            s = Settings(settings_file=path)
            s.settings["graphics"]["animation_sprites_path"] = ""
            s.settings["graphics"]["sprites_path"] = ""
            base = os.path.join(tmpdir, "sprites")
            os.makedirs(base)
            s.settings["graphics"]["sprites_path"] = base
            assert s.get_sprites_path("animation") == base
            s.settings["graphics"]["sprites_path"] = ""


class TestSettingsSave:
    """Tests for writing the settings file."""

    def test_save_returns_true_on_success(self):
        """save() returns True on successful write."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            s = Settings(settings_file=path)
            assert s.save() is True

    def test_save_returns_false_on_error(self):
        """save() returns False when write fails."""
        s = Settings(settings_file="/nonexistent/dir/settings.json")
        # Override settings to avoid load error
        s.settings = Settings.DEFAULT_SETTINGS.copy()
        assert s.save() is False


class TestHeadlessCallersLeaveNoFiles:
    """Reading settings, or running a CLI mode that needs none, writes nothing to the cwd.

    ``Settings.load`` used to save the defaults whenever the file was missing,
    and ``cli.main`` loaded the settings and created maps/, models/, replays/,
    saves/ and videos/ before it parsed its arguments, so even ``--help`` left
    six entries behind.
    """

    @staticmethod
    def _fresh_cwd(tmp_path, monkeypatch):
        from reinforcetactics.utils import language as language_module
        from reinforcetactics.utils import settings as settings_module

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(settings_module, "_settings_instance", None)
        monkeypatch.setattr(language_module, "_language_instance", None)

    def test_cli_help_creates_no_files(self, tmp_path, monkeypatch, capsys):
        from reinforcetactics.cli import main as cli

        self._fresh_cwd(tmp_path, monkeypatch)
        monkeypatch.setattr(sys, "argv", ["main.py", "--help"])
        with pytest.raises(SystemExit) as exit_info:
            cli.main()
        assert exit_info.value.code == 0
        assert capsys.readouterr().out.startswith("usage: main.py")  # nothing printed above the usage text
        assert os.listdir(tmp_path) == []

    def test_cli_stats_mode_creates_no_files(self, tmp_path, monkeypatch):
        from reinforcetactics.cli import main as cli
        from reinforcetactics.utils import settings as settings_module

        self._fresh_cwd(tmp_path, monkeypatch)
        monkeypatch.setattr(sys, "argv", ["main.py", "--mode", "stats"])
        cli.main()
        assert os.listdir(tmp_path) == []
        assert settings_module._settings_instance is None  # a headless mode never loads the settings

    def test_reading_the_global_settings_creates_no_file(self, tmp_path, monkeypatch):
        from reinforcetactics.utils.language import get_language
        from reinforcetactics.utils.settings import get_settings

        self._fresh_cwd(tmp_path, monkeypatch)
        assert get_settings().get_enabled_units() == ["W", "M", "C", "A", "K", "R", "S", "B"]
        assert get_language().get_current_language() == "english"
        assert os.listdir(tmp_path) == []
