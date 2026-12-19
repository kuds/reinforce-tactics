"""Tests for TournamentConfig and config parsing."""

import os
import tempfile

import pytest

from reinforcetactics.tournament.bots import BotType
from reinforcetactics.tournament.config import TournamentConfig, parse_bots_from_config
from reinforcetactics.tournament.schedule import MapConfig


class TestTournamentConfigBasics:
    """Tests for basic TournamentConfig creation."""

    def test_default_config(self):
        """Default config has sensible defaults."""
        config = TournamentConfig()
        assert config.name == "Tournament"
        assert config.games_per_side == 2
        assert config.max_turns == 500
        assert config.save_replays is True
        assert config.concurrent_games == 1

    def test_config_with_string_maps(self):
        """String maps are converted to MapConfig."""
        config = TournamentConfig(maps=["maps/1v1/beginner.csv"])
        assert len(config.maps) == 1
        assert isinstance(config.maps[0], MapConfig)
        assert config.maps[0].path == "maps/1v1/beginner.csv"

    def test_config_with_dict_maps(self):
        """Dict maps are converted to MapConfig."""
        config = TournamentConfig(
            maps=[{"path": "maps/test.csv", "max_turns": 200}],
            max_turns=500,
        )
        assert len(config.maps) == 1
        assert config.maps[0].path == "maps/test.csv"

    def test_config_with_mapconfig(self):
        """MapConfig objects are preserved."""
        mc = MapConfig(path="maps/test.csv", max_turns=100)
        config = TournamentConfig(maps=[mc])
        assert config.maps[0] is mc

    def test_invalid_map_config_raises(self):
        """Invalid map config type raises ValueError."""
        with pytest.raises(ValueError, match="Invalid map config"):
            TournamentConfig(maps=[42])

    def test_replay_dir_default(self):
        """Replay dir defaults to output_dir/replays."""
        config = TournamentConfig(output_dir="results")
        assert "replays" in config.replay_dir


class TestTournamentConfigFromDict:
    """Tests for TournamentConfig.from_dict()."""

    def test_from_flat_dict(self):
        """from_dict handles flat config format."""
        data = {
            "name": "Test Tournament",
            "maps": ["maps/test.csv"],
            "games_per_side": 3,
            "max_turns": 300,
            "enabled_units": ["W", "M"],
        }
        config = TournamentConfig.from_dict(data)
        assert config.name == "Test Tournament"
        assert config.games_per_side == 3
        assert config.max_turns == 300
        assert config.enabled_units == ["W", "M"]

    def test_from_flat_dict_string_maps(self):
        """from_dict handles single string map."""
        data = {"maps": "maps/test.csv"}
        config = TournamentConfig.from_dict(data)
        assert len(config.maps) == 1

    def test_from_nested_dict(self):
        """from_dict handles nested 'tournament' key format.

        The LLM settings a config written before the LLM bots were removed may
        still carry (``log_conversations``, ``should_reason``, ``llm_api_delay``,
        ``conversation_log_dir``) are ignored.
        """
        data = {
            "tournament": {
                "name": "Docker Tournament",
                "games_per_matchup": 4,
                "max_turns": 200,
                "save_replays": False,
                "log_conversations": True,
                "should_reason": True,
                "llm_api_delay": 2.0,
                "concurrent_games": 2,
                "enabled_units": ["W", "C"],
            },
            "maps": [{"path": "maps/test.csv"}],
            "output": {
                "results_dir": "custom_results",
                "replay_dir": "custom_replays",
                "conversation_log_dir": "custom_logs",
            },
        }
        config = TournamentConfig.from_dict(data)
        assert config.name == "Docker Tournament"
        assert config.games_per_side == 4
        assert config.max_turns == 200
        assert config.save_replays is False
        assert config.concurrent_games == 2
        assert config.output_dir == "custom_results"
        assert config.replay_dir == "custom_replays"
        assert config.enabled_units == ["W", "C"]
        retired = {"log_conversations", "should_reason", "llm_api_delay", "conversation_log_dir"}
        assert not retired & set(config.to_dict()) and not any(hasattr(config, key) for key in retired)


class TestTournamentConfigSerialization:
    """Tests for to_dict/to_json/from_json."""

    def test_to_dict(self):
        """to_dict produces serializable dict."""
        config = TournamentConfig(name="Test", maps=["maps/test.csv"])
        d = config.to_dict()
        assert d["name"] == "Test"
        assert isinstance(d["maps"], list)
        assert "games_per_side" in d
        assert "enabled_units" in d

    def test_to_json_and_from_json(self):
        """Round-trip through JSON file preserves config."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "config.json")
            config = TournamentConfig(
                name="Round Trip",
                maps=["maps/test.csv"],
                games_per_side=5,
                enabled_units=["W", "M", "C"],
            )
            config.to_json(filepath)
            loaded = TournamentConfig.from_json(filepath)
            assert loaded.name == "Round Trip"
            assert loaded.games_per_side == 5
            assert loaded.enabled_units == ["W", "M", "C"]


class TestTournamentConfigValidation:
    """Tests for config validation."""

    def test_validate_no_maps(self):
        """Validation catches missing maps."""
        config = TournamentConfig(maps=[])
        errors = config.validate()
        assert any("map" in e.lower() for e in errors)

    def test_validate_invalid_games_per_side(self):
        """Validation catches games_per_side < 1."""
        config = TournamentConfig(games_per_side=0)
        errors = config.validate()
        assert any("games_per_side" in e for e in errors)

    def test_validate_invalid_max_turns(self):
        """Validation catches max_turns < 1."""
        config = TournamentConfig(max_turns=0)
        errors = config.validate()
        assert any("max_turns" in e for e in errors)

    def test_validate_invalid_map_pool_mode(self):
        """Validation catches invalid map_pool_mode."""
        config = TournamentConfig(map_pool_mode="invalid")
        errors = config.validate()
        assert any("map_pool_mode" in e for e in errors)

    def test_validate_invalid_concurrent_games(self):
        """Validation catches concurrent_games < 1."""
        config = TournamentConfig(concurrent_games=0)
        errors = config.validate()
        assert any("concurrent_games" in e for e in errors)

    def test_validate_invalid_unit_types(self):
        """Validation catches invalid unit types."""
        config = TournamentConfig(enabled_units=["W", "X", "Z"])
        errors = config.validate()
        assert any("Invalid unit types" in e for e in errors)

    def test_validate_empty_enabled_units(self):
        """Validation catches empty enabled_units list."""
        config = TournamentConfig(enabled_units=[])
        errors = config.validate()
        assert any("empty" in e.lower() for e in errors)

    def test_validate_none_enabled_units_ok(self):
        """None enabled_units passes validation (means all enabled)."""
        config = TournamentConfig(maps=["maps/1v1/beginner.csv"])
        errors = config.validate()
        # Only map-not-found errors expected, not unit errors
        assert not any("enabled_units" in e for e in errors)


class TestTournamentConfigAddMaps:
    """Tests for map addition methods."""

    def test_add_map(self):
        """add_map appends a map and returns self for chaining."""
        config = TournamentConfig()
        result = config.add_map("maps/test.csv", max_turns=200)
        assert result is config
        assert len(config.maps) == 1
        assert config.maps[0].path == "maps/test.csv"


class TestParseBots:
    """Tests for parse_bots_from_config."""

    def test_parse_simple_bot(self):
        """Parse a simple bot config."""
        data = {"bots": [{"name": "Easy Bot", "type": "simple"}]}
        bots = parse_bots_from_config(data)
        assert len(bots) == 1
        assert bots[0].name == "Easy Bot"
        assert bots[0].bot_type == BotType.SIMPLE

    def test_parse_medium_bot(self):
        """Parse a medium bot config."""
        data = {"bots": [{"name": "Med Bot", "type": "medium"}]}
        bots = parse_bots_from_config(data)
        assert bots[0].bot_type == BotType.MEDIUM

    def test_parse_advanced_bot(self):
        """Parse an advanced bot config."""
        data = {"bots": [{"name": "Hard Bot", "type": "advanced"}]}
        bots = parse_bots_from_config(data)
        assert bots[0].bot_type == BotType.ADVANCED

    def test_scripted_rosters_discover_and_round_trip_separate_types(self, monkeypatch):
        import json
        import runpy
        import sys
        from pathlib import Path

        from reinforcetactics.tournament.bots import BotDescriptor, discover_builtin_bots

        legacy = ["simple", "medium", "advanced", "master"]
        tiers = ["difficulty_beginner", "difficulty_medium", "difficulty_advanced", "difficulty_master"]
        assert [bot.bot_type.value for bot in discover_builtin_bots()] == legacy
        discovered = discover_builtin_bots(include_difficulty_tiers=True)
        assert [bot.bot_type.value for bot in discovered] == legacy + tiers
        cfg = {"bots": [bot.to_dict() for bot in discovered]}
        docker_dir = Path(__file__).resolve().parents[1] / "docker" / "tournament"
        schema = json.loads((docker_dir / "config.schema.json").read_text())
        assert set(schema["properties"]["bots"]["items"]["properties"]["type"]["enum"]) == {kind.value for kind in BotType}
        # The Docker entry point adds its container workdir to the import path.
        monkeypatch.setattr(sys, "path", list(sys.path))
        docker_runner = runpy.run_path(str(docker_dir / "run_tournament.py"))
        assert docker_runner["create_bots_from_config"](cfg) == parse_bots_from_config(cfg) == discovered
        for descriptor in discovered:
            assert BotDescriptor.from_dict(descriptor.to_dict()) == descriptor

    def test_docker_runner_rejects_unknown_types_and_skips_only_unavailable_bots(self, monkeypatch, tmp_path, caplog):
        """The Docker entry point parses bots with the library, then drops what the container cannot run.

        It used to carry its own copy of the parser with no ``else`` branch, so a
        mistyped bot type vanished from the tournament without a log line.
        """
        import logging
        import runpy
        import sys
        from pathlib import Path

        docker_dir = Path(__file__).resolve().parents[1] / "docker" / "tournament"
        monkeypatch.setattr(sys, "path", list(sys.path))
        create_bots = runpy.run_path(str(docker_dir / "run_tournament.py"))["create_bots_from_config"]

        scripted = [{"name": "A", "type": "simple"}, {"name": "B", "type": "medium"}]
        with pytest.raises(ValueError, match="Unknown bot type: masterr"):
            create_bots({"bots": [*scripted, {"name": "Typo", "type": "masterr"}]})

        weights = tmp_path / "policy.zip"
        weights.write_bytes(b"")
        cfg = {
            "bots": [
                *scripted,
                {"name": "NoFile", "type": "model", "model_path": str(tmp_path / "missing.zip")},
                {"name": "NoPath", "type": "model"},
                {"name": "File", "type": "model", "model_path": str(weights)},
                {"name": "NoNet", "type": "alphazero", "model_path": str(tmp_path / "missing.pt"), "num_simulations": 8},
            ]
        }
        with caplog.at_level(logging.WARNING):
            bots = create_bots(cfg)
        kept = ["A", "B", "File"]
        assert [bot.name for bot in bots] == kept
        assert bots == [bot for bot in parse_bots_from_config(cfg) if bot.name in kept]
        assert [record.getMessage() for record in caplog.records] == [
            f"Skipping NoFile: model file not found at {tmp_path / 'missing.zip'}",
            "Skipping NoPath: model file not found at None",
            f"Skipping NoNet: AlphaZero model file not found at {tmp_path / 'missing.pt'}",
        ]

    def test_docker_runner_exits_on_an_unknown_bot_type(self, monkeypatch, tmp_path, caplog):
        import json
        import runpy
        import sys
        from pathlib import Path

        docker_dir = Path(__file__).resolve().parents[1] / "docker" / "tournament"
        config = json.loads((docker_dir / "config.simple.json").read_text())
        config["bots"].append({"name": "Typo", "type": "masterr"})
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(sys, "path", list(sys.path))
        monkeypatch.setattr(sys, "argv", ["run_tournament.py", "--config", str(config_path)])
        monkeypatch.chdir(tmp_path)
        with pytest.raises(SystemExit) as exited:
            runpy.run_path(str(docker_dir / "run_tournament.py"))["main"]()
        assert exited.value.code == 1
        assert "Invalid bot in config: Unknown bot type: masterr" in caplog.text
        assert list(tmp_path.iterdir()) == [config_path]  # refused before anything was written

    def test_docker_runner_refuses_a_config_written_for_the_llm_bots(self, monkeypatch, tmp_path, caplog):
        """The default config.json used to field LLM bots; one kept from then stops with one line naming the type."""
        import json
        import runpy
        import sys
        from pathlib import Path

        docker_dir = Path(__file__).resolve().parents[1] / "docker" / "tournament"
        config = json.loads((docker_dir / "config.simple.json").read_text())
        config["tournament"].update(should_reason=True, log_conversations=True, llm_api_delay=1.0)
        config["output"]["conversation_log_dir"] = str(tmp_path / "conversations")
        config["bots"].append(
            {
                "name": "Claude Haiku 4.5",
                "type": "llm",
                "provider": "anthropic",
                "model": "claude-haiku-4-5",
                "max_tokens": 8000,
            }
        )
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(sys, "path", list(sys.path))
        monkeypatch.setattr(sys, "argv", ["run_tournament.py", "--config", str(config_path)])
        monkeypatch.chdir(tmp_path)
        with pytest.raises(SystemExit) as exited:
            runpy.run_path(str(docker_dir / "run_tournament.py"))["main"]()
        assert exited.value.code == 1
        (refusal,) = [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]
        assert refusal.startswith("Invalid bot in config: Unknown bot type: llm (accepted: ") and "\n" not in refusal
        assert list(tmp_path.iterdir()) == [config_path]  # refused before anything was written

    @pytest.mark.parametrize("bot_type", ["llm", "ClaudeBot", "GeminiBot"])
    def test_an_llm_bot_is_an_unknown_type(self, bot_type):
        """The LLM bots were removed: a config that still names one is refused with the type it names."""
        data = {
            "bots": [
                {
                    "name": "Claude Bot",
                    "type": bot_type,
                    "provider": "anthropic",
                    "model": "claude-3-haiku",
                    "temperature": 0.5,
                    "max_tokens": 4000,
                }
            ]
        }
        with pytest.raises(ValueError, match=f"^Unknown bot type: {bot_type} \\(accepted: "):
            parse_bots_from_config(data)

    def test_parse_model_bot(self):
        """Parse a model bot config."""
        data = {"bots": [{"name": "RL Bot", "type": "model", "model_path": "models/best.zip"}]}
        bots = parse_bots_from_config(data)
        assert bots[0].bot_type == BotType.MODEL
        assert bots[0].model_path == "models/best.zip"

    def test_parse_unknown_bot_type_raises(self):
        """Unknown bot type raises ValueError."""
        data = {"bots": [{"name": "Bad Bot", "type": "unknown"}]}
        with pytest.raises(ValueError, match="Unknown bot type"):
            parse_bots_from_config(data)

    def test_parse_empty_bots(self):
        """Empty bots list returns empty."""
        data = {"bots": []}
        assert parse_bots_from_config(data) == []

    def test_parse_no_bots_key(self):
        """Missing bots key returns empty."""
        data = {}
        assert parse_bots_from_config(data) == []

    def test_parse_multiple_bots(self):
        """Parse multiple bots of different types."""
        data = {
            "bots": [
                {"name": "Easy", "type": "simple"},
                {"name": "Medium", "type": "medium"},
                {"name": "RL", "type": "model", "model_path": "models/best.zip"},
            ]
        }
        bots = parse_bots_from_config(data)
        assert [bot.bot_type for bot in bots] == [BotType.SIMPLE, BotType.MEDIUM, BotType.MODEL]
