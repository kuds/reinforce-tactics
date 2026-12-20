"""Every place that turns a name into a bot resolves it through the bot registry.

The GUI factory, the tournament factory, the Docker runner and the gym env
used to accept different names: the tournament refused the baseline bots
the env trains against (``random``, ``mixed``, ...), the GUI played any name
it did not know as SimpleBot with a line on stdout, the tournament dropped a
scripted bot's ``extra_kwargs``, and the choice of class for a trained model
file was written out in the GUI factory, the tournament factory and the
GUI's model picker. These tests pin one set of names, one error for an
unknown one, and one model-file router.
"""

import json
import logging
import random
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from reinforcetactics.app import bot_factory
from reinforcetactics.app.bot_factory import create_bot, create_bots_from_config
from reinforcetactics.core.game_state import GameState
from reinforcetactics.game import bot_registry
from reinforcetactics.game.bot import (
    AdvancedBot,
    BalancedRandomBot,
    MasterBot,
    MediumBot,
    MixedBot,
    NoopBot,
    RandomBot,
    SimpleBot,
)
from reinforcetactics.game.bot_registry import (
    SCRIPTED_BOTS,
    accepted_names,
    bot_family,
    build_model_bot,
)
from reinforcetactics.game.difficulty import (
    AdvancedDifficultyBot,
    BeginnerDifficultyBot,
    MasterDifficultyBot,
    MediumDifficultyBot,
)
from reinforcetactics.rl.gym_env import StrategyGameEnv
from reinforcetactics.tournament import bots as tournament_bots
from reinforcetactics.tournament.bots import BotDescriptor, BotType, create_bot_instance
from reinforcetactics.tournament.config import parse_bots_from_config

REPO_ROOT = Path(__file__).resolve().parents[1]
BEGINNER_MAP = str(REPO_ROOT / "maps" / "1v1" / "beginner.csv")

# Written out here, not read from the registry: what each accepted name builds.
CLASS_OF = {
    "bot": SimpleBot,
    "simple": SimpleBot,
    "medium": MediumBot,
    "advanced": AdvancedBot,
    "master": MasterBot,
    "mixed": MixedBot,
    "random": RandomBot,
    "balanced_random": BalancedRandomBot,
    "noop": NoopBot,
    "difficulty_beginner": BeginnerDifficultyBot,
    "difficulty_medium": MediumDifficultyBot,
    "difficulty_advanced": AdvancedDifficultyBot,
    "difficulty_master": MasterDifficultyBot,
}
# The LLM bots (by type, provider and class name) were removed: their names are unknown now.
REMOVED_LLM_NAMES = ["llm", "ClaudeBot", "OpenAIBot", "GeminiBot", "anthropic", "openai", "google"]
UNKNOWN_NAMES = ["typo_bot", "masterr", "self", "rl", "", None, *REMOVED_LLM_NAMES]


@pytest.fixture
def game():
    grid = np.full((6, 6), "p", dtype=object)
    grid[0, 0], grid[5, 5] = "h_1", "h_2"
    return GameState(grid, num_players=2)


def test_the_table_covers_every_accepted_name():
    assert set(CLASS_OF) == set(accepted_names())


# ---------------------------------------------------------------------------
# One set of names
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(CLASS_OF))
class TestEveryAcceptedNameBuildsEverywhere:
    def test_in_the_gui_factory(self, game, name):
        bot = create_bot(game, 2, name)
        assert type(bot) is CLASS_OF[name]
        assert bot.game_state is game and bot.bot_player == 2

    def test_in_a_tournament(self, game, name):
        """``random``, ``balanced_random``, ``mixed``, ``noop`` and the alias ``bot`` used to be refused."""
        for descriptor in (
            BotDescriptor(name="Guest", bot_type=name),
            BotDescriptor.from_dict({"name": "Guest", "type": name}),
            *parse_bots_from_config({"bots": [{"name": "Guest", "type": name}]}),
        ):
            assert descriptor.bot_type.value == bot_registry.canonical_name(name)
            bot = create_bot_instance(descriptor, game, player=2, rng=random.Random(1))
            assert type(bot) is CLASS_OF[name]
            assert bot.game_state is game and bot.bot_player == 2

    def test_as_the_env_opponent(self, name):
        env = StrategyGameEnv(map_file=BEGINNER_MAP, opponent=name)
        try:
            env.reset(seed=0)
            assert type(env.opponent) is CLASS_OF[name]
        finally:
            env.close()

    def test_by_class_name_too(self, game, name):
        class_name = CLASS_OF[name].__name__
        assert type(create_bot(game, 2, class_name)) is CLASS_OF[name]
        descriptor = BotDescriptor(name="Guest", bot_type=class_name.upper())
        assert type(create_bot_instance(descriptor, game, player=1)) is CLASS_OF[name]


def test_every_scripted_bot_has_a_tournament_type():
    """A bot added to the registry without a ``BotType`` member could not enter a tournament."""
    assert set(tournament_bots.SCRIPTED_TOURNAMENT_TYPES) == set(SCRIPTED_BOTS)
    assert {kind.value for kind in BotType} == set(SCRIPTED_BOTS) | {"model", "alphazero"}


@pytest.mark.parametrize(
    "name,family",
    [
        ("simple", "scripted"),
        ("BOT", "scripted"),
        ("MasterBot", "scripted"),
        (BotType.DIFFICULTY_MEDIUM, "scripted"),
        ("model", "model"),
        ("ModelBot", "model"),
        (BotType.MODEL, "model"),
        ("alphazero", "alphazero"),
        ("AlphaZeroBot", "alphazero"),
        (BotType.ALPHAZERO, "alphazero"),
    ],
)
def test_bot_family(name, family):
    assert bot_family(name) == family
    assert BotType.parse(name).value == (bot_registry.canonical_name(name) if family == "scripted" else family)


@pytest.mark.parametrize("name", REMOVED_LLM_NAMES)
def test_a_removed_llm_bot_is_refused_in_one_line_that_names_it(name):
    """A config or a save that still asks for an LLM bot gets the unknown-type error, not a KeyError or ImportError."""
    with pytest.raises(ValueError) as refused:
        bot_family(name)
    message = str(refused.value)
    assert message.startswith(f"Unknown bot type: {name} (accepted: ") and "\n" not in message
    assert "llm" not in message.removeprefix(f"Unknown bot type: {name}").lower()


# ---------------------------------------------------------------------------
# An unknown name is an error everywhere
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", UNKNOWN_NAMES)
class TestAnUnknownNameIsAnError:
    def test_in_the_registry(self, name):
        with pytest.raises(ValueError, match="Unknown bot type: .*accepted: .*simple"):
            bot_family(name)

    def test_in_the_gui_factory(self, game, name, capsys):
        """It used to come back as a SimpleBot."""
        with pytest.raises(ValueError, match="Unknown bot type"):
            create_bot(game, 2, name)
        assert capsys.readouterr().out == ""

    def test_a_gui_seat_falls_back_to_simplebot_and_says_so(self, game, name, caplog):
        """The GUI still starts the game, but the player is told and the log has it; before, neither."""
        configs = [{"type": "human"}, {"type": "computer", "bot_type": name}]
        notices: list[str] = []

        with caplog.at_level(logging.WARNING, logger="reinforcetactics.app.bot_factory"):
            bots = create_bots_from_config(game, configs, notices=notices)

        assert type(bots[2]) is SimpleBot
        assert configs[1]["player_name"] == "SimpleBot" and configs[1]["player_type"] == "bot"
        assert len(notices) == 1 and "Unknown bot type" in notices[0] and "using SimpleBot" in notices[0]
        assert [record.levelname for record in caplog.records] == ["WARNING"]
        assert "Falling back to SimpleBot" in caplog.text

    def test_in_a_tournament(self, name):
        with pytest.raises(ValueError, match="Unknown bot type"):
            BotDescriptor(name="Guest", bot_type=name)
        with pytest.raises(ValueError, match="Unknown bot type"):
            BotDescriptor.from_dict({"name": "Guest", "type": name})
        with pytest.raises(ValueError, match="Unknown bot type"):
            parse_bots_from_config({"bots": [{"name": "Guest", "type": name}]})


# "self" (self-play) and None (no opponent) are settings of the env's own, not bot names.
@pytest.mark.parametrize("name", [name for name in UNKNOWN_NAMES if name not in ("self", None)])
def test_an_unknown_name_is_an_error_as_the_env_opponent(name):
    with pytest.raises(ValueError):
        StrategyGameEnv(map_file=BEGINNER_MAP, opponent=name)


def test_the_docker_runner_refuses_an_unknown_type_and_takes_the_registry_names(monkeypatch):
    """Its own parser had no ``else``: a mistyped bot vanished from the tournament without a message."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    docker_dir = REPO_ROOT / "docker" / "tournament"
    create_bots = runpy.run_path(str(docker_dir / "run_tournament.py"))["create_bots_from_config"]

    with pytest.raises(ValueError, match="Unknown bot type: mediun"):
        create_bots({"bots": [{"name": "A", "type": "simple"}, {"name": "Typo", "type": "mediun"}]})

    roster = [{"name": name, "type": name} for name in sorted(SCRIPTED_BOTS)]
    assert [bot.bot_type.value for bot in create_bots({"bots": roster})] == sorted(SCRIPTED_BOTS)
    schema = json.loads((docker_dir / "config.schema.json").read_text())
    assert set(schema["properties"]["bots"]["items"]["properties"]["type"]["enum"]) == {kind.value for kind in BotType}


def test_a_gui_model_seat_needs_what_it_names(game):
    for name in ("ModelBot", "model", "AlphaZeroBot", "alphazero"):
        with pytest.raises(ValueError, match="model_path is required"):
            create_bot(game, 2, name)


# ---------------------------------------------------------------------------
# A scripted bot's arguments reach it in a tournament
# ---------------------------------------------------------------------------


class TestTournamentScriptedKwargs:
    def test_they_are_passed_to_the_bot(self, game):
        """They used to be dropped: a ``random`` bot with ``max_actions: 3`` played with the default 20."""
        (descriptor,) = parse_bots_from_config(
            {"bots": [{"name": "R3", "type": "random", "extra_kwargs": {"max_actions": 3}}]}
        )
        assert descriptor.extra_kwargs == {"max_actions": 3}
        assert BotDescriptor.from_dict(descriptor.to_dict()) == descriptor

        bot = create_bot_instance(descriptor, game, player=2, rng=random.Random(0))

        assert type(bot) is RandomBot and bot.max_actions == 3

    def test_a_mixed_bot_gets_its_inner_bots(self, game):
        kwargs = {"easy": "random", "hard": "master", "p_hard": 1.0, "easy_kwargs": {"max_actions": 5}}
        bot = create_bot_instance(
            BotDescriptor(name="Bridge", bot_type="mixed", extra_kwargs=kwargs), game, player=1, rng=random.Random(0)
        )
        assert (bot.easy, bot.hard, bot.p_hard) == ("random", "master", 1.0)
        assert type(bot._inner) is MasterBot

    @pytest.mark.parametrize(
        "bot_type,kwargs",
        [
            ("simple", {"max_actions": 3}),
            ("random", {"max_actionz": 3}),
            ("random", {"max_actions": 0}),
            ("mixed", {"easy": "nope"}),
            ("mixed", {"p_hard": 2}),
        ],
    )
    def test_one_the_bot_does_not_take_is_refused_when_the_roster_is_read(self, bot_type, kwargs):
        with pytest.raises(ValueError):
            BotDescriptor(name="Guest", bot_type=bot_type, extra_kwargs=kwargs)
        with pytest.raises(ValueError):
            parse_bots_from_config({"bots": [{"name": "Guest", "type": bot_type, "extra_kwargs": kwargs}]})

    def test_display_names_use_the_bot_class(self):
        assert BotDescriptor(name="A", bot_type="simple").get_display_info() == "A: SimpleBot"
        assert BotDescriptor(name="B", bot_type="balanced_random").get_display_info() == "B: BalancedRandomBot"
        assert BotDescriptor(name="C", bot_type="difficulty_master").get_display_info() == "C: Master"


# ---------------------------------------------------------------------------
# One router for trained model files
# ---------------------------------------------------------------------------


class _Recorder:
    """Stands in for ModelBot / AlphaZeroBot: remembers how it was constructed."""

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs


@pytest.fixture
def model_classes(monkeypatch):
    """Stub bot classes and a checkpoint inspector that reads the kind from the file's text."""
    from reinforcetactics.game import alphazero_bot, model_bot
    from reinforcetactics.rl import saved_policy

    model, alphazero = type("ModelBot", (_Recorder,), {}), type("AlphaZeroBot", (_Recorder,), {})
    monkeypatch.setattr(model_bot, "ModelBot", model)
    monkeypatch.setattr(alphazero_bot, "AlphaZeroBot", alphazero)
    monkeypatch.setattr(saved_policy, "inspect_pt_checkpoint", lambda path: (Path(path).read_text(), {"from": str(path)}))
    return model, alphazero


class TestBuildModelBot:
    def test_an_sb3_zip_is_a_model_bot(self, model_classes, tmp_path):
        model, _ = model_classes
        path = tmp_path / "policy.zip"
        path.write_text("anything")

        bot = build_model_bot("game", 2, str(path), deterministic=False)

        assert type(bot) is model
        assert bot.args == ("game",) and bot.kwargs == {"player": 2, "model_path": str(path), "deterministic": False}

    def test_a_feudal_pt_is_a_model_bot_given_the_loaded_checkpoint(self, model_classes, tmp_path):
        model, _ = model_classes
        path = tmp_path / "agent.pt"
        path.write_text("feudal")

        bot = build_model_bot("game", 1, path)

        assert type(bot) is model
        assert bot.kwargs == {"player": 1, "model_path": str(path), "preloaded_feudal_ckpt": {"from": str(path)}}

    def test_an_alphazero_pt_is_an_alphazero_bot_given_the_loaded_checkpoint(self, model_classes, tmp_path):
        _, alphazero = model_classes
        path = tmp_path / "net.pt"
        path.write_text("alphazero")

        bot = build_model_bot("game", 2, str(path), num_simulations=8)

        assert type(bot) is alphazero
        assert bot.kwargs == {
            "player": 2,
            "model_path": str(path),
            "preloaded_ckpt": {"from": str(path)},
            "num_simulations": 8,
        }

    def test_any_other_pt_is_refused(self, model_classes, tmp_path):
        path = tmp_path / "weights.pt"
        path.write_text("unknown")
        with pytest.raises(ValueError, match="Unrecognized .pt checkpoint format"):
            build_model_bot("game", 2, str(path))

    def test_a_missing_file_is_left_to_the_bot_to_report(self, model_classes, tmp_path):
        """ModelBot raises FileNotFoundError for it; nothing is inspected here."""
        model, _ = model_classes
        bot = build_model_bot("game", 2, str(tmp_path / "moved.pt"))
        assert type(bot) is model and "preloaded_feudal_ckpt" not in bot.kwargs

    @pytest.mark.parametrize("path", [None, ""])
    def test_no_path_is_an_error(self, path):
        with pytest.raises(ValueError, match="model_path is required"):
            build_model_bot("game", 2, path)

    @pytest.mark.parametrize(
        ("kind", "argument", "is_alphazero"),
        [
            ("alphazero", "preloaded_network", True),
            ("feudal", "preloaded_feudal_ckpt", False),
            ("sb3", "preloaded_model", False),
        ],
    )
    def test_a_preloaded_model_goes_to_the_class_of_its_kind_without_reading_the_file(
        self, model_classes, monkeypatch, tmp_path, kind, argument, is_alphazero
    ):
        """The ladder loads a file once per worker and builds a bot from it for every game."""
        from reinforcetactics.rl import saved_policy

        model, alphazero = model_classes
        monkeypatch.setattr(saved_policy, "inspect_pt_checkpoint", lambda path: pytest.fail("read the file again"))
        path = tmp_path / "moved.pt"  # no file: nothing may read it

        bot = build_model_bot("game", 2, str(path), preloaded=(kind, "loaded"), strict=True)

        assert type(bot) is (alphazero if is_alphazero else model)
        assert bot.kwargs == {"player": 2, "model_path": str(path), argument: "loaded", "strict": True}

    def test_a_preloaded_kind_load_model_file_does_not_return_is_refused(self, model_classes, tmp_path):
        with pytest.raises(ValueError, match="Unknown preloaded model kind 'unknown'"):
            build_model_bot("game", 2, str(tmp_path / "net.pt"), preloaded=("unknown", object()))

    def test_the_gui_the_tournament_and_the_model_picker_all_use_it(self, game, monkeypatch, tmp_path):
        """Each used to carry its own copy of the .pt routing."""
        from reinforcetactics.ui.menus.game_setup.player_config_menu import PlayerConfigMenu

        calls = []

        def router(game_state, player, model_path, **kwargs):
            calls.append((player, str(model_path), kwargs))
            return _Recorder()

        monkeypatch.setattr(bot_factory, "build_model_bot", router)
        monkeypatch.setattr(tournament_bots, "build_model_bot", router)
        monkeypatch.setattr(bot_registry, "build_model_bot", router)
        path = tmp_path / "agent.pt"
        path.write_text("x")

        create_bot(game, 2, "ModelBot", model_path=str(path))
        create_bot_instance(
            BotDescriptor(name="M", bot_type="model", model_path=str(path), extra_kwargs={"deterministic": False}),
            game,
            player=1,
        )
        menu = PlayerConfigMenu.__new__(PlayerConfigMenu)
        menu.selected_map, menu.num_players, menu.fog_of_war = BEGINNER_MAP, 2, False
        verdict = menu._validate_model(str(path))

        assert calls == [(2, str(path), {}), (1, str(path), {"deterministic": False}), (2, str(path), {})]
        # The stub loaded nothing, which the picker reports.
        assert verdict == {"valid": False, "error": "Failed to load model"}

    def test_a_tournament_model_bot_needs_a_path(self, game):
        with pytest.raises(ValueError, match="Model bot M requires model_path"):
            create_bot_instance(BotDescriptor(name="M", bot_type="model"), game, player=1)


class TestLoadModelFile:
    @pytest.fixture
    def loaders(self, model_classes, monkeypatch):
        """The network builder and the SB3 loader, stubbed to say what they were given."""
        from reinforcetactics.rl import saved_policy

        _, alphazero = model_classes
        monkeypatch.setattr(
            alphazero,
            "load_network_from_checkpoint",
            staticmethod(lambda ckpt, device: (("network", ckpt, device), {})),
            raising=False,
        )
        monkeypatch.setattr(saved_policy, "load_saved_policy", lambda path, device: ("sb3 model", Path(path), device))

    def test_each_kind_is_read_onto_the_cpu(self, loaders, tmp_path):
        for name, text in (("net.pt", "alphazero"), ("agent.pt", "feudal")):
            (tmp_path / name).write_text(text)
        ckpt = {"from": str(tmp_path / "net.pt")}
        assert bot_registry.load_model_file(tmp_path / "net.pt") == ("alphazero", ("network", ckpt, "cpu"))
        assert bot_registry.load_model_file(str(tmp_path / "agent.pt")) == ("feudal", {"from": str(tmp_path / "agent.pt")})
        assert bot_registry.load_model_file(tmp_path / "policy.zip") == ("sb3", ("sb3 model", tmp_path / "policy.zip", "cpu"))

    def test_any_other_pt_is_refused(self, loaders, tmp_path):
        (tmp_path / "weights.pt").write_text("unknown")
        with pytest.raises(ValueError, match="Unrecognized .pt checkpoint format"):
            bot_registry.load_model_file(tmp_path / "weights.pt")


# ---------------------------------------------------------------------------
# The opponents the shipped configs name are built as before
# ---------------------------------------------------------------------------

CONFIG_FILES = sorted(p for p in (REPO_ROOT / "configs").rglob("*") if p.suffix.lower() in {".yaml", ".yml"})


def _opponent_specs(node, found):
    """Every ``opponent`` / ``eval_opponent`` (with its kwargs) and BC ``demonstrator`` named anywhere in a config."""
    if isinstance(node, dict):
        for key in ("opponent", "eval_opponent", "bot_opponent"):
            if isinstance(node.get(key), str):
                kwargs = node.get("opponent_kwargs") if key == "opponent" else None
                found.add((node[key], json.dumps(kwargs or {}, sort_keys=True)))
        if isinstance(node.get("demonstrator"), str):
            found.add((node["demonstrator"], "{}"))
        for value in node.values():
            _opponent_specs(value, found)
    elif isinstance(node, list):
        for value in node:
            _opponent_specs(value, found)


def _shipped_specs():
    found: set[tuple[str, str]] = set()
    for path in CONFIG_FILES:
        _opponent_specs(yaml.safe_load(path.read_text(encoding="utf-8")) or {}, found)
    return sorted(found)


SHIPPED_SPECS = _shipped_specs()


def test_the_shipped_configs_name_opponents():
    names = {name for name, _ in SHIPPED_SPECS}
    assert {"bot", "simple", "medium", "advanced", "random", "balanced_random", "mixed", "difficulty_advanced"} <= names
    assert names <= set(CLASS_OF) | {"self"}
    assert any(kwargs != "{}" for _, kwargs in SHIPPED_SPECS)


@pytest.mark.parametrize("name,kwargs_json", [spec for spec in SHIPPED_SPECS if spec[0] != "self"])
def test_a_shipped_opponent_spec_builds_the_same_bot_with_the_same_arguments(name, kwargs_json):
    """What ``configs/**`` asks for: this class, on the opponent's seat, with exactly these arguments."""
    kwargs = json.loads(kwargs_json)
    env = StrategyGameEnv(map_file=BEGINNER_MAP, opponent=name, opponent_kwargs=kwargs or None)
    try:
        env.reset(seed=11)
        bot = env.opponent
        assert type(bot) is CLASS_OF[name]
        assert bot.game_state is env.game_state and bot.bot_player == 3 - env.agent_player
        if name == "noop":
            return
        assert isinstance(bot._rng, random.Random)  # a per-episode stream, never the shared module
        if name == "random":
            assert bot.max_actions == kwargs.get("max_actions", 20)
            assert set(kwargs) <= {"max_actions"}
        elif name == "mixed":
            assert (bot.easy, bot.hard, bot.p_hard) == (
                kwargs.get("easy", "simple"),
                kwargs.get("hard", "medium"),
                kwargs.get("p_hard", 0.5),
            )
            chosen, chosen_kwargs = (
                (bot.hard, kwargs.get("hard_kwargs")) if bot.use_hard else (bot.easy, kwargs.get("easy_kwargs"))
            )
            assert type(bot._inner) is CLASS_OF[chosen]
            assert bot._inner._rng is bot._rng
            for key, value in (chosen_kwargs or {}).items():
                assert getattr(bot._inner, key) == value
            assert set(kwargs) <= {"easy", "hard", "p_hard", "easy_kwargs", "hard_kwargs"}
        else:
            assert kwargs == {}

        # The same spec is a valid tournament entry and builds the same class there.
        descriptor = BotDescriptor(name="Guest", bot_type=name, extra_kwargs=kwargs)
        tournament_bot = create_bot_instance(descriptor, env.game_state, player=bot.bot_player, rng=random.Random(5))
        assert type(tournament_bot) is type(bot)
    finally:
        env.close()
