"""The bot registry: name resolution, construction and player-type classification (review rulebots-14).

``reinforcetactics.game.bot_registry`` is what the gym env, the GUI factory,
the tournament and imitation learning resolve bot names through, and what
labels every replay's players. Its aliases and classifications had no direct
tests, so drift (a missing tier, a misclassified bot) went unnoticed.
"""

import json
import random

import numpy as np
import pytest

from reinforcetactics.core.game_state import GameState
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
    STOCHASTIC_BOTS,
    accepted_names,
    build_scripted,
    canonical_name,
    constructor_kwargs,
    is_scripted_name,
    player_type,
    resolve_scripted,
    validate_scripted_kwargs,
)
from reinforcetactics.game.difficulty import (
    AdvancedDifficultyBot,
    BeginnerDifficultyBot,
    MasterDifficultyBot,
    MediumDifficultyBot,
)
from reinforcetactics.tournament.bots import BotDescriptor, BotType, create_bot_instance

EXPECTED = {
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


@pytest.fixture
def game():
    grid = np.full((6, 6), "p", dtype=object)
    grid[0, 0], grid[5, 5] = "h_1", "h_2"
    return GameState(grid, num_players=2)


def test_every_scripted_bot_is_registered_under_its_short_name():
    assert SCRIPTED_BOTS == EXPECTED
    assert STOCHASTIC_BOTS == {"mixed", "random", "balanced_random"}
    assert STOCHASTIC_BOTS <= SCRIPTED_BOTS.keys()


@pytest.mark.parametrize("name,cls", sorted(EXPECTED.items()))
def test_short_and_class_names_resolve(name, cls):
    for spelling in (name, name.upper(), f"  {name} ", cls.__name__, cls.__name__.lower(), cls.__name__.upper()):
        assert canonical_name(spelling) == name
        assert resolve_scripted(spelling) is cls


def test_bot_is_the_historic_alias_of_simple():
    assert canonical_name("bot") == canonical_name("BOT") == "simple"
    assert resolve_scripted("bot") is SimpleBot


@pytest.mark.parametrize("member", [kind for kind in BotType if kind not in (BotType.LLM, BotType.MODEL, BotType.ALPHAZERO)])
def test_tournament_bot_types_resolve(game, member):
    assert canonical_name(member) == member.value
    assert resolve_scripted(member) is EXPECTED[member.value]
    instance = create_bot_instance(BotDescriptor(name="Guest", bot_type=member), game, player=2)
    assert type(instance) is EXPECTED[member.value]


@pytest.mark.parametrize(
    "unknown",
    ["nope", "", "llm", "model", "alphazero", "ModelBot", "OpenAIBot", BotType.LLM, BotType.MODEL, BotType.ALPHAZERO],
)
def test_unknown_names_raise_a_key_error_listing_the_known_bots(unknown):
    """LLM and model bots are classified here but never built here."""
    with pytest.raises(KeyError) as excinfo:
        canonical_name(unknown)
    message = excinfo.value.args[0]
    assert message == f"Unknown scripted bot type: {unknown!r} (known: {', '.join(sorted(EXPECTED))})"
    with pytest.raises(KeyError):
        resolve_scripted(unknown)
    with pytest.raises(KeyError):
        build_scripted(unknown, None, player=2)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_build_scripted_binds_game_player_and_rng(game, name):
    rng = random.Random(3)
    bot = build_scripted(name, game, player=2, rng=rng)
    assert type(bot) is EXPECTED[name]
    assert bot.game_state is game and bot.bot_player == 2
    if name == "mixed":
        # MixedBot flips its coin with the rng, then hands it to the bot it picked.
        assert bot._rng is rng and bot._inner._rng is rng
    elif name != "noop":  # NoopBot takes no rng: it never chooses anything.
        assert bot._rng is rng


def test_build_scripted_forwards_extra_kwargs(game):
    assert build_scripted("random", game, player=1, max_actions=3).max_actions == 3
    mixed = build_scripted("mixed", game, player=2, rng=random.Random(0), easy="medium", hard="master", p_hard=1.0)
    assert isinstance(mixed._inner, MasterBot)
    mixed = build_scripted("mixed", game, player=2, rng=random.Random(0), easy="medium", hard="difficulty_medium", p_hard=1.0)
    assert type(mixed._inner) is MediumDifficultyBot


@pytest.mark.parametrize(
    "suffix,legacy", [("beginner", "SimpleBot"), ("medium", "MediumBot"), ("advanced", "AdvancedBot"), ("master", "MasterBot")]
)
def test_saved_computer_opponents_reopen_with_their_original_strategy(game, suffix, legacy):
    from reinforcetactics.app.bot_factory import create_bots_from_config

    identifier = f"difficulty_{suffix}"
    game.player_configs = [{"type": "computer", "bot_type": key} for key in (legacy, identifier)]
    restored = GameState.from_dict(json.loads(json.dumps(game.to_dict())))
    bots = create_bots_from_config(restored, restored.player_configs, settings=None)
    assert [cfg["bot_type"] for cfg in restored.player_configs] == [legacy, identifier]
    assert type(bots[1]) is EXPECTED[canonical_name(legacy)]
    assert type(bots[2]) is EXPECTED[identifier]
    assert bots[2].bot_player == 2 and bots[2].game_state is restored


@pytest.mark.parametrize(
    "bot_type,expected",
    [
        # LLM bots, by class name and by the resolved type string.
        ("OpenAIBot", "llm"),
        ("ClaudeBot", "llm"),
        ("GeminiBot", "llm"),
        ("claudebot", "llm"),
        ("llm", "llm"),
        (BotType.LLM, "llm"),
        # Bots that play a trained network.
        ("ModelBot", "rl"),
        ("model", "rl"),
        ("rl", "rl"),
        (BotType.MODEL, "rl"),
        ("AlphaZeroBot", "rl"),
        ("alphazerobot", "rl"),
        ("alphazero", "rl"),
        (BotType.ALPHAZERO, "rl"),
        # Scripted bots, by any spelling, and anything unrecognised.
        ("SimpleBot", "bot"),
        ("simple", "bot"),
        ("bot", "bot"),
        ("MasterBot", "bot"),
        ("mixed", "bot"),
        (BotType.ADVANCED, "bot"),
        ("something_else", "bot"),
        ("", "bot"),
    ],
)
def test_player_type(bot_type, expected):
    assert player_type(bot_type) == expected


# ---------------------------------------------------------------------------
# The accepted-name list and constructor-kwargs validation that the gym env,
# the curriculum config and the CLIs derive from (review rlenv-10 /
# rulebots-7 / rltrain-22).
# ---------------------------------------------------------------------------


def test_accepted_names_are_the_registry_plus_short_aliases():
    names = accepted_names()
    assert names == tuple(sorted(names))
    assert set(names) == set(SCRIPTED_BOTS) | {"bot"}
    assert "master" in names and "noop" in names
    for name in names:
        canonical_name(name)  # every listed name resolves


def test_is_scripted_name():
    assert is_scripted_name("master") and is_scripted_name("SimpleBot") and is_scripted_name("bot")
    assert not is_scripted_name("simpel") and not is_scripted_name("self") and not is_scripted_name("")


def test_constructor_kwargs():
    assert constructor_kwargs("random") == {"max_actions"}
    assert constructor_kwargs("mixed") == {"easy", "hard", "p_hard", "easy_kwargs", "hard_kwargs"}
    for name in ("simple", "medium", "advanced", "master", "balanced_random", "noop"):
        assert constructor_kwargs(name) == frozenset(), name


@pytest.mark.parametrize(
    "bot_type,kwargs",
    [
        ("random", {"max_actions": 10}),
        ("mixed", {"easy": "random", "hard": "simple", "p_hard": 0.25, "easy_kwargs": {"max_actions": 15}}),
        ("mixed", {"easy": "medium", "hard": "master"}),
        ("simple", {}),
        ("simple", None),
    ],
)
def test_validate_scripted_kwargs_accepts(bot_type, kwargs):
    validate_scripted_kwargs(bot_type, kwargs)


@pytest.mark.parametrize(
    "bot_type,kwargs,exc",
    [
        ("simple", {"max_actions": 10}, ValueError),
        ("random", {"max_action": 10}, ValueError),
        ("mixed", {"easy": "simple", "hard": "bogus"}, ValueError),
        ("mixed", {"p_hard": -0.1}, ValueError),
        ("mixed", {"hard": "medium", "hard_kwargs": {"max_actions": 3}}, ValueError),
        ("mixed", {"easy_kwargs": [1]}, TypeError),
        ("random", [("max_actions", 1)], TypeError),
        ("simpel", {}, KeyError),
    ],
)
def test_validate_scripted_kwargs_rejects(bot_type, kwargs, exc):
    with pytest.raises(exc):
        validate_scripted_kwargs(bot_type, kwargs)
