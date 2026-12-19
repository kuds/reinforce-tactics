"""
Canonical bot registry.

The single source of truth for mapping a bot-type identifier — canonical
short name (``"simple"``), PascalCase class name (``"SimpleBot"``), or
tournament ``BotType`` enum member — to the scripted bot class, for
deciding which kind of bot any identifier names (:func:`bot_family`), and
for classifying any bot type into the standardized player type
(``'bot'`` / ``'rl'``) used in replays and player configs.

Before this module existed the name→class dispatch was hand-written in
five places (``MixedBot._build_inner``, ``app/bot_factory``,
``tournament/bots``, ``rl/imitation``, ``StrategyGameEnv.reset``) with
two naming conventions, and the player-type classifier three times
(``app/bot_factory``, ``core/game_state``, ``tournament/runner``).
Adding a scripted bot now means adding it to :data:`SCRIPTED_BOTS`
(and :data:`STOCHASTIC_BOTS` when its action choice is rng-driven).

The GUI factory (``app/bot_factory``) and the tournament factory
(``tournament/bots``) both resolve names here, so they accept the same
ones and an unknown name is an error in both. What stays with them is
only what differs by context: what is passed on to a trained model's
bot. Which class plays a model file is decided here
(:func:`build_model_bot`): it was decided four times before, in the two
factories, the GUI's model picker and the ladder.
"""

from __future__ import annotations

import inspect
import io
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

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
from reinforcetactics.game.difficulty import (
    AdvancedDifficultyBot,
    BeginnerDifficultyBot,
    MasterDifficultyBot,
    MediumDifficultyBot,
)

# Ordered choices for a new game's computer seats. Historical opponents below
# keep their own identifiers so training stages and saved games resolve exactly.
DEFAULT_DIFFICULTY = "difficulty_beginner"
DIFFICULTY_BOTS: dict[str, type] = {
    DEFAULT_DIFFICULTY: BeginnerDifficultyBot,
    "difficulty_medium": MediumDifficultyBot,
    "difficulty_advanced": AdvancedDifficultyBot,
    "difficulty_master": MasterDifficultyBot,
}

# Canonical short name → class for every scripted (non-RL) bot.
SCRIPTED_BOTS: dict[str, type] = {
    "simple": SimpleBot,
    "medium": MediumBot,
    "advanced": AdvancedBot,
    "master": MasterBot,
    "mixed": MixedBot,
    "random": RandomBot,
    "balanced_random": BalancedRandomBot,
    "noop": NoopBot,
    **DIFFICULTY_BOTS,
}

# MixedBot can choose any playable scripted strategy except itself.
MIXED_INNER_NAMES = tuple(name for name in SCRIPTED_BOTS if name not in ("mixed", "noop"))

# Bots whose *action selection* consumes the rng stream. The deterministic
# ladder (simple/medium/advanced/master) accepts an rng too, but uses it
# only for shuffle-before-sort tiebreaks — callers that keep separate rng
# streams for the two groups (see rl/imitation) key off this set.
STOCHASTIC_BOTS = frozenset({"mixed", "random", "balanced_random"})

# Short aliases → canonical short name. "bot" is the historic alias for the
# default scripted opponent. These, with the canonical names, are what
# configs and CLIs list (see :func:`accepted_names`).
_SHORT_ALIASES: dict[str, str] = {"bot": "simple"}

# Every accepted alias → canonical short name. Class names also resolve,
# case-insensitively ("SimpleBot" → "simple").
_ALIASES: dict[str, str] = dict(_SHORT_ALIASES)
_ALIASES.update({cls.__name__.lower(): name for name, cls in SCRIPTED_BOTS.items()})

# Constructor arguments every scripted bot takes from its caller rather than
# from ``kwargs`` (see :func:`build_scripted`); never valid as extra kwargs.
_SUPPLIED_ARGS = frozenset({"game_state", "player", "rng"})

_MODEL_TYPES = frozenset({"modelbot", "model"})
_ALPHAZERO_TYPES = frozenset({"alphazerobot", "alphazero"})
# AlphaZeroBot plays a trained network too (through MCTS), so like ModelBot
# it is an 'rl' player; it used to fall through to 'bot' (review rulebots-23).
_RL_TYPES = _MODEL_TYPES | _ALPHAZERO_TYPES | {"rl"}


def _key_of(bot_type: Any) -> str:
    """Normalize an identifier (str, class name, or Enum member) to a key."""
    raw = getattr(bot_type, "value", bot_type)
    return str(raw).strip().lower()


def canonical_name(bot_type: Any) -> str:
    """Resolve any accepted identifier to the canonical short name.

    Raises:
        KeyError: If the identifier names no scripted bot.
    """
    key = _key_of(bot_type)
    key = _ALIASES.get(key, key)
    if key not in SCRIPTED_BOTS:
        raise KeyError(f"Unknown scripted bot type: {bot_type!r} (known: {', '.join(sorted(SCRIPTED_BOTS))})")
    return key


def accepted_names() -> tuple[str, ...]:
    """The scripted-opponent names configs, CLIs and the gym env accept, sorted.

    Every canonical short name in :data:`SCRIPTED_BOTS` (``noop`` included)
    plus the short aliases (``"bot"``). The single list that CLI ``choices``
    and config validation derive from, so a new registry entry (``master``
    was the one that drifted) is accepted everywhere at once.
    :func:`canonical_name` also resolves class names (``"SimpleBot"``);
    those are left out here to keep listings short.
    """
    return tuple(sorted(set(SCRIPTED_BOTS) | set(_SHORT_ALIASES)))


def is_scripted_name(bot_type: Any) -> bool:
    """Whether :func:`canonical_name` resolves ``bot_type`` (no exception)."""
    key = _key_of(bot_type)
    return _ALIASES.get(key, key) in SCRIPTED_BOTS


def constructor_kwargs(bot_type: Any) -> frozenset[str] | None:
    """The extra keyword arguments the scripted bot's constructor takes.

    Everything but ``game_state`` / ``player`` / ``rng``, which callers
    supply themselves. ``None`` means the constructor takes ``**kwargs``
    (anything goes). Raises ``KeyError`` for an unknown bot.
    """
    cls = resolve_scripted(bot_type)
    params = inspect.signature(cls).parameters.values()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return None
    return frozenset(
        p.name
        for p in params
        if p.name not in _SUPPLIED_ARGS and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    )


def validate_scripted_kwargs(bot_type: Any, kwargs: Mapping[str, Any] | None) -> None:
    """Check extra constructor kwargs for a scripted bot before it is built.

    Keys must be parameters of the bot's constructor (see
    :func:`constructor_kwargs`): today only ``random`` (``max_actions``)
    and ``mixed`` take any, so kwargs given for the deterministic ladder,
    which the gym env used to drop silently, are rejected. The values are
    checked too, by each bot's ``validate_config``: RandomBot's
    ``max_actions`` must be an integer >= 1, and ``MixedBot``'s are checked
    in depth (inner bot names, ``p_hard`` in ``[0, 1]``, and
    ``easy_kwargs`` / ``hard_kwargs`` against the inner bots' own
    constructors and values) so a bad bridge stage fails when it is
    configured, not at the random reset whose coin flip first picks the bad
    side.

    Raises:
        KeyError: ``bot_type`` names no scripted bot.
        TypeError: ``kwargs`` (or a nested ``*_kwargs``) is not a mapping.
        ValueError: A key the bot does not take, or a bad MixedBot value.
    """
    name = canonical_name(bot_type)
    if kwargs is None:
        return
    if not isinstance(kwargs, Mapping):
        raise TypeError(f"kwargs for scripted bot {name!r} must be a mapping, got {type(kwargs).__name__}")
    if not kwargs:
        return
    allowed = constructor_kwargs(name)
    if allowed is not None:
        unknown = sorted(set(kwargs) - allowed)
        if unknown:
            raise ValueError(
                f"unknown kwargs {unknown} for scripted bot {name!r}; it takes: {', '.join(sorted(allowed)) or '(none)'}"
            )
    if name == "mixed":
        MixedBot.validate_config(**kwargs)
    elif name == "random":
        RandomBot.validate_config(**kwargs)


def resolve_scripted(bot_type: Any) -> type:
    """The scripted bot class for any accepted identifier (KeyError if unknown)."""
    return SCRIPTED_BOTS[canonical_name(bot_type)]


def build_scripted(
    bot_type: Any,
    game_state: Any,
    player: int,
    rng: random.Random | None = None,
    **kwargs: Any,
) -> Any:
    """Construct a scripted bot bound to ``(game_state, player)``.

    ``rng`` is forwarded to every bot except ``NoopBot`` (which takes no
    rng — it never chooses anything). Extra kwargs are forwarded verbatim.

    Raises:
        KeyError: If ``bot_type`` names no scripted bot.
    """
    cls = resolve_scripted(bot_type)
    if cls is NoopBot:
        return cls(game_state, player=player, **kwargs)
    return cls(game_state, player=player, rng=rng, **kwargs)


def bot_family(bot_type: Any) -> str:
    """Which kind of bot an identifier names: ``'scripted'``, ``'model'`` or ``'alphazero'``.

    Accepts everything :func:`canonical_name` does for the scripted bots,
    ``'model'`` / ``'ModelBot'`` and ``'alphazero'`` / ``'AlphaZeroBot'``,
    in any case. The GUI and tournament factories both dispatch on this, so
    a name is known to both or to neither.

    Raises:
        ValueError: If the identifier names no bot, such as the LLM bots
            (``'llm'``, ``'ClaudeBot'``), which were removed. (The GUI factory
            used to play such a seat as SimpleBot, with a line on stdout.)
    """
    key = _key_of(bot_type)
    if _ALIASES.get(key, key) in SCRIPTED_BOTS:
        return "scripted"
    if key in _MODEL_TYPES:
        return "model"
    if key in _ALPHAZERO_TYPES:
        return "alphazero"
    raw = getattr(bot_type, "value", bot_type)
    raise ValueError(
        f"Unknown bot type: {raw} (accepted: {', '.join(accepted_names())}, model, alphazero, "
        "or a bot class name such as SimpleBot or ModelBot)"
    )


# The kinds of model :func:`load_model_file` reads, and the argument of the
# bot class that takes each one already loaded.
_PRELOADED_ARGUMENT = {"alphazero": "preloaded_network", "feudal": "preloaded_feudal_ckpt", "sb3": "preloaded_model"}


def load_model_file(model_path: Any, data: bytes | None = None) -> tuple[str, Any]:
    """Read the trained model saved at ``model_path`` onto the CPU, for :func:`build_model_bot` to play many times.

    Returns ``(kind, model)``: ``("alphazero", network)``, ``("feudal",
    checkpoint dict)`` or ``("sb3", model)``. A caller that plays one file
    in many games (the ladder keeps one per worker process) reads it once
    and hands the pair to each :func:`build_model_bot` call as ``preloaded``.

    ``data``, if given, is the file's contents, already read: the model is
    loaded from those bytes and the file is not opened (its suffix still
    picks the format). The ladder loads the bytes it has hashed this way.

    Raises:
        ValueError: If a ``.pt`` file is neither a Feudal RL nor an
            AlphaZero checkpoint.
        FileNotFoundError: If there is no file at ``model_path``.
        ImportError: If the model's framework is not installed.
    """
    path = Path(model_path)
    source = path if data is None else io.BytesIO(data)
    if path.suffix == ".pt":
        from reinforcetactics.rl.saved_policy import inspect_pt_checkpoint

        kind, ckpt = inspect_pt_checkpoint(source)
        if kind == "alphazero":
            from reinforcetactics.game.alphazero_bot import AlphaZeroBot

            network, _ = AlphaZeroBot.load_network_from_checkpoint(ckpt, device="cpu")
            return kind, network
        if kind != "feudal":
            raise ValueError(f"Unrecognized .pt checkpoint format: {model_path}")
        return kind, ckpt
    from reinforcetactics.rl.saved_policy import load_saved_policy

    return "sb3", load_saved_policy(source, device="cpu")


def build_model_bot(
    game_state: Any, player: int, model_path: Any, *, preloaded: tuple[str, Any] | None = None, **kwargs: Any
) -> Any:
    """Construct the bot that plays the trained model saved at ``model_path``.

    The one place that decides which class loads a model file: a
    Stable-Baselines3 ``.zip`` and a Feudal RL ``.pt`` are played by
    ``ModelBot``, an AlphaZero ``.pt`` by ``AlphaZeroBot``. A ``.pt`` is
    told apart by its payload (``saved_policy.inspect_pt_checkpoint``),
    which is handed to the bot so the file is read once. ``preloaded`` is
    what :func:`load_model_file` read from ``model_path``; with it the file
    is not read at all. ``kwargs`` go to the class that is built.

    Raises:
        ValueError: If ``model_path`` is empty, a ``.pt`` file is neither
            a Feudal RL nor an AlphaZero checkpoint, or ``preloaded`` names
            a kind :func:`load_model_file` does not return.
        FileNotFoundError: If there is no file at ``model_path``.
        ImportError: If the model's framework is not installed.
    """
    if not model_path:
        raise ValueError("model_path is required for a model bot")
    path = Path(model_path)
    kind: str | None = None
    if preloaded is not None:
        kind, model = preloaded
        if kind not in _PRELOADED_ARGUMENT:
            raise ValueError(
                f"Unknown preloaded model kind {kind!r} (load_model_file returns {', '.join(_PRELOADED_ARGUMENT)})"
            )
        kwargs = {_PRELOADED_ARGUMENT[kind]: model, **kwargs}
    elif path.suffix == ".pt" and path.is_file():
        from reinforcetactics.rl.saved_policy import inspect_pt_checkpoint

        kind, ckpt = inspect_pt_checkpoint(path)
        if kind not in ("alphazero", "feudal"):
            raise ValueError(f"Unrecognized .pt checkpoint format: {model_path}")
        kwargs = {("preloaded_ckpt" if kind == "alphazero" else "preloaded_feudal_ckpt"): ckpt, **kwargs}
    if kind == "alphazero":
        from reinforcetactics.game.alphazero_bot import AlphaZeroBot

        return AlphaZeroBot(game_state, player=player, model_path=str(model_path), **kwargs)
    from reinforcetactics.game.model_bot import ModelBot

    return ModelBot(game_state, player=player, model_path=str(model_path), **kwargs)


def player_type(bot_type: Any) -> str:
    """Standardized player type for replays/configs: ``'rl'`` or ``'bot'``.

    Accepts class names ("ModelBot"), short names, tournament ``BotType``
    members, and the already-resolved type string "rl". Anything
    unrecognized classifies as ``'bot'`` — matching the historic fallback
    in every one of the three classifiers this replaces. (Replays recorded
    before the LLM bots were removed may still name the type ``'llm'``.)
    """
    key = _key_of(bot_type)
    if key in _RL_TYPES:
        return "rl"
    return "bot"
