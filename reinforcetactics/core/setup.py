"""
Starting a game: one description (``GameSetup``) and one factory (``new_game``).

Every driver that starts a game from a map -- the GUI, the gym env, the
tournament runner, the bot ladder, behaviour-cloning recording and AlphaZero
self-play -- builds its ``GameState`` here, so a missing map file, a map the
seats do not fit and an option one driver forgot to pass fail the same way
everywhere. Saves and replays are not started here: they restore a recorded
position (``GameState.from_dict``, ``utils.replay_actions``).

No pygame and no ``reinforcetactics.rl`` imports: this is engine code.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from reinforcetactics.core.game_state import GameState
from reinforcetactics.rules import TileType, normalize_enabled_units
from reinforcetactics.utils.file_io import FileIO

# Source checkouts keep maps/ next to the package; an installed package has
# no such directory and only the path as given is tried.
_REPO_ROOT = Path(__file__).resolve().parents[2]

_TILE_CODES = frozenset(tile_type.value for tile_type in TileType)


@dataclass(frozen=True, eq=False)
class GameSetup:
    """Everything that defines a new game.

    The terrain is, in order of precedence, ``map_data`` (a grid the caller
    already holds), ``map_file`` (a CSV map) or a generated map of
    ``random_map_size`` drawn from ``map_seed``. A ``map_file`` given
    alongside ``map_data`` is only recorded as the game's map reference.

    Attributes:
        map_file: Path of a CSV map, tried as given and then relative to the
            repository root (see ``resolve_map_path``).
        map_data: Tile codes by row (DataFrame, array or list of lists).
        num_players: Number of seats.
        max_turns: Turn limit (``None`` for unlimited).
        enabled_units: Unit codes that can be recruited, in the order create
            actions list them (``None`` for all).
        fog_of_war: Whether players see only what their units see.
        engine_overrides: Sparse overlay over the engine constants
            (``GameState.ENGINE_OVERRIDE_KEYS``).
        teams: Optional ``{player: team}``; must agree with the map's own.
        seed: Seed of the game's combat RNG (``None`` draws one from entropy).
        map_seed: Seed of a generated map (``None`` uses the global NumPy RNG).
        random_map_size: ``(width, height)`` of a generated map.
    """

    map_file: str | None = None
    map_data: Any | None = None
    num_players: int = 2
    max_turns: int | None = None
    enabled_units: Sequence[str] | None = None
    fog_of_war: bool = False
    engine_overrides: Mapping[str, Any] | None = None
    teams: Mapping[int, int] | None = None
    seed: int | None = None
    map_seed: int | None = None
    random_map_size: tuple[int, int] = (20, 20)


def resolve_map_path(map_file: str | Path) -> Path:
    """``map_file`` as given if it exists, else relative to the repository root.

    Raises:
        FileNotFoundError: naming the path asked for and where it was looked up.
    """
    path = Path(map_file)
    if path.is_file():
        return path
    searched = [Path.cwd()]
    if not path.is_absolute():
        candidate = _REPO_ROOT / path
        if candidate.is_file():
            return candidate
        searched.append(_REPO_ROOT)
    # Once each: run from the repository root, the two are one directory.
    where = " and ".join(dict.fromkeys(str(p) for p in searched))
    raise FileNotFoundError(f"map file not found: {map_file} (looked in {where})")


def load_map_file(map_file: str | Path) -> Any:
    """The map in ``map_file`` as a DataFrame of tile codes.

    Raises:
        FileNotFoundError: if there is no such file (see ``resolve_map_path``).
        ValueError: if it is not a rectangular grid of tile codes.
    """
    return FileIO.read_map(resolve_map_path(map_file))


def load_map_data(setup: GameSetup) -> Any:
    """The terrain ``setup`` plays on: its grid, its map file or a generated map."""
    if setup.map_data is not None:
        return setup.map_data
    if setup.map_file:
        return load_map_file(setup.map_file)
    width, height = setup.random_map_size
    return FileIO.generate_random_map(width, height, num_players=setup.num_players, seed=setup.map_seed)


def _owned_tiles(map_data: Any) -> list[tuple[str, int]]:
    """``(tile type, owner)`` of every well-formed owned tile code in the map."""
    owned = []
    for cell in np.asarray(map_data, dtype=object).ravel():
        parts = [part.strip() for part in str(cell).split("_")]
        if len(parts) > 1 and parts[1].isdigit():
            owned.append((parts[0], int(parts[1])))
    return owned


def validate_map(map_data: Any, num_players: int) -> list[str]:
    """Why a ``num_players`` game cannot be started on ``map_data`` (empty if it can).

    The engine itself is lenient -- an unknown tile code becomes ocean, an
    owner without a seat keeps its structures -- because scenario positions
    and tests build partial boards on purpose. A new game needs more: with
    a seat that owns no headquarters the game can never end, and seizing a
    headquarters whose owner has no seat ends it for the wrong reason.
    """
    grid = np.asarray(map_data, dtype=object)
    if grid.ndim != 2 or grid.size == 0:
        return ["the map is not a rectangular grid of tile codes"]

    problems: list[str] = []
    unknown: dict[str, tuple[int, int]] = {}
    for (y, x), cell in np.ndenumerate(grid):
        code = str(cell).strip()
        parts = [part.strip() for part in code.split("_")]
        well_formed = parts[0] in _TILE_CODES and len(parts) <= 3 and all(part.isdigit() for part in parts[1:])
        if not well_formed:
            unknown.setdefault(code, (x, y))
    if unknown:
        listed = ", ".join(f"{code!r} at ({x}, {y})" for code, (x, y) in list(unknown.items())[:5])
        more = f" and {len(unknown) - 5} more" if len(unknown) > 5 else ""
        problems.append(f"unknown tile code {listed}{more}")

    owned = _owned_tiles(grid)
    seats = set(range(1, num_players + 1))
    strangers = sorted({owner for _, owner in owned} - seats)
    if strangers:
        problems.append(
            f"tiles belong to player {', '.join(map(str, strangers))}, but the game has players 1 to {num_players}"
        )
    homeless = sorted(seats - {owner for tile_type, owner in owned if tile_type == TileType.HEADQUARTERS.value})
    if homeless:
        problems.append(f"player {', '.join(map(str, homeless))} has no headquarters")
    return problems


def startable_map_problems(map_data: Any, num_players: int) -> list[str]:
    """Why a new ``num_players`` game on ``map_data`` could not be played out (empty if it can).

    ``validate_map`` plus the check the New Game menu and directory
    tournaments make before offering a map: every seat owns a building, the
    only structure that recruits units. A new game starts with an empty
    board, so on terrain without one (the layouts under the bundled scenario
    saves) nobody ever fields a unit. Such terrain is still valid for a
    saved position, and ``new_game`` accepts it when asked for by name.
    """
    problems = validate_map(map_data, num_players)
    if not problems:
        producers = {owner for tile_type, owner in _owned_tiles(map_data) if tile_type == TileType.BUILDING.value}
        idle = sorted(set(range(1, num_players + 1)) - producers)
        if idle:
            problems.append(f"player {', '.join(map(str, idle))} owns no building, so it can never recruit a unit")
    return problems


def is_startable_map(map_data: Any, num_players: int) -> bool:
    """Whether a new ``num_players`` game on ``map_data`` can be played out (``startable_map_problems``)."""
    return not startable_map_problems(map_data, num_players)


def new_game(setup: GameSetup, *, validate: bool = True) -> GameState:
    """Start the game ``setup`` describes.

    Args:
        setup: The game to start.
        validate: Check that the map fits the seats (``validate_map``).
            Pass ``False`` only to rebuild a game from terrain that was
            already checked, e.g. the gym env's per-episode reset.

    Raises:
        FileNotFoundError: if ``setup.map_file`` does not exist.
        ValueError: if the map or an option is not valid for a new game.
        TypeError: if ``enabled_units`` is a string.
    """
    map_data = load_map_data(setup)
    if validate:
        problems = validate_map(map_data, setup.num_players)
        if problems:
            source = setup.map_file or ("the given map" if setup.map_data is not None else "the generated map")
            raise ValueError(f"Cannot start a {setup.num_players}-player game on {source}: {'; '.join(problems)}")
    game = GameState(
        map_data,
        num_players=setup.num_players,
        max_turns=setup.max_turns,
        enabled_units=None if setup.enabled_units is None else normalize_enabled_units(setup.enabled_units),
        fog_of_war=setup.fog_of_war,
        engine_overrides=None if setup.engine_overrides is None else dict(setup.engine_overrides),
        seed=setup.seed,
        teams=None if setup.teams is None else dict(setup.teams),
    )
    if setup.map_file:
        # Saves and replays name the map the game was started on.
        game.map_file_used = str(setup.map_file)
    return game
