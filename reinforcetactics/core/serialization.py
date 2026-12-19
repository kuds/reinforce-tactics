"""Saves and replays: GameState to and from JSON-ready dicts (review core-16).

Moved out of ``game_state.py`` so persistence can be read and changed
without the rules engine around it. ``GameState`` keeps its methods
(``to_dict``, ``from_dict``, ``saved_map_data``, ``save_to_file``,
``save_replay_to_file``, ``build_player_config``), which call these.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import logging
import random
import struct
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Any

import pandas as pd

from reinforcetactics.core.unit import Unit

if TYPE_CHECKING:
    from reinforcetactics.core.game_state import GameState

# Version of the save format written by ``GameState.to_dict``, and the
# oldest one ``from_dict`` loads. Version 1 (a save without the field:
# everything before it existed) is refused with a clear error. Version 2
# records what ``from_dict`` needs to resume a game exactly
# (winning_action_index, healing_totals, per-unit has_moved, fog-of-war
# attack snapshot and ambushed flag, the fog-of-war state). Early version 2
# saves also carry padding metadata (original_map_width/height,
# map_padding_offset_x/y, original_map_data); nothing ever set it, so it
# always described the saved grid itself, and ``from_dict`` ignores it.
# Later additions, optional on load: per-unit haste_refreshed, the
# fog-of-war pre-move view cancel_move restores, and initial_state (see
# ``starting_position``).
SAVE_FORMAT_VERSION = 2

# Load warnings keep the logger they had while this code lived in
# game_state.py, so log filters set up for it still apply.
logger = logging.getLogger("reinforcetactics.core.game_state")


def rng_state_for_save(rng: Any) -> str | None:
    """The game RNG's exact position, compact enough for a JSON save.

    The seed alone only reproduces a game from turn 0; a mid-game save
    also needs the stream position so a reload rolls what the unsaved
    game would have rolled. None for a caller-supplied source whose
    state cannot be captured.
    """
    if not isinstance(rng, random.Random):
        return None
    try:
        version, internal, gauss_next = rng.getstate()
    except NotImplementedError:  # e.g. random.SystemRandom
        return None
    packed = base64.b64encode(struct.pack(f"<{len(internal)}I", *internal)).decode("ascii")
    return f"{version}:{gauss_next!r}:{packed}"


def rng_from_save(encoded: str) -> random.Random:
    """Rebuild the RNG ``rng_state_for_save`` captured."""
    version, gauss_next, packed = encoded.split(":", 2)
    raw = base64.b64decode(packed)
    internal = struct.unpack(f"<{len(raw) // 4}I", raw)
    rng = random.Random()
    rng.setstate((int(version), internal, None if gauss_next == "None" else float(gauss_next)))
    return rng


def unit_to_save_dict(unit: Unit) -> dict[str, Any]:
    """``unit.to_dict()`` plus, under fog of war, the view ``cancel_move`` restores.

    A unit whose move can still be cancelled carries its side's
    visibility map from before the move, so a game saved at that point
    can cancel it after loading, taking back what the move revealed.
    """
    data = unit.to_dict()
    if unit.pre_move_visibility is not None:
        data["pre_move_visibility"] = unit.pre_move_visibility.to_dict()
    return data


def starting_position(game: GameState) -> dict[str, Any]:
    """The position ``game`` is in now, as the record a replay can start from.

    A game's action log only rebuilds the game when it starts from the bare
    map. A game continued from a save with no log of its own (the bundled
    scenarios) starts with armies, gold and structures that no action
    created, so ``from_dict`` keeps this record of where it started
    (``GameState.initial_state``) and the replay writer stores it as
    ``game_info["initial_state"]`` (see ``restore_starting_position``).
    JSON-ready, and the same before and after a JSON round trip.
    """
    return {
        "current_player": game.current_player,
        "turn_number": game.turn_number,
        "player_gold": {str(p): gold for p, gold in game.player_gold.items()},
        "healing_totals": {str(p): dict(totals) for p, totals in game.healing_totals.items()},
        "eliminated_players": sorted(game.eliminated_players),
        "next_unit_id": game._next_unit_id,
        "units": [unit.to_dict() for unit in game.units],
        "tiles": game.grid.to_dict()["tiles"],
    }


def _restore_units(game: GameState, units: list[dict[str, Any]]) -> None:
    """Replace the game's units with saved ones, built with this game's stats.

    The game's own table (engine_overrides may change it) rather than the
    module defaults, so max_health and attack match the game the save was
    made in.
    """
    game.units = []
    for unit_data in units:
        unit = Unit.from_dict(unit_data, stats=game.unit_data[unit_data["type"]])
        if game.fog_of_war and unit_data.get("pre_move_visibility") is not None:
            unit.pre_move_visibility = game.fog.map_from_dict(unit_data["pre_move_visibility"], unit.player)
        game.units.append(unit)


def _restore_tiles(game: GameState, tiles: list[dict[str, Any]]) -> None:
    """Set the owner, HP and regeneration of every saved structure that is on the board."""
    for tile_data in tiles:
        x, y = tile_data["x"], tile_data["y"]
        if 0 <= x < game.grid.width and 0 <= y < game.grid.height:
            tile = game.grid.tiles[y][x]
            # Restore a recorded neutral owner too: an eliminated
            # player's structures turn neutral (review core-7).
            if "player" in tile_data:
                tile.player = tile_data["player"] or None
            if tile_data.get("health") is not None:
                tile.health = tile_data["health"]
            if tile_data.get("regenerating") is not None:
                tile.regenerating = tile_data["regenerating"]


def _moved_unit(unit_data: dict[str, Any], translate: Callable[[int, int], tuple[int, int]]) -> dict[str, Any]:
    """``unit_data`` with every coordinate passed through ``translate``."""
    moved = dict(unit_data)
    moved["x"], moved["y"] = translate(unit_data["x"], unit_data["y"])
    if unit_data.get("original_x") is not None and unit_data.get("original_y") is not None:
        moved["original_x"], moved["original_y"] = translate(unit_data["original_x"], unit_data["original_y"])
    if unit_data.get("visible_enemies_at_action_start") is not None:
        moved["visible_enemies_at_action_start"] = [
            list(translate(x, y)) for x, y in unit_data["visible_enemies_at_action_start"]
        ]
    return moved


def restore_starting_position(
    game: GameState, position: Mapping[str, Any], translate: Callable[[int, int], tuple[int, int]] | None = None
) -> None:
    """Put a recorded ``starting_position`` onto a freshly built game, for replay playback.

    ``translate`` maps the record's coordinates (the game's own grid) onto
    ``game``'s, for a playback that frames the map for display. Each
    player's fog-of-war view is recomputed from the restored board; what
    they had explored before is not part of the record.
    """
    if translate is None:
        units = list(position.get("units", []))
        tiles = list(position.get("tiles", []))
    else:
        units = [_moved_unit(unit_data, translate) for unit_data in position.get("units", [])]
        tiles = []
        for tile_data in position.get("tiles", []):
            x, y = translate(tile_data["x"], tile_data["y"])
            tiles.append({**tile_data, "x": x, "y": y})

    game.current_player = position.get("current_player", 1)
    game.turn_number = position.get("turn_number", 0)
    for p, gold in (position.get("player_gold") or {}).items():
        game.player_gold[int(p)] = gold
    for p, totals in (position.get("healing_totals") or {}).items():
        game.healing_totals[int(p)] = {"hp": int(totals.get("hp", 0)), "gold": int(totals.get("gold", 0))}
    game.eliminated_players = {int(p) for p in position.get("eliminated_players", [])}
    game._next_unit_id = position.get("next_unit_id", 0)
    _restore_units(game, units)
    _restore_tiles(game, tiles)
    game._invalidate_cache()
    game.fog.reset()


def structure_checksum(game: GameState) -> str:
    """A digest of every structure's owner, HP and regeneration, in board order.

    Board order without coordinates, so a game and its playback on a map
    framed for display give the same value. The replay writers record it as
    ``game_info["final_structure_checksum"]``: unit counts and HP do not
    show a playback whose structures alone ended up different.
    """
    state = [
        [tile.type, tile.player, tile.health, bool(tile.regenerating)]
        for row in game.grid.tiles
        for tile in row
        if tile.is_capturable()
    ]
    return hashlib.sha256(json.dumps(state).encode("utf-8")).hexdigest()[:16]


def game_to_dict(game: GameState) -> dict[str, Any]:
    """Convert game state to dictionary for serialization (``GameState.to_dict``).

    Records everything ``from_dict`` needs to resume the game exactly:
    ``from_dict(json(to_dict(g))).to_dict()`` equals ``json(to_dict(g))``,
    and both games offer every player the same legal actions (see
    tests/test_save_roundtrip_core.py). Not recorded: the legal-action
    caches and the UI-only ``Unit.selected``. Mutable containers are
    copied, so the result shares nothing with the live game.
    """
    save_data = {
        "save_format_version": SAVE_FORMAT_VERSION,
        "timestamp": game.game_start_time.strftime("%Y-%m-%d %H-%M-%S"),
        "current_player": game.current_player,
        "num_players": game.num_players,
        "player_gold": dict(game.player_gold),
        "turn_number": game.turn_number,
        "game_over": game.game_over,
        "winner": game.winner,
        # from_dict has always read these two back; without them a
        # turn-limited game reloaded as unlimited and a finished game
        # lost how it ended.
        "end_reason": game.end_reason,
        "max_turns": game.max_turns,
        # The index of the action that ended the game, and the
        # game-lifetime auto-heal totals: both feed the replay's
        # integrity fields, which were wrong for continued games.
        "winning_action_index": game.game_over_action_index,
        "healing_totals": {p: dict(t) for p, t in game.healing_totals.items()},
        "map_file": game.map_file_used,
        # The exact tile codes the grid was built from (after any UI
        # padding), written for every save, not only map-file-less ones.
        # "tiles" below holds only capturable tiles, so without this a
        # random-map save could never be reloaded, and a save that
        # points at a map file breaks silently if that file is later
        # edited, renamed or padded differently: unit and structure
        # coordinates would land on different terrain. The cost is one
        # short string per tile: a fixed ~7 KB for the usual 24x24 padded
        # map at the save writer's indent=2, about a quarter of an
        # early-game save and a shrinking share as action_history grows.
        "map_data": [list(row) for row in game.initial_map_data],
        "player_configs": copy.deepcopy(game.player_configs),
        "enabled_units": list(game.enabled_units),
        "fog_of_war": game.fog_of_war,
        "fog_of_war_method": game.fog_of_war_method,
        # What each player has explored and remembers. Without it a
        # reloaded fog-of-war game re-fogged every tile out of current
        # sight and forgot every structure (critic-integration-11).
        # Keyed by str(player) so the dict is the same before and after
        # a JSON round trip.
        "fog_of_war_state": game.fog.to_dict(),
        # Persist the engine-constant overlay so a reloaded game runs under
        # the same balance (damage_model, structure HP, economy, unit cap)
        # it was saved under.
        "engine_overrides": game.engine_config.to_overrides(),
        # The combat RNG (review core-10): its seed, and its position so a
        # reloaded game rolls exactly what the unsaved game would have.
        "seed": game.seed,
        "rng_state": rng_state_for_save(game.rng),
        # Every seat's team and who is out (review core-4/core-7). Teams a
        # map declares are re-derived from map_data on load and must
        # agree; this also carries ones passed as GameState(teams=...).
        "teams": game.teams,
        "eliminated_players": sorted(game.eliminated_players),
        "units": [unit_to_save_dict(unit) for unit in game.units],
        "tiles": game.grid.to_dict()["tiles"],
        # Records are never edited once written, so a new list suffices.
        "action_history": list(game.action_history),
        # Restore the per-game unit-id counter on reload so newly
        # created units after load don't reuse retired ids
        # (which would let the replay v3 dispatch route an action
        # to the wrong unit -- exactly the brittleness this whole
        # schema bump is meant to eliminate).
        "next_unit_id": game._next_unit_id,
    }
    # Where the action log starts, for a game that did not start from the
    # bare map. A save with no log yet is itself that position (from_dict
    # derives it), so it is written only once there is a log.
    if game.initial_state is not None and game.action_history:
        save_data["initial_state"] = copy.deepcopy(game.initial_state)
    return save_data


def save_to_file(game: GameState, filepath: str | None = None) -> str:
    """
    Save game state to file.

    Args:
        game: The game to save
        filepath: Path to save file (auto-generated if None)

    Returns:
        Path to saved file

    Raises:
        OSError: If the file cannot be written (see ``FileIO.save_game``).
    """
    from reinforcetactics.utils.file_io import FileIO

    return FileIO.save_game(game, filepath)


def replay_player_type(config: dict[str, Any]) -> str:
    """
    Get the standardized player type for replay logs.

    Args:
        config: Player configuration dictionary

    Returns:
        Player type string: 'human', 'bot', 'llm', or 'rl'
    """
    if config.get("type") == "human":
        return "human"

    # Prefer the type already resolved by the app / tournament layers
    # (create_bots_from_config and the tournament runner both stamp it).
    resolved = config.get("player_type")
    if resolved:
        return resolved

    # Fallback for configs that never went through those layers.
    # Deferred import: the engine must not import the game layer at
    # module load (core stays self-contained); this only runs on the
    # save-replay path.
    from reinforcetactics.game.bot_registry import player_type

    return player_type(config.get("bot_type", ""))


def build_player_config(
    player_no: int, name: str, player_type: str, temperature: float | None = None, max_tokens: int | None = None
) -> dict[str, Any]:
    """
    Build a standardized player config for replay logs.

    Args:
        player_no: Player number (1, 2, etc.)
        name: Display name for the player/bot
        player_type: One of 'human', 'bot', 'llm', 'rl'
        temperature: LLM temperature (only for llm type)
        max_tokens: LLM max tokens (only for llm type)

    Returns:
        Standardized player config dictionary
    """
    config: dict[str, Any] = {"player_no": player_no, "type": player_type, "name": name}

    # Add LLM-specific fields
    if player_type == "llm":
        config["temperature"] = temperature
        config["max_tokens"] = max_tokens

    return config


def _replay_player_configs(game: GameState) -> list[dict[str, Any]]:
    """The game's seats in the replay log's standard form (see ``build_player_config``)."""
    configs = []
    for i, config in enumerate(game.player_configs):
        # A seat already in the standard form (it has 'player_no') is kept.
        if "player_no" in config:
            configs.append(config)
            continue
        # The GUI's seat form (player_name, player_type, bot_type, ...).
        player_type = replay_player_type(config)
        standard = {
            "player_no": i + 1,
            "type": player_type,
            "name": config.get("player_name", config.get("name", "Unknown")),
        }
        if player_type == "llm":
            standard["temperature"] = config.get("temperature", None)
            standard["max_tokens"] = config.get("max_tokens", None)
        configs.append(standard)
    return configs


def build_replay_game_info(
    game: GameState, *, map_file: str | None = None, extra: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The ``game_info`` of ``game``'s replay: what every replay writer records.

    The one layout the replay list, the replay viewer and video export
    read. ``GameState.save_replay_to_file`` writes it as is; the tournament
    runner adds its own fields (bot names, per-seat totals) through
    ``extra``, whose entries win over the ones built here.

    Args:
        game: The game whose replay is being written
        map_file: The map's path, for a caller that knows it when the game
            does not (``game.map_file_used`` is the default)
        extra: Further entries, merged last
    """
    from reinforcetactics import __version__ as _rt_version

    # Final-state snapshot, doubling as replay-integrity checksums: after
    # the action log has been played back, the game must match them.
    final_units_by_player: dict[int, list] = {}
    for u in game.units:
        final_units_by_player.setdefault(u.player, []).append(u)
    final_counts = {p: len(us) for p, us in final_units_by_player.items()}
    final_hp = {p: sum(u.health for u in us) for p, us in final_units_by_player.items()}

    game_info: dict[str, Any] = {
        "num_players": game.num_players,
        "max_turns": game.max_turns,
        "total_turns": game.turn_number,
        "winner": game.winner,
        "game_over": game.game_over,
        "end_reason": game.end_reason,
        "winning_action_index": game.game_over_action_index,
        "start_time": game.game_start_time.isoformat(),
        "end_time": datetime.now().isoformat(),
        "map_file": map_file if map_file is not None else game.map_file_used,
        # The grid the actions' coordinates refer to (see record_action)
        "initial_map": game.initial_map_data,
        "player_configs": _replay_player_configs(game),
        "enabled_units": game.enabled_units,
        "fog_of_war": game.fog_of_war,
        "fog_of_war_method": game.fog_of_war_method,
        # Seed of the combat RNG, so the game can be re-run (core-10).
        "seed": game.seed,
        "library_version": _rt_version,
        "replay_schema_version": 3,
        "final_unit_counts": final_counts,
        "final_hp_totals": final_hp,
        # Unit counts and HP do not show a playback whose structures alone
        # ended up different; this does. Replays written before it was
        # added have no such entry.
        "final_structure_checksum": structure_checksum(game),
        # Structure auto-heal economics (HP restored / gold spent per
        # player over the whole game). Queryable without re-simulating
        # the action log, and doubles as a replay-integrity checksum:
        # playback re-executes end_turn, so a faithful replay's
        # re-accumulated healing_totals must match these values.
        "healing_totals": {p: dict(t) for p, t in game.healing_totals.items()},
        # What the replay's GameState must be built with to play the log
        # back faithfully (see replay_actions.replay_game_state_kwargs):
        # the balance overlay (e.g. begin_first_turn gives Player 1 turn-0
        # income its first creates may spend) and the teams (explicit
        # ones are not in the map). eliminated_players is informational.
        "engine_overrides": game.engine_overrides,
        "begin_first_turn": game.begin_first_turn,
        "teams": game.teams,
        "eliminated_players": sorted(game.eliminated_players),
    }
    if game.initial_state is not None:
        # The position the action log starts from, for a game continued
        # from a save that had no log (see starting_position). Absent for a
        # game that started from the bare map.
        game_info["initial_state"] = game.initial_state
    if extra:
        game_info.update(extra)
    return game_info


def save_replay_to_file(game: GameState, filepath: str | None = None) -> str:
    """
    Save replay to file.

    Args:
        game: The game whose replay to save
        filepath: Path to replay file (auto-generated if None)

    Returns:
        Path to saved replay

    Raises:
        OSError: If the file cannot be written (see ``FileIO.save_replay``).
    """
    from reinforcetactics.utils.file_io import FileIO

    return FileIO.save_replay(game.action_history, build_replay_game_info(game), filepath)


def saved_map_data(save_data: dict[str, Any]) -> pd.DataFrame | None:
    """Return the terrain a save recorded via ``to_dict``, or None if it recorded none."""
    terrain = save_data.get("map_data")
    if not terrain:
        return None
    return pd.DataFrame(terrain)


def game_from_dict(cls: type[GameState], save_data: dict[str, Any], map_data=None) -> GameState:
    """
    Restore game state from dictionary (``GameState.from_dict``).

    Loads save format version ``SAVE_FORMAT_VERSION``. A field the format
    gained later (see ``SAVE_FORMAT_VERSION``) is optional and takes the
    value a new game would have.

    Args:
        cls: The GameState class to build
        save_data: Dictionary with saved game data
        map_data: Map data (2D array). ``None`` rebuilds the grid from the
            terrain ``to_dict`` records under ``"map_data"``.

    Returns:
        Restored GameState instance

    Raises:
        ValueError: If the save is format version 1 (or its version is not
            a number), or if ``map_data`` is None and the save records no
            terrain.
    """
    # Checked before anything is read: a version 1 save lacks the unit
    # ids, terrain and resume state the rest of this function relies on,
    # and loading it anyway would give a silently different game.
    raw_version = save_data.get("save_format_version", 1)
    try:
        version = int(raw_version)
    except (TypeError, ValueError):
        raise ValueError(f"save_format_version must be an integer, got {raw_version!r}") from None
    if version < SAVE_FORMAT_VERSION:
        raise ValueError(
            f"save format v{version} is no longer supported; only saves written in format v{SAVE_FORMAT_VERSION} can be loaded"
        )
    if version > SAVE_FORMAT_VERSION:
        logger.warning(
            "Save format version %s is newer than this version of the game (%s); loading what it recognises",
            version,
            SAVE_FORMAT_VERSION,
        )

    if map_data is None:
        map_data = saved_map_data(save_data)
        if map_data is None:
            raise ValueError("Save has no recorded terrain ('map_data'); pass the map explicitly")

    # Every container read from save_data is copied: the caller keeps its
    # dict, and a game must not share lists with it (or with the
    # class-level ALL_UNIT_TYPES) that either side could mutate.
    saved_units = save_data.get("enabled_units")
    enabled_units = list(saved_units) if saved_units is not None else list(cls.ALL_UNIT_TYPES)

    fog_of_war = save_data.get("fog_of_war", False)

    # Extract fog_of_war_method (default to 'simple_radius' if FOW enabled, 'none' otherwise)
    fog_of_war_method = save_data.get("fog_of_war_method", "simple_radius" if fog_of_war else "none")

    max_turns = save_data.get("max_turns")
    # Restore the engine-constant overlay (damage_model / structure HP /
    # economy / unit cap).
    engine_overrides = copy.deepcopy(save_data.get("engine_overrides") or {})
    # JSON turns the int player keys into strings. An early version 2
    # save, from before teams existed, has none and was played
    # free-for-all, whatever team codes its map carries: load it that way
    # (map_teams=False).
    teams = {int(p): int(t) for p, t in (save_data.get("teams") or {}).items()} or None
    game = cls(
        map_data,
        save_data.get("num_players", 2),
        max_turns=max_turns,
        enabled_units=enabled_units,
        fog_of_war=fog_of_war,
        engine_overrides=engine_overrides,
        # A save that records no seed (early version 2 saves, the bundled
        # scenarios) gets a fresh one.
        seed=save_data.get("seed"),
        teams=teams,
        map_teams="teams" in save_data,
    )
    # What a new game on this map looks like, to tell below whether the save
    # is of one.
    new_game_position = starting_position(game)
    if save_data.get("rng_state"):
        # Continue the saved stream exactly. The seed stays what the save
        # recorded (None for a caller-supplied rng), not a fresh draw.
        game.rng = rng_from_save(save_data["rng_state"])
        game.seed = save_data.get("seed")
    game.eliminated_players = {int(p) for p in save_data.get("eliminated_players", [])}

    # Restore the fog of war method
    game.fog.method = fog_of_war_method

    try:
        game.game_start_time = datetime.strptime(save_data["timestamp"], "%Y-%m-%d %H-%M-%S")
    except (KeyError, TypeError, ValueError):
        pass  # keep "now" for saves without a usable timestamp
    game.current_player = save_data.get("current_player", 1)
    game.turn_number = save_data.get("turn_number", 0)
    game.game_over = save_data.get("game_over", False)
    game.winner = save_data.get("winner")
    game.end_reason = save_data.get("end_reason")
    game.game_over_action_index = save_data.get("winning_action_index")
    # Restore the unit-id counter, so units created after the load do not
    # reuse an id.
    game._next_unit_id = save_data.get("next_unit_id", 0)

    # Fix player_gold dictionary key type (JSON serializes as strings)
    saved_gold = save_data.get("player_gold", {})
    game.player_gold = {int(k): v for k, v in saved_gold.items()}

    # Game-lifetime auto-heal totals
    for p, totals in (save_data.get("healing_totals") or {}).items():
        game.healing_totals[int(p)] = {"hp": int(totals.get("hp", 0)), "gold": int(totals.get("gold", 0))}

    game.map_file_used = save_data.get("map_file")

    # Restore player_configs
    game.player_configs = copy.deepcopy(save_data.get("player_configs", []))

    _restore_units(game, save_data.get("units", []))
    _restore_tiles(game, save_data.get("tiles", []))

    # Restore action history (for continuing replay recording from a loaded save)
    game.action_history = copy.deepcopy(save_data.get("action_history", []))
    # Where that log starts. A save that carries no log is the starting
    # position itself, unless it is simply a new game.
    if save_data.get("initial_state") is not None:
        game.initial_state = copy.deepcopy(save_data["initial_state"])
    elif not game.action_history:
        position = starting_position(game)
        if position != new_game_position:
            game.initial_state = position

    # Fog of war: restore what each player had explored and remembers.
    # The maps __init__ computed describe the fresh map, not this game.
    game.fog.restore(save_data.get("fog_of_war_state"))

    game._invalidate_cache()
    return game
