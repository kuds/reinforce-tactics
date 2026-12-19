"""Apply recorded action outcomes directly to a GameState during replay.

A replay (``replay_schema_version`` 3 in its game_info, the only schema
this module plays) carries enough information per action -- HP after,
killed flags, counter damage, etc. -- that the replay player can mutate
state directly instead of re-calling the engine. That sidesteps two
divergence sources:

  * RNG inside ``mechanics.attack_unit`` (Rogue evade roll)
  * Cascading state drift once any single action's recomputation
    disagrees with the recorded outcome

Every action is also tagged with the stable ``actor_unit_id`` /
``target_unit_id`` of the units involved. The helpers look up units by
id so position drift (e.g. a buggy bot iteration that calls
``move_unit`` on a unit whose ``unit.x, unit.y`` are stale) can't
silently mis-route the action in the replay. When the recorded id isn't
in ``self.units`` (real divergence), the helpers emit a warning and fall
back to position-based recovery so the cascade stops loudly instead of
quietly.

Schemas 1 and 2 (games recorded before unit ids) are no longer played
back: :func:`get_schema_version` refuses them.

These helpers are shared by :mod:`reinforcetactics.utils.replay_player`
and :mod:`reinforcetactics.utils.video` so the two playback paths
stay in sync.
"""

import logging
from collections.abc import Callable
from typing import Any

from reinforcetactics.core.actions import ACTOR_KEYS

logger = logging.getLogger(__name__)


# The schema every writer emits (``serialization.build_replay_game_info``:
# ``GameState.save_replay_to_file`` and the tournament runner) and the oldest
# one playback accepts.
REPLAY_SCHEMA_VERSION = 3


def get_schema_version(game_info: dict[str, Any]) -> int:
    """Return the replay's schema version; ``ValueError`` if it is one playback no longer supports.

    Schemas 1 and 2 (a game_info with no ``replay_schema_version`` is
    schema 1) recorded units by position only and were played back by
    re-running the engine, which no longer reproduces those games. They
    are refused here, before any action is applied, rather than played
    back wrongly.
    """
    raw = game_info.get("replay_schema_version", 1)
    try:
        version = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"replay_schema_version must be an integer, got {raw!r}") from None
    if version < REPLAY_SCHEMA_VERSION:
        raise ValueError(
            f"replay schema v{version} is no longer supported; "
            f"only replays recorded with schema v{REPLAY_SCHEMA_VERSION} or later can be played back"
        )
    return version


def replay_game_state_kwargs(game_info: dict[str, Any]) -> dict[str, Any]:
    """Keyword arguments for the ``GameState`` a replay is played back on.

    Besides the seat count, the replay needs the game's engine overrides (a
    ``begin_first_turn`` game gives Player 1 turn-0 income its first creates
    spend; economy overrides change what is affordable), its teams (ones
    passed as ``GameState(teams=...)`` are not in the map) and its turn
    limit (so the final ``end_turn`` of a drawn game ends it instead of
    starting another turn with its income and healing). Replays written
    before game_info carried them fall back to the defaults they were
    always played back with -- free-for-all included, even on a map whose
    codes declare teams (the old 2v2 map put one player on two teams).
    """
    teams = {int(p): int(t) for p, t in (game_info.get("teams") or {}).items()} or None
    num_players = game_info.get("num_players", 2)
    engine_overrides = dict(game_info.get("engine_overrides") or {})
    enabled_units = game_info.get("enabled_units")
    if not isinstance(enabled_units, list) or not enabled_units:
        enabled_units = None
    return {
        "num_players": num_players,
        "max_turns": game_info.get("max_turns"),
        "enabled_units": enabled_units,
        "fog_of_war": bool(game_info.get("fog_of_war", False)),
        "engine_overrides": engine_overrides or None,
        "teams": teams,
        "map_teams": "teams" in game_info,
    }


def new_replay_game(game_info: dict[str, Any], map_data, translate_fn: Callable | None = None):
    """The game a replay's actions are applied to, as it stood before the first one.

    Built on ``map_data`` with what the replay recorded
    (:func:`replay_game_state_kwargs`), then put in the replay's recorded
    starting position if it has one. A game continued from a save that
    carried no action log (the bundled scenarios) starts with armies, gold
    and structure owners that no action created; its replay records them as
    ``game_info["initial_state"]``. ``translate_fn`` maps recorded
    coordinates onto ``map_data`` when the caller framed the map for
    display, as for :func:`execute_replay_action`.
    """
    from reinforcetactics.core.game_state import GameState
    from reinforcetactics.core.serialization import restore_starting_position

    game_state = GameState(map_data, **replay_game_state_kwargs(game_info))
    initial_state = game_info.get("initial_state")
    if initial_state:
        restore_starting_position(game_state, initial_state, translate_fn)
    return game_state


def replay_summary(game_info: dict[str, Any]) -> dict[str, Any]:
    """What a list of replays shows about one, whichever writer recorded it.

    Returns ``total_turns``, ``map_file``, ``game_over`` and ``winner``
    (``None`` unless a player won). Every replay written since
    ``build_replay_game_info`` records these under the same keys. Tournament
    replays written before it recorded ``turns`` and ``map`` instead, and
    still record a draw as winner ``0`` where a GameState replay has
    ``None``; both readings are folded in here so a caller needs neither.
    Values are returned as recorded (a caller listing files it did not
    write coerces them itself).
    """
    total_turns = game_info.get("total_turns")
    if total_turns is None:
        total_turns = game_info.get("turns")
    map_file = game_info.get("map_file")
    if map_file is None:
        map_file = game_info.get("map")
    return {
        "total_turns": total_turns,
        "map_file": map_file,
        "game_over": bool(game_info.get("game_over", False)),
        "winner": game_info.get("winner") or None,
    }


def find_unit_by_id(game_state, unit_id: int | None):
    """Locate a unit in ``game_state.units`` by its stable id.

    Returns ``None`` for missing or null ids -- the dispatchers
    log a warning in that case so any future bot bug that produces
    a stale unit reference (the original "Knight ghost" symptom)
    surfaces in tests instead of cascading silently.
    """
    if unit_id is None:
        return None
    for unit in game_state.units:
        if unit.unit_id == unit_id:
            return unit
    return None


# ---------------------------------------------------------------------------
# Inner helpers (take Unit objects, not action dicts).
# ---------------------------------------------------------------------------


def _refresh_hasted_actor(game_state, unit, slot: str = "can_attack") -> None:
    """Reproduce the haste refresh that the action log does not record.

    The engine now grants the extra action itself when a hasted unit spends
    its action (``GameState._consume_action``, which the outcome helpers
    below call too), so a game recorded since then needs nothing here. In
    games recorded before, the extra action came when the unit's turn was
    ended: ``GameState.end_unit_turn`` consumed the haste and re-armed
    ``can_move``/``can_attack``; the GUI and the rule bots both relied on
    this. ``end_unit_turn`` is not a recorded action, so on playback the
    unit still has ``is_hasted`` set and ``slot`` spent when its second
    recorded action arrives. The engine refuses an action whose slot is
    spent, so without this a hasted Mage's attack-then-paralyze or a hasted
    Cleric's heal-then-cure lost its second half on replay. A unit that
    moved and then waited (no act, so ``can_attack`` still set) before
    moving again also lands here, through the ``can_move`` slot.

    The original game can only have re-armed a hasted unit this way (haste
    and cure, the other refreshes, are recorded and replayed), so do the
    same here and let the engine judge the action on every other rule
    (turn, range, target, cooldown). A unit that is not hasted is left
    alone: a repeat action from it is a real rules violation and is
    refused and reported.

    The outcome helpers bypass the engine's gates, but they refresh
    too: the refresh also restarts the unit's move bookkeeping
    (``original_x/y``, ``has_moved``, ``distance_moved``), which a
    recorded ``cancel_move`` reads.
    """
    if unit is not None and unit.is_hasted and not getattr(unit, slot):
        game_state.end_unit_turn(unit)


def _apply_attack_outcome(
    game_state,
    action: dict[str, Any],
    attacker,
    target,
    attacker_player: int | None,
) -> None:
    """Apply the recorded attack outcome to (optionally-found) units."""
    _refresh_hasted_actor(game_state, attacker)
    attacker_killed = bool(action.get("attacker_killed", False))
    target_killed = bool(action.get("target_killed", False))
    # Action records ``player`` for the attacker only. The target unit
    # (found by id or position) knows its owner; failing that, the target is
    # the other side in a 2-player game. With more seats the owner can't be
    # inferred, and the recorded ``eliminate`` action applies it instead.
    if target is not None:
        target_player = target.player
    elif game_state.num_players == 2:
        target_player = 2 if attacker_player == 1 else 1
    else:
        target_player = None

    # Apply HP-after for survivors. Dead units get removed outright;
    # the live engine doesn't bother zeroing HP before removal.
    if target is not None and not target_killed and "target_hp_after" in action:
        target.health = action["target_hp_after"]
    if attacker is not None and not attacker_killed and "attacker_hp_after" in action:
        attacker.health = action["attacker_hp_after"]

    # Death side-effects. Order (target first, then attacker) and
    # tile-regen behaviour mirror GameState.attack so capturable
    # tiles vacated by a dying defender start regenerating exactly
    # as they did in the original game.
    if target_killed:
        if target is not None:
            target_tile = game_state.grid.get_tile(target.x, target.y)
            if target_tile.is_capturable() and target_tile.health < target_tile.max_health:
                target_tile.regenerating = True
            if target in game_state.units:
                game_state.units.remove(target)
            game_state._invalidate_cache()
        # Fire the elimination check even if the target is missing --
        # in pre-fix replays this is the only way game_over can land
        # on the recorded winning_action_index.
        if target_player is not None:
            game_state._check_player_eliminated(target_player)

    if attacker_killed:
        if attacker is not None:
            attacker_tile = game_state.grid.get_tile(attacker.x, attacker.y)
            if attacker_tile.is_capturable() and attacker_tile.health < attacker_tile.max_health:
                attacker_tile.regenerating = True
            if attacker in game_state.units:
                game_state.units.remove(attacker)
            game_state._invalidate_cache()
        if attacker_player is not None:
            game_state._check_player_eliminated(attacker_player)

    # Spend the attacker's action (only if still alive and present); a
    # hasted attacker is refreshed, as the engine does.
    if attacker is not None and not attacker_killed:
        game_state._consume_action(attacker)
    game_state._invalidate_cache()
    if target_killed or attacker_killed:
        game_state.fog.update()


def _apply_seize_outcome(game_state, action: dict[str, Any], position, unit) -> None:
    """Apply the recorded seize outcome at ``position`` with (optional) ``unit``."""
    _refresh_hasted_actor(game_state, unit)
    tile = game_state.grid.get_tile(*position)
    previous_owner = tile.player

    # Record-driven tile state -- applied even if the seizer is gone.
    if "tile_hp_after" in action:
        tile.health = action["tile_hp_after"]
    if "tile_owner_after" in action:
        tile.player = action["tile_owner_after"]
    tile.regenerating = False

    # HQ capture end-game can be derived from the recorded captured
    # flag + action player; doesn't need the seizer unit. The engine's own
    # rule decides what it means: the game ends with two teams, the
    # previous owner is eliminated in a free-for-all.
    if action.get("captured") and action.get("structure_type") == "h":
        game_state._on_hq_captured(action.get("player"), previous_owner)

    if unit is not None:
        game_state._consume_action(unit)
    game_state._invalidate_cache()
    if tile.player != previous_owner or action.get("captured"):
        game_state.fog.update()


def _apply_heal_outcome(game_state, action: dict[str, Any], healer, target) -> None:
    if healer is None or target is None:
        return
    _refresh_hasted_actor(game_state, healer)
    if "target_hp_after" in action:
        target.health = action["target_hp_after"]
    game_state._consume_action(healer)
    game_state._invalidate_cache()


def _apply_move_outcome(game_state, action: dict[str, Any], unit, to_x: int, to_y: int) -> None:
    """Apply a recorded move directly to ``unit``.

    Sets ``unit.x``/``unit.y`` from the recorded destination (instead of
    calling ``game_state.move_unit``) so the engine's ``can_move`` /
    reachable / fog-of-war / occupancy gates can't reject a
    legitimately-recorded second move (e.g. after a Sorcerer Haste
    resets ``can_move``). ``distance_moved`` is
    computed from the recorded ``from`` -> ``to`` to keep Knight
    Charge bookkeeping faithful to the original.
    """
    if unit is None:
        return
    if game_state.fog_of_war and unit.pre_move_visibility is None:
        vis_map = game_state.fog.maps.get(unit.player)
        if vis_map is not None:
            unit.pre_move_visibility = vis_map.copy()
    from_x = action.get("from_x")
    from_y = action.get("from_y")
    if from_x is not None and from_y is not None:
        # Translate the recorded from-coords through the caller's
        # padding so we measure distance in the same grid the move
        # was originally executed on.
        delta_x = abs(to_x - unit.x) if unit.x != from_x else abs(to_x - from_x)
        delta_y = abs(to_y - unit.y) if unit.y != from_y else abs(to_y - from_y)
        distance = delta_x + delta_y
    else:
        distance = abs(to_x - unit.x) + abs(to_y - unit.y)
    unit.x = to_x
    unit.y = to_y
    unit.distance_moved += distance
    unit.has_moved = True
    unit.can_move = False
    unit.haste_refreshed = False
    game_state._invalidate_cache()
    game_state.fog.update()


# ---------------------------------------------------------------------------
# Record helpers (id-based lookup). A missing-id lookup logs a warning and
# falls back to position-based recovery, so a divergence is loud.
# ---------------------------------------------------------------------------


def _resolve_or_warn(game_state, unit_id: int | None, position, label: str):
    """Find unit by id; warn and fall back to position lookup on miss.

    A record with no id is looked up by position alone; when nothing stands
    there either the unit is missing from the playback altogether, which is
    reported too (it used to pass silently, so a replay that started
    without its armies played back as an empty board with no complaint).
    """
    unit = find_unit_by_id(game_state, unit_id)
    if unit is not None:
        return unit
    if unit_id is not None:
        logger.warning(
            "replay: %s unit_id=%s not in game_state.units; "
            "falling back to position %s. This indicates state divergence "
            "from the recorded game -- check for bot bugs that pass stale "
            "unit references to engine APIs.",
            label,
            unit_id,
            position,
        )
    unit = game_state.get_unit_at_position(*position) if position is not None else None
    if unit is None and unit_id is None:
        logger.warning(
            "replay: %s has no unit id and no unit stands at %s; playback has diverged from the recorded game",
            label,
            position,
        )
    return unit


def apply_recorded_attack(game_state, action: dict[str, Any], translate_fn: Callable) -> None:
    """Locate attacker/target by ``attacker_unit_id``/``target_unit_id`` and apply the recorded outcome."""
    attacker_pos = translate_fn(*action["attacker_pos"])
    target_pos = translate_fn(*action["target_pos"])
    attacker = _resolve_or_warn(game_state, action.get("attacker_unit_id"), attacker_pos, "attack attacker")
    target = _resolve_or_warn(game_state, action.get("target_unit_id"), target_pos, "attack target")
    _apply_attack_outcome(game_state, action, attacker, target, action.get("player"))


def apply_recorded_seize(game_state, action: dict[str, Any], translate_fn: Callable) -> None:
    """Apply a recorded seize: tile state is positional but the seizer lockout is id-based."""
    position = translate_fn(*action["position"])
    unit = _resolve_or_warn(game_state, action.get("actor_unit_id"), position, "seize actor")
    _apply_seize_outcome(game_state, action, position, unit)


def apply_recorded_heal(game_state, action: dict[str, Any], translate_fn: Callable) -> None:
    """Locate healer/target by id and apply the recorded outcome."""
    healer_pos = translate_fn(*action["healer_pos"])
    target_pos = translate_fn(*action["target_pos"])
    healer = _resolve_or_warn(game_state, action.get("actor_unit_id"), healer_pos, "heal healer")
    target = _resolve_or_warn(game_state, action.get("target_unit_id"), target_pos, "heal target")
    _apply_heal_outcome(game_state, action, healer, target)


def apply_recorded_move(game_state, action: dict[str, Any], translate_fn: Callable) -> None:
    """Locate mover by id, set position directly.

    Sidesteps the engine's ``can_move`` / reachable / occupancy
    checks, which would reject a legitimately recorded second move
    under Sorcerer Haste. The recorded ``to_x, to_y``
    is the authoritative destination -- no validation, just apply.
    """
    from_x, from_y = translate_fn(action["from_x"], action["from_y"])
    to_x, to_y = translate_fn(action["to_x"], action["to_y"])
    unit = _resolve_or_warn(game_state, action.get("actor_unit_id"), (from_x, from_y), "move actor")
    # A spent hasted unit moving again from where it stands followed an
    # unrecorded haste refresh (see _refresh_hasted_actor). A move that
    # starts somewhere else followed an unrecorded cancel_move instead,
    # which re-arms the move but keeps the haste for later.
    if unit is not None and (unit.x, unit.y) == (from_x, from_y):
        _refresh_hasted_actor(game_state, unit, "can_move")
    _apply_move_outcome(game_state, action, unit, to_x, to_y)


def _warn_refused(action: dict[str, Any]) -> None:
    """Log that the engine refused a recorded action the replay re-executes.

    The engine enforces the rules itself (turn, spent actions, range,
    targets, spawn tiles), so a recorded action it refuses means playback
    has diverged from the recorded game; say so loudly instead of silently
    dropping the action.
    """
    logger.warning(
        "Replay: the engine refused recorded %s action %r; playback diverges from the recorded game",
        action.get("type"),
        {k: v for k, v in action.items() if k != "timestamp"},
    )


def _rerun_targeted_action(game_state, action: dict[str, Any], translate_fn: Callable) -> None:
    """Re-run a recorded targeted action through the engine; warn if the engine refuses it.

    For the records with no outcome to apply: paralyze, cure and the
    buffs. The actor is found at its
    recorded position (``<actor>_pos``, e.g. ``paralyzer_pos``: the engine
    records it under its ``ACTOR_KEYS`` name) and the target at
    ``target_pos``; a hasted actor first gets the refresh the original did
    (``_refresh_hasted_actor``).
    """
    kind = action["type"]
    actor_key = ACTOR_KEYS[kind]
    actor = game_state.get_unit_at_position(*translate_fn(*action[f"{actor_key}_pos"]))
    target = game_state.get_unit_at_position(*translate_fn(*action["target_pos"]))
    if actor and target:
        _refresh_hasted_actor(game_state, actor)
        if not game_state.apply_action(kind, {actor_key: actor, "target": target}).accepted:
            _warn_refused(action)


def execute_replay_action(game_state, action: dict[str, Any], translate_fn: Callable) -> None:
    """Execute a single replay action on ``game_state``.

    The one shared dispatcher for both playback paths (the interactive
    :class:`~reinforcetactics.utils.replay_player.ReplayPlayer` and the
    headless :mod:`~reinforcetactics.utils.video` recorder), so replay
    semantics can't drift between them.

    Coordinates in ``action`` are on the replay's recorded ``initial_map``
    (the grid the game was played on, including padding recorded by older GUI games);
    ``translate_fn`` maps them onto ``game_state``, which the playback path
    built from that map with display padding of its own. The caller has
    already checked the replay's schema (:func:`get_schema_version`).
    """
    action_type = action.get("type")

    # Defensive guard: skip anything recorded after the game ended, so
    # playback never advances past the actual end of the game.
    if game_state.game_over:
        return

    try:
        if action_type == "create_unit":
            px, py = translate_fn(action["x"], action["y"])
            created = game_state.apply_action(
                "create_unit", {"unit_type": action["unit_type"], "x": px, "y": py, "player": action["player"]}
            )
            unit = created.result
            if not created.accepted:
                _warn_refused(action)
            elif "unit_id" in action:
                # Pin the unit's id to the recorded value so later actions
                # can look it up. The engine's natural id assignment is
                # monotonic, so values normally already match, but pinning
                # hardens against any transient create-unit failure in the
                # replay (e.g. a gold-cost mismatch) skewing the counter.
                unit.unit_id = action["unit_id"]
                game_state._next_unit_id = max(game_state._next_unit_id, unit.unit_id + 1)
        elif action_type == "move":
            apply_recorded_move(game_state, action, translate_fn)
        elif action_type == "attack":
            apply_recorded_attack(game_state, action, translate_fn)
        elif action_type == "seize":
            apply_recorded_seize(game_state, action, translate_fn)
        elif action_type == "heal":
            apply_recorded_heal(game_state, action, translate_fn)
        elif action_type in ("paralyze", "cure", "defence_buff", "attack_buff"):
            _rerun_targeted_action(game_state, action, translate_fn)
        elif action_type == "haste":
            sp = translate_fn(*action["sorcerer_pos"])
            tp = translate_fn(*action["target_pos"])
            sorcerer = game_state.get_unit_at_position(*sp)
            target = game_state.get_unit_at_position(*tp)
            if sorcerer and target:
                _refresh_hasted_actor(game_state, sorcerer)
                # Haste is refused on a unit that is already hasted, so a
                # recorded haste on one that still is here means the
                # original consumed the earlier haste (end_unit_turn)
                # before a second Sorcerer re-hasted it.
                if target.is_hasted:
                    game_state.end_unit_turn(target)
                if not game_state.apply_action("haste", {"sorcerer": sorcerer, "target": target}).accepted:
                    _warn_refused(action)
        elif action_type == "resign":
            game_state.resign(action["player"])
        elif action_type == "eliminate":
            # Recorded in games with more than two seats (review core-7).
            # Usually already applied by the action that caused it (the
            # engine rules re-run above); this is a no-op then, and applies
            # it when the cause could not be re-derived.
            game_state._eliminate_player(
                action["eliminated_player"], action.get("reason", "elimination"), by_player=action.get("player")
            )
        elif action_type == "cancel_move":
            # A move taken back after other actions (a cancel right after
            # its move deletes the move's record instead; review core-9).
            fx, fy = translate_fn(action["from_x"], action["from_y"])
            unit = _resolve_or_warn(game_state, action.get("actor_unit_id"), (fx, fy), "cancel_move actor")
            if unit is None or not game_state.cancel_move(unit):
                _warn_refused(action)
        elif action_type == "end_turn":
            # Don't re-record this action while replaying it
            old_history = game_state.action_history
            game_state.action_history = []
            game_state.end_turn()
            game_state.action_history = old_history
        else:
            logger.warning("Unknown replay action type %r; skipping", action_type)
    except Exception as e:  # noqa: BLE001
        logger.warning("Error executing replay action %s: %s", action_type, e)
