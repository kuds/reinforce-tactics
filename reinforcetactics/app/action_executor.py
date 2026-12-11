"""
Action Executor for Reinforce Tactics.

This module handles unit action execution from the unit action menu.
"""

from dataclasses import dataclass
from typing import Any

from reinforcetactics.core.actions import ACTOR_KEYS

# Targeted actions (get_legal_actions kinds): past-tense verb for the console
# log. The engine refuses an illegal action without changing anything
# (review §1.2) and apply_action reports whether it did.
TARGETED_ACTIONS = {
    "attack": "attacked",
    "paralyze": "paralyzed",
    "heal": "healed",
    "cure": "cured",
    "haste": "hasted",
    "defence_buff": "granted defence buff to",
    "attack_buff": "granted attack buff to",
}


@dataclass
class ActionExecutionResult:
    """Outcome of resolving a unit action or UnitActionMenu interaction."""

    target_selection_mode: bool = False
    target_selection_action: dict[str, Any] | None = None
    selected_unit: Any = None
    target_selection_unit: Any = None
    close_menu: bool = True


def apply_targeted_action(game, kind, unit, target):
    """Run the targeted action ``kind`` from ``unit`` on ``target``.

    Returns:
        True if the engine carried it out. On False nothing changed, and the
        caller must not end the unit's turn: the refused action did not use it.
    """
    verb = TARGETED_ACTIONS[kind]
    if game.apply_action(kind, {ACTOR_KEYS[kind]: unit, "target": target}).accepted:
        print(f"{unit.type} {verb} {target.type}")
        return True
    print(f"{unit.type} can't {kind.replace('_', ' ')} {target.type} right now (not a legal action)")
    return False


def finish_unit_action(game, unit) -> bool:
    """Finalize ``unit``'s current action and handle Haste continuation consistently.

    Returns:
        ``True`` if Haste granted ``unit`` another action (its Fog-of-War
        pre-move attack snapshot is refreshed for the new action); ``False``
        if the unit's turn is finished.
    """
    can_still_act = bool(game.end_unit_turn(unit))
    if can_still_act:
        print(f"{unit.type} used haste action (can act again)")
        game.capture_visible_enemies_for_unit(unit)
        return True
    return False


def run_unit_action(game, action, unit, *, selected_unit: Any = None) -> ActionExecutionResult:
    """Execute a unit action and return a typed :class:`ActionExecutionResult`."""
    action_type = action["type"]

    if action_type == "wait":
        if finish_unit_action(game, unit):
            return ActionExecutionResult(selected_unit=unit, target_selection_unit=unit)
        print(f"{unit.type} ended turn")
        return ActionExecutionResult()

    if action_type == "cancel_move":
        if game.cancel_move(unit):
            print(f"Cancelled move for {unit.type}")
        return ActionExecutionResult()

    if action_type == "capture":
        seized = game.apply_action("seize", {"unit": unit})
        if not seized.accepted:
            # Refused by the engine (see GameState.seize): nothing happened,
            # so the unit keeps its action.
            print(f"{unit.type} can't capture here right now (not a legal action)")
            return ActionExecutionResult(selected_unit=unit, target_selection_unit=unit)
        if seized.result["captured"]:
            print(f"{unit.type} captured structure!")
        if finish_unit_action(game, unit):
            return ActionExecutionResult(selected_unit=unit, target_selection_unit=unit)
        return ActionExecutionResult()

    if action_type in TARGETED_ACTIONS:
        targets = action["targets"]
        if len(targets) == 1:
            target = targets[0]
            if not apply_targeted_action(game, action_type, unit, target):
                return ActionExecutionResult(selected_unit=unit, target_selection_unit=unit)
            if finish_unit_action(game, unit):
                return ActionExecutionResult(selected_unit=unit, target_selection_unit=unit)
            return ActionExecutionResult()

        # Multiple targets: enter target selection mode
        print(f"Select target for {action_type}")
        return ActionExecutionResult(
            target_selection_mode=True,
            target_selection_action=action,
            selected_unit=selected_unit,
            target_selection_unit=unit,
        )

    return ActionExecutionResult(selected_unit=selected_unit, target_selection_unit=unit)


def resolve_action_menu_result(
    game, menu_result: dict[str, Any], unit: Any, *, selected_unit: Any = None
) -> ActionExecutionResult | None:
    """Resolve a result dict from ``UnitActionMenu`` without pointer-list out-params."""
    result_type = menu_result.get("type")
    if result_type == "cancel":
        if unit and unit.has_moved:
            if game.cancel_move(unit):
                print(f"Cancelled move for {unit.type}")
        return ActionExecutionResult(selected_unit=selected_unit, target_selection_unit=None, close_menu=True)

    if result_type == "action_selected":
        return run_unit_action(game, menu_result["action"], unit, selected_unit=selected_unit)

    return None


def handle_action_menu_result(game, menu_result, active_menu_ref, target_selection_unit_ref, selected_unit_ref):
    """Backward-compatible wrapper around :func:`resolve_action_menu_result`."""
    outcome = resolve_action_menu_result(
        game,
        menu_result,
        target_selection_unit_ref[0],
        selected_unit=selected_unit_ref[0],
    )
    if outcome is None:
        return None
    if outcome.close_menu:
        active_menu_ref[0] = None
    target_selection_unit_ref[0] = outcome.target_selection_unit
    selected_unit_ref[0] = outcome.selected_unit
    if menu_result.get("type") == "action_selected":
        return (outcome.target_selection_mode, outcome.target_selection_action)
    return None


def execute_unit_action(game, action, unit, selected_unit_ref):
    """Backward-compatible wrapper around :func:`run_unit_action`."""
    outcome = run_unit_action(game, action, unit, selected_unit=selected_unit_ref[0])
    selected_unit_ref[0] = outcome.selected_unit
    return (outcome.target_selection_mode, outcome.target_selection_action, outcome.target_selection_unit)
