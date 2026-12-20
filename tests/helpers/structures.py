"""Structure state for whole-game comparisons (a live game against its replay, save or clone)."""

from reinforcetactics.core.game_state import GameState


def structure_snapshot(game: GameState) -> list[tuple]:
    """``(x, y, type, owner, HP, regenerating)`` for every tower, building and headquarters, in board order."""
    return [
        (tile.x, tile.y, tile.type, tile.player, tile.health, tile.regenerating)
        for row in game.grid.tiles
        for tile in row
        if tile.is_capturable()
    ]


def abandoned_damaged_structures(game: GameState) -> list[tuple]:
    """Damaged structures nobody stands on that are not regenerating: what ``end_turn`` restores to full HP."""
    occupied = {(unit.x, unit.y) for unit in game.units}
    return [
        entry
        for entry in structure_snapshot(game)
        if entry[4] < game.grid.get_tile(entry[0], entry[1]).max_health and not entry[5] and entry[:2] not in occupied
    ]
