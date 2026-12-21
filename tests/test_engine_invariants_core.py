"""Seeded random play with engine invariants checked after every action (review core-17).

Drives bot mixes (RandomBot, BalancedRandomBot, AdvancedBot, plus a random
player that also cancels moves and ends unit actions early the way the GUI
does) on 1v1, 1v1v1 and 2v2 maps, with fog of war on and off, and after every
engine call asserts:

* no two units share a tile, and no unit stands on an unwalkable one;
* living units have 0 < health <= max_health (dead ones are removed);
* per turn, each unit moves and acts at most once, plus once per haste it
  received that turn (derived from the action history);
* gold is never negative;
* no turn starts on an eliminated seat, an eliminated player acts no more
  and holds no units or structures;
* the legal-action cache equals a fresh recompute;
* no turn starts with a damaged structure that nobody stands on and that is
  not regenerating (review game-1: the reset used to depend on the driver);
* the game ends within max_turns, and replaying its action log reproduces
  the final units, structures, gold, eliminations and result.

The tests at the end pin the half-seized structure rule itself.
"""

import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from reinforcetactics.core.game_state import GameState
from reinforcetactics.core.mechanics import GameMechanics
from reinforcetactics.game.bot import AdvancedBot, BalancedRandomBot, MediumBot, RandomBot, SimpleBot
from reinforcetactics.rules import BUILDING_MAX_HEALTH, STRUCTURE_HEAL_AMOUNTS, STRUCTURE_REGEN_RATE, TOWER_MAX_HEALTH
from reinforcetactics.utils import replay_actions
from reinforcetactics.utils.file_io import FileIO
from reinforcetactics.utils.replay_actions import execute_replay_action
from tests.helpers.structures import abandoned_damaged_structures, structure_snapshot

MAPS_DIR = Path(__file__).resolve().parents[1] / "maps"

# Engine calls that change state; each is wrapped to check invariants after it.
_MUTATORS = (
    "create_unit",
    "move_unit",
    "attack",
    "paralyze",
    "heal",
    "cure",
    "haste",
    "defence_buff",
    "attack_buff",
    "seize",
    "end_turn",
    "resign",
    "cancel_move",
    "end_unit_turn",
)
# Recorded actions that spend a unit's action (the actor field of each record).
_ACTS = {
    "attack": "attacker_unit_id",
    "seize": "actor_unit_id",
    "paralyze": "actor_unit_id",
    "heal": "actor_unit_id",
    "cure": "actor_unit_id",
    "haste": "actor_unit_id",
    "defence_buff": "actor_unit_id",
    "attack_buff": "actor_unit_id",
}


class GuiLikeRandomBot(RandomBot):
    """RandomBot that sometimes takes a move back or ends a unit's action early, as a GUI player can."""

    def _execute(self, action_key, action):
        super()._execute(action_key, action)
        unit = action.get("unit") or action.get("attacker") or action.get("sorcerer") or action.get("healer")
        if unit is None or unit not in self.game_state.units:
            return
        roll = self._rng.random()
        if action_key == "move" and roll < 0.3:
            self.game_state.cancel_move(unit)
        elif roll < 0.15:
            self.game_state.end_unit_turn(unit)


def _check_invariants(game):
    positions = [(u.x, u.y) for u in game.units]
    assert len(positions) == len(set(positions)), "two units on one tile"
    for unit in game.units:
        assert game.grid.get_tile(unit.x, unit.y).is_walkable(), f"{unit.type} on unwalkable ({unit.x}, {unit.y})"
        assert 0 < unit.health <= unit.max_health, f"{unit.type} at ({unit.x}, {unit.y}) has {unit.health} HP"
    assert all(gold >= 0 for gold in game.player_gold.values()), game.player_gold

    if not game.game_over:
        for player in getattr(game, "eliminated_players", ()):
            assert not any(u.player == player for u in game.units)
            assert not any(t.player == player for row in game.grid.tiles for t in row)

    for player in (game.current_player,):
        if game._legal_actions_cache_valid and player in game._legal_actions_cache:
            assert game._legal_actions_cache[player] == game._compute_legal_actions(player), "stale legal-action cache"


def _check_history(game):
    """Per turn segment (between end_turns): moves and acts per unit <= 1 + hastes it received."""
    segment_moves: Counter = Counter()
    segment_acts: Counter = Counter()
    hastes: Counter = Counter()
    eliminated: set[int] = set()
    for action in game.action_history:
        kind = action["type"]
        if kind != "end_turn":
            assert action["player"] not in eliminated or kind == "eliminate", f"eliminated player acted: {action}"
        if kind == "end_turn":
            segment_moves.clear()
            segment_acts.clear()
            hastes.clear()
        elif kind == "move":
            segment_moves[action["actor_unit_id"]] += 1
        elif kind == "cancel_move":
            segment_moves[action["actor_unit_id"]] -= 1
        elif kind == "eliminate":
            eliminated.add(action["eliminated_player"])
        if kind == "haste":
            hastes[action["target_unit_id"]] += 1
        if kind in _ACTS:
            segment_acts[action[_ACTS[kind]]] += 1
        for unit_id, n in list(segment_moves.items()) + list(segment_acts.items()):
            assert n <= 1 + hastes[unit_id], f"unit {unit_id} acted {n} times with {hastes[unit_id]} haste(s): {action}"


def _instrument(game):
    starts = []

    def wrap(name):
        method = getattr(game, name)

        def checked(*args, **kwargs):
            result = method(*args, **kwargs)
            _check_invariants(game)
            if name == "end_turn" and not game.game_over:
                starts.append(game.current_player)
                assert game.current_player not in getattr(game, "eliminated_players", ()), "turn given to an eliminated seat"
                assert not abandoned_damaged_structures(game), "a half-seized structure nobody stands on kept its damage"
            return result

        return checked

    for name in _MUTATORS:
        setattr(game, name, wrap(name))
    return starts


# A small free-for-all arena, so three seats meet (and capture HQs) within
# the test's turn budget; the bundled 1v1v1 maps are 17-20 tiles across.
SMALL_FFA = [
    "h_1,b_1,p,p,p,p,p,b_2,h_2",
    "b_1,p,p,f,p,f,p,p,b_2",
    "p,p,t,p,p,p,t,p,p",
    "p,f,p,p,m,p,p,f,p",
    "p,p,p,b,p,b,p,p,p",
    "p,p,t,p,p,p,t,p,p",
    "p,p,p,p,r,p,p,p,p",
    "p,p,p,b_3,p,b_3,p,p,p",
    "p,p,p,p,h_3,p,p,p,p",
]

SCENARIOS = [
    # (map, seats, bot classes by seat, fog, seed, max_turns)
    ("1v1/beginner.csv", 2, (GuiLikeRandomBot, AdvancedBot), False, 1, 20),
    ("1v1/beginner.csv", 2, (BalancedRandomBot, GuiLikeRandomBot), True, 2, 20),
    ("1v1/crossroads.csv", 2, (AdvancedBot, GuiLikeRandomBot), True, 7, 20),
    ("1v1v1/triangle_arena.csv", 3, (GuiLikeRandomBot, BalancedRandomBot, RandomBot), True, 3, 12),
    ("1v1v1/three_islands.csv", 3, (RandomBot, AdvancedBot, GuiLikeRandomBot), False, 4, 10),
    ("small_ffa", 3, (AdvancedBot, GuiLikeRandomBot, AdvancedBot), False, 8, 30),
    ("small_ffa", 3, (GuiLikeRandomBot, AdvancedBot, BalancedRandomBot), True, 9, 30),
    ("small_ffa", 3, (AdvancedBot, AdvancedBot, RandomBot), False, 10, 30),
    ("2v2/beginner.csv", 4, (GuiLikeRandomBot, BalancedRandomBot, AdvancedBot, RandomBot), False, 5, 16),
    ("2v2/beginner.csv", 4, (RandomBot, GuiLikeRandomBot, BalancedRandomBot, AdvancedBot), True, 6, 16),
    ("2v2/beginner.csv", 4, (AdvancedBot, AdvancedBot, GuiLikeRandomBot, BalancedRandomBot), False, 11, 20),
    # Rule bots end every unit's action (end_unit_turn) as the GUI does, and
    # walk off structures they have half seized.
    ("1v1/beginner.csv", 2, (SimpleBot, MediumBot), False, 12, 40),
    ("1v1/beginner.csv", 2, (MediumBot, SimpleBot), False, 15, 40),
    ("1v1/crossroads.csv", 2, (SimpleBot, MediumBot), True, 14, 40),
]


def _load(map_name):
    if map_name == "small_ffa":
        return np.array([row.split(",") for row in SMALL_FFA], dtype=object)
    return FileIO.load_map(str(MAPS_DIR / map_name))


def _make_bot(cls, game, player, seed):
    rng = random.Random(seed * 10 + player)
    if cls is AdvancedBot:
        return cls(game, player, rng=rng)
    return cls(game, player=player, rng=rng)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: f"{s[0]}-fog{s[3]}-seed{s[4]}")
def test_random_play_keeps_engine_invariants(scenario):
    map_name, seats, bot_classes, fog, seed, max_turns = scenario
    map_data = _load(map_name)
    game = GameState(map_data, num_players=seats, max_turns=max_turns, fog_of_war=fog, rng=random.Random(seed))
    if fog:
        game.update_visibility()
    bots = {p: _make_bot(cls, game, p, seed) for p, cls in zip(range(1, seats + 1), bot_classes)}
    turn_starts = _instrument(game)

    for _ in range(max_turns * seats + 1):
        if game.game_over:
            break
        player = game.current_player
        bots[player].take_turn()
        if not game.game_over and game.current_player == player:
            # A bot whose seat was eliminated mid-turn still ends its turn.
            game.end_turn()

    assert game.game_over, "the game outlived max_turns"
    assert game.turn_number <= max_turns
    assert turn_starts, "no turn was ever handed on"
    _check_history(game)

    # The action log alone reproduces the game.
    info = {
        "num_players": seats,
        "teams": game.teams,
        "max_turns": max_turns,
        "eliminated_players": sorted(game.eliminated_players),
    }
    replay = GameState(map_data, **replay_actions.replay_game_state_kwargs(info))
    for action in game.action_history:
        execute_replay_action(replay, action, lambda x, y: (x, y))
    assert sorted((u.unit_id, u.player, u.type, u.x, u.y, u.health) for u in replay.units) == sorted(
        (u.unit_id, u.player, u.type, u.x, u.y, u.health) for u in game.units
    )
    assert structure_snapshot(replay) == structure_snapshot(game)
    assert replay.player_gold == game.player_gold
    assert replay.eliminated_players == game.eliminated_players
    assert (replay.winner, replay.end_reason) == (game.winner, game.end_reason)


# --------------------------------------------------------------------------
# Half-seized structures (review game-1)
# --------------------------------------------------------------------------

VACATE_MAP = [
    "h_1,p,p,p,p,p",
    "p,t,p,p,p,p",
    "p,p,p,b,p,p",
    "p,p,p,p,p,h_2",
]
TOWER = (1, 1)
BUILDING = (3, 2)
WARRIOR_HP = 15


def _vacate_game(seats=2):
    rows = [row.split(",") for row in VACATE_MAP]
    if seats == 3:
        rows[3][0] = "h_3"
    return GameState(np.array(rows, dtype=object), num_players=seats, seed=0)


def _half_seize(game, unit, position):
    """``unit`` (standing on ``position``) seizes without capturing; returns the tile."""
    tile = game.grid.get_tile(*position)
    result = game.seize(unit)
    assert not result["captured"] and tile.health == tile.max_health - unit.health
    return tile


def _back_to(game, player):
    game.end_turn()
    while game.current_player != player:
        game.end_turn()


def _walk_off(game, unit, sorcerer, enemy):
    """Engine calls only: the RL env, MCTS and replay playback never end a unit's action."""
    assert game.move_unit(unit, 2, 1)


def _walk_off_and_wait(game, unit, sorcerer, enemy):
    """The GUI's Wait and every rule bot end the unit's action, which clears its move bookkeeping."""
    assert game.move_unit(unit, 2, 1)
    game.end_unit_turn(unit)


def _walk_off_hasted(game, unit, sorcerer, enemy):
    """A hasted unit's refresh clears the same bookkeeping, with engine calls only."""
    assert game.haste(sorcerer, unit)
    assert game.move_unit(unit, 2, 1)
    assert game.attack(unit, enemy)["damage"] > 0
    assert (unit.has_moved, unit.original_x, unit.original_y) == (False, 2, 1)


def _walk_off_and_die_to_the_counter(game, unit, sorcerer, enemy):
    """Engine calls only: the seizer dies off the structure, so nothing marks it as regenerating.

    The reset used to look only at the current player's living units, so the
    structure stayed damaged and never regenerated (review game-verify-1).
    """
    assert game.move_unit(unit, 2, 1)
    unit.health = 1
    assert game.attack(unit, enemy)["attacker_alive"] is False
    assert unit not in game.units and not game.grid.get_tile(2, 1).is_capturable()


@pytest.mark.parametrize(
    "leave",
    [_walk_off, _walk_off_and_wait, _walk_off_hasted, _walk_off_and_die_to_the_counter],
    ids=lambda f: f.__name__.lstrip("_"),
)
def test_a_half_seized_structure_is_restored_when_its_seizer_walks_off(leave):
    """Whoever drives the engine: the reset used to be skipped after end_unit_turn, a haste refresh or the seizer's death."""
    game = _vacate_game()
    warrior = game.place_unit("W", *TOWER, 1)
    sorcerer = game.place_unit("S", 0, 1, 1)
    enemy = game.place_unit("W", 3, 1, 2)
    game.place_unit("W", 5, 2, 2)
    tower = _half_seize(game, warrior, TOWER)
    assert tower.health == TOWER_MAX_HEALTH - WARRIOR_HP
    _back_to(game, 1)
    assert tower.health == TOWER_MAX_HEALTH - WARRIOR_HP  # the seizer stayed: nothing recovers

    leave(game, warrior, sorcerer, enemy)
    assert tower.health == TOWER_MAX_HEALTH - WARRIOR_HP  # not before the turn ends
    game.end_turn()

    assert (tower.health, tower.player, tower.regenerating) == (TOWER_MAX_HEALTH, None, False)


def test_strategy_game_env_restores_a_structure_whose_seizer_walked_off_and_died_to_the_counter():
    """The same rule through the RL env's own action path (review game-verify-1)."""
    from reinforcetactics.rl.gym_env import StrategyGameEnv

    env = StrategyGameEnv(map_file=str(MAPS_DIR / "1v1" / "beginner.csv"), opponent="noop", action_space_type="multi_discrete")
    env.reset(seed=0)
    gs = env.game_state
    warrior = gs.place_unit("W", 2, 2, env.agent_player)  # on a neutral tower
    gs.place_unit("W", 5, 0, env.agent_player)  # keeps the agent in the game
    gs.place_unit("W", 0, 2, 2)
    tower = gs.grid.get_tile(2, 2)
    end_turn = np.array([5, 0, 0, 0, 0, 0])

    assert env.step(np.array([3, 0, 2, 2, 2, 2]))[4]["valid_action"]  # seize
    env.step(end_turn)
    assert tower.health == TOWER_MAX_HEALTH - WARRIOR_HP
    warrior.health = 1
    assert env.step(np.array([1, 0, 2, 2, 1, 2]))[4]["valid_action"]  # move off
    assert env.step(np.array([2, 0, 1, 2, 0, 2]))[4]["valid_action"]  # attack, killed by the counter
    assert warrior not in gs.units and tower.health == TOWER_MAX_HEALTH - WARRIOR_HP
    _, _, terminated, _, _ = env.step(end_turn)

    assert not terminated
    assert (tower.health, tower.player, tower.regenerating) == (TOWER_MAX_HEALTH, None, False)
    env.close()


def test_a_unit_stepping_onto_a_half_seized_structure_in_the_same_turn_keeps_its_damage():
    game = _vacate_game()
    warrior = game.place_unit("W", *TOWER, 1)
    second = game.place_unit("W", 1, 0, 1)
    game.place_unit("W", 5, 2, 2)
    tower = _half_seize(game, warrior, TOWER)
    _back_to(game, 1)

    assert game.move_unit(warrior, 2, 1)
    game.end_unit_turn(warrior)
    assert game.move_unit(second, *TOWER)
    game.end_turn()

    assert tower.health == TOWER_MAX_HEALTH - WARRIOR_HP
    _back_to(game, 1)
    assert game.seize(second)["captured"] and tower.player == 1  # and carries the seize on


def test_a_structure_whose_seizer_is_killed_regenerates_gradually():
    """The killed-seizer path is its own rule: half the structure's max HP per turn, not a full reset."""
    game = _vacate_game()
    warrior = game.place_unit("W", *BUILDING, 1)
    game.place_unit("W", 0, 1, 1)  # keeps player 1 in the game
    enemy = game.place_unit("W", 4, 2, 2)
    building = _half_seize(game, warrior, BUILDING)
    _back_to(game, 1)
    assert game.seize(warrior)["remaining_hp"] == BUILDING_MAX_HEALTH - 2 * WARRIOR_HP
    game.end_turn()

    warrior.health = 1
    assert game.attack(enemy, warrior)["target_alive"] is False
    assert (building.health, building.regenerating) == (BUILDING_MAX_HEALTH - 2 * WARRIOR_HP, True)
    game.end_turn()

    regen = int(BUILDING_MAX_HEALTH * STRUCTURE_REGEN_RATE)
    assert (building.health, building.regenerating) == (BUILDING_MAX_HEALTH - 2 * WARRIOR_HP + regen, True)
    game.end_turn()
    assert (building.health, building.regenerating) == (BUILDING_MAX_HEALTH, False)


def test_a_structure_an_eliminated_players_unit_was_seizing_is_restored():
    """An eliminated seat's units are removed without a kill, so nothing marks the tile as regenerating."""
    game = _vacate_game(seats=3)
    seizer = game.place_unit("W", *TOWER, 3)
    game.place_unit("W", 4, 0, 1)
    game.place_unit("W", 5, 2, 2)
    _back_to(game, 3)
    tower = _half_seize(game, seizer, TOWER)

    game.resign(3)
    assert not game.game_over and seizer not in game.units
    assert (tower.health, tower.regenerating) == (TOWER_MAX_HEALTH - WARRIOR_HP, False)
    game.end_turn()

    assert (tower.health, tower.regenerating) == (TOWER_MAX_HEALTH, False)


def test_reset_vacated_structures_reads_only_the_board():
    game = _vacate_game()
    tower, building = game.grid.get_tile(*TOWER), game.grid.get_tile(*BUILDING)
    hq_1, hq_2 = game.grid.get_tile(0, 0), game.grid.get_tile(5, 3)
    grass = game.grid.get_tile(2, 2)
    tower.health = 1  # empty and damaged: restored
    building.health = 5  # damaged, but its seizer was killed
    building.regenerating = True
    hq_1.health = 7  # damaged, with a unit standing on it
    game.place_unit("W", 0, 0, 2)

    restored = GameMechanics.reset_vacated_structures(game.grid, game.units)

    assert restored == [tower]
    assert (tower.health, building.health, hq_1.health) == (TOWER_MAX_HEALTH, 5, 7)
    assert (building.regenerating, hq_2.health, grass.health) == (True, hq_2.max_health, None)
    assert GameMechanics.reset_vacated_structures(game.grid, game.units) == []


# --------------------------------------------------------------------------
# Structure healing amounts (review game-10)
# --------------------------------------------------------------------------


def test_the_engine_and_the_bots_read_structure_healing_from_one_table(monkeypatch):
    assert STRUCTURE_HEAL_AMOUNTS == {"t": 1, "h": 2, "b": 2}
    monkeypatch.setitem(STRUCTURE_HEAL_AMOUNTS, "t", 3)
    rows = [row.split(",") for row in VACATE_MAP]
    rows[1][1] = "t_1"
    game = GameState(np.array(rows, dtype=object), num_players=2, seed=0)
    warrior = game.place_unit("W", *TOWER, 1)
    warrior.health = 5

    assert SimpleBot(game, player=1).heal_amount_at(*TOWER) == 3
    stats = game.heal_units_on_structures(1)

    assert (warrior.health, stats["total_healed"]) == (8, 3)
    assert stats["units_healed"][0]["structure"] == "Tower"
