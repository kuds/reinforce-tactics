"""MCTS on forced lines: the search must pick the winning action and report the right value sign.

A player takes several actions per turn here, so a child node often has the
same player as its parent. A sign error in the backup or in the selection
would still give well-formed visit distributions, which is all the other MCTS
tests look at. These positions have a known answer.

The network is a real ``AlphaZeroNet`` with its last policy and value layers
zeroed: uniform priors and a value of 0 everywhere, so what the search finds
comes from the terminal positions it reaches.
"""

import numpy as np
import pytest
import torch

from reinforcetactics.core.game_state import GameState
from reinforcetactics.core.unit import Unit
from reinforcetactics.rl.alphazero_net import AlphaZeroNet
from reinforcetactics.rl.mcts import MCTS

SIZE = 6


@pytest.fixture(autouse=True)
def _one_torch_thread():
    """These networks are tiny: more threads only fight over the cores (and a loaded machine makes that minutes)."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _zero_net() -> AlphaZeroNet:
    net = AlphaZeroNet(grid_height=SIZE, grid_width=SIZE, num_res_blocks=1, channels=8)
    with torch.no_grad():
        for layer in (net.policy_head[-1], net.end_turn_head, net.value_fc[-2]):
            for parameter in layer.parameters():
                parameter.zero_()
    net.eval()
    return net


def _position() -> GameState:
    """An empty 6x6 plain with P1's HQ at (0, 0) and P2's at (5, 5); nobody can buy anything."""
    tiles = np.full((SIZE, SIZE), "p", dtype=object)
    tiles[0, 0] = "h_1"
    tiles[SIZE - 1, SIZE - 1] = "h_2"
    game = GameState(tiles, num_players=2, seed=1)
    game.player_gold[1] = 0
    game.player_gold[2] = 0
    return game


def _hq(game: GameState, player: int):
    return next(tile for row in game.grid.tiles for tile in row if tile.type == "h" and tile.player == player)


def _add_unit(game: GameState, x: int, y: int, player: int) -> Unit:
    unit = Unit("W", x, y, player=player)
    unit.can_move = True
    unit.can_attack = True
    game.units.append(unit)
    game._invalidate_cache()
    return unit


def _search(game: GameState, simulations: int, batch: int) -> tuple[MCTS, dict]:
    mcts = MCTS(_zero_net(), SIZE, SIZE, num_simulations=simulations, eval_batch_size=batch, reuse_tree=True, seed=0)
    _flat, _probs, info = mcts.select_action_with_info(game, temperature=0, add_noise=False)
    assert info is not None
    return mcts, info


@pytest.mark.parametrize("batch", [1, 8])
def test_a_one_action_win_is_taken_and_valued_as_a_win(batch):
    """P1 stands on the enemy HQ at 1 HP: seizing wins now."""
    game = _position()
    enemy_hq = _hq(game, 2)
    enemy_hq.health = 1
    _add_unit(game, enemy_hq.x, enemy_hq.y, 1)
    _add_unit(game, 0, 1, 2)

    mcts, info = _search(game, 60, batch)

    assert info["key"] == "seize"
    assert mcts._last_root.q_value > 0.5


@pytest.mark.parametrize("batch", [1, 8])
def test_a_two_action_win_in_one_turn_is_found(batch):
    """P1 is next to the enemy HQ at 1 HP: move onto it, then seize. Both actions are P1's, with no sign flip between."""
    game = _position()
    enemy_hq = _hq(game, 2)
    enemy_hq.health = 1
    _add_unit(game, enemy_hq.x - 1, enemy_hq.y, 1)
    _add_unit(game, 0, 1, 2)

    mcts, info = _search(game, 400, batch)

    assert info["key"] == "move"
    assert (info["action"]["to_x"], info["action"]["to_y"]) == (enemy_hq.x, enemy_hq.y)
    root = mcts._last_root
    assert root.q_value > 0.5
    best = max(root.children.values(), key=lambda child: child.visit_count)
    assert best.player == root.player == 1  # still P1's turn after the move
    assert best.q_value > 0.5


@pytest.mark.parametrize("batch", [1, 8])
def test_a_forced_loss_is_valued_as_a_loss(batch):
    """P2 stands on P1's HQ at 1 HP and P1 has nothing: whatever P1 does, P2 seizes next turn."""
    game = _position()
    own_hq = _hq(game, 1)
    own_hq.health = 1
    _add_unit(game, own_hq.x, own_hq.y, 2)

    mcts, info = _search(game, 200, batch)

    assert info["key"] == "end_turn"
    assert mcts._last_root.q_value < -0.5


@pytest.mark.parametrize("batch", [1, 8])
def test_a_reused_tree_keeps_the_right_sign_across_a_turn_change(batch):
    """After P1's end_turn the kept subtree is P2's: its value is P2's (a win), not P1's negated twice."""
    game = _position()
    own_hq = _hq(game, 1)
    own_hq.health = 1
    _add_unit(game, own_hq.x, own_hq.y, 2)
    mcts, info = _search(game, 200, batch)
    assert info["key"] == "end_turn"

    game.end_turn()
    assert mcts.advance_root() is True
    _flat, _probs, info = mcts.select_action_with_info(game, temperature=0, add_noise=False)

    root = mcts._last_root
    assert root.player == 2 == game.current_player
    assert info["key"] == "seize"
    assert root.q_value > 0.5
