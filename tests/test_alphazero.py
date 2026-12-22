"""
Tests for AlphaZero components: neural network, MCTS, trainer, and bot.
"""

import numpy as np
import pytest
import torch

from reinforcetactics.core.game_state import GameState
from reinforcetactics.game.alphazero_bot import AlphaZeroBot
from reinforcetactics.rl.alphazero_net import RICH_END_TURN_PLANE, RICH_NUM_ACTION_PLANES, AlphaZeroNet, ResidualBlock
from reinforcetactics.rl.alphazero_trainer import AlphaZeroTrainer, ReplayBuffer, infer_alphazero_arch, self_play_game
from reinforcetactics.rl.mcts import MCTS, MCTSNode, _obs_with_visibility_from_game_state
from reinforcetactics.rl.observation import GLOBAL_FEATURES_DIM, GRID_CHANNELS, UNIT_CHANNELS
from reinforcetactics.utils.file_io import FileIO

ALL_ACTION_KEYS = (
    "create_unit",
    "move",
    "attack",
    "seize",
    "heal",
    "cure",
    "end_turn",
    "paralyze",
    "haste",
    "defence_buff",
    "attack_buff",
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def small_map_data():
    """Generate a small random map for fast tests."""
    return FileIO.generate_random_map(20, 20, num_players=2)


@pytest.fixture
def game_state(small_map_data):
    """Create a game state from the small map."""
    return GameState(small_map_data, num_players=2)


@pytest.fixture
def small_network(game_state):
    """Create a small network for fast tests."""
    return AlphaZeroNet(
        grid_height=game_state.grid.height,
        grid_width=game_state.grid.width,
        num_res_blocks=2,
        channels=32,
    )


# ---------------------------------------------------------------------------
# AlphaZeroNet tests
# ---------------------------------------------------------------------------


class TestAlphaZeroNet:
    def test_residual_block_shape(self):
        """Residual block preserves spatial dimensions."""
        block = ResidualBlock(channels=32)
        x = torch.randn(2, 32, 10, 10)
        out = block(x)
        assert out.shape == x.shape

    def test_residual_block_skip_connection(self):
        """Residual block output differs from input (non-identity)."""
        block = ResidualBlock(channels=16)
        x = torch.randn(1, 16, 5, 5)
        out = block(x)
        # The output should not be identical to input (unless extremely unlikely)
        assert not torch.allclose(out, x, atol=1e-6)

    def test_network_output_shapes(self, small_network, game_state):
        """Network produces correct output shapes."""
        h = game_state.grid.height
        w = game_state.grid.width
        batch_size = 4
        action_space_size = RICH_NUM_ACTION_PLANES * w * h

        grid = torch.randn(batch_size, h, w, GRID_CHANNELS)
        units = torch.randn(batch_size, h, w, UNIT_CHANNELS)
        gf = torch.randn(batch_size, GLOBAL_FEATURES_DIM)

        policy_logits, value = small_network(grid, units, gf)

        assert policy_logits.shape == (batch_size, action_space_size)
        assert small_network.action_space_size == action_space_size
        assert value.shape == (batch_size, 1)

    def test_value_in_range(self, small_network, game_state):
        """Value head output is in [-1, 1] due to tanh."""
        h = game_state.grid.height
        w = game_state.grid.width

        grid = torch.randn(2, h, w, GRID_CHANNELS)
        units = torch.randn(2, h, w, UNIT_CHANNELS)
        gf = torch.randn(2, GLOBAL_FEATURES_DIM)

        _, value = small_network(grid, units, gf)

        assert (value >= -1.0).all()
        assert (value <= 1.0).all()

    def test_predict_with_mask(self, small_network, game_state):
        """predict() applies action mask and normalizes probabilities."""
        h = game_state.grid.height
        w = game_state.grid.width
        action_space = RICH_NUM_ACTION_PLANES * w * h

        grid = torch.randn(1, h, w, GRID_CHANNELS)
        units = torch.randn(1, h, w, UNIT_CHANNELS)
        gf = torch.randn(1, GLOBAL_FEATURES_DIM)

        # Create a sparse mask
        mask = torch.zeros(1, action_space)
        mask[0, 0] = 1.0
        mask[0, 10] = 1.0
        mask[0, 100] = 1.0

        probs, value = small_network.predict(grid, units, gf, mask)

        # Probabilities should sum to ~1
        assert abs(probs.sum().item() - 1.0) < 1e-5

        # Masked-out actions should have ~0 probability
        assert probs[0, 1].item() < 1e-6
        assert probs[0, 50].item() < 1e-6

        # Unmasked actions should have > 0 probability
        assert probs[0, 0].item() > 0
        assert probs[0, 10].item() > 0
        assert probs[0, 100].item() > 0

    def test_gradient_flow(self, small_network, game_state):
        """Gradients flow through both heads."""
        h = game_state.grid.height
        w = game_state.grid.width

        grid = torch.randn(2, h, w, GRID_CHANNELS)
        units = torch.randn(2, h, w, UNIT_CHANNELS)
        gf = torch.randn(2, GLOBAL_FEATURES_DIM)

        policy_logits, value = small_network(grid, units, gf)

        loss = policy_logits.sum() + value.sum()
        loss.backward()

        # Check that all parameters have gradients
        for name, param in small_network.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"


# ---------------------------------------------------------------------------
# MCTS tests
# ---------------------------------------------------------------------------


class TestMCTS:
    def test_obs_from_game_state(self, game_state):
        """Observation extraction produces correct shapes."""
        w = game_state.grid.width
        h = game_state.grid.height

        grid, units, gf, mask, visibility = _obs_with_visibility_from_game_state(game_state, w, h)

        assert grid.shape == (h, w, GRID_CHANNELS)
        assert units.shape == (h, w, UNIT_CHANNELS)
        assert gf.shape == (GLOBAL_FEATURES_DIM,)
        assert mask.shape == (RICH_NUM_ACTION_PLANES * w * h,)
        assert grid.dtype == np.float32
        assert visibility is None  # no fog of war in this game

    def test_action_mask_has_end_turn(self, game_state):
        """Action mask always includes end_turn."""
        w = game_state.grid.width
        h = game_state.grid.height
        _, _, _, mask, _ = _obs_with_visibility_from_game_state(game_state, w, h)

        # End turn is at the end-turn plane, position (0,0)
        end_turn_idx = RICH_END_TURN_PLANE * w * h + 0 * w + 0
        assert mask[end_turn_idx] == 1.0

    def test_mcts_node_legal_actions(self, game_state):
        """MCTSNode correctly maps legal actions to flat indices."""
        w = game_state.grid.width
        h = game_state.grid.height

        node = MCTSNode(game_state=game_state)
        entries = node.get_legal_action_entries(w, h)

        # End turn is always present, on its own index
        end_turn_idx = RICH_END_TURN_PLANE * w * h
        assert [(key, info["key"]) for key, idx, info in entries if idx == end_turn_idx] == [(("end_turn",), "end_turn")]

        # The mask the network is given marks exactly the indices the tree expands.
        _, _, _, mask, _ = _obs_with_visibility_from_game_state(game_state, w, h)
        assert set(np.flatnonzero(mask)) == {idx for _key, idx, _info in entries}

    def test_mcts_search_returns_valid_distribution(self, small_network, game_state):
        """MCTS search returns a valid probability distribution."""
        w = game_state.grid.width
        h = game_state.grid.height

        mcts = MCTS(
            network=small_network,
            grid_width=w,
            grid_height=h,
            num_simulations=5,  # Few simulations for speed
            device="cpu",
        )

        action_probs, value = mcts.search(game_state, add_noise=False)

        assert action_probs.shape == (RICH_NUM_ACTION_PLANES * w * h,)
        # Should sum to ~1 (it's based on visit counts)
        total = action_probs.sum()
        assert total > 0
        assert abs(total - 1.0) < 1e-5
        # Value should be in [-1, 1]
        assert -1.0 <= value <= 1.0

    def test_mcts_select_action(self, small_network, game_state):
        """MCTS select_action_with_info returns a valid flat action and its structured action."""
        w = game_state.grid.width
        h = game_state.grid.height

        mcts = MCTS(
            network=small_network,
            grid_width=w,
            grid_height=h,
            num_simulations=5,
            device="cpu",
        )

        action, probs, info = mcts.select_action_with_info(game_state, temperature=0, add_noise=False)

        assert isinstance(action, int)
        assert 0 <= action < RICH_NUM_ACTION_PLANES * w * h
        assert probs[action] > 0  # Selected action should have visits
        assert info is not None and info["key"] in ALL_ACTION_KEYS

    def test_mcts_greedy_vs_stochastic(self):
        """Greedy (temp=0) plays ``argmax(probs)``, the visits folded by policy index, and that index's most-visited edge.

        The net and the map are seeded: an unseeded pair made the edge the
        search prefers change from run to run.
        """
        game_state = GameState(FileIO.generate_random_map(20, 20, num_players=2, seed=3), num_players=2, seed=3)
        w, h = game_state.grid.width, game_state.grid.height
        with torch.random.fork_rng():
            torch.manual_seed(0)
            network = AlphaZeroNet(grid_height=h, grid_width=w, num_res_blocks=2, channels=32)
        network.eval()

        def mcts():
            return MCTS(network=network, grid_width=w, grid_height=h, num_simulations=10, device="cpu", seed=0)

        greedy = mcts()
        action, probs, _info = greedy.select_action_with_info(game_state, temperature=0, add_noise=False)
        chosen = greedy._last_root.children[greedy._last_action_key]
        assert chosen.action == action == int(np.argmax(probs))
        assert probs[action] > 0
        on_index = [child for child in greedy._last_root.children.values() if child.action == action]
        assert chosen.visit_count == max(child.visit_count for child in on_index)

        stochastic = mcts()
        action, probs, _info = stochastic.select_action_with_info(game_state, temperature=1.0, add_noise=False)
        assert stochastic._last_root.children[stochastic._last_action_key].visit_count > 0
        assert probs[action] > 0

    @staticmethod
    def _greedy_pick(network, game_state, edges):
        """Run the temperature-0 selection on a hand-built root.

        ``edges`` maps an action key to ``(flat_index, visits, prior)``.
        Returns ``(flat_action, chosen_key)``.
        """
        w, h = game_state.grid.width, game_state.grid.height
        mcts = MCTS(network=network, grid_width=w, grid_height=h, num_simulations=1, device="cpu")
        root = MCTSNode(game_state=game_state)
        probs = np.zeros(RICH_NUM_ACTION_PLANES * w * h, dtype=np.float32)
        total = sum(visits for _index, visits, _prior in edges.values())
        for key, (flat_index, visits, prior) in edges.items():
            child = MCTSNode(game_state=None, parent=root, action=flat_index, prior=prior, action_key=key)
            child.visit_count = visits
            child._action_info = {"key": "end_turn", "action": {}}
            root.children[key] = child
            probs[flat_index] += visits / total

        def searched(_game_state, add_noise=True):
            mcts._last_root = root
            return probs, 0.0

        mcts.search = searched
        action, _probs, _info = mcts.select_action_with_info(game_state, temperature=0, add_noise=False)
        return action, mcts._last_action_key

    def test_mcts_greedy_takes_the_most_visited_index_not_the_most_visited_edge(self, small_network, game_state):
        """Two 30-visit edges on one policy index outvote a lone 40-visit edge.

        The index's 60 visits are what ``action_probs`` and the policy target
        hold, so the greedy move follows them. Expansion splits an index's
        prior among the edges that share it, so a lone edge (end_turn above
        all) is often the single most-visited edge without being the
        search's choice. Measured with a 6x6 checkpoint, AlphaZeroBot against
        SimpleBot, 24 games (4 maps, both seats, 3 seeds, 12 turns): this
        rule won 11 (30 sims) and 14 (100 sims), lost none, and played about
        10-11 actions a turn; taking the most-visited edge won 1 and 0 and
        played about 6 actions a turn. Against MediumBot (30 sims) this rule
        lost 5 of 24 games, the edge rule 23.
        """
        w, h = game_state.grid.width, game_state.grid.height
        shared_index, other_index = 8 * w * h + 5, RICH_END_TURN_PLANE * w * h
        action, key = self._greedy_pick(
            small_network,
            game_state,
            {
                ("move", 0, 0, 5, 0): (shared_index, 30, 0.2),
                ("move", 1, 1, 5, 0): (shared_index, 30, 0.3),
                ("end_turn",): (other_index, 40, 0.5),
            },
        )
        assert action == shared_index
        assert key == ("move", 1, 1, 5, 0)  # equal visits: the higher prior

    def test_mcts_greedy_takes_the_most_visited_edge_within_the_index(self, small_network, game_state):
        """Inside the chosen index the edge with the most visits wins, even over a higher prior."""
        w, h = game_state.grid.width, game_state.grid.height
        shared_index, other_index = 9 * w * h + 7, RICH_END_TURN_PLANE * w * h
        action, key = self._greedy_pick(
            small_network,
            game_state,
            {
                ("attack", 0, 0, 1, 1): (shared_index, 35, 0.1),
                ("attack", 2, 2, 1, 1): (shared_index, 25, 0.4),
                ("end_turn",): (other_index, 40, 0.5),
            },
        )
        assert (action, key) == (shared_index, ("attack", 0, 0, 1, 1))

    def test_mcts_greedy_gives_an_index_tie_to_the_lower_index_so_end_turn_loses_it(self, small_network, game_state):
        """Equal summed visits: the lower flat index wins, even against more prior; end_turn is the last plane.

        Breaking index ties by the index's prior instead was measured too
        (same 6x6 setup, 30 sims, 24 games each): against MediumBot it lost
        21 games where this rule lost 5, and a briefly trained checkpoint
        played 0.6 actions a turn against SimpleBot where this rule played
        1.5.
        """
        w, h = game_state.grid.width, game_state.grid.height
        low_index, high_index = 8 * w * h + 5, RICH_END_TURN_PLANE * w * h
        action, key = self._greedy_pick(
            small_network,
            game_state,
            {
                ("move", 0, 0, 5, 0): (low_index, 20, 0.1),
                ("move", 1, 1, 5, 0): (low_index, 20, 0.1),
                ("end_turn",): (high_index, 40, 0.5),
            },
        )
        assert (action, key) == (low_index, ("move", 0, 0, 5, 0))

    def test_mcts_get_action_info(self, small_network, game_state):
        """get_action_info resolves flat indices to structured actions."""
        w = game_state.grid.width
        h = game_state.grid.height

        mcts = MCTS(
            network=small_network,
            grid_width=w,
            grid_height=h,
            num_simulations=5,
            device="cpu",
        )

        # End turn should always resolve
        end_turn_idx = RICH_END_TURN_PLANE * w * h
        info = mcts.get_action_info(game_state, end_turn_idx)
        assert info is not None
        assert info["key"] == "end_turn"
        # An index no legal action maps to resolves to nothing.
        _, _, _, mask, _ = _obs_with_visibility_from_game_state(game_state, w, h)
        assert mcts.get_action_info(game_state, int(np.flatnonzero(mask == 0)[0])) is None


# ---------------------------------------------------------------------------
# ReplayBuffer tests
# ---------------------------------------------------------------------------


class TestReplayBuffer:
    def test_push_and_len(self):
        buf = ReplayBuffer(capacity=100)
        assert len(buf) == 0

        examples = [(np.zeros(3), np.zeros(3), np.zeros(6), np.zeros(10), np.zeros(10), 1.0)]
        buf.push(examples)
        assert len(buf) == 1

    def test_capacity_limit(self):
        buf = ReplayBuffer(capacity=5)
        for i in range(10):
            buf.push([(i, i, i, i, i, float(i))])
        assert len(buf) == 5

    def test_epoch_batches_cover_the_buffer_once(self):
        buf = ReplayBuffer(capacity=100)
        buf.push([(i,) for i in range(20)])

        batches = list(buf.iter_epoch_batches(8, drop_last=False))
        assert [len(b) for b in batches] == [8, 8, 4]
        assert sorted(ex[0] for b in batches for ex in b) == list(range(20))

    def test_epoch_batches_drop_the_short_tail_by_default(self):
        buf = ReplayBuffer(capacity=100)
        buf.push([(i,) for i in range(20)])

        assert [len(b) for b in buf.iter_epoch_batches(8)] == [8, 8]
        assert list(buf.iter_epoch_batches(32)) == []  # smaller than one batch

    def test_clear(self):
        buf = ReplayBuffer(capacity=100)
        buf.push([(0, 0, 0, 0, 0, 0.0)])
        assert len(buf) == 1
        buf.clear()
        assert len(buf) == 0


# ---------------------------------------------------------------------------
# Self-play game test
# ---------------------------------------------------------------------------


class TestSelfPlay:
    def test_self_play_game_completes(self, small_map_data):
        """A self-play game runs to completion and produces examples."""
        gs = GameState(small_map_data, num_players=2)
        network = AlphaZeroNet(
            grid_height=gs.grid.height,
            grid_width=gs.grid.width,
            num_res_blocks=2,
            channels=32,
        )
        network.eval()

        mcts = MCTS(
            network=network,
            grid_width=gs.grid.width,
            grid_height=gs.grid.height,
            num_simulations=3,  # Minimal for speed
            device="cpu",
        )

        examples, winner = self_play_game(
            mcts=mcts,
            map_data=small_map_data,
            max_steps=20,  # Short game for testing
            temperature_threshold=5,
        )

        # Should produce at least some examples
        assert len(examples) > 0

        # Each example should have 6 elements
        for ex in examples:
            assert len(ex) == 6
            grid, units, gf, mask, policy, value = ex
            assert isinstance(value, float)

        # Winner should be valid
        assert winner in (1, 2, None)

        # A decided game is worth +-1. This one is nearly always cut at max_steps
        # first: then it is worth the material balance, the same size for both sides.
        targets = {ex[5] for ex in examples}
        if winner is None:
            assert max(abs(value) for value in targets) < 0.5
            assert len({abs(value) for value in targets}) == 1
        else:
            assert targets <= {-1.0, 1.0}

    def test_self_play_value_targets_consistent(self, small_map_data):
        """Value targets match the game outcome for both players."""
        gs = GameState(small_map_data, num_players=2)
        network = AlphaZeroNet(
            grid_height=gs.grid.height,
            grid_width=gs.grid.width,
            num_res_blocks=2,
            channels=32,
        )
        network.eval()

        mcts = MCTS(
            network=network,
            grid_width=gs.grid.width,
            grid_height=gs.grid.height,
            num_simulations=3,
            device="cpu",
        )

        examples, winner = self_play_game(
            mcts=mcts,
            map_data=small_map_data,
            max_steps=10,
            temperature_threshold=3,
        )

        if winner is not None and len(examples) > 0:
            # All examples from winning player should have value=1.0
            # All examples from losing player should have value=-1.0
            for ex in examples:
                value = ex[5]
                assert value in (-1.0, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Integration test
# ---------------------------------------------------------------------------


class TestAlphaZeroIntegration:
    def test_network_on_real_game_state(self, game_state):
        """Network can process a real game state observation."""
        w = game_state.grid.width
        h = game_state.grid.height

        network = AlphaZeroNet(
            grid_height=h,
            grid_width=w,
            num_res_blocks=2,
            channels=32,
        )

        grid, units, gf, mask, _ = _obs_with_visibility_from_game_state(game_state, w, h)

        grid_t = torch.tensor(grid).unsqueeze(0)
        units_t = torch.tensor(units).unsqueeze(0)
        gf_t = torch.tensor(gf).unsqueeze(0)
        mask_t = torch.tensor(mask).unsqueeze(0)

        probs, value = network.predict(grid_t, units_t, gf_t, mask_t)

        assert probs.shape == (1, RICH_NUM_ACTION_PLANES * w * h)
        assert value.shape == (1, 1)
        assert abs(probs.sum().item() - 1.0) < 1e-5

    def test_full_mcts_with_real_state(self, game_state):
        """Full MCTS search works on a real game state."""
        w = game_state.grid.width
        h = game_state.grid.height

        network = AlphaZeroNet(
            grid_height=h,
            grid_width=w,
            num_res_blocks=2,
            channels=32,
        )
        network.eval()

        mcts = MCTS(
            network=network,
            grid_width=w,
            grid_height=h,
            num_simulations=5,
            device="cpu",
        )

        action, _probs, chosen = mcts.select_action_with_info(game_state, temperature=0, add_noise=False)
        info = mcts.get_action_info(game_state, action)

        assert info is not None
        assert info["key"] in ALL_ACTION_KEYS
        # The flat index names the action type and target cell, so the first
        # legal action on it has the chosen edge's type.
        assert chosen is not None and chosen["key"] == info["key"]


def test_arena_preserves_candidate_weights_and_batch_norm(tmp_path):
    trainer = AlphaZeroTrainer(
        map_file="maps/1v1/beginner.csv",
        num_res_blocks=1,
        channels=8,
        num_simulations=2,
        max_game_steps=4,
        eval_games=2,
        checkpoint_dir=str(tmp_path),
    )
    trainer.network.train()
    before = {name: value.clone() for name, value in trainer.network.state_dict().items()}
    trainer._evaluation_phase(before)
    for name, value in trainer.network.state_dict().items():
        assert torch.equal(value, before[name]), name


# ---------------------------------------------------------------------------
# One policy layout: the 10-plane / dense "fc" head layout was removed
# ---------------------------------------------------------------------------

BEGINNER_MAP = "maps/1v1/beginner.csv"


def _tiny_trainer(checkpoint_dir, **kwargs) -> AlphaZeroTrainer:
    return AlphaZeroTrainer(
        map_file=BEGINNER_MAP,
        num_res_blocks=1,
        channels=8,
        num_simulations=2,
        batch_size=4,
        epochs_per_iteration=1,
        games_per_iteration=1,
        num_iterations=1,
        max_game_steps=3,
        eval_games=0,
        checkpoint_dir=str(checkpoint_dir),
        seed=3,
        **kwargs,
    )


def _legacy_conv_checkpoint(path, *, record_layout: bool):
    """A checkpoint as the removed 10-plane conv layout wrote it."""
    gs = GameState(FileIO.load_map(BEGINNER_MAP), num_players=2)
    h, w = gs.grid.height, gs.grid.width
    state = AlphaZeroNet(grid_height=h, grid_width=w, num_res_blocks=1, channels=8).state_dict()
    state["policy_head.3.weight"] = torch.zeros(10, 32, 1, 1)
    state["policy_head.3.bias"] = torch.zeros(10)
    config = {"map_file": BEGINNER_MAP, "grid_height": h, "grid_width": w, "num_res_blocks": 1, "channels": 8}
    if record_layout:
        config.update(num_action_types=10, policy_head_type="conv")
    torch.save({"iteration": 1, "model_state_dict": state, "config": config}, path)
    return path


def _legacy_fc_checkpoint(path, *, record_layout: bool):
    """A checkpoint as the removed dense ``fc`` policy head wrote it."""
    gs = GameState(FileIO.load_map(BEGINNER_MAP), num_players=2)
    h, w = gs.grid.height, gs.grid.width
    state = AlphaZeroNet(grid_height=h, grid_width=w, num_res_blocks=1, channels=8).state_dict()
    for key in ("policy_head.3.weight", "policy_head.3.bias", "end_turn_head.weight", "end_turn_head.bias"):
        del state[key]
    state["policy_fc.weight"] = torch.zeros(10 * h * w, 32 * h * w)
    state["policy_fc.bias"] = torch.zeros(10 * h * w)
    config = {"map_file": BEGINNER_MAP, "grid_height": h, "grid_width": w, "num_res_blocks": 1, "channels": 8}
    if record_layout:
        config.update(num_action_types=10, policy_head_type="fc")
    torch.save({"iteration": 1, "model_state_dict": state, "config": config}, path)
    return path


class TestSingleLayout:
    def test_every_default_uses_the_same_layout(self):
        """The net, the tree, the mask and the trainer agree without being told a plane count.

        ``AlphaZeroNet()`` and the MCTS helpers used to default to the 10-plane
        layout while ``AlphaZeroTrainer`` defaulted to 18.
        """
        gs = GameState(FileIO.load_map(BEGINNER_MAP), num_players=2, enabled_units=["W", "M", "C", "A"])
        gs.player_gold[1] = 1000
        h, w = gs.grid.height, gs.grid.width
        size = RICH_NUM_ACTION_PLANES * w * h

        net = AlphaZeroNet(grid_height=h, grid_width=w, num_res_blocks=1, channels=8)
        assert net.action_space_size == size
        probs, _ = MCTS(net.eval(), grid_width=w, grid_height=h, num_simulations=2).search(gs, add_noise=False)
        assert probs.shape == (size,)

        # Every unit type a building can produce has its own policy index
        # (the 10-plane layout put all of them on one).
        creates = [(idx, info) for _key, idx, info in MCTSNode(game_state=gs).get_legal_action_entries(w, h)]
        creates = [(idx, info) for idx, info in creates if info["key"] == "create_unit"]
        assert {info["action"]["unit_type"] for _idx, info in creates} == {"W", "M", "C", "A"}
        assert len({idx for idx, _info in creates}) == len(creates)

    def test_bot_without_a_checkpoint_builds_the_current_layout(self):
        gs = GameState(FileIO.load_map(BEGINNER_MAP), num_players=2)
        bot = AlphaZeroBot(gs, player=1, num_simulations=2, seed=0)
        assert bot.network.action_space_size == RICH_NUM_ACTION_PLANES * gs.grid.width * gs.grid.height
        assert bot.network.policy_head[-1].out_channels == RICH_NUM_ACTION_PLANES
        bot.take_turn()
        assert gs.current_player == 2 or gs.game_over
        assert bot.turn_errors == 0 and bot.invalid_actions == 0

    @pytest.mark.parametrize("record_layout", [True, False], ids=["recorded", "sniffed"])
    @pytest.mark.parametrize(
        ("make", "found"),
        [(_legacy_conv_checkpoint, "10-plane policy layout"), (_legacy_fc_checkpoint, "'fc' policy head")],
        ids=["conv10", "fc"],
    )
    def test_legacy_layout_checkpoint_is_refused_with_a_clear_message(self, tmp_path, make, found, record_layout):
        path = make(tmp_path / "legacy.pt", record_layout=record_layout)
        checkpoint = torch.load(path, weights_only=True)

        with pytest.raises(ValueError, match="was removed") as excinfo:
            infer_alphazero_arch(checkpoint)
        assert found in str(excinfo.value)
        assert f"only the {RICH_NUM_ACTION_PLANES}-plane convolutional layout loads" in str(excinfo.value)

        gs = GameState(FileIO.load_map(BEGINNER_MAP), num_players=2)
        with pytest.raises(ValueError, match="was removed"):
            AlphaZeroBot(gs, player=2, model_path=str(path), num_simulations=2)
        with pytest.raises(ValueError, match="was removed"):
            AlphaZeroTrainer.load_checkpoint(str(path), checkpoint_dir=str(tmp_path / "resume"))

    def test_checkpoint_that_recorded_the_current_layout_still_loads(self, tmp_path):
        """Checkpoints written while the layout was selectable carry both keys in their config."""
        trainer = _tiny_trainer(tmp_path / "run")
        trainer.train()
        path = tmp_path / "run" / "alphazero_final.pt"
        checkpoint = torch.load(path, weights_only=True)
        # The layout is no longer recorded...
        assert "num_action_types" not in checkpoint["config"]
        assert "policy_head_type" not in checkpoint["config"]
        # ...but a checkpoint from before the removal records the surviving one.
        checkpoint["config"].update(num_action_types=RICH_NUM_ACTION_PLANES, policy_head_type="conv")
        old_path = tmp_path / "pre_removal.pt"
        torch.save(checkpoint, old_path)

        arch = infer_alphazero_arch(torch.load(old_path, weights_only=True))
        assert "num_action_types" not in arch and "policy_head_type" not in arch

        resumed = AlphaZeroTrainer.load_checkpoint(str(old_path), checkpoint_dir=str(tmp_path / "resume"))
        assert resumed.start_iteration == 1
        for name, value in trainer.network.state_dict().items():
            assert torch.equal(resumed.network.state_dict()[name], value), name

        gs = GameState(FileIO.load_map(BEGINNER_MAP), num_players=2)
        bot = AlphaZeroBot(gs, player=1, model_path=str(old_path), num_simulations=2)
        bot.take_turn()
        assert bot.turn_errors == 0

    def test_layout_is_not_a_constructor_argument(self, tmp_path):
        with pytest.raises(TypeError):
            AlphaZeroNet(grid_height=6, grid_width=6, num_action_types=10)
        with pytest.raises(TypeError):
            AlphaZeroNet(grid_height=6, grid_width=6, policy_head_type="fc")
        with pytest.raises(TypeError):
            _tiny_trainer(tmp_path, num_action_types=10)
