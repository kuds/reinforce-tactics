"""
AlphaZero training pipeline for Reinforce Tactics.

Implements the full AlphaZero training loop:
1. Self-play: generate training data by having the network play against itself
   using MCTS to select moves.
2. Training: optimize the network on self-play data using shuffled full-buffer
   epochs with combined policy + value loss.
3. Evaluation: every ``eval_interval`` iterations, pit the new network against
   the best one so far in seat-paired seeded games (draws score 0.5). A score
   of ``eval_win_threshold`` or more makes the new network the best one. What a
   lower score does is ``gate_mode``: ``promote`` (the default) keeps training
   from the current weights, ``revert`` goes back to the best network's
   weights, optimizer and scheduler. ``eval_games=0`` runs no arena.

The replay buffer stores (observation, mcts_policy, game_outcome) tuples in an
O(1) ring buffer, and is written next to each checkpoint so that a resumed run
continues with the games the stopped one had.

Stopping: ``train(should_stop=...)`` polls the callable between actions,
batches and arena games. A stopped run goes back to the last point it can
resume from exactly (see :meth:`AlphaZeroTrainer.train`) and saves
``alphazero_interrupted.pt``. The trainer installs no signal handlers of its
own; ``scripts/train/train_alphazero.py`` passes its run context's stop flag.

Reproducibility: with a ``seed``, the games, the search noise, the random maps
and the replay shuffle are all derived from it and from the count of completed
iterations, so a resumed run continues as the stopped one would have. The
network's initial weights come from torch's global generator, which this
module never seeds: seed it before constructing a trainer
(:func:`reinforcetactics.rl.runtime.seed_everything`). Two runs then match on
one machine with one torch thread count.
"""

import copy
import dataclasses
import inspect
import json
import logging
import math
import random
import time
import zipfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from reinforcetactics.core.game_state import GameState, derive_seed
from reinforcetactics.core.setup import GameSetup, load_map_data, new_game
from reinforcetactics.experiments.artifacts import atomic_path, write_json_atomic
from reinforcetactics.rl.alphazero_net import RICH_NUM_ACTION_PLANES, AlphaZeroNet
from reinforcetactics.rl.config import ALPHAZERO_GATE_MODES, ALPHAZERO_TRUNCATION_VALUES, AlphaZeroConfig
from reinforcetactics.rl.mcts import (
    MCTS,
    _execute_action_on_state,
    _obs_with_visibility_from_game_state,
)
from reinforcetactics.utils.file_io import FileIO

logger = logging.getLogger(__name__)

# Files of a run directory. ``alphazero_iter_NNNN.pt`` is a periodic checkpoint.
FINAL_CHECKPOINT = "alphazero_final.pt"
INTERRUPTED_CHECKPOINT = "alphazero_interrupted.pt"
REPLAY_BUFFER_FILE = "replay_buffer.npz"
HISTORY_FILE = "training_history.json"

# Checkpoint ``status`` values (the last two are run_status.json's words).
STATUS_IN_PROGRESS = "in_progress"
STATUS_COMPLETED = "completed"
STATUS_INTERRUPTED = "interrupted"

_BUFFER_FORMAT = 1
# Examples per archive member: what save() and load() hold in memory at once beyond the buffer itself.
_BUFFER_CHUNK = 1024

# AlphaZeroConfig field -> AlphaZeroTrainer argument, where the names differ.
_CONFIG_FIELD_TO_ARG: dict[str, str] = {
    "res_blocks": "num_res_blocks",
    "iterations": "num_iterations",
    "games_per_iter": "games_per_iteration",
    "epochs_per_iter": "epochs_per_iteration",
    "buffer_size": "replay_buffer_size",
    "eval_threshold": "eval_win_threshold",
}
# One basic unit of material ahead is worth ``0.5 * tanh(1 / _MATERIAL_SCALE)`` (about 0.12).
_MATERIAL_SCALE = 4.0


class StopRequested(Exception):
    """Raised at a stop point when the ``should_stop`` callable turned true; :meth:`AlphaZeroTrainer.train` catches it."""


def trainer_kwargs(az: AlphaZeroConfig, only: Iterable[str] | None = None) -> dict[str, Any]:
    """The fields of ``az`` (all of them, or those named in ``only``) under ``AlphaZeroTrainer``'s argument names."""
    wanted = None if only is None else set(only)
    return {
        _CONFIG_FIELD_TO_ARG.get(f.name, f.name): getattr(az, f.name)
        for f in dataclasses.fields(az)
        if wanted is None or f.name in wanted
    }


def material_value(game_state: GameState, player: int) -> float:
    """A bounded material balance in (-0.5, 0.5) from ``player``'s side, for a game that was cut short.

    Material is each side's units at cost, scaled by remaining health, plus
    its gold, counted in basic units (the cheapest unit's cost), plus one per
    structure it owns. The difference goes through ``0.5 * tanh(d / 4)``: it
    stays inside what a decided game is worth (+-1), and the two players'
    values sum to zero.
    """
    unit_data = game_state.unit_data
    basic_cost = min(float(stats["cost"]) for stats in unit_data.values())

    def side(p: int) -> float:
        units = sum(
            float(unit_data[u.type]["cost"]) * max(0.0, u.health) / u.max_health for u in game_state.units if u.player == p
        )
        gold = float(game_state.player_gold.get(p, 0))
        return (units + gold) / basic_cost + len(game_state.grid.get_capturable_tiles(player=p))

    opponent = 3 - player
    return 0.5 * math.tanh((side(player) - side(opponent)) / _MATERIAL_SCALE)


def _reject_removed_layout(config: dict[str, Any], state: dict[str, Any]) -> None:
    """Raise if a checkpoint was saved with the removed 10-plane / ``fc`` policy layout.

    The weights are the authority; the recorded ``policy_head_type`` /
    ``num_action_types`` are consulted only when the state dict holds no
    policy head to inspect.
    """
    if "policy_fc.weight" in state:
        head, planes = "fc", RICH_NUM_ACTION_PLANES
    elif "policy_head.3.weight" in state:
        head, planes = "conv", int(state["policy_head.3.weight"].shape[0])
    else:
        head = str(config.get("policy_head_type", "conv"))
        planes = int(config.get("num_action_types", RICH_NUM_ACTION_PLANES))
    if head == "conv" and planes == RICH_NUM_ACTION_PLANES:
        return
    found = f"the dense '{head}' policy head" if head != "conv" else f"the {planes}-plane policy layout"
    raise ValueError(
        f"This AlphaZero checkpoint was saved with {found}. Support for the legacy 10-plane layout and the "
        f"dense 'fc' policy head was removed: only the {RICH_NUM_ACTION_PLANES}-plane convolutional layout "
        "loads. Retrain with scripts/train/train_alphazero.py, or use a checkout from before the removal."
    )


def infer_alphazero_arch(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Infer AlphaZeroNet architecture kwargs from a checkpoint dict.

    Reads explicit keys from ``checkpoint["config"]`` when present and falls
    back to inspecting ``checkpoint["model_state_dict"]`` tensor shapes for a
    checkpoint that lacks ``num_res_blocks`` / ``channels`` / ``fog_of_war``.

    Raises:
        ValueError: the checkpoint uses the removed 10-plane layout or the
            removed dense ``fc`` policy head.
    """
    config = dict(checkpoint.get("config") or {})
    state = checkpoint.get("model_state_dict") or {}

    _reject_removed_layout(config, state)
    # Checkpoints written while the layout was selectable record it; it is no
    # longer an argument of the net or the trainer.
    config.pop("policy_head_type", None)
    config.pop("num_action_types", None)

    if "channels" not in config and "input_conv.0.weight" in state:
        config["channels"] = int(state["input_conv.0.weight"].shape[0])

    if "num_res_blocks" not in config:
        block_indices = {
            int(k.split(".")[1])
            for k in state
            if k.startswith("res_blocks.") and len(k.split(".")) > 2 and k.split(".")[1].isdigit()
        }
        if block_indices:
            config["num_res_blocks"] = max(block_indices) + 1

    if "fog_of_war" not in config and "input_conv.0.weight" in state:
        from reinforcetactics.rl.observation import GLOBAL_FEATURES_DIM, GRID_CHANNELS, UNIT_CHANNELS

        in_ch = int(state["input_conv.0.weight"].shape[1])
        base_ch = GRID_CHANNELS + UNIT_CHANNELS + GLOBAL_FEATURES_DIM
        config["fog_of_war"] = in_ch == base_ch + 2

    return config


class ReplayBuffer:
    """
    Fixed-size O(1) ring-buffer replay store for self-play training examples.

    Each example is a 6-tuple (or 7-tuple when fog-of-war visibility is stored):
    - grid: (H, W, GRID_CHANNELS) numpy array
    - units: (H, W, UNIT_CHANNELS) numpy array
    - global_features: (GLOBAL_FEATURES_DIM,) numpy array
    - action_mask: (action_space_size,) numpy array
    - mcts_policy: (action_space_size,) numpy array of visit-count probabilities
    - value_target: float, game outcome from current player's perspective
    - [optional] visibility: (H, W) uint8 numpy array (only when fog_of_war=True)

    :meth:`save` and :meth:`load` write and read the examples as one ``.npz``
    file; the action mask is taken as binary (legal or not), which is all the
    training loss reads of it.
    """

    def __init__(self, capacity: int = 100_000):
        if capacity <= 0:
            raise ValueError(f"ReplayBuffer capacity must be positive, got {capacity}")
        self.capacity = int(capacity)
        self._data: list[tuple] = []
        self._pos: int = 0

    @property
    def buffer(self) -> list[tuple]:
        """Underlying example list (read-only view for compatibility)."""
        return self._data

    def push(self, examples: list[tuple]) -> None:
        """Add a list of training examples in O(len(examples)) time."""
        for ex in examples:
            if len(self._data) < self.capacity:
                self._data.append(ex)
            else:
                self._data[self._pos] = ex
            self._pos = (self._pos + 1) % self.capacity

    def iter_epoch_batches(
        self,
        batch_size: int,
        *,
        shuffle: bool = True,
        drop_last: bool = True,
        rng: random.Random | None = None,
    ) -> Iterator[list[tuple]]:
        """Yield shuffled mini-batches covering the entire replay buffer.

        ``rng`` shuffles (the global ``random`` module when None).
        """
        n = len(self._data)
        if n == 0 or batch_size <= 0:
            return
        indices = list(range(n))
        if shuffle:
            (rng or random).shuffle(indices)
        for start in range(0, n, batch_size):
            chunk = indices[start : start + batch_size]
            if drop_last and len(chunk) < batch_size:
                break
            yield [self._data[i] for i in chunk]

    def __len__(self) -> int:
        return len(self._data)

    def clear(self) -> None:
        self._data.clear()
        self._pos = 0

    def save(self, path: str | Path, *, extra: Mapping[str, Any] | None = None) -> None:
        """Write every example to ``path`` (an ``.npz``), atomically.

        The examples go in chunks of :data:`_BUFFER_CHUNK`, compressed, with
        the mask as bits and the policy as its non-zero entries, so writing a
        full buffer needs one chunk of extra memory, not a second buffer.
        ``extra`` (JSON values) is stored with the file's own record and
        returned by :meth:`load`.
        """
        n = len(self._data)
        meta: dict[str, Any] = {
            **(extra or {}),
            "format": _BUFFER_FORMAT,
            "capacity": self.capacity,
            "pos": self._pos,
            "examples": n,
            "chunk": _BUFFER_CHUNK,
        }
        if n:
            first = self._data[0]
            meta["action_space_size"] = int(first[3].shape[0])
            meta["mask_dtype"] = first[3].dtype.name
            meta["policy_dtype"] = first[4].dtype.name
        with (
            atomic_path(path) as partial,
            zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive,
        ):
            _write_member(archive, "meta", np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8))
            for index, start in enumerate(range(0, n, _BUFFER_CHUNK)):
                for name, array in _pack_examples(self._data[start : start + _BUFFER_CHUNK]).items():
                    _write_member(archive, f"{name}_{index}", array)

    def load(self, path: str | Path) -> dict[str, Any]:
        """Replace the contents with the examples :meth:`save` wrote to ``path``; returns the file's record.

        With the capacity the file was saved at, the buffer is exactly as it
        was (the same ring order, so a seeded shuffle draws the same
        batches). With another capacity, the newest examples that fit are kept.

        Raises:
            ValueError: ``path`` is not a replay buffer this version reads.
        """
        with np.load(path, allow_pickle=False) as archive:
            if "meta" not in archive.files:
                raise ValueError(f"{path} is not a replay buffer file (it has no 'meta' record)")
            meta = json.loads(archive["meta"].tobytes().decode("utf-8"))
            if meta.get("format") != _BUFFER_FORMAT:
                raise ValueError(f"{path}: replay buffer format {meta.get('format')!r}; this version reads {_BUFFER_FORMAT}")
            examples: list[tuple] = []
            for index in range(math.ceil(meta["examples"] / meta["chunk"])):
                examples.extend(_unpack_examples(archive, index, meta))
        if len(examples) != meta["examples"]:
            raise ValueError(f"{path}: holds {len(examples)} examples, its record says {meta['examples']}")
        pos = int(meta["pos"])
        if meta["capacity"] == self.capacity:
            self._data = examples
            self._pos = pos
        else:
            oldest_first = examples[pos:] + examples[:pos]
            self.clear()
            self.push(oldest_first[-self.capacity :])
        return meta


def _write_member(archive: zipfile.ZipFile, name: str, array: np.ndarray) -> None:
    """Add ``array`` to an ``.npz`` being written, as ``np.savez`` does, without building the whole file in memory."""
    with archive.open(f"{name}.npy", "w", force_zip64=True) as member:
        np.lib.format.write_array(member, np.asanyarray(array), allow_pickle=False)


def _pack_examples(examples: list[tuple]) -> dict[str, np.ndarray]:
    """One chunk of examples as arrays: the mask as bits, the policy as its non-zero entries."""
    policy = np.stack([ex[4] for ex in examples])
    rows, cols = np.nonzero(policy)
    packed = {
        "grid": np.stack([ex[0] for ex in examples]),
        "units": np.stack([ex[1] for ex in examples]),
        "global_features": np.stack([ex[2] for ex in examples]),
        "mask_bits": np.packbits(np.stack([ex[3] for ex in examples]) > 0, axis=1),
        "policy_index": np.stack([rows, cols], axis=1).astype(np.int32),
        "policy_value": policy[rows, cols],
        "value": np.asarray([ex[5] for ex in examples], dtype=np.float64),
    }
    if len(examples[0]) >= 7:
        packed["visibility"] = np.stack([ex[6] for ex in examples])
    return packed


def _unpack_examples(archive: Any, index: int, meta: Mapping[str, Any]) -> list[tuple]:
    """The examples of chunk ``index``, as :func:`self_play_game` returned them."""
    size = int(meta["action_space_size"])
    grid = archive[f"grid_{index}"]
    units = archive[f"units_{index}"]
    global_features = archive[f"global_features_{index}"]
    masks = np.unpackbits(archive[f"mask_bits_{index}"], axis=1, count=size).astype(meta["mask_dtype"])
    policy = np.zeros((grid.shape[0], size), dtype=meta["policy_dtype"])
    where = archive[f"policy_index_{index}"]
    policy[where[:, 0], where[:, 1]] = archive[f"policy_value_{index}"]
    values = archive[f"value_{index}"]
    visibility = archive[f"visibility_{index}"] if f"visibility_{index}" in archive.files else None
    examples: list[tuple] = []
    for row in range(grid.shape[0]):
        example: tuple = (
            grid[row].copy(),
            units[row].copy(),
            global_features[row].copy(),
            masks[row].copy(),
            policy[row].copy(),
            float(values[row]),
        )
        if visibility is not None:
            example = (*example, visibility[row].copy())
        examples.append(example)
    return examples


def self_play_game(
    mcts: MCTS,
    map_data: list,
    max_steps: int = 400,
    temperature_threshold: int = 30,
    enabled_units: list | None = None,
    seed: int | None = None,
    fog_of_war: bool | None = None,
    truncation_value: str = "material",
    should_stop: Callable[[], bool] | None = None,
) -> tuple[list[tuple], int | None]:
    """
    Play a complete game using MCTS for both players.

    For the first `temperature_threshold` actions, temperature=1.0 is used
    to encourage exploration. After that, temperature=0 (greedy) is used.

    Args:
        mcts: MCTS instance with the current network.
        map_data: Map data to create the game.
        max_steps: Maximum actions before truncating.
        temperature_threshold: Number of actions before switching to greedy.
        enabled_units: Optional list of enabled unit types.
        seed: Seed for the game's combat RNG (``GameState(seed=...)``);
            None draws one from entropy.
        fog_of_war: Whether to enable fog of war (defaults to ``mcts.fog_of_war``).
        truncation_value: The value target of a game cut at ``max_steps``:
            ``"zero"`` (a draw) or ``"material"`` (:func:`material_value`
            of the final position, for each example's player).
        should_stop: Polled before every action; when it returns true the
            game is abandoned with :class:`StopRequested`.

    Returns:
        (examples, winner) where examples is a list of
        (grid, units, global_features, action_mask, mcts_policy, value_target[, visibility])
        tuples, and winner is the game winner (1, 2, or None for a game cut
        at ``max_steps``).
    """
    if truncation_value not in ALPHAZERO_TRUNCATION_VALUES:
        raise ValueError(f"truncation_value must be one of {ALPHAZERO_TRUNCATION_VALUES}, got {truncation_value!r}")
    use_fow = bool(getattr(mcts, "fog_of_war", False)) if fog_of_war is None else bool(fog_of_war)
    game_state = new_game(
        GameSetup(map_data=map_data, num_players=2, enabled_units=enabled_units, fog_of_war=use_fow, seed=seed)
    )
    mcts.reset_tree()
    examples: list[tuple] = []
    step = 0

    while not game_state.game_over and step < max_steps:
        if should_stop is not None and should_stop():
            raise StopRequested
        temperature = 1.0 if step < temperature_threshold else 0.0

        # Get observation for the current state
        grid, units, global_features, action_mask, visibility = _obs_with_visibility_from_game_state(
            game_state,
            mcts.grid_width,
            mcts.grid_height,
        )

        # Run MCTS to get collision-free action + policy distribution
        _flat_action, action_probs, action_info = mcts.select_action_with_info(
            game_state,
            temperature=temperature,
            add_noise=True,
        )

        # Store training example (value target will be filled in after game ends)
        if use_fow:
            vis_arr = visibility if visibility is not None else np.full((mcts.grid_height, mcts.grid_width), 2, dtype=np.uint8)
            examples.append((grid, units, global_features, action_mask, action_probs, game_state.current_player, vis_arr))
        else:
            examples.append((grid, units, global_features, action_mask, action_probs, game_state.current_player))

        # Execute the selected action, checking engine acceptance
        executed = False
        if action_info is not None:
            try:
                executed = _execute_action_on_state(game_state, action_info["key"], action_info["action"])
            except Exception:
                logger.debug("Self-play action failed, ending turn")
                executed = False

        if not executed:
            game_state.end_turn()
            mcts.reset_tree()
        elif mcts.reuse_tree:
            mcts.advance_root()

        step += 1

    # Determine game outcome
    winner = game_state.winner if game_state.game_over else None
    # A game the engine ended without a winner is a draw; one cut at max_steps is worth ``truncation_value``.
    by_material = truncation_value == "material" and not game_state.game_over
    no_winner = {p: material_value(game_state, p) if by_material else 0.0 for p in (1, 2)}

    # Assign value targets based on game outcome
    training_examples: list[tuple] = []
    for item in examples:
        if use_fow:
            grid, units, gf, mask, policy, player, vis_arr = item
        else:
            grid, units, gf, mask, policy, player = item
            vis_arr = None

        if winner is None:
            value_target = no_winner[player]
        elif winner == player:
            value_target = 1.0  # Win
        else:
            value_target = -1.0  # Loss

        if use_fow:
            training_examples.append((grid, units, gf, mask, policy, value_target, vis_arr))
        else:
            training_examples.append((grid, units, gf, mask, policy, value_target))

    return training_examples, winner


class AlphaZeroTrainer:
    """
    Full AlphaZero training loop.

    Alternates between self-play data generation and network training.
    Periodically evaluates new networks against the previous best.

    Every argument but ``start_iteration`` is recorded in each checkpoint's
    ``config`` (:meth:`settings`), and :meth:`load_checkpoint` builds the
    resumed trainer from it. ``num_iterations`` is the run's total: training
    goes from ``start_iteration + 1`` to it.
    """

    def __init__(
        self,
        map_file: str | None = None,
        grid_height: int = 20,
        grid_width: int = 20,
        num_res_blocks: int = 6,
        channels: int = 128,
        num_simulations: int = 100,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.3,
        dirichlet_epsilon: float = 0.25,
        replay_buffer_size: int = 100_000,
        batch_size: int = 256,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        num_iterations: int = 100,
        games_per_iteration: int = 25,
        epochs_per_iteration: int = 10,
        max_game_steps: int = 400,
        temperature_threshold: int = 30,
        eval_games: int = 20,
        eval_win_threshold: float = 0.55,
        checkpoint_dir: str = "checkpoints/alphazero",
        device: str = "cpu",
        enabled_units: list | None = None,
        seed: int | None = None,
        fog_of_war: bool = False,
        eval_batch_size: int = 8,
        reuse_tree: bool = True,
        max_batches_per_epoch: int | None = None,
        eval_opening_steps: int = 4,
        eval_opening_temperature: float = 0.25,
        eval_interval: int = 5,
        checkpoint_interval: int = 10,
        gate_mode: str = "promote",
        truncation_value: str = "material",
        start_iteration: int = 0,
    ):
        if gate_mode not in ALPHAZERO_GATE_MODES:
            raise ValueError(f"gate_mode must be one of {ALPHAZERO_GATE_MODES}, got {gate_mode!r}")
        if truncation_value not in ALPHAZERO_TRUNCATION_VALUES:
            raise ValueError(f"truncation_value must be one of {ALPHAZERO_TRUNCATION_VALUES}, got {truncation_value!r}")
        if eval_interval < 1 or checkpoint_interval < 1:
            raise ValueError(
                f"eval_interval and checkpoint_interval must be >= 1, got {eval_interval} and {checkpoint_interval}"
            )
        self.map_file = map_file
        # Base seed of the run: each self-play and evaluation game, its
        # search, a random map and each iteration's replay shuffle get a
        # ``derive_seed(seed, ...)``. None leaves each to entropy.
        self.seed = seed
        self.grid_height = grid_height
        self.grid_width = grid_width
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon
        self.replay_buffer_size = replay_buffer_size
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.num_iterations = num_iterations
        self.games_per_iteration = games_per_iteration
        self.epochs_per_iteration = epochs_per_iteration
        self.max_game_steps = max_game_steps
        self.temperature_threshold = temperature_threshold
        self.eval_games = max(0, int(eval_games))  # 0: no arena
        self.eval_win_threshold = eval_win_threshold
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = device
        self.enabled_units = list(enabled_units) if enabled_units is not None else None
        self.fog_of_war = bool(fog_of_war)
        self.eval_batch_size = max(1, int(eval_batch_size))
        self.reuse_tree = bool(reuse_tree)
        self.max_batches_per_epoch = max_batches_per_epoch
        self.eval_opening_steps = max(0, int(eval_opening_steps))
        self.eval_opening_temperature = float(eval_opening_temperature)
        self.eval_interval = int(eval_interval)
        self.checkpoint_interval = int(checkpoint_interval)
        self.gate_mode = gate_mode
        self.truncation_value = truncation_value
        self.start_iteration = max(0, int(start_iteration))

        # The map file or, without one, the arena's fixed generated map;
        # self-play then draws a map per game (_self_play_phase).
        setup = GameSetup(
            map_file=map_file or None,
            num_players=2,
            enabled_units=self.enabled_units,
            fog_of_war=self.fog_of_war,
            map_seed=None if seed is None else derive_seed(seed, "eval_map"),
            random_map_size=(grid_width, grid_height),
        )
        self.map_data = load_map_data(setup)

        # Infer grid dimensions from map
        temp_gs = new_game(dataclasses.replace(setup, map_data=self.map_data))
        self.grid_height = temp_gs.grid.height
        self.grid_width = temp_gs.grid.width

        # Store architecture params for checkpoint saving
        self.num_res_blocks = num_res_blocks
        self.channels = channels

        # Create network
        self.network = self._build_network()

        # Optimizer
        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

        # LR scheduler: reduce on plateau
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=5,
        )

        # Replay buffer
        self.replay_buffer = ReplayBuffer(capacity=replay_buffer_size)

        # MCTS config
        self.mcts_kwargs: dict[str, Any] = dict(
            grid_width=self.grid_width,
            grid_height=self.grid_height,
            num_simulations=num_simulations,
            c_puct=c_puct,
            dirichlet_alpha=dirichlet_alpha,
            dirichlet_epsilon=dirichlet_epsilon,
            device=device,
            eval_batch_size=self.eval_batch_size,
            reuse_tree=self.reuse_tree,
        )

        # The best network so far (the arena's opponent) with its optimizer
        # and scheduler, which gate_mode="revert" goes back to.
        self._best_network_state: dict[str, Any] | None = None
        self._best_optimizer_state: dict[str, Any] | None = None
        self._best_scheduler_state: dict[str, Any] | None = None
        self.last_eval_stats: dict[str, Any] = {}

        # The self-play of the iteration after the last completed one, when
        # its games are already in the replay buffer (a run stopped while it
        # trained on them): {"iteration", "stats", "examples"}.
        self._pending_self_play: dict[str, Any] | None = None
        self._should_stop: Callable[[], bool] | None = None
        # True after train() returned because should_stop() turned true.
        self.stopped_early = False
        # Set by load_checkpoint(): whether the checkpoint's replay buffer came with it.
        self.replay_buffer_restored: bool | None = None

        # Training history: one entry per completed iteration in every list.
        self.history: dict[str, list[Any]] = {key: [] for key in _HISTORY_KEYS}

        # Create checkpoint directory
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_config(cls, az: AlphaZeroConfig, **kwargs: Any) -> Self:
        """A trainer with every field of ``az`` (see :func:`trainer_kwargs`).

        ``kwargs`` are the arguments the ``alphazero`` config section does not
        hold: ``map_file``, ``enabled_units``, ``fog_of_war``, ``seed``,
        ``checkpoint_dir``, ``device``.
        """
        return cls(**trainer_kwargs(az), **kwargs)

    def settings(self) -> dict[str, Any]:
        """Every constructor argument at the value this trainer runs with (a checkpoint's ``config``).

        ``start_iteration`` is left out: a checkpoint records its own
        ``iteration`` instead. ``grid_height`` / ``grid_width`` are the
        map's.
        """
        values = {name: getattr(self, name) for name in _RECORDED_ARGS}
        values["checkpoint_dir"] = str(self.checkpoint_dir)
        return values

    def _build_network(self) -> AlphaZeroNet:
        """Instantiate an ``AlphaZeroNet`` matching this trainer's architecture."""
        return AlphaZeroNet(
            grid_height=self.grid_height,
            grid_width=self.grid_width,
            num_res_blocks=self.num_res_blocks,
            channels=self.channels,
            fog_of_war=self.fog_of_war,
        ).to(self.device)

    def train(self, should_stop: Callable[[], bool] | None = None) -> dict:
        """
        Run the full AlphaZero training loop from ``start_iteration + 1`` to
        ``num_iterations``.

        Args:
            should_stop: Polled before every self-play and arena action and
                every training batch. When it returns true, the iteration in
                progress is abandoned and the trainer goes back to the last
                point it can resume from exactly:

                - during self-play, the start of the iteration (the
                  unfinished iteration's games are dropped);
                - after it, the end of that self-play: its games stay in the
                  replay buffer, the weights, optimizer and scheduler go
                  back to what they were before training on them, and the
                  resumed run trains on them without playing them again.

                ``alphazero_interrupted.pt`` is then saved and
                :attr:`stopped_early` is set. Without ``should_stop`` nothing
                stops the loop early (Ctrl-C raises ``KeyboardInterrupt``
                where it lands and nothing is saved for it).

        A run that reaches ``num_iterations`` saves ``alphazero_final.pt``.
        A run that raises saves no checkpoint of its own: the last periodic
        one (every ``checkpoint_interval`` iterations) is what it leaves.
        ``training_history.json`` is written in every case.

        Returns:
            Training history dict.
        """
        logger.info(
            "Starting AlphaZero training: iterations %d..%d, %d games/iter, %d simulations/move, grid=%dx%d",
            self.start_iteration + 1,
            self.num_iterations,
            self.games_per_iteration,
            self.num_simulations,
            self.grid_width,
            self.grid_height,
        )

        if self._best_network_state is None:
            self._best_network_state = copy.deepcopy(self.network.state_dict())
            self._best_optimizer_state = copy.deepcopy(self.optimizer.state_dict())
            self._best_scheduler_state = copy.deepcopy(self.scheduler.state_dict())

        self._should_stop = should_stop
        self.stopped_early = False
        last_completed = self.start_iteration
        try:
            for iteration in range(self.start_iteration + 1, self.num_iterations + 1):
                iter_start = time.time()
                logger.info("=== Iteration %d/%d ===", iteration, self.num_iterations)
                try:
                    self._run_iteration(iteration)
                except StopRequested:
                    self.stopped_early = True
                    logger.warning(
                        "Stop requested during iteration %d: saving a resumable checkpoint at iteration %d",
                        iteration,
                        last_completed,
                    )
                    break
                last_completed = iteration
                if iteration % self.checkpoint_interval == 0 and iteration != self.num_iterations:
                    self._save_checkpoint(iteration)
                logger.info("Iteration %d complete in %.1fs", iteration, time.time() - iter_start)
            self._save_checkpoint(last_completed, STATUS_INTERRUPTED if self.stopped_early else STATUS_COMPLETED)
        finally:
            self._should_stop = None
            self._save_history()

        return self.history

    def _check_stop(self) -> None:
        if self._should_stop is not None and self._should_stop():
            raise StopRequested

    def _run_iteration(self, iteration: int) -> None:
        """One iteration: self-play, training, the arena when it is due, and its history entry."""
        self._check_stop()

        # Phase 1: Self-play
        pending = self._pending_self_play
        if pending is not None and pending["iteration"] == iteration:
            stats = pending["stats"]
            logger.info(
                "Self-play: iteration %d's games were played before the run stopped; training on the %d examples "
                "they left in the buffer (buffer=%d)",
                iteration,
                pending["examples"],
                len(self.replay_buffer),
            )
        else:
            self.network.eval()
            examples, stats = self._self_play_phase()
            self.replay_buffer.push(examples)
            self._pending_self_play = {"iteration": iteration, "stats": stats, "examples": len(examples)}
            logger.info(
                "Self-play: %d games, P1 wins=%d, P2 wins=%d, cut at %d actions (draws)=%d, %d examples (buffer=%d)",
                self.games_per_iteration,
                stats["p1_wins"],
                stats["p2_wins"],
                self.max_game_steps,
                stats["draws"],
                len(examples),
                len(self.replay_buffer),
            )

        # A stop from here on goes back to this point: the games stay, the training on them is redone.
        before_training = self._training_state()
        eval_score: float | None = None
        accepted: bool | None = None
        try:
            # Phase 2: Training
            self.network.train()
            train_stats = self._training_phase()
            logger.info(
                "Training: policy_loss=%.4f, value_loss=%.4f, total=%.4f (%d batches)",
                train_stats["policy_loss"],
                train_stats["value_loss"],
                train_stats["total_loss"],
                train_stats.get("num_batches", 0),
            )

            # Phase 3: Evaluation (optional)
            if self.eval_games > 0 and iteration % self.eval_interval == 0:
                eval_score, accepted = self._gate()
        except StopRequested:
            self._restore_training_state(before_training)
            raise

        self.history["iteration"].append(iteration)
        self.history["policy_loss"].append(train_stats["policy_loss"])
        self.history["value_loss"].append(train_stats["value_loss"])
        self.history["total_loss"].append(train_stats["total_loss"])
        self.history["self_play_wins_p1"].append(stats["p1_wins"])
        self.history["self_play_wins_p2"].append(stats["p2_wins"])
        self.history["self_play_draws"].append(stats["draws"])
        self.history["eval_score"].append(eval_score)
        self.history["accepted"].append(accepted)
        self._pending_self_play = None

    def _training_state(self) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Copies of the network, optimizer and scheduler state."""
        return (
            copy.deepcopy(self.network.state_dict()),
            copy.deepcopy(self.optimizer.state_dict()),
            copy.deepcopy(self.scheduler.state_dict()),
        )

    def _restore_training_state(self, state: tuple[dict[str, Any], dict[str, Any], dict[str, Any]]) -> None:
        network, optimizer, scheduler = state
        self.network.load_state_dict(network)
        self.optimizer.load_state_dict(optimizer)
        self.scheduler.load_state_dict(scheduler)

    def _gate(self) -> tuple[float, bool]:
        """Play the arena against the best network and apply ``gate_mode``; returns ``(score, accepted)``."""
        assert self._best_network_state is not None and self._best_optimizer_state is not None
        assert self._best_scheduler_state is not None
        score = self._evaluation_phase(self._best_network_state)
        logger.info(
            "Evaluation: new network score = %.3f (W=%d D=%d L=%d)",
            score,
            self.last_eval_stats.get("wins", 0),
            self.last_eval_stats.get("draws", 0),
            self.last_eval_stats.get("losses", 0),
        )
        accepted = score >= self.eval_win_threshold
        if accepted:
            logger.info("Accepting new network (%.3f >= %.3f)", score, self.eval_win_threshold)
            self._best_network_state, self._best_optimizer_state, self._best_scheduler_state = self._training_state()
        elif self.gate_mode == "revert":
            logger.info(
                "Rejecting new network (%.3f < %.3f), reverting weights, optimizer, and scheduler",
                score,
                self.eval_win_threshold,
            )
            self.network.load_state_dict(self._best_network_state)
            self.optimizer.load_state_dict(self._best_optimizer_state)
            self.scheduler.load_state_dict(self._best_scheduler_state)
        else:
            logger.info(
                "New network not promoted (%.3f < %.3f): training continues from it, the best network stays as it was",
                score,
                self.eval_win_threshold,
            )
        return score, accepted

    def _self_play_phase(self) -> tuple[list[tuple], dict]:
        """Generate self-play training data."""
        all_examples = []
        stats = {"p1_wins": 0, "p2_wins": 0, "draws": 0}
        phase_start = time.monotonic()

        for game_idx in range(self.games_per_iteration):
            self._check_stop()
            game_seed = self._game_seed("self_play", game_idx)
            # Optionally randomize map for diversity
            if self.map_file is None:
                map_data = FileIO.generate_random_map(
                    self.grid_width,
                    self.grid_height,
                    num_players=2,
                    seed=None if game_seed is None else derive_seed(game_seed, "map"),
                )
            else:
                map_data = self.map_data

            mcts_seed = derive_seed(game_seed, "mcts") if game_seed is not None else None
            mcts = MCTS(network=self.network, seed=mcts_seed, **self.mcts_kwargs)

            examples, winner = self_play_game(
                mcts=mcts,
                map_data=map_data,
                max_steps=self.max_game_steps,
                temperature_threshold=self.temperature_threshold,
                enabled_units=self.enabled_units,
                seed=game_seed,
                fog_of_war=self.fog_of_war,
                truncation_value=self.truncation_value,
                should_stop=self._should_stop,
            )

            all_examples.extend(examples)

            if winner == 1:
                stats["p1_wins"] += 1
            elif winner == 2:
                stats["p2_wins"] += 1
            else:
                stats["draws"] += 1

            # At INFO: on a large map one game takes minutes, and the iteration's own line comes after the last.
            done = game_idx + 1
            elapsed = time.monotonic() - phase_start
            logger.info(
                "Self-play game %d/%d: %s after %d actions (%.0fs so far, about %.0fs left in this phase)",
                done,
                self.games_per_iteration,
                "cut" if winner is None else f"P{winner} won",
                len(examples),
                elapsed,
                elapsed / done * (self.games_per_iteration - done),
            )

        return all_examples, stats

    def _training_phase(self) -> dict[str, Any]:
        """Train the network using genuine shuffled epochs over the replay buffer."""
        if len(self.replay_buffer) < self.batch_size:
            logger.info("Buffer too small (%d < %d), skipping training", len(self.replay_buffer), self.batch_size)
            return {"policy_loss": 0.0, "value_loss": 0.0, "total_loss": 0.0, "num_batches": 0}

        total_policy_loss = 0.0
        total_value_loss = 0.0
        num_batches = 0
        # Keyed like _game_seed, so a resumed run shuffles as the stopped one would have.
        shuffle_rng = (
            None if self.seed is None else random.Random(derive_seed(self.seed, "replay", len(self.history["iteration"])))
        )

        phase_start = time.monotonic()
        for epoch in range(1, self.epochs_per_iteration + 1):
            epoch_batches = 0
            for batch in self.replay_buffer.iter_epoch_batches(self.batch_size, shuffle=True, drop_last=True, rng=shuffle_rng):
                self._check_stop()

                # Unpack batch
                grids = torch.as_tensor(np.asarray([ex[0] for ex in batch]), dtype=torch.float32, device=self.device)
                units_batch = torch.as_tensor(np.asarray([ex[1] for ex in batch]), dtype=torch.float32, device=self.device)
                global_features = torch.as_tensor(np.asarray([ex[2] for ex in batch]), dtype=torch.float32, device=self.device)
                masks = torch.as_tensor(np.asarray([ex[3] for ex in batch]), dtype=torch.float32, device=self.device)
                target_policies = torch.as_tensor(np.asarray([ex[4] for ex in batch]), dtype=torch.float32, device=self.device)
                target_values = torch.as_tensor(
                    np.asarray([ex[5] for ex in batch]), dtype=torch.float32, device=self.device
                ).unsqueeze(1)

                # Forward pass (with optional FOW visibility planes)
                if self.fog_of_war and len(batch[0]) >= 7 and batch[0][6] is not None:
                    vis_batch = torch.as_tensor(np.asarray([ex[6] for ex in batch]), dtype=torch.float32, device=self.device)
                    policy_logits, values = self.network(grids, units_batch, global_features, visibility=vis_batch)
                else:
                    policy_logits, values = self.network(grids, units_batch, global_features)

                # Policy loss: cross-entropy between MCTS policy and network output
                # Per-row safe mask guard before log_softmax
                mask_bool = masks > 0
                has_any = mask_bool.any(dim=-1, keepdim=True)
                effective_mask = torch.where(has_any, mask_bool, torch.ones_like(mask_bool))
                masked_logits = policy_logits.masked_fill(~effective_mask, -1e8)
                log_probs = F.log_softmax(masked_logits, dim=-1)
                policy_loss = -torch.sum(target_policies * log_probs, dim=-1).mean()

                # Value loss: MSE between predicted value and game outcome
                value_loss = F.mse_loss(values, target_values)

                # Combined loss
                loss = policy_loss + value_loss

                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=1.0)
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                num_batches += 1
                epoch_batches += 1

                if self.max_batches_per_epoch is not None and epoch_batches >= self.max_batches_per_epoch:
                    break

            elapsed = time.monotonic() - phase_start
            logger.info(
                "Training pass %d/%d: %d batches (%.0fs so far, about %.0fs left in this phase)",
                epoch,
                self.epochs_per_iteration,
                epoch_batches,
                elapsed,
                elapsed / epoch * (self.epochs_per_iteration - epoch),
            )

        avg_policy = total_policy_loss / max(num_batches, 1)
        avg_value = total_value_loss / max(num_batches, 1)

        # Step LR scheduler
        self.scheduler.step(avg_policy + avg_value)

        return {
            "policy_loss": avg_policy,
            "value_loss": avg_value,
            "total_loss": avg_policy + avg_value,
            "num_batches": num_batches,
        }

    def _evaluation_phase(self, best_state_dict: dict) -> float:
        """
        Evaluate the current network against the previous best.

        Plays ``eval_games`` games in seat-paired seeded matches (each pair
        shares a game seed and opening-exploration seed while swapping P1/P2),
        scoring draws as ``0.5``: ``(wins + 0.5 * draws) / total_games``.

        Returns:
            Score of the current network in [0.0, 1.0].

        Raises:
            StopRequested: ``should_stop`` turned true during the arena.
        """
        opponent_net = self._build_network()
        opponent_net.load_state_dict(best_state_dict)
        opponent_net.eval()

        was_training = self.network.training
        self.network.eval()

        wins = 0
        losses = 0
        draws = 0

        try:
            for game_idx in range(self.eval_games):
                self._check_stop()
                pair_idx = game_idx // 2
                current_is_p1 = game_idx % 2 == 0
                pair_seed = self._game_seed("eval", pair_idx)
                mcts_seed_cur = derive_seed(pair_seed, "mcts_cur") if pair_seed is not None else None
                mcts_seed_opp = derive_seed(pair_seed, "mcts_opp") if pair_seed is not None else None

                current_mcts = MCTS(network=self.network, seed=mcts_seed_cur, **self.mcts_kwargs)
                opponent_mcts = MCTS(network=opponent_net, seed=mcts_seed_opp, **self.mcts_kwargs)
                p1_mcts = current_mcts if current_is_p1 else opponent_mcts
                p2_mcts = opponent_mcts if current_is_p1 else current_mcts

                winner = self._play_eval_game(p1_mcts, p2_mcts, seed=pair_seed)

                if winner is None:
                    draws += 1
                elif (winner == 1 and current_is_p1) or (winner == 2 and not current_is_p1):
                    wins += 1
                else:
                    losses += 1
        finally:
            if was_training:
                self.network.train()

        total_games = wins + losses + draws
        score = 0.5 if total_games == 0 else (wins + 0.5 * draws) / total_games
        self.last_eval_stats = {"wins": wins, "losses": losses, "draws": draws, "score": score}
        return score

    def _game_seed(self, phase: str, game_idx: int) -> int | None:
        """Seed for one game of the current iteration (its combat RNG; its search and map derive theirs from it), or None.

        Keyed on the completed-iteration count (part of the checkpointed
        history), so a resumed run does not replay earlier games' seeds.
        """
        if self.seed is None:
            return None
        return derive_seed(self.seed, phase, len(self.history["iteration"]), game_idx)

    def _play_eval_game(self, p1_mcts: MCTS, p2_mcts: MCTS, seed: int | None = None) -> int | None:
        """Play a single evaluation game. Returns winner (1, 2, or None)."""
        game_state = new_game(
            GameSetup(
                map_data=self.map_data,
                num_players=2,
                enabled_units=self.enabled_units,
                fog_of_war=self.fog_of_war,
                seed=seed,
            ),
            validate=False,  # the map was checked when the trainer was built
        )
        p1_mcts.reset_tree()
        p2_mcts.reset_tree()

        for step in range(self.max_game_steps):
            if game_state.game_over:
                break
            self._check_stop()

            mcts = p1_mcts if game_state.current_player == 1 else p2_mcts
            # Mild opening temperature for the first few actions prevents fixed-map
            # deterministic arenas from replaying 2 identical games N/2 times.
            temp = self.eval_opening_temperature if step < self.eval_opening_steps else 0.0

            _flat_action, _, action_info = mcts.select_action_with_info(
                game_state,
                temperature=temp,
                add_noise=False,
            )

            executed = False
            if action_info is not None:
                try:
                    executed = _execute_action_on_state(
                        game_state,
                        action_info["key"],
                        action_info["action"],
                    )
                except Exception:
                    executed = False

            if not executed:
                game_state.end_turn()
                p1_mcts.reset_tree()
                p2_mcts.reset_tree()
            else:
                # Advance acting player's subtree; reset opponent's since board changed.
                other = p2_mcts if mcts is p1_mcts else p1_mcts
                if mcts.reuse_tree:
                    mcts.advance_root()
                other.reset_tree()

        return game_state.winner if game_state.game_over else None

    def _save_checkpoint(self, iteration: int, status: str = STATUS_IN_PROGRESS) -> Path:
        """Atomically save a checkpoint a run can resume from, with the replay buffer beside it.

        ``status`` names the file and is recorded in it: a periodic
        checkpoint (``in_progress``, ``alphazero_iter_NNNN.pt``), the end of
        the run (``completed``, ``alphazero_final.pt``) or a stop
        (``interrupted``, ``alphazero_interrupted.pt``).

        The directory holds one ``replay_buffer.npz``, the buffer as of the
        latest checkpoint. It is written first, so a checkpoint never names a
        buffer older than itself.
        """
        name = {
            STATUS_IN_PROGRESS: f"alphazero_iter_{iteration:04d}.pt",
            STATUS_COMPLETED: FINAL_CHECKPOINT,
            STATUS_INTERRUPTED: INTERRUPTED_CHECKPOINT,
        }[status]
        path = self.checkpoint_dir / name

        pending = self._pending_self_play
        if pending is not None and pending["iteration"] != iteration + 1:
            pending = None
        buffer_record = {"iteration": iteration, "pending_self_play": pending}
        self.replay_buffer.save(self.checkpoint_dir / REPLAY_BUFFER_FILE, extra=buffer_record)

        payload: dict[str, Any] = {
            "iteration": iteration,
            "status": status,
            "model_state_dict": self.network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "history": self.history,
            "config": self.settings(),
            "replay_buffer": {"file": REPLAY_BUFFER_FILE, "examples": len(self.replay_buffer), **buffer_record},
        }
        if self._best_network_state is not None:
            payload["best_model_state_dict"] = self._best_network_state
        if self._best_optimizer_state is not None:
            payload["best_optimizer_state_dict"] = self._best_optimizer_state
        if self._best_scheduler_state is not None:
            payload["best_scheduler_state_dict"] = self._best_scheduler_state

        with atomic_path(path) as partial:
            torch.save(payload, partial)
        if status == STATUS_COMPLETED:
            # The stop this run resumed from is behind it.
            (self.checkpoint_dir / INTERRUPTED_CHECKPOINT).unlink(missing_ok=True)

        logger.info("Saved checkpoint: %s (%s, replay buffer: %d examples)", path, status, len(self.replay_buffer))
        return path

    def _save_history(self) -> None:
        """Atomically save training history to JSON."""
        path = self.checkpoint_dir / HISTORY_FILE
        write_json_atomic(path, self.history)
        logger.info("Saved training history: %s", path)

    @classmethod
    def load_checkpoint(cls, path: str | Path, device: str = "cpu", **kwargs: Any) -> Self:
        """
        Load a trainer from a checkpoint, to continue the run that saved it.

        Every setting comes from the checkpoint's ``config`` unless ``kwargs``
        names it. The replay buffer is read from ``replay_buffer.npz`` beside
        the checkpoint; without that file the run resumes with an empty
        buffer and a warning.

        Args:
            path: Path to the .pt checkpoint file.
            device: Torch device.
            **kwargs: Constructor arguments that replace the checkpoint's
                (a None replaces too). ``checkpoint_dir`` defaults to the
                checkpoint's own directory, not the recorded one: the run's
                directory may have been moved. An ``lr`` or ``weight_decay``
                given here is also set on the restored optimizer.

        Returns:
            AlphaZeroTrainer instance with loaded weights and resume state.

        Raises:
            ValueError: ``kwargs`` asks for another network than the
                checkpoint holds (``num_res_blocks``, ``channels``,
                ``fog_of_war``, or a map of another size).
        """
        path = Path(path)
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        recorded = infer_alphazero_arch(checkpoint)

        changed = [
            f"{name} (checkpoint: {recorded[name]!r}, asked for: {kwargs[name]!r})"
            for name in ("num_res_blocks", "channels", "fog_of_war")
            if name in kwargs and name in recorded and kwargs[name] != recorded[name]
        ]
        if changed:
            raise ValueError(f"A resumed run keeps the checkpoint's network; cannot change {', '.join(changed)}")
        not_recorded = [name for name in _RECORDED_ARGS if name not in recorded and name not in kwargs]
        # A run from before this setting gave a cut game 0; the default has since become "material".
        recorded.setdefault("truncation_value", "zero")

        config = {**recorded, **kwargs}
        config["device"] = device
        config["checkpoint_dir"] = kwargs.get("checkpoint_dir") or str(path.parent)
        config.setdefault("start_iteration", int(checkpoint.get("iteration", 0)))

        trainer = cls(**config)
        saved_grid = (recorded.get("grid_height", trainer.grid_height), recorded.get("grid_width", trainer.grid_width))
        if (trainer.grid_height, trainer.grid_width) != saved_grid:
            raise ValueError(
                f"A resumed run keeps the checkpoint's network: it was trained on a {saved_grid[1]}x{saved_grid[0]} grid, "
                f"and map {trainer.map_file!r} is {trainer.grid_width}x{trainer.grid_height}"
            )
        trainer.network.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            trainer.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if "history" in checkpoint:
            trainer.history = checkpoint["history"]
            completed = len(trainer.history.get("iteration", []))
            for key in _HISTORY_KEYS:  # a checkpoint from before a key existed
                trainer.history.setdefault(key, [None] * completed)
        if "best_model_state_dict" in checkpoint:
            trainer._best_network_state = checkpoint["best_model_state_dict"]
        if "best_optimizer_state_dict" in checkpoint:
            trainer._best_optimizer_state = checkpoint["best_optimizer_state_dict"]
        if "best_scheduler_state_dict" in checkpoint:
            trainer._best_scheduler_state = checkpoint["best_scheduler_state_dict"]
        # The optimizer's own state holds the rate it ran at; an asked-for one replaces it.
        for name in ("lr", "weight_decay"):
            if name in kwargs:
                groups = list(trainer.optimizer.param_groups)
                if trainer._best_optimizer_state is not None:
                    groups += trainer._best_optimizer_state["param_groups"]
                for group in groups:
                    group[name] = kwargs[name]

        trainer._restore_replay_buffer(path, checkpoint)

        if not_recorded:
            logger.warning(
                "Checkpoint %s does not record %s (it was saved before they were); using %s",
                path,
                ", ".join(not_recorded),
                ", ".join(f"{name}={getattr(trainer, name)!r}" for name in not_recorded),
            )
        logger.info(
            "Loaded checkpoint from iteration %d: %s (replay buffer: %d examples)",
            trainer.start_iteration,
            path,
            len(trainer.replay_buffer),
        )
        return trainer

    def _restore_replay_buffer(self, checkpoint_path: Path, checkpoint: Mapping[str, Any]) -> None:
        """Read the replay buffer saved beside ``checkpoint_path``, and the self-play it had finished ahead."""
        record = checkpoint.get("replay_buffer") or {}
        buffer_path = checkpoint_path.parent / str(record.get("file", REPLAY_BUFFER_FILE))
        if not buffer_path.is_file():
            self.replay_buffer_restored = False
            logger.warning(
                "No replay buffer beside %s (%s): resuming with an empty buffer, so the first iterations train only "
                "on new games",
                checkpoint_path,
                buffer_path.name,
            )
            return
        saved = self.replay_buffer.load(buffer_path)
        self.replay_buffer_restored = True
        iteration = int(checkpoint.get("iteration", 0))
        same_save = saved.get("iteration") == iteration and saved.get("pending_self_play") == record.get("pending_self_play")
        if not same_save:
            logger.warning(
                "%s was saved with a later checkpoint (iteration %s) than %s (iteration %d): resuming with its %d "
                "examples, some of them from games after this checkpoint",
                buffer_path.name,
                saved.get("iteration"),
                checkpoint_path.name,
                iteration,
                len(self.replay_buffer),
            )
            return
        pending = saved.get("pending_self_play")
        if pending is not None and pending.get("iteration") == self.start_iteration + 1:
            self._pending_self_play = dict(pending)


# The keys of AlphaZeroTrainer.history.
_HISTORY_KEYS: tuple[str, ...] = (
    "iteration",
    "policy_loss",
    "value_loss",
    "total_loss",
    "self_play_wins_p1",
    "self_play_wins_p2",
    # Games cut at max_game_steps: the engine has no draw of its own without a turn limit.
    "self_play_draws",
    # The arena's score and whether the network was promoted; None for an iteration without an arena.
    "eval_score",
    "accepted",
)
# What a checkpoint's config records: every constructor argument except start_iteration (its "iteration").
_RECORDED_ARGS: tuple[str, ...] = tuple(
    name for name in inspect.signature(AlphaZeroTrainer.__init__).parameters if name not in ("self", "start_iteration")
)
