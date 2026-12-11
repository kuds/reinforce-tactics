"""
AlphaZero training pipeline for Reinforce Tactics.

Implements the full AlphaZero training loop:
1. Self-play: generate training data by having the network play against itself
   using MCTS to select moves.
2. Training: optimize the network on self-play data using shuffled full-buffer
   epochs with combined policy + value loss.
3. Evaluation: periodically pit the new network against the previous best
   using seat-paired seeded games (with draws scored as 0.5) to decide
   whether to accept the update, reverting optimizer/scheduler state alongside
   network weights on rejection.

The replay buffer stores (observation, mcts_policy, game_outcome) tuples in an
O(1) ring buffer.
"""

import copy
import json
import logging
import os
import random
import signal
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from reinforcetactics.cloud.storage import PARTIAL_SUFFIX
from reinforcetactics.core.game_state import GameState, derive_seed
from reinforcetactics.rl.alphazero_net import (
    LEGACY_NUM_ACTION_PLANES,
    RICH_NUM_ACTION_PLANES,
    AlphaZeroNet,
)
from reinforcetactics.rl.mcts import (
    MCTS,
    _execute_action_on_state,
    _obs_with_visibility_from_game_state,
)
from reinforcetactics.utils.file_io import FileIO

logger = logging.getLogger(__name__)


def infer_alphazero_arch(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Infer AlphaZeroNet architecture kwargs from a checkpoint dict.

    Reads explicit keys from ``checkpoint["config"]`` when present and falls
    back to inspecting ``checkpoint["model_state_dict"]`` tensor shapes so
    legacy checkpoints (pre-conv FC head, 10 action planes, or missing
    ``num_res_blocks`` / ``channels``) still load cleanly.
    """
    config = dict(checkpoint.get("config") or {})
    state = checkpoint.get("model_state_dict") or {}

    if "policy_head_type" not in config:
        config["policy_head_type"] = "fc" if "policy_fc.weight" in state else "conv"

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

    grid_h = config.get("grid_height")
    grid_w = config.get("grid_width")
    if "num_action_types" not in config:
        if config["policy_head_type"] == "conv" and "policy_head.3.weight" in state:
            config["num_action_types"] = int(state["policy_head.3.weight"].shape[0])
        elif "policy_fc.weight" in state and grid_h and grid_w:
            config["num_action_types"] = int(state["policy_fc.weight"].shape[0]) // (int(grid_h) * int(grid_w))
        else:
            config["num_action_types"] = LEGACY_NUM_ACTION_PLANES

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

    def sample(self, batch_size: int) -> list[tuple]:
        """Sample a random batch of examples in O(batch_size) time without copying."""
        n = len(self._data)
        k = min(batch_size, n)
        if k <= 0:
            return []
        indices = random.sample(range(n), k)
        return [self._data[i] for i in indices]

    def iter_epoch_batches(
        self,
        batch_size: int,
        *,
        shuffle: bool = True,
        drop_last: bool = True,
    ) -> Iterator[list[tuple]]:
        """Yield shuffled mini-batches covering the entire replay buffer."""
        n = len(self._data)
        if n == 0 or batch_size <= 0:
            return
        indices = list(range(n))
        if shuffle:
            random.shuffle(indices)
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


def self_play_game(
    mcts: MCTS,
    map_data: list,
    max_steps: int = 400,
    temperature_threshold: int = 30,
    enabled_units: list | None = None,
    seed: int | None = None,
    fog_of_war: bool | None = None,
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

    Returns:
        (examples, winner) where examples is a list of
        (grid, units, global_features, action_mask, mcts_policy, value_target[, visibility])
        tuples, and winner is the game winner (1, 2, or None for draw).
    """
    use_fow = bool(getattr(mcts, "fog_of_war", False)) if fog_of_war is None else bool(fog_of_war)
    game_state = GameState(
        map_data,
        num_players=2,
        enabled_units=enabled_units,
        fog_of_war=use_fow,
        seed=seed,
    )
    mcts.reset_tree()
    examples: list[tuple] = []
    step = 0

    while not game_state.game_over and step < max_steps:
        temperature = 1.0 if step < temperature_threshold else 0.0

        # Get observation for the current state (matching MCTS plane count)
        grid, units, global_features, action_mask, visibility = _obs_with_visibility_from_game_state(
            game_state,
            mcts.grid_width,
            mcts.grid_height,
            num_action_types=mcts.num_action_types,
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

    # Assign value targets based on game outcome
    training_examples: list[tuple] = []
    for item in examples:
        if use_fow:
            grid, units, gf, mask, policy, player, vis_arr = item
        else:
            grid, units, gf, mask, policy, player = item
            vis_arr = None

        if winner is None:
            value_target = 0.0  # Draw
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
        num_action_types: int = RICH_NUM_ACTION_PLANES,
        policy_head_type: str = "conv",
        fog_of_war: bool = False,
        eval_batch_size: int = 8,
        reuse_tree: bool = True,
        max_batches_per_epoch: int | None = None,
        eval_opening_steps: int = 4,
        eval_opening_temperature: float = 0.25,
        start_iteration: int = 0,
    ):
        self.map_file = map_file
        # Base seed for every game's combat RNG (review core-10): each
        # self-play and evaluation game gets ``derive_seed(seed, ...)``.
        # None leaves each game to draw its own seed from entropy.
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
        self.eval_games = eval_games
        self.eval_win_threshold = eval_win_threshold
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = device
        self.enabled_units = list(enabled_units) if enabled_units is not None else None
        self.num_action_types = int(num_action_types)
        self.policy_head_type = policy_head_type
        self.fog_of_war = bool(fog_of_war)
        self.eval_batch_size = max(1, int(eval_batch_size))
        self.reuse_tree = bool(reuse_tree)
        self.max_batches_per_epoch = max_batches_per_epoch
        self.eval_opening_steps = max(0, int(eval_opening_steps))
        self.eval_opening_temperature = float(eval_opening_temperature)
        self.start_iteration = max(0, int(start_iteration))

        # Load map data
        if map_file:
            self.map_data = FileIO.load_map(map_file)
        else:
            self.map_data = FileIO.generate_random_map(grid_width, grid_height, num_players=2)

        # Infer grid dimensions from map
        temp_gs = GameState(
            self.map_data,
            num_players=2,
            enabled_units=self.enabled_units,
            fog_of_war=self.fog_of_war,
        )
        self.grid_height = temp_gs.grid.height
        self.grid_width = temp_gs.grid.width

        # Store architecture params for checkpoint saving
        self.num_res_blocks = num_res_blocks
        self.channels = channels

        # Create network
        self.network = AlphaZeroNet(
            grid_height=self.grid_height,
            grid_width=self.grid_width,
            num_action_types=self.num_action_types,
            num_res_blocks=num_res_blocks,
            channels=channels,
            policy_head_type=policy_head_type,
            fog_of_war=self.fog_of_war,
        ).to(device)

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
            num_action_types=self.num_action_types,
            eval_batch_size=self.eval_batch_size,
            reuse_tree=self.reuse_tree,
        )

        # Best-accepted state snapshots (restored on candidate rejection and resume)
        self._best_network_state: dict[str, Any] | None = None
        self._best_optimizer_state: dict[str, Any] | None = None
        self._best_scheduler_state: dict[str, Any] | None = None
        self.last_eval_stats: dict[str, Any] = {}

        # Training history
        self.history: dict[str, list[Any]] = {
            "iteration": [],
            "policy_loss": [],
            "value_loss": [],
            "total_loss": [],
            "self_play_wins_p1": [],
            "self_play_wins_p2": [],
            "self_play_draws": [],
        }

        # Create checkpoint directory
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _build_network(self) -> AlphaZeroNet:
        """Instantiate an ``AlphaZeroNet`` matching this trainer's architecture."""
        return AlphaZeroNet(
            grid_height=self.grid_height,
            grid_width=self.grid_width,
            num_action_types=self.num_action_types,
            num_res_blocks=self.num_res_blocks,
            channels=self.channels,
            policy_head_type=self.policy_head_type,
            fog_of_war=self.fog_of_war,
        ).to(self.device)

    def train(self) -> dict:
        """
        Run the full AlphaZero training loop from ``start_iteration + 1`` to
        ``num_iterations``.

        Returns:
            Training history dict.
        """
        logger.info(
            "Starting AlphaZero training: iterations %d..%d, %d games/iter, %d simulations/move, grid=%dx%d, planes=%d",
            self.start_iteration + 1,
            self.num_iterations,
            self.games_per_iteration,
            self.num_simulations,
            self.grid_width,
            self.grid_height,
            self.num_action_types,
        )

        best_network_state = (
            copy.deepcopy(self._best_network_state)
            if self._best_network_state is not None
            else copy.deepcopy(self.network.state_dict())
        )
        best_optimizer_state = (
            copy.deepcopy(self._best_optimizer_state)
            if self._best_optimizer_state is not None
            else copy.deepcopy(self.optimizer.state_dict())
        )
        best_scheduler_state = (
            copy.deepcopy(self._best_scheduler_state)
            if self._best_scheduler_state is not None
            else copy.deepcopy(self.scheduler.state_dict())
        )

        stop_requested = False

        def _request_stop(signum, _frame):
            nonlocal stop_requested
            stop_requested = True
            logger.info("Received signal %d; finishing current iteration and saving checkpoint", signum)

        prev_sigterm = None
        prev_sigint = None
        installed_signals = False
        try:
            prev_sigterm = signal.signal(signal.SIGTERM, _request_stop)
            prev_sigint = signal.signal(signal.SIGINT, _request_stop)
            installed_signals = True
        except (ValueError, OSError):
            pass

        last_completed = self.start_iteration
        try:
            for iteration in range(self.start_iteration + 1, self.num_iterations + 1):
                if stop_requested:
                    break
                iter_start = time.time()
                logger.info("=== Iteration %d/%d ===", iteration, self.num_iterations)

                # Phase 1: Self-play
                self.network.eval()
                examples, stats = self._self_play_phase()
                self.replay_buffer.push(examples)

                logger.info(
                    "Self-play: %d games, P1 wins=%d, P2 wins=%d, draws=%d, %d examples (buffer=%d)",
                    self.games_per_iteration,
                    stats["p1_wins"],
                    stats["p2_wins"],
                    stats["draws"],
                    len(examples),
                    len(self.replay_buffer),
                )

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
                if self.eval_games > 0 and iteration % 5 == 0:
                    score = self._evaluation_phase(best_network_state)
                    logger.info(
                        "Evaluation: new network score = %.3f (W=%d D=%d L=%d)",
                        score,
                        self.last_eval_stats.get("wins", 0),
                        self.last_eval_stats.get("draws", 0),
                        self.last_eval_stats.get("losses", 0),
                    )
                    if score >= self.eval_win_threshold:
                        logger.info("Accepting new network (%.3f >= %.3f)", score, self.eval_win_threshold)
                        best_network_state = copy.deepcopy(self.network.state_dict())
                        best_optimizer_state = copy.deepcopy(self.optimizer.state_dict())
                        best_scheduler_state = copy.deepcopy(self.scheduler.state_dict())
                    else:
                        logger.info(
                            "Rejecting new network (%.3f < %.3f), reverting weights, optimizer, and scheduler",
                            score,
                            self.eval_win_threshold,
                        )
                        self.network.load_state_dict(best_network_state)
                        self.optimizer.load_state_dict(best_optimizer_state)
                        self.scheduler.load_state_dict(best_scheduler_state)

                self._best_network_state = best_network_state
                self._best_optimizer_state = best_optimizer_state
                self._best_scheduler_state = best_scheduler_state

                # Record history
                self.history["iteration"].append(iteration)
                self.history["policy_loss"].append(train_stats["policy_loss"])
                self.history["value_loss"].append(train_stats["value_loss"])
                self.history["total_loss"].append(train_stats["total_loss"])
                self.history["self_play_wins_p1"].append(stats["p1_wins"])
                self.history["self_play_wins_p2"].append(stats["p2_wins"])
                self.history["self_play_draws"].append(stats["draws"])
                last_completed = iteration

                # Checkpoint
                if iteration % 10 == 0 or iteration == self.num_iterations:
                    self._save_checkpoint(iteration)

                elapsed = time.time() - iter_start
                logger.info("Iteration %d complete in %.1fs", iteration, elapsed)
        finally:
            if installed_signals:
                signal.signal(signal.SIGTERM, prev_sigterm)
                signal.signal(signal.SIGINT, prev_sigint)
            self._best_network_state = best_network_state
            self._best_optimizer_state = best_optimizer_state
            self._best_scheduler_state = best_scheduler_state
            self._save_checkpoint(last_completed, is_final=True)
            self._save_history()

        return self.history

    def _self_play_phase(self) -> tuple[list[tuple], dict]:
        """Generate self-play training data."""
        all_examples = []
        stats = {"p1_wins": 0, "p2_wins": 0, "draws": 0}

        for game_idx in range(self.games_per_iteration):
            # Optionally randomize map for diversity
            if self.map_file is None:
                map_data = FileIO.generate_random_map(
                    self.grid_width,
                    self.grid_height,
                    num_players=2,
                )
            else:
                map_data = self.map_data

            game_seed = self._game_seed("self_play", game_idx)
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
            )

            all_examples.extend(examples)

            if winner == 1:
                stats["p1_wins"] += 1
            elif winner == 2:
                stats["p2_wins"] += 1
            else:
                stats["draws"] += 1

            if (game_idx + 1) % 5 == 0:
                logger.debug("Self-play game %d/%d complete", game_idx + 1, self.games_per_iteration)

        return all_examples, stats

    def _training_phase(self) -> dict[str, Any]:
        """Train the network using genuine shuffled epochs over the replay buffer."""
        if len(self.replay_buffer) < self.batch_size:
            logger.info("Buffer too small (%d < %d), skipping training", len(self.replay_buffer), self.batch_size)
            return {"policy_loss": 0.0, "value_loss": 0.0, "total_loss": 0.0, "num_batches": 0}

        total_policy_loss = 0.0
        total_value_loss = 0.0
        num_batches = 0

        for _epoch in range(self.epochs_per_iteration):
            epoch_batches = 0
            for batch in self.replay_buffer.iter_epoch_batches(self.batch_size, shuffle=True, drop_last=True):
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
        """Combat-RNG seed for one game of the current iteration, or None.

        Keyed on the completed-iteration count (part of the checkpointed
        history), so a resumed run does not replay earlier games' seeds.
        """
        if self.seed is None:
            return None
        return derive_seed(self.seed, phase, len(self.history["iteration"]), game_idx)

    def _play_eval_game(self, p1_mcts: MCTS, p2_mcts: MCTS, seed: int | None = None) -> int | None:
        """Play a single evaluation game. Returns winner (1, 2, or None)."""
        game_state = GameState(
            self.map_data,
            num_players=2,
            enabled_units=self.enabled_units,
            fog_of_war=self.fog_of_war,
            seed=seed,
        )
        p1_mcts.reset_tree()
        p2_mcts.reset_tree()

        for step in range(self.max_game_steps):
            if game_state.game_over:
                break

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

    def _save_checkpoint(self, iteration: int, is_final: bool = False) -> None:
        """Atomically save a training checkpoint with full resume metadata."""
        suffix = "final" if is_final else f"iter_{iteration:04d}"
        path = self.checkpoint_dir / f"alphazero_{suffix}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + PARTIAL_SUFFIX)

        payload: dict[str, Any] = {
            "iteration": iteration,
            "model_state_dict": self.network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "history": self.history,
            "config": {
                "map_file": self.map_file,
                "grid_height": self.grid_height,
                "grid_width": self.grid_width,
                "num_simulations": self.num_simulations,
                "c_puct": self.c_puct,
                "dirichlet_alpha": self.dirichlet_alpha,
                "dirichlet_epsilon": self.dirichlet_epsilon,
                "num_res_blocks": self.num_res_blocks,
                "channels": self.channels,
                "num_action_types": self.num_action_types,
                "policy_head_type": self.policy_head_type,
                "fog_of_war": self.fog_of_war,
                "replay_buffer_size": self.replay_buffer_size,
                "batch_size": self.batch_size,
                "lr": self.lr,
                "weight_decay": self.weight_decay,
                "max_game_steps": self.max_game_steps,
                "temperature_threshold": self.temperature_threshold,
                "eval_games": self.eval_games,
                "eval_win_threshold": self.eval_win_threshold,
                "eval_batch_size": self.eval_batch_size,
                "reuse_tree": self.reuse_tree,
                "enabled_units": self.enabled_units,
                "seed": self.seed,
            },
        }
        if self._best_network_state is not None:
            payload["best_model_state_dict"] = self._best_network_state
        if self._best_optimizer_state is not None:
            payload["best_optimizer_state_dict"] = self._best_optimizer_state
        if self._best_scheduler_state is not None:
            payload["best_scheduler_state_dict"] = self._best_scheduler_state

        try:
            torch.save(payload, partial)
            os.replace(partial, path)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise

        logger.info("Saved checkpoint: %s", path)

    def _save_history(self) -> None:
        """Atomically save training history to JSON."""
        path = self.checkpoint_dir / "training_history.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + PARTIAL_SUFFIX)
        try:
            with open(partial, "w", encoding="utf-8") as f:
                json.dump(self.history, f, indent=2)
            os.replace(partial, path)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        logger.info("Saved training history: %s", path)

    @classmethod
    def load_checkpoint(cls, path: str, device: str = "cpu", **kwargs) -> Self:
        """
        Load a trainer from a checkpoint, preserving saved architecture, map,
        units, learning rate, and iteration counter.

        Args:
            path: Path to the .pt checkpoint file.
            device: Torch device.
            **kwargs: Additional kwargs to override trainer config.

        Returns:
            AlphaZeroTrainer instance with loaded weights and resume state.
        """
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        config = infer_alphazero_arch(checkpoint)
        config.update({k: v for k, v in kwargs.items() if v is not None or k not in config})
        config["device"] = device
        config.setdefault("start_iteration", int(checkpoint.get("iteration", 0)))

        trainer = cls(**config)
        trainer.network.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            trainer.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if "history" in checkpoint:
            trainer.history = checkpoint["history"]
        if "best_model_state_dict" in checkpoint:
            trainer._best_network_state = checkpoint["best_model_state_dict"]
        if "best_optimizer_state_dict" in checkpoint:
            trainer._best_optimizer_state = checkpoint["best_optimizer_state_dict"]
        if "best_scheduler_state_dict" in checkpoint:
            trainer._best_scheduler_state = checkpoint["best_scheduler_state_dict"]

        logger.info("Loaded checkpoint from iteration %d: %s", trainer.start_iteration, path)
        return trainer
