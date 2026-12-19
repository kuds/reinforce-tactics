"""
AlphaZero bot that uses a trained network + MCTS for game play.

Integrates with the existing bot interface so it can be used in
tournaments, human-vs-AI games, bot ladders, and evaluation.
"""

import logging
import traceback
from pathlib import Path
from typing import Any

import torch

from reinforcetactics.game.bot_base import BaseBot
from reinforcetactics.rl.alphazero_net import AlphaZeroNet
from reinforcetactics.rl.alphazero_trainer import infer_alphazero_arch
from reinforcetactics.rl.mcts import MCTS, _execute_action_on_state

logger = logging.getLogger(__name__)


class AlphaZeroBot(BaseBot):
    """
    Bot that uses a trained AlphaZero network with MCTS for decision-making.

    Compatible with the existing bot interface (take_turn method).
    """

    def __init__(
        self,
        game_state,
        player: int = 2,
        model_path: str | None = None,
        num_simulations: int = 100,
        c_puct: float = 1.5,
        temperature: float = 0.0,
        device: str = "cpu",
        *,
        eval_batch_size: int = 8,
        reuse_tree: bool = True,
        max_actions_per_turn: int = 50,
        strict: bool = False,
        seed: int | None = None,
        preloaded_network: AlphaZeroNet | None = None,
        preloaded_ckpt: dict[str, Any] | None = None,
    ):
        """
        Args:
            game_state: GameState instance.
            player: Player number for this bot.
            model_path: Path to a .pt checkpoint file.
            num_simulations: MCTS simulations per move.
            c_puct: Exploration constant.
            temperature: Action selection temperature (0 = greedy).
            device: Torch device.
            eval_batch_size: Batched leaf evaluation width for MCTS.
            reuse_tree: Reuse the MCTS subtree across consecutive actions in a turn.
            max_actions_per_turn: Safety cap on actions executed in one turn.
            strict: False (default, for a game someone is playing): an
                exception while carrying out the chosen action is logged and
                counted in ``turn_errors`` and the turn is ended. True (for a
                measurement): it is raised out of ``take_turn``. A failure
                of the search or the network is raised either way.
            seed: Optional seed for MCTS search RNG.
            preloaded_network: Optional preloaded ``AlphaZeroNet`` (shared across
                games in eval workers while keeping per-game MCTS state isolated).
            preloaded_ckpt: Optional already-loaded checkpoint dict to avoid a
                second ``torch.load``.
        """
        self.game_state = game_state
        self.bot_player = player
        self.model_path = model_path
        self.temperature = temperature
        self.device = device
        self.num_simulations = num_simulations
        self._max_actions_per_turn = max(1, int(max_actions_per_turn))
        self.strict = bool(strict)
        # Turns given up on an exception, and the last such exception. A
        # caller that records results must check these after a game: the
        # bot has ended its turn, so the game itself looks clean.
        self.turn_errors: int = 0
        self.last_turn_error: str | None = None
        self.invalid_actions: int = 0

        grid_width = game_state.grid.width
        grid_height = game_state.grid.height
        live_fow = bool(getattr(game_state, "fog_of_war", False))

        if preloaded_network is not None:
            self._validate_network_compatibility(preloaded_network, grid_width, grid_height, live_fow)
            self.network = preloaded_network
            self.network.eval()
            self.mcts = MCTS(
                network=self.network,
                grid_width=grid_width,
                grid_height=grid_height,
                num_simulations=num_simulations,
                c_puct=c_puct,
                device=device,
                eval_batch_size=eval_batch_size,
                reuse_tree=reuse_tree,
                seed=seed,
            )
        elif preloaded_ckpt is not None or model_path:
            self.network, self.mcts = self._load_model(
                model_path,
                grid_width,
                grid_height,
                num_simulations,
                c_puct,
                device,
                live_fow=live_fow,
                eval_batch_size=eval_batch_size,
                reuse_tree=reuse_tree,
                seed=seed,
                ckpt=preloaded_ckpt,
            )
        else:
            self.network = AlphaZeroNet(
                grid_height=grid_height,
                grid_width=grid_width,
                fog_of_war=live_fow,
            ).to(device)
            self.network.eval()
            self.mcts = MCTS(
                network=self.network,
                grid_width=grid_width,
                grid_height=grid_height,
                num_simulations=num_simulations,
                c_puct=c_puct,
                device=device,
                eval_batch_size=eval_batch_size,
                reuse_tree=reuse_tree,
                seed=seed,
            )

    @staticmethod
    def _validate_network_compatibility(
        network: AlphaZeroNet,
        grid_width: int,
        grid_height: int,
        live_fow: bool,
    ) -> None:
        """Fail loudly if the network's board dimensions or FOW mode don't match."""
        if (network.grid_width, network.grid_height) != (grid_width, grid_height):
            raise ValueError(
                f"AlphaZero checkpoint was trained on a {network.grid_width}x{network.grid_height} grid; "
                f"this game is {grid_width}x{grid_height}. Pick a checkpoint matching the map."
            )
        if bool(getattr(network, "fog_of_war", False)) != live_fow:
            raise ValueError(
                f"AlphaZero checkpoint fog-of-war mismatch: checkpoint has fog_of_war={network.fog_of_war} "
                f"but the live game has fog_of_war={live_fow}."
            )

    @classmethod
    def load_network_from_checkpoint(
        cls,
        path_or_ckpt: str | Path | dict[str, Any],
        *,
        device: str = "cpu",
    ) -> tuple[AlphaZeroNet, dict[str, Any]]:
        """Construct and load an ``AlphaZeroNet`` from a checkpoint path or dict.

        Shared by :class:`AlphaZeroBot` and worker-cached evaluators (e.g.
        ``bot_ladder.py``) so architecture recovery lives in one place.

        Raises:
            ValueError: not an AlphaZero checkpoint, or one saved with the
                removed 10-plane / ``fc`` policy layout.
        """
        if isinstance(path_or_ckpt, dict):
            checkpoint = path_or_ckpt
        else:
            path = Path(path_or_ckpt)
            if not path.exists():
                raise FileNotFoundError(f"Model file not found: {path}")
            checkpoint = torch.load(str(path), map_location=device, weights_only=True)

        if "model_state_dict" not in checkpoint:
            raise ValueError(
                "Checkpoint does not contain 'model_state_dict'; this does not look like an AlphaZero checkpoint."
            )

        arch = infer_alphazero_arch(checkpoint)
        net_height = int(arch.get("grid_height", 20))
        net_width = int(arch.get("grid_width", 20))
        num_res_blocks = int(arch.get("num_res_blocks", 6))
        channels = int(arch.get("channels", 128))
        fog_of_war = bool(arch.get("fog_of_war", False))

        network = AlphaZeroNet(
            grid_height=net_height,
            grid_width=net_width,
            num_res_blocks=num_res_blocks,
            channels=channels,
            fog_of_war=fog_of_war,
        ).to(device)
        network.load_state_dict(checkpoint["model_state_dict"])
        network.eval()
        return network, checkpoint

    def _load_model(
        self,
        model_path: str | None,
        grid_width: int,
        grid_height: int,
        num_simulations: int,
        c_puct: float,
        device: str,
        *,
        live_fow: bool = False,
        eval_batch_size: int = 8,
        reuse_tree: bool = True,
        seed: int | None = None,
        ckpt: dict[str, Any] | None = None,
    ):
        """Load a trained AlphaZero model from checkpoint path or preloaded dict."""
        source: str | Path | dict[str, Any]
        if ckpt is not None:
            source = ckpt
        elif model_path is not None:
            source = Path(model_path)
        else:
            raise ValueError("Either model_path or preloaded_ckpt must be provided")

        network, checkpoint = self.load_network_from_checkpoint(source, device=device)
        self._validate_network_compatibility(network, grid_width, grid_height, live_fow)

        mcts = MCTS(
            network=network,
            grid_width=grid_width,
            grid_height=grid_height,
            num_simulations=num_simulations,
            c_puct=c_puct,
            device=device,
            eval_batch_size=eval_batch_size,
            reuse_tree=reuse_tree,
            seed=seed,
        )

        logger.info(
            "Loaded AlphaZero model from %s (iteration=%d, blocks=%d, channels=%d)",
            model_path or "<preloaded>",
            checkpoint.get("iteration", 0),
            network.num_res_blocks,
            network.channels,
        )
        return network, mcts

    def take_turn(self) -> None:
        """Execute the bot's turn using MCTS-guided decisions."""
        if self.game_state.game_over or self.game_state.current_player != self.bot_player:
            return

        # Opponent acted since our last turn, so start from a fresh root.
        self.mcts.reset_tree()
        actions_taken = 0

        while actions_taken < self._max_actions_per_turn:
            if self.game_state.game_over:
                break
            if self.game_state.current_player != self.bot_player:
                break

            _flat_action, _, action_info = self.mcts.select_action_with_info(
                self.game_state,
                temperature=self.temperature,
                add_noise=False,
            )

            if action_info is None:
                self.invalid_actions += 1
                self.game_state.end_turn()
                break

            if action_info["key"] == "end_turn":
                self.game_state.end_turn()
                break

            try:
                accepted = _execute_action_on_state(
                    self.game_state,
                    action_info["key"],
                    action_info["action"],
                )
            except Exception as e:
                self.turn_errors += 1
                self.last_turn_error = "".join(traceback.format_exception_only(type(e), e)).strip()
                if self.strict:
                    raise
                logger.exception("AlphaZero action failed: %s, ending turn", e)
                self.game_state.end_turn()
                break

            if not accepted:
                logger.debug("AlphaZero action rejected by engine: %s, ending turn", action_info["key"])
                self.invalid_actions += 1
                self.game_state.end_turn()
                break

            if self.mcts.reuse_tree:
                self.mcts.advance_root()

            actions_taken += 1

        # Ensure turn is ended
        if not self.game_state.game_over and self.game_state.current_player == self.bot_player:
            self.game_state.end_turn()
