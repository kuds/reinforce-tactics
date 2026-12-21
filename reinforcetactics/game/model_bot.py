"""
Model-based bot that uses trained Stable-Baselines3 models.
"""

import contextlib
import dataclasses
import logging
import traceback
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from reinforcetactics.core.engine_config import EngineConfig
from reinforcetactics.game.bot_base import BaseBot
from reinforcetactics.rules import ALL_UNIT_TYPES

# Configure logging
logger = logging.getLogger(__name__)

# A checkpoint that records "no cap" plays with this many actions per unit
# the engine allows a player. A turn cannot legally hold that many, so it
# only stops a loop that would not end.
UNCAPPED_ACTIONS_PER_UNIT = 10


def env_default_max_actions_per_turn() -> int | None:
    """The per-turn action cap a policy trains under when nothing sets one: ``StrategyGameEnv``'s default.

    A checkpoint that records no cap (one saved before the env stamped its
    settings, with no training record) plays under it, like the learner
    that a self-play snapshot opponent is a copy of. The default is no cap.
    """
    import inspect  # pylint: disable=import-outside-toplevel

    from reinforcetactics.rl.gym_env import StrategyGameEnv  # pylint: disable=import-outside-toplevel

    return inspect.signature(StrategyGameEnv.__init__).parameters["max_actions_per_turn"].default


# (checkpoint, difference) pairs already logged by this process: a ladder or
# tournament builds a bot per game, and one warning per difference is enough.
_reported_mismatches: set[tuple[str, str]] = set()


def _rules_of(config: EngineConfig) -> EngineConfig:
    """``config`` without the overlay it was built from: two spellings of the same rules compare equal."""
    return dataclasses.replace(config, overrides={})


def board_mismatches(recorded: Mapping[str, Any], game_state) -> list[str]:
    """How ``game_state`` differs from the env settings a checkpoint was trained with: one sentence per difference.

    ``recorded`` is what the checkpoint's training recorded: the settings
    stamped on its action space and the record next to it
    (``saved_policy.recorded_env_kwargs``). Three settings are compared,
    each only when ``recorded`` has the key: the roster (``enabled_units``),
    the turn clock (``max_turns``) and the rules (``engine_overrides``).
    Board size, fog of war and the action space are not listed here: a
    checkpoint does not load on a game that differs in those.
    """
    found: list[str] = []
    if "max_turns" in recorded and recorded["max_turns"] != game_state.max_turns:
        found.append(f"max_turns: the checkpoint trained with {recorded['max_turns']}, this game has {game_state.max_turns}")
    if "enabled_units" in recorded:
        trained = sorted(recorded["enabled_units"] or ALL_UNIT_TYPES)
        live = sorted(game_state.enabled_units)
        if trained != live:
            found.append(f"enabled_units: the checkpoint trained with {','.join(trained)}, this game has {','.join(live)}")
    if "engine_overrides" in recorded:
        trained_overlay = dict(recorded["engine_overrides"] or {})
        live_overlay = dict(game_state.engine_overrides or {})
        try:
            same = _rules_of(EngineConfig.from_overrides(trained_overlay)) == _rules_of(game_state.engine_config)
        except (KeyError, TypeError, ValueError) as exc:
            found.append(f"engine_overrides: the recorded overlay {trained_overlay} is not valid in this build ({exc})")
        else:
            if not same:
                keys = sorted(k for k in {*trained_overlay, *live_overlay} if trained_overlay.get(k) != live_overlay.get(k))
                found.append(
                    f"engine_overrides: the checkpoint trained with { {k: trained_overlay.get(k) for k in keys} }, "
                    f"this game has { {k: live_overlay.get(k) for k in keys} }"
                )
    return found


class ModelBot(BaseBot):  # pylint: disable=too-few-public-methods
    """Bot that uses a trained Stable-Baselines3 model for decision-making."""

    def __init__(
        self,
        game_state,
        player: int = 2,
        model_path: str | None = None,
        *,
        deterministic: bool = True,
        max_invalid_actions_per_turn: int = 3,
        strict: bool = False,
        seed: int | None = None,
        preloaded_model: Any | None = None,
        preloaded_feudal_ckpt: dict[str, Any] | None = None,
    ):
        """
        Initialize the model bot.

        Args:
            game_state: GameState instance
            player: Player number for this bot (default 2)
            model_path: Path to the trained model. ``.zip`` -> SB3 (PPO,
                MaskablePPO, A2C, DQN). ``.pt`` -> ``FeudalRLAgent`` checkpoint.
            deterministic: Whether policy inference picks argmax actions
                (default True) or samples stochastically.
            max_invalid_actions_per_turn: Consecutive invalid action retries
                permitted before ending the turn (default 3).
            strict: What to do about a fault. False (default, for a game
                someone is playing): an exception in a turn is logged and
                counted in ``turn_errors`` and the turn is ended, and a
                checkpoint trained on other board settings
                (``board_mismatches``) is played with a warning. True (for a
                measurement): the exception is raised out of ``take_turn``,
                and such a checkpoint is refused with ``ValueError``.
            seed: Seed of this bot's own action-sampling stream, used when
                ``deterministic`` is False. With it, the actions sampled in
                a game depend only on the seed and the states seen, not on
                what else drew from torch's global generator. None
                (default) samples from the global streams.
            preloaded_model: Optional already-loaded SB3 model instance to
                reuse across games without re-reading disk.
            preloaded_feudal_ckpt: Optional already-loaded feudal checkpoint
                dict to construct a fresh ``FeudalRLAgent`` without re-reading
                disk (keeps per-game goal state isolated).
        """
        self.game_state = game_state
        self.bot_player = player
        self.model_path = model_path
        self.deterministic: bool = bool(deterministic)
        self._max_invalid_actions_per_turn: int = max(1, int(max_invalid_actions_per_turn))
        self.strict: bool = bool(strict)
        # Turns given up on an exception, and the last such exception. A
        # caller that records results must check these after a game: the
        # bot has ended its turn, so the game itself looks clean.
        self.turn_errors: int = 0
        self.last_turn_error: str | None = None
        self.invalid_actions: int = 0
        # Differences between the checkpoint's recorded board settings and
        # this game (see board_mismatches), and the record they came from.
        self.board_mismatches: list[str] = []
        self.training_record: str | None = None
        self._mismatches_reported = False
        # The env's default until a loaded checkpoint says otherwise (_apply_env_settings).
        self._max_actions_per_turn = self._action_budget(env_default_max_actions_per_turn())
        self._sampling_seed: int | None = None
        if seed is not None and not self.deterministic:
            self._sampling_seed = int(seed) & 0xFFFF_FFFF_FFFF_FFFF  # the range torch.Generator.manual_seed takes
        self._generator: Any | None = None  # built on first use: torch stays a lazy import
        self._observation_scales: dict[str, float] = {}
        self.model: Any | None = None
        # Set when loading a .pt feudal checkpoint. Take-turn flow branches on this.
        # Typed as Any rather than ``Optional["FeudalRLAgent"]`` to avoid pulling
        # the heavy reinforcetactics.rl.feudal_rl import at module load time.
        self.feudal_agent: Any | None = None

        # SB3-checkpoint runtime config, derived from the loaded model's
        # saved observation/action spaces by ``_configure_from_sb3_model``:
        #   _action_mode:          "flat" (Discrete policy; actions decoded
        #                          via the shared build_flat_actions table)
        #                          or "multi_discrete" (6-vector actions).
        #   _max_flat_actions:     Discrete(n) size in flat mode.
        #   _flat_action_version:  the decode-table layout the checkpoint
        #                          was trained on (gym_env
        #                          flat_action_version_of; unstamped
        #                          checkpoints are version 1).
        #   _pad_to:               (pad_h, pad_w) when the checkpoint was
        #                          trained on padded observations larger
        #                          than the live map; None = no padding.
        #   _accepts_action_masks: model.predict takes ``action_masks``
        #                          (MaskablePPO); plain PPO/A2C/DQN don't.
        #   _flat_actions:         the decode table built for the most
        #                          recent flat-mode predict call.
        self._action_mode: str = "multi_discrete"
        self._max_flat_actions: int = 0
        self._flat_action_version: int = 1
        self._pad_to: tuple | None = None
        self._accepts_action_masks: bool = False
        self._include_action_descriptors: bool = False
        self._flat_actions: list = []

        if preloaded_feudal_ckpt is not None:
            self._load_feudal(Path(model_path) if model_path else None, ckpt=preloaded_feudal_ckpt)
        elif preloaded_model is not None:
            self.model = preloaded_model
            self._configure_from_sb3_model()
            self._apply_env_settings(
                getattr(self.model.action_space, "policy_env_settings", None),
                Path(model_path) if model_path else None,
            )
        elif model_path:
            self._load_model(model_path)

    @property
    def is_feudal(self) -> bool:
        """True if this bot was loaded from a feudal ``.pt`` checkpoint."""
        return self.feudal_agent is not None

    def _read_training_record(self, path: Path | None, *, required: bool) -> dict[str, Any]:
        """The env settings recorded next to the checkpoint (``saved_policy.recorded_env_kwargs``); {} if none.

        ``required``: the checkpoint carries no settings of its own, so a
        record that cannot be read is an error. Otherwise the record is only
        compared with the game, and an unreadable one is a warning (an error
        in ``strict`` mode).
        """
        if path is None or not path.exists():
            return {}
        from reinforcetactics.rl.saved_policy import recorded_env_kwargs

        try:
            record, source = recorded_env_kwargs(path)
        except Exception as exc:
            if required or self.strict:
                raise
            logger.warning(
                "Could not read the training record of %s (%s); its settings are not compared with this game", path, exc
            )
            return {}
        self.training_record = str(source) if source is not None else None
        return dict(record) if isinstance(record, dict) else {}

    def _action_budget(self, cap: int | None) -> int:
        """The actions this bot takes in a turn when the policy trained under the env cap ``cap``."""
        if cap is None:
            # No cap: the env let the policy act until it ended its turn.
            return UNCAPPED_ACTIONS_PER_UNIT * int(self.game_state.max_units_per_player)
        return int(cap)

    def _apply_env_settings(self, settings: dict[str, Any] | None, path: Path | None) -> None:
        """Take the checkpoint's turn budget and observation scales, and compare its board settings with the game.

        ``settings`` is what the checkpoint itself carries (the env's stamp
        on an SB3 action space, a feudal checkpoint's hyperparams). The
        training record next to ``path`` supplies the budget and the scales
        only when the checkpoint carries none, and the board settings
        (:func:`board_mismatches`) either way.

        Raises:
            ValueError: ``strict`` and the game differs from those settings.
        """
        stamp: dict[str, Any] = dict(settings) if isinstance(settings, dict) else {}
        record = self._read_training_record(path, required=not stamp)
        resolved = stamp or record
        name = str(path) if path is not None else "<preloaded>"
        if "max_actions_per_turn" in resolved:
            cap = resolved["max_actions_per_turn"]
            source = "recorded by the checkpoint" if cap is not None else "the checkpoint was trained without a cap"
        else:
            cap = env_default_max_actions_per_turn()
            source = "the checkpoint records no limit; the env's default"
        self._max_actions_per_turn = self._action_budget(cap)
        if cap is None:
            source += ", so a safety bound"
        logger.info("%s: at most %d actions per turn (%s)", name, self._max_actions_per_turn, source)
        self._observation_scales = {
            key: float(resolved[key])
            for key in ("gold_scale", "turn_scale", "unit_count_scale")
            if resolved.get(key) is not None
        }
        self.board_mismatches = board_mismatches({**record, **stamp}, self.game_state)
        if self.board_mismatches and self.strict:
            raise ValueError(f"{name} was trained on other settings than this game: " + "; ".join(self.board_mismatches))

    def _report_board_mismatches(self) -> None:
        """Log each board mismatch once per process, the first time the bot plays.

        Not at load time: a checkpoint is also loaded against a placeholder
        game just to see that it loads.
        """
        self._mismatches_reported = True
        name = self.model_path or "<preloaded>"
        for difference in self.board_mismatches:
            if (name, difference) not in _reported_mismatches:
                _reported_mismatches.add((name, difference))
                logger.warning("%s was trained on other settings than this game: %s", name, difference)

    def _load_model(self, model_path: str) -> None:
        """Load either an SB3 ``.zip`` or a feudal ``.pt`` checkpoint.

        File extension picks the loader: ``.pt`` goes through
        :meth:`_load_feudal`, anything else falls back to the SB3 path.
        """
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        if path.suffix == ".pt":
            self._load_feudal(path)
            return

        # Keep RL imports lazy so scripted games can run without loading torch.
        from reinforcetactics.rl.saved_policy import load_saved_policy

        self.model = load_saved_policy(path, device="auto")
        self._configure_from_sb3_model()
        self._apply_env_settings(getattr(self.model.action_space, "policy_env_settings", None), path)
        logger.info("Loaded %s checkpoint: %s", type(self.model).__name__, path)

    def _configure_from_sb3_model(self) -> None:
        """Configure inference from the checkpoint's saved spaces.

        SB3 checkpoints carry the training-time ``observation_space`` and
        ``action_space``; together with the live ``self.game_state`` they
        determine everything ModelBot needs to replicate the training env's
        encode/decode contract:

          * ``Discrete(n)`` action space -> ``flat_discrete`` mode: actions
            are indices into the legal-action table from
            :func:`reinforcetactics.rl.gym_env.build_flat_actions`
            (``n`` = the training env's ``max_flat_actions``).
          * ``MultiDiscrete([10, 8, W, H, W, H])`` -> 6-vector mode. ``W``/``H``
            are the *unpadded* training grid dims and must match the live map.
          * Obs ``grid`` shape ``(pad_h, pad_w, C)`` larger than the live map
            -> observations are zero-padded to ``(pad_h, pad_w)`` exactly like
            the curriculum runner's ``pad_to_size`` (smaller than the live
            map fails loud: the policy literally cannot see the whole board).
          * A ``visibility`` key in the obs space means the checkpoint was
            trained under fog of war; the live game must match either way.

        Raises ``ValueError`` with an actionable message on any mismatch.
        """
        from gymnasium import spaces as gym_spaces

        from reinforcetactics.rl.evaluation import _model_accepts_action_masks
        from reinforcetactics.rl.observation import GRID_CHANNELS, UNIT_CHANNELS

        obs_space = getattr(self.model, "observation_space", None)
        act_space = getattr(self.model, "action_space", None)
        if not isinstance(obs_space, gym_spaces.Dict) or "grid" not in obs_space.spaces or "units" not in obs_space.spaces:
            raise ValueError(
                f"Checkpoint observation space {obs_space} is not the reinforcetactics Dict(grid, units, "
                "global_features[, visibility]) contract; this does not look like a StrategyGameEnv checkpoint."
            )

        live_h = self.game_state.grid.height
        live_w = self.game_state.grid.width

        grid_shape = obs_space.spaces["grid"].shape  # (H, W, C)
        units_shape = obs_space.spaces["units"].shape
        # Box.shape is Optional in gymnasium's typing; a Dict-of-Box obs
        # space from a real checkpoint always carries concrete 3-D shapes,
        # so anything else is a malformed/foreign checkpoint.
        if grid_shape is None or len(grid_shape) != 3 or units_shape is None or len(units_shape) != 3:
            raise ValueError(
                f"Checkpoint grid/units spaces have unexpected shapes ({grid_shape}, {units_shape}); "
                "expected (H, W, C) Boxes from StrategyGameEnv."
            )
        if grid_shape[2] != GRID_CHANNELS or units_shape[2] != UNIT_CHANNELS:
            raise ValueError(
                f"Checkpoint obs channels (grid={grid_shape[2]}, units={units_shape[2]}) do not match this "
                f"build's encoding (grid={GRID_CHANNELS}, units={UNIT_CHANNELS}). The checkpoint was trained "
                "on an older observation schema."
            )
        obs_h, obs_w = int(grid_shape[0]), int(grid_shape[1])
        if obs_h < live_h or obs_w < live_w:
            raise ValueError(
                f"Checkpoint was trained on a ({obs_h}, {obs_w}) observation but this map is "
                f"({live_h}, {live_w}); the policy cannot see the whole board. Pick a checkpoint whose "
                "(padded) observation covers the map."
            )
        # Equal dims need no padding; strictly-larger dims mean the
        # checkpoint trained with pad_to_size and the live obs must be
        # padded up to match (build_observation pads with the all-zero
        # signature the policy saw in training).
        self._pad_to = (obs_h, obs_w) if (obs_h, obs_w) != (live_h, live_w) else None

        expects_visibility = "visibility" in obs_space.spaces
        live_fow = bool(getattr(self.game_state, "fog_of_war", False))
        if expects_visibility != live_fow:
            raise ValueError(
                f"Checkpoint fog-of-war mismatch: checkpoint {'expects' if expects_visibility else 'does not expect'} "
                f"a visibility layer but the live game has fog_of_war={live_fow}. Start the game with matching "
                "fog-of-war settings for this checkpoint."
            )

        if isinstance(act_space, gym_spaces.Discrete):
            from reinforcetactics.rl.gym_env import flat_action_version_of

            self._action_mode = "flat"
            self._max_flat_actions = int(act_space.n)
            # The table layout rides on the saved action space; checkpoints
            # from before versioning carry none and decode as version 1,
            # exactly as they were trained.
            self._flat_action_version = flat_action_version_of(act_space)
        elif isinstance(act_space, gym_spaces.MultiDiscrete):
            self._action_mode = "multi_discrete"
            nvec = [int(x) for x in act_space.nvec]
            # Layout: [10 action types, 8 unit types, W, H, W, H]. The grid
            # dims are baked into the action space, so a map-size mismatch
            # makes coordinate sub-actions meaningless -- fail loud, exactly
            # like the feudal loader does.
            if len(nvec) == 6 and (nvec[2] != live_w or nvec[3] != live_h):
                raise ValueError(
                    f"MultiDiscrete checkpoint was trained on a {nvec[2]}x{nvec[3]} grid; this game is "
                    f"{live_w}x{live_h}. Pick a checkpoint whose grid matches the map."
                )
        else:
            raise ValueError(
                f"Unsupported action space {act_space} in checkpoint; expected Discrete (flat_discrete) or MultiDiscrete."
            )

        self._include_action_descriptors = "action_descriptors" in obs_space.spaces
        if self._include_action_descriptors and self._action_mode != "flat":
            raise ValueError(
                "Checkpoint observation space includes 'action_descriptors' which requires a Discrete (flat_discrete) action space."
            )

        # MaskablePPO.predict accepts ``action_masks``; plain PPO/A2C/DQN
        # raise TypeError on the kwarg, so probe the signature once here.
        self._accepts_action_masks = _model_accepts_action_masks(self.model)
        logger.info(
            "ModelBot configured: mode=%s%s pad_to=%s masked_predict=%s action_descriptors=%s",
            self._action_mode,
            f"(n={self._max_flat_actions}, v{self._flat_action_version})" if self._action_mode == "flat" else "",
            self._pad_to,
            self._accepts_action_masks,
            self._include_action_descriptors,
        )

    def _load_feudal(self, path: Path | None, ckpt: dict[str, Any] | None = None) -> None:
        """Load a ``FeudalRLAgent`` ``.pt`` checkpoint and stash it for inference.

        We construct the agent from the checkpoint's ``hyperparams`` blob so the
        grid dims and manager horizon match training. A checkpoint of the
        removed 6-head worker is refused (``ValueError``). The
        observation space is built directly from constants + the saved grid
        dims (no dummy env round-trip) — the live ``self.game_state`` is what
        observations and masks are built from at turn time.
        """
        try:
            import torch  # pylint: disable=import-outside-toplevel
            from gymnasium import spaces

            from reinforcetactics.rl.feudal_rl import FeudalRLAgent
            from reinforcetactics.rl.observation import (
                GLOBAL_FEATURES_DIM,
                GRID_CHANNELS,
                UNIT_CHANNELS,
            )
        except ImportError as e:
            raise ImportError("torch and reinforcetactics.rl.feudal_rl are required to load .pt checkpoints") from e

        # Probe the checkpoint once to recover the runtime config without
        # hitting disk twice. The hyperparams dict was added in the recent
        # feudal review; older checkpoints fall back to legacy defaults.
        if ckpt is None:
            if path is None:
                raise ValueError("Either path or ckpt must be provided to load a feudal checkpoint")
            ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
        from reinforcetactics.rl.saved_policy import inspect_pt_checkpoint

        kind, ckpt = inspect_pt_checkpoint(ckpt)
        if kind == "alphazero":
            raise ValueError(
                f"Checkpoint {path or '<preloaded>'} is an AlphaZero checkpoint; use AlphaZeroBot instead of ModelBot."
            )
        if kind != "feudal":
            raise ValueError(
                f"Unrecognized .pt checkpoint format in {path or '<preloaded>'}; expected a Feudal RL checkpoint."
            )
        hp = ckpt.get("hyperparams") or {}

        # The feature extractor's linear projection bakes in grid_width *
        # grid_height, so the agent must be constructed with the saved dims.
        gw = int(hp.get("grid_width") or self.game_state.grid.width)
        gh = int(hp.get("grid_height") or self.game_state.grid.height)
        # If the saved dims don't match the live game's, fail loudly rather
        # than risk a silent shape mismatch deeper in the encoder.
        live_w = self.game_state.grid.width
        live_h = self.game_state.grid.height
        if (gw, gh) != (live_w, live_h):
            raise ValueError(
                f"Feudal checkpoint trained on {gw}x{gh} grid; this game is {live_w}x{live_h}. "
                f"Pick a checkpoint whose grid matches the map."
            )

        ckpt_fow = bool(hp.get("fog_of_war", False))
        live_fow = bool(getattr(self.game_state, "fog_of_war", False))
        if ckpt_fow != live_fow:
            raise ValueError(
                f"Feudal checkpoint fog-of-war mismatch: checkpoint has fog_of_war={ckpt_fow} "
                f"but the live game has fog_of_war={live_fow}."
            )

        # Build the observation space directly. The CNN trunk is shape-driven
        # by the spatial dims; the linear projection by their product times
        # the channel counts; both must match the saved state_dict exactly.
        obs_dict: dict[str, Any] = {
            "grid": spaces.Box(low=0.0, high=1.0, shape=(gh, gw, GRID_CHANNELS), dtype=np.float32),
            "units": spaces.Box(low=0.0, high=1.0, shape=(gh, gw, UNIT_CHANNELS), dtype=np.float32),
            # ``global_features`` are tanh-squashed in ``build_observation``
            # (see ``reinforcetactics.rl.observation``), so all five
            # entries land in [0, 1). Matches the env-side bounds in
            # ``StrategyGameEnv``.
            "global_features": spaces.Box(low=0.0, high=1.0, shape=(GLOBAL_FEATURES_DIM,), dtype=np.float32),
        }
        if ckpt_fow:
            obs_dict["visibility"] = spaces.Box(low=0, high=2, shape=(gh, gw), dtype=np.uint8)
        obs_space = spaces.Dict(obs_dict)
        self.feudal_agent = FeudalRLAgent(
            observation_space=obs_space,
            grid_width=gw,
            grid_height=gh,
            agent_player=self.bot_player,
            device="cpu",
        )
        # Pass the already-loaded dict to avoid a second torch.load, and keep
        # ``agent_player`` pinned to ``self.bot_player`` rather than the seat
        # recorded at training time.
        self.feudal_agent.load_checkpoint(ckpt, restore_agent_player=False)
        self.feudal_agent.agent_player = self.bot_player
        # Apply recorded observation scales / max_actions_per_turn if present in
        # hyperparams or an adjacent config.json sidecar (matching SB3 parity).
        env_settings = {
            k: hp[k] for k in ("max_actions_per_turn", "gold_scale", "turn_scale", "unit_count_scale") if hp.get(k) is not None
        }
        if env_settings:
            # The checkpoint lists only the settings its env set to a number
            # (feudal_rl.env_settings_of), and an env always has its scales:
            # scales without a cap mean the env had none.
            env_settings.setdefault("max_actions_per_turn", None)
        self._apply_env_settings(env_settings or None, path)
        # Inference mode — no dropout / batchnorm twiddling.
        self.feudal_agent.feature_extractor.eval()
        self.feudal_agent.manager.eval()
        self.feudal_agent.worker.eval()
        # Reset goal so we don't carry over any stale goal_step_counter from
        # training (load_checkpoint doesn't touch the in-memory goal).
        self.feudal_agent.reset_goal()
        logger.info("Loaded feudal agent from %s (grid=%dx%d)", path or "<preloaded>", gw, gh)

    def take_turn(self) -> None:
        """Execute the bot's turn using the trained model.

        Feudal agents share the SB3 take-turn loop (predict → execute →
        check for end_turn) but route action selection through
        ``FeudalRLAgent.select_action`` with stage-conditional masks built
        from the live ``self.game_state`` rather than an env's.

        An exception in the turn is counted in ``turn_errors`` (and kept in
        ``last_turn_error``). Unless ``strict``, it is then logged and the
        turn ended, so the game goes on and looks clean from outside:
        whoever records the result must read ``turn_errors``.
        """
        if self.game_state.game_over or self.game_state.current_player != self.bot_player:
            return

        if self.model is None and self.feudal_agent is None:
            logger.warning("No model loaded, ending turn")
            self.game_state.end_turn()
            return

        if not self._mismatches_reported:
            self._report_board_mismatches()

        try:
            # Keep taking actions until we decide to end turn or exceed invalid retries
            actions_taken = 0
            consecutive_invalid = 0
            last_invalid_action: np.ndarray | None = None

            while (
                actions_taken < self._max_actions_per_turn
                and not self.game_state.game_over
                and self.game_state.current_player == self.bot_player
            ):
                # Get observation from current game state
                obs = self._get_observation()

                if self.feudal_agent is not None:
                    action = self._predict_feudal(obs)
                else:
                    # Guarded above: take_turn returns early when both
                    # ``self.model`` and ``self.feudal_agent`` are None.
                    assert self.model is not None
                    action = self._predict_sb3(obs)

                # Execute the action
                action_valid = self._execute_action(action)

                if self._is_end_turn_action(action):
                    break

                if not action_valid:
                    self.invalid_actions += 1
                    consecutive_invalid += 1
                    action_arr = np.asarray(action)
                    repeated_det = (
                        self.deterministic
                        and self.feudal_agent is None
                        and last_invalid_action is not None
                        and np.array_equal(action_arr, last_invalid_action)
                    )
                    last_invalid_action = action_arr.copy()
                    if repeated_det or consecutive_invalid >= self._max_invalid_actions_per_turn:
                        break
                    continue

                consecutive_invalid = 0
                last_invalid_action = None
                actions_taken += 1

            # Make sure turn is ended
            if not self.game_state.game_over and self.game_state.current_player == self.bot_player:
                self.game_state.end_turn()

        except Exception as e:
            self.turn_errors += 1
            self.last_turn_error = "".join(traceback.format_exception_only(type(e), e)).strip()
            if self.strict:
                raise
            logger.exception("Error during model bot turn: %s", e)
            # Fallback: just end turn
            if not self.game_state.game_over and self.game_state.current_player == self.bot_player:
                self.game_state.end_turn()

    def _predict_sb3(self, obs) -> np.ndarray:
        """Sample a 6-vector action from the loaded SB3 model.

        Mirrors the training env's encode/decode contract per
        ``_configure_from_sb3_model``:

          * flat mode: build the legal-action table via the shared
            :func:`reinforcetactics.rl.gym_env.build_flat_actions` (in the
            checkpoint's ``flat_action_version``), predict a
            ``Discrete`` index with the exact "first ``len(table)`` entries
            legal" mask, and decode the index through the table. An
            out-of-range index (only possible without masking, e.g. plain
            DQN) falls back to end_turn so the bot's turn still ends
            (``StrategyGameEnv.step`` instead scores it as invalid).
          * multi_discrete mode: predict the 6-vector directly, forwarding
            the per-dimension masks (concatenated, as MaskablePPO expects)
            when the model supports them.
        """
        # Lazy import: mirrors _get_observation (reinforcetactics.game loads
        # before reinforcetactics.rl during package init).
        from reinforcetactics.rl.gym_env import build_flat_actions, build_per_dim_masks, pack_action_descriptors

        # take_turn guards this already; the assert narrows the Optional for
        # mypy and for any direct callers.
        assert self.model is not None

        mask: np.ndarray | None = None

        if self._action_mode == "flat":
            self._flat_actions = build_flat_actions(
                self.game_state, self.bot_player, self._max_flat_actions, version=self._flat_action_version
            )
            if self._include_action_descriptors:
                obs = dict(obs)
                obs["action_descriptors"] = pack_action_descriptors(self._flat_actions, self._max_flat_actions)
            if self._accepts_action_masks:
                mask = np.zeros(self._max_flat_actions, dtype=bool)
                mask[: len(self._flat_actions)] = True
            raw_action = self._choose(obs, mask)
            idx = int(np.asarray(raw_action).reshape(-1)[0])
            if 0 <= idx < len(self._flat_actions):
                return self._flat_actions[idx]
            logger.debug(
                "Flat action index %d out of range (%d legal); falling back to end_turn", idx, len(self._flat_actions)
            )
            return np.array([5, 0, 0, 0, 0, 0], dtype=np.int32)

        if self._accepts_action_masks:
            _, at_mask, ut_mask, fx_mask, fy_mask, tx_mask, ty_mask = build_per_dim_masks(
                self.game_state,
                self.game_state.grid.width,
                self.game_state.grid.height,
                enabled_units=getattr(self.game_state, "enabled_units", None),
                player=self.bot_player,
            )
            mask = np.concatenate([m.astype(np.bool_) for m in (at_mask, ut_mask, fx_mask, fy_mask, tx_mask, ty_mask)])
        return np.asarray(self._choose(obs, mask))

    def _sampling_generator(self) -> Any | None:
        """This bot's own sampling stream: a CPU ``torch.Generator``, or None when greedy or unseeded."""
        if self._sampling_seed is None:
            return None
        if self._generator is None:
            import torch  # pylint: disable=import-outside-toplevel

            self._generator = torch.Generator(device="cpu")
            self._generator.manual_seed(self._sampling_seed)
        return self._generator

    @contextlib.contextmanager
    def _own_global_streams(self, model: Any) -> Iterator[None]:
        """Inside, the global random streams are this bot's: seeded from its generator, restored on exit.

        For a sampler that takes no generator and draws from torch's global
        stream (``FeudalRLAgent``; an SB3 ``predict``, for DQN with NumPy
        and the action space's stream as well). Does nothing when the bot
        is greedy or unseeded.
        """
        generator = self._sampling_generator()
        if generator is None:
            yield
            return
        import torch  # pylint: disable=import-outside-toplevel

        from reinforcetactics.rl.evaluation import _isolated_policy_rng

        with _isolated_policy_rng(model, True) as reseed:
            assert reseed is not None
            # 31 bits: NumPy's legacy seed (DQN's epsilon draw) takes 32.
            reseed(int(torch.randint(0, 2**31 - 1, (1,), generator=generator).item()))
            yield

    def _choose(self, obs, mask: np.ndarray | None) -> Any:
        """The model's raw action for ``obs``: the argmax, or a sample when not ``deterministic``.

        Goes through the evaluator's ``_predict_step``. Greedy and unseeded
        play is ``model.predict``, as it always was. A seeded sample is
        drawn from the policy's distribution with this bot's generator, the
        way ``evaluate_model`` draws it; where ``_predict_step`` falls back
        to ``model.predict`` (no actor-critic distribution, as for DQN, or
        one it does not read), that samples from the global streams, which
        are this bot's for the call.
        """
        from reinforcetactics.rl.evaluation import _predict_step

        generator = self._sampling_generator()
        with self._own_global_streams(self.model):
            action, _ = _predict_step(
                self.model,
                obs,
                action_masks=mask,
                has_action_masks=self._accepts_action_masks,
                deterministic=self.deterministic,
                batched=False,
                generators=[generator] if generator is not None else None,
            )
        return action

    def _predict_feudal(self, obs):
        """Sample an action from the loaded ``FeudalRLAgent``.

        Builds stage-conditional masks (``StructuredActionMasks``) against
        the live ``self.game_state`` — same canonical layout the env uses,
        just bypassing the env wrapper so the bot can play in the GUI /
        tournament without one.
        """
        from reinforcetactics.rl.gym_env import build_structured_masks  # pylint: disable=import-outside-toplevel

        gw = self.game_state.grid.width
        gh = self.game_state.grid.height
        structured = build_structured_masks(self.game_state, gw, gh, player=self.bot_player)
        with self._own_global_streams(self.feudal_agent):
            action, _goal = self.feudal_agent.select_action(obs, deterministic=self.deterministic, structured_masks=structured)
        return action

    def _get_observation(self) -> Any:
        """
        Get observation from current game state in the format expected by the model.

        The observation is built from ``self.bot_player``'s perspective so
        global_features start with this bot's own gold / unit count, matching
        the agent-relative contract used by the training environment. When
        the loaded checkpoint was trained on padded observations
        (``_pad_to`` set from its saved observation space), the live obs is
        zero-padded to the same shape -- without this, padded-curriculum
        checkpoints fail SB3's obs-shape check on every predict.

        Returns:
            Observation dict compatible with StrategyGameEnv
        """
        # Lazy import: reinforcetactics.game is imported before reinforcetactics.rl
        # during package init, so a top-level import would be circular.
        from reinforcetactics.rl.observation import GOLD_SCALE, TURN_SCALE, UNIT_COUNT_SCALE, build_observation

        # ``action_mask`` is no longer part of the PPO observation space;
        # the policy receives the mask via ``predict(action_masks=...)``.
        return build_observation(
            self.game_state,
            perspective_player=self.bot_player,
            action_mask=None,
            pad_to=self._pad_to,
            gold_scale=self._observation_scales.get("gold_scale", GOLD_SCALE),
            turn_scale=self._observation_scales.get("turn_scale", TURN_SCALE),
            unit_count_scale=self._observation_scales.get("unit_count_scale", UNIT_COUNT_SCALE),
            flat_policy_version=self._flat_action_version if self._action_mode == "flat" else None,
        )

    def _execute_action(self, action) -> bool:
        """
        Carry out a model action in the game, through the training env's executor.

        :func:`reinforcetactics.rl.gym_env.execute_game_action` is what
        ``StrategyGameEnv.step`` runs, so an action does here exactly what it
        did in training (an end_turn action ends the turn).

        Args:
            action: ``[action_type, unit_type, from_x, from_y, to_x, to_y]``

        Returns:
            True if the engine carried the action out. False if it refused
            it (nothing changed then) or ``action`` is not such a 6-vector.

        Raises:
            Whatever the engine raises: it refuses an illegal action by
            returning, so an exception is a fault, not an invalid action
            (``take_turn`` counts it in ``turn_errors``).
        """
        # Lazy import: mirrors _get_observation (reinforcetactics.game loads
        # before reinforcetactics.rl during package init).
        from reinforcetactics.rl.gym_env import encode_action_vector, execute_game_action

        if isinstance(action, np.ndarray):
            action = action.tolist()
        if not isinstance(action, (list, tuple)) or len(action) < 6:
            logger.warning("Invalid action format: %s", action)
            return False
        try:
            action_dict = encode_action_vector(action)
        except (TypeError, ValueError):
            logger.warning("Invalid action format: %s", action)
            return False
        # The env's action space cannot name a unit type outside the table
        # (the encoder wraps the index); a vector from elsewhere can.
        if action_dict["action_type"] == 0 and not 0 <= int(action[1]) < len(ALL_UNIT_TYPES):
            return False
        return execute_game_action(self.game_state, action_dict, self.bot_player)[1]

    def _is_end_turn_action(self, action) -> bool:
        """Check if the action is an end turn action."""
        if isinstance(action, np.ndarray):
            action = action.tolist()
        if isinstance(action, (list, tuple)) and len(action) > 0:
            return action[0] == 5  # End turn action type
        return False
