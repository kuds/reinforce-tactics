"""PPO extensions for turn-based strategy games.

:class:`CriticWarmupCallback` trains only the critic at the start of a
warm-started run. The rest of this module is turn-level discounting.

``TurnDiscountedMaskablePPO`` and ``TurnDiscountedRolloutBuffer`` apply the
discount factor ``gamma`` and GAE trace decay ``gae_lambda`` *at game-turn
boundaries* (``info["is_turn_end"] == True``) while setting intra-turn
discounting to ``1.0``.

Why:
    A single Reinforce Tactics turn consists of 5-30 sequential micro-actions
    (recruit, move, attack, seize, ..., end_turn). Standard per-step PPO with
    ``gamma=0.99, gae_lambda=0.95`` decays credit by ``(0.99 * 0.95)^26 ≈ 0.20``
    within a single turn and ``0.99^500 ≈ 0.006`` over 20 turns, making
    economic and HQ capture decisions nearly invisible to early actions.

    Turn-level discounting stretches the effective GAE credit-assignment window
    from <1 game turn to 20-100 game turns, and pairs with
    ``per_turn_potential=True`` in
    :class:`~reinforcetactics.rl.gym_env.StrategyGameEnv` to preserve exact
    Ng et al. (1999) potential-based shaping invariance.

Cost:
    The advantages spread more widely, because GAE then sums every TD error of
    a turn undamped. With equal, independent TD errors and 20-turn games, their
    standard deviation at 8, 16 and 26 steps per turn is 2.2, 3.1 and 3.9 times
    that of per-step discounting with ``gae_lambda=0.95`` when this buffer uses
    0.95 as well, and 1.4, 1.9 and 2.4 times that same baseline when it uses
    0.8. In the same simulation the longer window credits effects three or more
    turns later that the critic misses clearly better, and effects the critic
    already sees less well. ``gae_lambda`` acts per game turn here, so a value
    chosen for per-step discounting covers a much longer window; choose it for
    this mode.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch as th
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableDictRolloutBuffer
from sb3_contrib.common.maskable.utils import get_action_masks, is_masking_supported
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.type_aliases import TensorDict
from stable_baselines3.common.utils import obs_as_tensor
from stable_baselines3.common.vec_env import VecEnv

logger = logging.getLogger(__name__)


class TurnDiscountedRolloutBuffer(MaskableDictRolloutBuffer):
    """``MaskableDictRolloutBuffer`` that discounts only on turn-end transitions.

    Transitions with ``turn_ends[step, env] > 0.5`` apply ``(self.gamma,
    self.gae_lambda)``; intra-turn transitions apply ``(1.0, 1.0)``. When
    ``turn_ends`` is not supplied to :meth:`add`, it defaults to ``1.0``
    (identical to standard per-step discounting).
    """

    turn_ends: np.ndarray

    def reset(self) -> None:
        super().reset()
        self.turn_ends = np.ones((self.buffer_size, self.n_envs), dtype=np.float32)

    def add(  # type: ignore[override]
        self,
        obs: dict[str, np.ndarray],
        action: np.ndarray,
        reward: np.ndarray,
        episode_start: np.ndarray,
        value: th.Tensor,
        log_prob: th.Tensor,
        action_masks: np.ndarray | None = None,
        turn_ends: np.ndarray | None = None,
    ) -> None:
        if turn_ends is None:
            self.turn_ends[self.pos] = 1.0
        else:
            self.turn_ends[self.pos] = np.asarray(turn_ends, dtype=np.float32).reshape(-1)
        super().add(obs, action, reward, episode_start, value, log_prob, action_masks=action_masks)

    def compute_returns_and_advantage(self, last_values: th.Tensor, dones: np.ndarray) -> None:
        last_values_np = last_values.clone().cpu().numpy().flatten()
        last_gae_lam = np.zeros(self.n_envs, dtype=np.float32)

        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - dones.astype(np.float32)
                next_values = last_values_np
            else:
                next_non_terminal = 1.0 - self.episode_starts[step + 1]
                next_values = self.values[step + 1]

            is_turn_end = self.turn_ends[step] > 0.5
            step_gamma = np.where(is_turn_end, self.gamma, 1.0).astype(np.float32)
            step_lam = np.where(is_turn_end, self.gae_lambda, 1.0).astype(np.float32)

            delta = self.rewards[step] + step_gamma * next_values * next_non_terminal - self.values[step]
            last_gae_lam = delta + step_gamma * step_lam * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam

        self.returns = self.advantages + self.values


class TurnDiscountedMaskablePPO(MaskablePPO):
    """``MaskablePPO`` subclass using :class:`TurnDiscountedRolloutBuffer`.

    Compatible with ``MaskablePPO.load`` / ``load_saved_policy`` for inference
    and evaluation (the policy architecture and checkpoint format are identical
    to ``MaskablePPO``).
    """

    def _setup_model(self) -> None:
        if isinstance(self.observation_space, spaces.Dict):
            self.rollout_buffer_class = TurnDiscountedRolloutBuffer
        super()._setup_model()

    def collect_rollouts(  # type: ignore[override]
        self,
        env: VecEnv,
        callback: BaseCallback,
        rollout_buffer: Any,
        n_rollout_steps: int,
        use_masking: bool = True,
    ) -> bool:
        if not isinstance(rollout_buffer, TurnDiscountedRolloutBuffer):
            return super().collect_rollouts(env, callback, rollout_buffer, n_rollout_steps, use_masking=use_masking)

        assert self._last_obs is not None, "No previous observation was provided"
        self.policy.set_training_mode(False)
        n_steps = 0
        action_masks = None
        rollout_buffer.reset()

        if use_masking and not is_masking_supported(env):
            raise ValueError("Environment does not support action masking. Consider using ActionMasker wrapper")

        callback.on_rollout_start()

        while n_steps < n_rollout_steps:
            last_obs = self._last_obs
            last_episode_starts = self._last_episode_starts
            assert isinstance(last_obs, dict), "TurnDiscountedRolloutBuffer requires dict observations"
            assert last_episode_starts is not None, "No previous episode starts were provided"
            with th.no_grad():
                obs_tensor: TensorDict = obs_as_tensor(last_obs, self.device)  # type: ignore[assignment]
                if use_masking:
                    action_masks = get_action_masks(env)
                actions, values, log_probs = self.policy(obs_tensor, action_masks=action_masks)

            actions_np = actions.cpu().numpy()
            new_obs, rewards, dones, infos = env.step(actions_np)

            self.num_timesteps += env.num_envs

            callback.update_locals(locals())
            if not callback.on_step():
                return False

            self._update_info_buffer(infos, dones)
            n_steps += 1

            if isinstance(self.action_space, spaces.Discrete):
                actions_np = actions_np.reshape(-1, 1)

            turn_ends = np.array([1.0 if info.get("is_turn_end", True) else 0.0 for info in infos], dtype=np.float32)

            # TimeLimit truncation bootstrapping: apply turn discount iff the
            # truncated step ended the turn, else 1.0 (intra-turn boundary).
            for idx, done in enumerate(dones):
                if (
                    done
                    and infos[idx].get("terminal_observation") is not None
                    and infos[idx].get("TimeLimit.truncated", False)
                ):
                    terminal_obs = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
                    with th.no_grad():
                        terminal_value = self.policy.predict_values(terminal_obs)[0]
                    boot_gamma = self.gamma if turn_ends[idx] > 0.5 else 1.0
                    rewards[idx] += boot_gamma * terminal_value

            rollout_buffer.add(
                last_obs,
                actions_np,
                rewards,
                last_episode_starts,
                values,
                log_probs,
                action_masks=action_masks,
                turn_ends=turn_ends,
            )
            self._last_obs = new_obs  # type: ignore[assignment]
            self._last_episode_starts = dones

        with th.no_grad():
            values = self.policy.predict_values(obs_as_tensor(new_obs, self.device))  # type: ignore[arg-type]

        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)
        callback.on_rollout_end()
        return True


# The modules of a policy that only the critic uses, by the start of their
# parameter names: the value MLP and output layer of SB3's policies and of
# SpatialPointerPolicy, and the critic's own encoder when the policy does not
# share one with the actor (a shared encoder is named ``features_extractor``).
# Behaviour cloning leaves these untrained.
_CRITIC_MODULES: tuple[str, ...] = ("value_net", "value_mlp", "mlp_extractor.value_net", "vf_features_extractor")

# The attribute on the model that is True from the start of a critic-only
# rollout until its update is done. Checkpoints carry a model's attributes.
_CRITIC_ROLLOUT_FLAG = "critic_only_rollout"


class CriticWarmupCallback(BaseCallback):
    """Train only the critic until the model has taken ``until_step`` env steps.

    A cloned policy starts PPO with a trained encoder and actor and an
    untrained critic. The first value losses are then large, and their
    gradient through the shared encoder overwrites what was cloned. During
    this phase every parameter outside :data:`_CRITIC_MODULES` has
    ``requires_grad`` False, so ``train()`` fits the value head to the frozen
    policy's returns and changes nothing else.

    ``train()`` needs no change for this. Its loss sums the policy, entropy
    and value terms; the first two carry no gradient in this phase, and
    ``backward()`` runs through the value term. ``zero_grad()`` leaves the
    frozen parameters without a gradient, and torch's optimizers skip those,
    momentum included. The policy does not move, so ``approx_kl`` is 0 and
    ``target_kl`` never cuts the critic's epochs short.

    The switch happens between rollouts: the last critic-only update is the
    one whose rollout began before ``until_step``. The step count is the
    model's own ``num_timesteps``, so a run resumed inside the phase finishes
    it. An interrupt loses the rollout it falls in, which may already have
    passed ``until_step``: the checkpoint says that this rollout was
    critic-only, and the one that replaces it is too.

    :meth:`restore` gives back ``requires_grad`` where the phase took it
    away. It runs at the end of the phase and of ``learn()``; a caller whose
    ``learn()`` may raise calls it too.
    """

    def __init__(self, until_step: int) -> None:
        super().__init__()
        self.until_step = int(until_step)
        self._frozen: list[th.nn.Parameter] = []
        self._replaces_critic_rollout = False

    def _on_training_start(self) -> None:
        self._replaces_critic_rollout = bool(getattr(self.model, _CRITIC_ROLLOUT_FLAG, False))

    def _on_rollout_start(self) -> None:
        critic_only = int(self.model.num_timesteps) < self.until_step or self._replaces_critic_rollout
        self._replaces_critic_rollout = False
        setattr(self.model, _CRITIC_ROLLOUT_FLAG, critic_only)
        if not critic_only:
            if self._frozen:
                logger.info("critic warm-up over at step %d: training the whole policy", self.model.num_timesteps)
            self.restore()
        elif not self._frozen:
            named = list(self.model.policy.named_parameters())
            if not any(name.startswith(_CRITIC_MODULES) for name, _ in named):
                raise ValueError(
                    f"{type(self.model.policy).__name__} has no parameters under {', '.join(_CRITIC_MODULES)}, so a "
                    "critic-only phase would train nothing"
                )
            self._frozen = [p for name, p in named if p.requires_grad and not name.startswith(_CRITIC_MODULES)]
            for param in self._frozen:
                param.requires_grad_(False)
            logger.info("critic warm-up: training only the value head until step %d", self.until_step)

    def restore(self) -> None:
        """Make the parameters this phase froze trainable again."""
        for param in self._frozen:
            param.requires_grad_(True)
        self._frozen = []

    def _on_training_end(self) -> None:
        setattr(self.model, _CRITIC_ROLLOUT_FLAG, False)
        self.restore()

    def _on_step(self) -> bool:
        return True
