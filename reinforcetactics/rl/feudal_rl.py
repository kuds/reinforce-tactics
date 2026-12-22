"""
Feudal Reinforcement Learning Architecture
Manager-Worker hierarchy for strategy games
"""

import numbers
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from reinforcetactics.core.visibility import VISIBLE
from reinforcetactics.rl.config import FeudalConfig
from reinforcetactics.rl.evaluation import _outcome_summary
from reinforcetactics.rl.extractors import SpatialFeatureExtractor
from reinforcetactics.rl.gym_env import StructuredActionMasks
from reinforcetactics.rl.observation import NUM_TILE_TYPES, NUM_UNIT_TYPES, TILE_TYPE_ORDER

# Keys used from the observation dict for feature extraction.
# Visibility is included when present (fog_of_war=True); other keys
# (action_mask, action_descriptors, etc.) are excluded.
_OBS_KEYS = ("grid", "units", "global_features", "visibility")

# The reward weights a rollout uses unless told otherwise: the config's, so
# the trainer script, the notebook and a bare ``collect_rollout`` call agree.
_DEFAULTS = FeudalConfig()

# What a checkpoint records about the env its agent was trained in. A later
# player of the checkpoint (``ModelBot``) has only a game state, and needs
# these to build the observations and the turn budget the agent learned on.
ENV_SETTING_KEYS = ("gold_scale", "turn_scale", "unit_count_scale", "max_actions_per_turn")


def env_settings_of(env) -> dict[str, float | int]:
    """The :data:`ENV_SETTING_KEYS` of ``env`` (through its wrappers) that it sets to a number."""
    base = getattr(env, "unwrapped", env)
    settings: dict[str, float | int] = {}
    for key in ENV_SETTING_KEYS:
        value = getattr(base, key, None)
        if isinstance(value, numbers.Real) and not isinstance(value, bool):
            # Plain numbers: a checkpoint is read back with weights_only=True.
            settings[key] = int(value) if isinstance(value, numbers.Integral) else float(value)
    return settings


class StructuredMaskProvider:
    """
    Adapter from a single-env ``StructuredActionMasks`` to per-stage batched
    masks for ``AutoregressiveActionHead.sample_with_provider``.

    The provider is what lets us mask exactly at each AR stage (atype -> src
    -> unit_type -> target) when the mask at later stages depends on values
    sampled at earlier stages. It assumes batch size 1, which is the shape
    the feudal rollout loop actually uses (single env stepping).
    """

    def __init__(
        self,
        masks: StructuredActionMasks,
        grid_height: int,
        grid_width: int,
        num_action_types: int = 10,
        num_unit_types: int = 8,
        device: str = "cpu",
    ):
        self.masks = masks
        self.H = grid_height
        self.W = grid_width
        self.A = num_action_types
        self.U = num_unit_types
        self.device = device

    def _to_tensor(self, arr: np.ndarray) -> torch.Tensor:
        # numpy bool arrays may share memory; copy to be safe before sending to torch.
        return torch.as_tensor(arr.copy(), dtype=torch.bool, device=self.device).unsqueeze(0)

    def atype_mask(self) -> torch.Tensor:
        return self._to_tensor(self.masks.atype)  # (1, A)

    def src_mask(self, atype: torch.Tensor) -> torch.Tensor:
        a = int(atype.item())
        return self._to_tensor(self.masks.source[a].reshape(-1))  # (1, H*W)

    def unit_type_mask(self, atype: torch.Tensor, sx: torch.Tensor, sy: torch.Tensor) -> torch.Tensor:
        # Only meaningful for create_unit (atype=0); for other atypes force a
        # single canonical dummy slot so the categorical is degenerate (0 log-prob,
        # 0 entropy) instead of injecting phantom ~ln(U) entropy on non-create steps.
        a = int(atype.item())
        if a != 0:
            m = np.zeros(self.U, dtype=bool)
            m[0] = True
            return self._to_tensor(m)
        sx_i, sy_i = int(sx.item()), int(sy.item())
        m = self.masks.unit_type.get((sx_i, sy_i))
        if m is None:
            m = np.ones(self.U, dtype=bool)
        return self._to_tensor(m)  # (1, U)

    def target_mask(self, atype: torch.Tensor, sx: torch.Tensor, sy: torch.Tensor) -> torch.Tensor:
        a = int(atype.item())
        sx_i, sy_i = int(sx.item()), int(sy.item())
        m = self.masks.target.get((a, sx_i, sy_i))
        if m is None:
            m = np.ones((self.H, self.W), dtype=bool)
        return self._to_tensor(m.reshape(-1))  # (1, H*W)


class ManagerNetwork(nn.Module):
    """
    Manager network for high-level goal generation.
    Outputs spatial goals: (goal_x, goal_y, goal_type)
    """

    def __init__(
        self,
        feature_dim: int = 512,
        grid_width: int = 20,
        grid_height: int = 20,
        num_goal_types: int = 4,  # attack, defend, capture, expand
    ):
        super().__init__()

        self.grid_width = grid_width
        self.grid_height = grid_height
        self.num_goal_types = num_goal_types

        # Process features
        self.mlp = nn.Sequential(nn.Linear(feature_dim, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU())

        # Goal heads
        self.goal_x_head = nn.Linear(256, grid_width)
        self.goal_y_head = nn.Linear(256, grid_height)
        self.goal_type_head = nn.Linear(256, num_goal_types)

        # Value head for critic
        self.value_head = nn.Linear(256, 1)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            features: (batch, feature_dim)

        Returns:
            goal_x_logits: (batch, grid_width)
            goal_y_logits: (batch, grid_height)
            goal_type_logits: (batch, num_goal_types)
            value: (batch, 1)
        """
        x = self.mlp(features)

        goal_x_logits = self.goal_x_head(x)
        goal_y_logits = self.goal_y_head(x)
        goal_type_logits = self.goal_type_head(x)
        value = self.value_head(x)

        return goal_x_logits, goal_y_logits, goal_type_logits, value

    def sample_goal(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample a goal from the policy.

        Returns:
            goal: (batch, 3) - [goal_x, goal_y, goal_type]
            log_prob: (batch,) - log probability of sampled goal
            value: (batch, 1) - value estimate
        """
        goal_x_logits, goal_y_logits, goal_type_logits, value = self.forward(features)

        # Sample from categorical distributions
        goal_x_dist = torch.distributions.Categorical(logits=goal_x_logits)
        goal_y_dist = torch.distributions.Categorical(logits=goal_y_logits)
        goal_type_dist = torch.distributions.Categorical(logits=goal_type_logits)

        goal_x = goal_x_dist.sample()
        goal_y = goal_y_dist.sample()
        goal_type = goal_type_dist.sample()

        # Compute log probability
        log_prob = goal_x_dist.log_prob(goal_x) + goal_y_dist.log_prob(goal_y) + goal_type_dist.log_prob(goal_type)

        goal = torch.stack([goal_x, goal_y, goal_type], dim=1)

        return goal, log_prob, value

    def evaluate_goal(self, features: torch.Tensor, goal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate a given goal.

        Args:
            features: (batch, feature_dim)
            goal: (batch, 3) - [goal_x, goal_y, goal_type]

        Returns:
            log_prob: (batch,)
            entropy: (batch,)
            value: (batch, 1)
        """
        goal_x_logits, goal_y_logits, goal_type_logits, value = self.forward(features)

        goal_x_dist = torch.distributions.Categorical(logits=goal_x_logits)
        goal_y_dist = torch.distributions.Categorical(logits=goal_y_logits)
        goal_type_dist = torch.distributions.Categorical(logits=goal_type_logits)

        goal_x, goal_y, goal_type = goal[:, 0].long(), goal[:, 1].long(), goal[:, 2].long()

        log_prob = goal_x_dist.log_prob(goal_x) + goal_y_dist.log_prob(goal_y) + goal_type_dist.log_prob(goal_type)

        entropy = goal_x_dist.entropy() + goal_y_dist.entropy() + goal_type_dist.entropy()

        return log_prob, entropy, value


class AutoregressiveActionHead(nn.Module):
    """
    AlphaStar-style autoregressive head over the env's 6-tuple action
    [action_type, unit_type, src_x, src_y, tgt_x, tgt_y].

    Joint distribution factorizes as
        p(atype) * p(src_xy | atype) * p(unit_type | atype, src) * p(tgt_xy | atype, src).

    A product of six independent Categoricals cannot represent dependencies
    between dimensions (e.g. "if action_type=move, source must be one of
    *my* units"), and per-dimension masks over-approximate the legal joint
    set; sampling stage by stage under the mask for that stage is exact.

    All sub-head masks are optional; when present they zero out illegal
    logits prior to softmax.

    Mask shapes (all bool):
        atype:      (B, A)
        src:        (B, H * W)
        unit_type:  (B, U)         — for the unit-type pick at the chosen src
        target:     (B, H * W)     — for the target pick at the chosen src
    """

    def __init__(
        self,
        feature_dim: int,
        grid_height: int,
        grid_width: int,
        num_action_types: int = 10,
        num_unit_types: int = 8,
        hidden_dim: int = 256,
        atype_emb_dim: int = 32,
        src_emb_dim: int = 32,
    ):
        super().__init__()
        self.H = grid_height
        self.W = grid_width
        self.A = num_action_types
        self.U = num_unit_types

        # Stage 1: action type
        self.atype_logits = nn.Linear(feature_dim, num_action_types)
        self.atype_emb = nn.Embedding(num_action_types, atype_emb_dim)

        # Stage 2: source position, conditioned on (features, atype)
        self.src_trunk = nn.Sequential(
            nn.Linear(feature_dim + atype_emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, grid_height * grid_width),
        )

        # Source-position embedding shared by stages 3 and 4.
        # Coordinates are normalized to [0, 1] before the linear projection
        # so that this layer remains valid if the grid size changes.
        self.src_pos_proj = nn.Linear(2, src_emb_dim)

        tail_in = feature_dim + atype_emb_dim + src_emb_dim
        # Stage 3: unit type (only meaningful for create_unit)
        self.ut_head = nn.Sequential(
            nn.Linear(tail_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_unit_types),
        )
        # Stage 4: target position
        self.tgt_head = nn.Sequential(
            nn.Linear(tail_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, grid_height * grid_width),
        )

    @staticmethod
    def _apply_mask(logits: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            return logits
        mask_t = mask.to(dtype=torch.bool, device=logits.device)
        if mask_t.dim() == 1:
            mask_t = mask_t.unsqueeze(0).expand_as(logits)
        has_any = mask_t.any(dim=-1, keepdim=True)
        effective_mask = torch.where(has_any, mask_t, torch.ones_like(mask_t))
        return logits.masked_fill(~effective_mask, -1e9)

    def _src_pos_emb(self, sx: torch.Tensor, sy: torch.Tensor) -> torch.Tensor:
        x_norm = sx.float() / max(self.W - 1, 1)
        y_norm = sy.float() / max(self.H - 1, 1)
        return self.src_pos_proj(torch.stack([x_norm, y_norm], dim=-1))

    def _atype_dist(self, features: torch.Tensor, mask: torch.Tensor | None = None):
        return torch.distributions.Categorical(logits=self._apply_mask(self.atype_logits(features), mask))

    def _src_dist(self, features: torch.Tensor, atype: torch.Tensor, mask: torch.Tensor | None = None):
        ae = self.atype_emb(atype)
        logits = self.src_trunk(torch.cat([features, ae], dim=-1))
        return torch.distributions.Categorical(logits=self._apply_mask(logits, mask))

    def _tail_input(self, features: torch.Tensor, atype: torch.Tensor, sx: torch.Tensor, sy: torch.Tensor) -> torch.Tensor:
        ae = self.atype_emb(atype)
        se = self._src_pos_emb(sx, sy)
        return torch.cat([features, ae, se], dim=-1)

    def _ut_dist(self, features, atype, sx, sy, mask=None):
        return torch.distributions.Categorical(
            logits=self._apply_mask(self.ut_head(self._tail_input(features, atype, sx, sy)), mask)
        )

    def _tgt_dist(self, features, atype, sx, sy, mask=None):
        return torch.distributions.Categorical(
            logits=self._apply_mask(self.tgt_head(self._tail_input(features, atype, sx, sy)), mask)
        )

    def sample(
        self,
        features: torch.Tensor,
        masks: dict[str, torch.Tensor] | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sample an action autoregressively.

        Returns:
            action: (B, 6) long — [atype, unit_type, src_x, src_y, tgt_x, tgt_y]
            log_prob: (B,) float — joint log probability of the sampled action
                (``unit_type`` log-prob is gated on ``atype == 0`` because only
                ``create_unit`` consumes the unit_type slot).
        """
        masks = masks or {}

        atype_dist = self._atype_dist(features, masks.get("atype"))
        atype = atype_dist.probs.argmax(dim=-1) if deterministic else atype_dist.sample()
        lp_a = atype_dist.log_prob(atype)

        src_dist = self._src_dist(features, atype, masks.get("src"))
        src_idx = src_dist.probs.argmax(dim=-1) if deterministic else src_dist.sample()
        lp_s = src_dist.log_prob(src_idx)
        sy = (src_idx // self.W).long()
        sx = (src_idx % self.W).long()

        ut_dist = self._ut_dist(features, atype, sx, sy, masks.get("unit_type"))
        ut = ut_dist.probs.argmax(dim=-1) if deterministic else ut_dist.sample()
        is_create = (atype == 0).to(dtype=lp_a.dtype)
        lp_u = ut_dist.log_prob(ut) * is_create

        tgt_dist = self._tgt_dist(features, atype, sx, sy, masks.get("target"))
        tgt_idx = tgt_dist.probs.argmax(dim=-1) if deterministic else tgt_dist.sample()
        lp_t = tgt_dist.log_prob(tgt_idx)
        ty = (tgt_idx // self.W).long()
        tx = (tgt_idx % self.W).long()

        action = torch.stack([atype, ut, sx, sy, tx, ty], dim=1).long()
        log_prob = lp_a + lp_s + lp_u + lp_t
        return action, log_prob

    def sample_with_provider(
        self,
        features: torch.Tensor,
        provider: StructuredMaskProvider,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """
        Sample autoregressively, fetching masks from a provider between stages.

        Used at rollout time: the source mask depends on the sampled atype,
        the unit_type mask depends on the sampled (sx, sy), etc., so they
        cannot be pre-computed. The conditional masks actually applied are
        returned alongside the action so they can be stored in the rollout
        buffer and replayed verbatim during the PPO update.

        Returns:
            action: (B, 6) long
            log_prob: (B,)
            conditional_masks: dict with keys ``atype``, ``src``, ``unit_type``,
                ``target`` — each the bool tensor passed to that stage's
                Categorical at sample time.
        """
        atype_mask = provider.atype_mask()
        atype_dist = self._atype_dist(features, atype_mask)
        atype = atype_dist.probs.argmax(dim=-1) if deterministic else atype_dist.sample()
        lp_a = atype_dist.log_prob(atype)

        src_mask = provider.src_mask(atype)
        src_dist = self._src_dist(features, atype, src_mask)
        src_idx = src_dist.probs.argmax(dim=-1) if deterministic else src_dist.sample()
        lp_s = src_dist.log_prob(src_idx)
        sy = (src_idx // self.W).long()
        sx = (src_idx % self.W).long()

        ut_mask = provider.unit_type_mask(atype, sx, sy)
        ut_dist = self._ut_dist(features, atype, sx, sy, ut_mask)
        ut = ut_dist.probs.argmax(dim=-1) if deterministic else ut_dist.sample()
        is_create = (atype == 0).to(dtype=lp_a.dtype)
        lp_u = ut_dist.log_prob(ut) * is_create

        tgt_mask = provider.target_mask(atype, sx, sy)
        tgt_dist = self._tgt_dist(features, atype, sx, sy, tgt_mask)
        tgt_idx = tgt_dist.probs.argmax(dim=-1) if deterministic else tgt_dist.sample()
        lp_t = tgt_dist.log_prob(tgt_idx)
        ty = (tgt_idx // self.W).long()
        tx = (tgt_idx % self.W).long()

        action = torch.stack([atype, ut, sx, sy, tx, ty], dim=1).long()
        log_prob = lp_a + lp_s + lp_u + lp_t
        conditional_masks = {
            "atype": atype_mask,
            "src": src_mask,
            "unit_type": ut_mask,
            "target": tgt_mask,
        }
        return action, log_prob, conditional_masks

    def evaluate(
        self,
        features: torch.Tensor,
        action: torch.Tensor,
        masks: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute joint log_prob and entropy of `action` under the AR policy.

        Args:
            action: (B, 6) long — [atype, unit_type, src_x, src_y, tgt_x, tgt_y]

        Returns:
            log_prob: (B,)
            entropy: (B,)  — sum of active per-stage entropies (``unit_type``
                log-prob and entropy are gated on ``atype == 0`` so non-create
                actions do not add phantom entropy or noisy gradients).
        """
        masks = masks or {}
        atype = action[:, 0].long()
        ut = action[:, 1].long()
        sx = action[:, 2].long()
        sy = action[:, 3].long()
        tx = action[:, 4].long()
        ty = action[:, 5].long()

        atype_dist = self._atype_dist(features, masks.get("atype"))
        src_dist = self._src_dist(features, atype, masks.get("src"))
        ut_dist = self._ut_dist(features, atype, sx, sy, masks.get("unit_type"))
        tgt_dist = self._tgt_dist(features, atype, sx, sy, masks.get("target"))

        src_idx = sy * self.W + sx
        tgt_idx = ty * self.W + tx

        lp_a = atype_dist.log_prob(atype)
        is_create = (atype == 0).to(dtype=lp_a.dtype)
        log_prob = lp_a + src_dist.log_prob(src_idx) + ut_dist.log_prob(ut) * is_create + tgt_dist.log_prob(tgt_idx)
        entropy = atype_dist.entropy() + src_dist.entropy() + ut_dist.entropy() * is_create + tgt_dist.entropy()
        return log_prob, entropy


class AutoregressiveWorkerNetwork(nn.Module):
    """
    Worker network for low-level action execution, conditioned on the
    manager's goal, with an AlphaStar-style autoregressive policy head.
    """

    def __init__(
        self,
        feature_dim: int = 512,
        goal_embedding_dim: int = 64,
        grid_width: int = 20,
        grid_height: int = 20,
        num_action_types: int = 10,
        num_unit_types: int = 8,
        hidden_dim: int = 256,
    ):
        super().__init__()

        # The env's MultiDiscrete layout, for diagnostics.
        self.action_space_dims = [
            num_action_types,
            num_unit_types,
            grid_width,
            grid_height,
            grid_width,
            grid_height,
        ]
        self.grid_width = grid_width
        self.grid_height = grid_height

        self.goal_embedding = nn.Sequential(
            nn.Linear(3, goal_embedding_dim),
            nn.ReLU(),
            nn.Linear(goal_embedding_dim, goal_embedding_dim),
            nn.ReLU(),
        )

        combined_dim = feature_dim + goal_embedding_dim
        self.trunk = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.ReLU(),
            nn.Linear(512, hidden_dim),
            nn.ReLU(),
        )

        self.head = AutoregressiveActionHead(
            feature_dim=hidden_dim,
            grid_height=grid_height,
            grid_width=grid_width,
            num_action_types=num_action_types,
            num_unit_types=num_unit_types,
            hidden_dim=hidden_dim,
        )

        self.value_head = nn.Linear(hidden_dim, 1)

    def _shared(self, features: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        goal_emb = self.goal_embedding(goal.float())
        return self.trunk(torch.cat([features, goal_emb], dim=1))

    def forward(self, features: torch.Tensor, goal: torch.Tensor) -> tuple[None, torch.Tensor]:
        """
        Value estimate for ``(features, goal)``; returns ``(None, value)``.

        The autoregressive head cannot expose a flat list of independent
        per-dimension logits, so the first return value is None (the
        ``sample_action*`` / ``evaluate_action`` methods are the policy API).
        """
        h = self._shared(features, goal)
        return None, self.value_head(h)

    def sample_action(
        self,
        features: torch.Tensor,
        goal: torch.Tensor,
        masks: dict[str, torch.Tensor] | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self._shared(features, goal)
        action, log_prob = self.head.sample(h, masks=masks, deterministic=deterministic)
        value = self.value_head(h)
        return action, log_prob, value

    def evaluate_action(
        self,
        features: torch.Tensor,
        goal: torch.Tensor,
        action: torch.Tensor,
        masks: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self._shared(features, goal)
        log_prob, entropy = self.head.evaluate(h, action, masks=masks)
        value = self.value_head(h)
        return log_prob, entropy, value

    def sample_action_with_provider(
        self,
        features: torch.Tensor,
        goal: torch.Tensor,
        provider: StructuredMaskProvider,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        h = self._shared(features, goal)
        action, log_prob, conditional_masks = self.head.sample_with_provider(h, provider, deterministic=deterministic)
        value = self.value_head(h)
        return action, log_prob, value, conditional_masks


def _compute_gae(rewards, values, dones, last_value, gamma, gae_lambda, segment_lengths=None):
    """
    Compute Generalized Advantage Estimation.

    For the manager, segment_lengths adjusts the discount to gamma^{k_t}
    where k_t is the number of worker steps in segment t. The same
    gamma^{k_t} factor (a) discounts V(s_{t+1}) in delta_t and (b) advances
    the GAE recursion one segment from t to t+1, so the propagation
    discount on the future advantage is gamma^{k_t}, *not* gamma^{k_{t+1}}.
    """
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(n)):
        next_val = last_value if t == n - 1 else values[t + 1]
        non_terminal = 1.0 - float(dones[t])
        discount = (gamma ** segment_lengths[t]) if segment_lengths is not None else gamma
        delta = rewards[t] + discount * next_val * non_terminal - values[t]
        last_gae = delta + discount * gae_lambda * non_terminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


class FeudalRolloutBuffer:
    """Rollout buffer for feudal RL with separate manager and worker storage.

    Each worker step also stores the four conditional masks that were applied
    at sample time. The PPO update replays them through ``evaluate_action`` so
    new and old log-probs are computed under identical mask supports.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Clear all stored data."""
        # True when the collector was stopped before its n_steps: the buffer
        # is not finalized and must not be trained on.
        self.partial = False
        # Steps of this rollout the env rejected (``info["valid_action"]`` False).
        self.invalid_actions = 0
        # Worker storage (one per env step)
        self.w_obs_grid = []
        self.w_obs_units = []
        self.w_obs_global = []
        self.w_obs_vis: Any = []
        self.w_actions = []
        self.w_log_probs = []
        self.w_values = []
        self.w_goals = []
        self.w_rewards = []
        self.w_dones = []
        # Diagnostics: per-step split of the worker reward into its intrinsic
        # (goal-shaping) and extrinsic (env-reward × alpha) components, plus
        # a bool per step recording whether the agent's nearest unit sat on
        # the goal cell. The PPO update only reads ``w_rewards``; these are
        # surfaced via ``finalize`` so the trainer can log them and we can
        # see whether the goal-conditioning is actually shaping behavior.
        self.w_intrinsic = []
        self.w_extrinsic = []
        self.w_reached_goal = []
        # The four stage-conditional masks applied at sample time, one entry
        # per worker step.
        self.w_mask_atype: list[np.ndarray] = []
        self.w_mask_src: list[np.ndarray] = []
        self.w_mask_unit_type: list[np.ndarray] = []
        self.w_mask_target: list[np.ndarray] = []

        # Manager storage (one per goal-setting event)
        self.m_obs_grid = []
        self.m_obs_units = []
        self.m_obs_global = []
        self.m_obs_vis: Any = []
        self.m_goals = []
        self.m_log_probs = []
        self.m_values = []
        self.m_rewards = []
        self.m_dones = []
        self.m_segment_lengths = []

    def add_worker_step(
        self,
        obs,
        action,
        log_prob,
        value,
        goal,
        extrinsic_reward,
        intrinsic_reward,
        done,
        worker_reward_alpha,
        masks: dict[str, np.ndarray],
        bootstrap_value: float = 0.0,
        reached_goal: bool | None = None,
    ):
        """Add a single worker step to the buffer.

        The stored reward is ``intrinsic_reward + worker_reward_alpha *
        extrinsic_reward`` (both as passed, i.e. already scaled by the
        collector): a weighted sum, not a mix. ``worker_reward_alpha`` weighs
        the env reward only, so 0 trains on the goal reward alone and 1 adds
        the whole env reward to it.

        ``masks`` holds the four conditional masks (``atype``, ``src``,
        ``unit_type``, ``target``) that were applied at sample time. Stored
        verbatim for replay during the PPO update.

        ``bootstrap_value`` is added to the GAE reward target only (not
        ``w_intrinsic`` / ``w_extrinsic``) to support TimeLimit truncation
        bootstrapping (``gamma * V(s_{t+1})`` when ``truncated and not terminated``).
        """
        self.w_obs_grid.append(obs["grid"])
        self.w_obs_units.append(obs["units"])
        self.w_obs_global.append(obs["global_features"])
        if "visibility" in obs:
            self.w_obs_vis.append(obs["visibility"])
        self.w_actions.append(action)
        self.w_log_probs.append(log_prob)
        self.w_values.append(value)
        self.w_goals.append(goal)
        self.w_rewards.append(intrinsic_reward + worker_reward_alpha * extrinsic_reward + bootstrap_value)
        self.w_dones.append(done)
        # Diagnostics: keep raw components so the trainer can log mean
        # intrinsic vs extrinsic separately. ``reached_goal`` captures whether
        # an own unit reached the goal cell (falling back to the unscaled +5.0
        # threshold for legacy callers).
        self.w_intrinsic.append(float(intrinsic_reward))
        self.w_extrinsic.append(float(extrinsic_reward))
        self.w_reached_goal.append(bool(intrinsic_reward >= 5.0) if reached_goal is None else bool(reached_goal))
        self.w_mask_atype.append(masks["atype"])
        self.w_mask_src.append(masks["src"])
        self.w_mask_unit_type.append(masks["unit_type"])
        self.w_mask_target.append(masks["target"])

    def add_manager_step(self, obs, goal, log_prob, value):
        """Record a goal-setting event (reward/done filled later)."""
        self.m_obs_grid.append(obs["grid"])
        self.m_obs_units.append(obs["units"])
        self.m_obs_global.append(obs["global_features"])
        if "visibility" in obs:
            self.m_obs_vis.append(obs["visibility"])
        self.m_goals.append(goal)
        self.m_log_probs.append(log_prob)
        self.m_values.append(value)

    def end_manager_segment(self, cumulative_reward, done, segment_length):
        """Finalize a manager goal segment with its accumulated reward."""
        self.m_rewards.append(cumulative_reward)
        self.m_dones.append(done)
        self.m_segment_lengths.append(segment_length)

    @property
    def has_manager_data(self) -> bool:
        """Check whether the buffer contains any finalized manager segments."""
        return len(self.m_rewards) > 0

    def finalize(self):
        """Convert all lists to numpy arrays."""
        self.w_obs_grid = np.stack(self.w_obs_grid)
        self.w_obs_units = np.stack(self.w_obs_units)
        self.w_obs_global = np.stack(self.w_obs_global)
        has_vis = len(self.w_obs_vis) == len(self.w_rewards) and len(self.w_obs_vis) > 0
        self.w_obs_vis = np.stack(self.w_obs_vis) if has_vis else None
        self.w_actions = np.array(self.w_actions, dtype=np.int64)
        self.w_log_probs = np.array(self.w_log_probs, dtype=np.float32)
        self.w_values = np.array(self.w_values, dtype=np.float32)
        self.w_goals = np.array(self.w_goals, dtype=np.float32)
        self.w_rewards = np.array(self.w_rewards, dtype=np.float32)
        self.w_dones = np.array(self.w_dones, dtype=np.float32)
        self.w_intrinsic = np.array(self.w_intrinsic, dtype=np.float32)
        self.w_extrinsic = np.array(self.w_extrinsic, dtype=np.float32)
        self.w_reached_goal = np.array(self.w_reached_goal, dtype=bool)
        self.w_mask_atype = np.stack(self.w_mask_atype).astype(bool)
        self.w_mask_src = np.stack(self.w_mask_src).astype(bool)
        self.w_mask_unit_type = np.stack(self.w_mask_unit_type).astype(bool)
        self.w_mask_target = np.stack(self.w_mask_target).astype(bool)

        if self.has_manager_data:
            self.m_obs_grid = np.stack(self.m_obs_grid)
            self.m_obs_units = np.stack(self.m_obs_units)
            self.m_obs_global = np.stack(self.m_obs_global)
            m_has_vis = len(self.m_obs_vis) == len(self.m_rewards) and len(self.m_obs_vis) > 0
            self.m_obs_vis = np.stack(self.m_obs_vis) if m_has_vis else None
            self.m_goals = np.array(self.m_goals, dtype=np.float32)
            self.m_log_probs = np.array(self.m_log_probs, dtype=np.float32)
            self.m_values = np.array(self.m_values, dtype=np.float32)
            self.m_rewards = np.array(self.m_rewards, dtype=np.float32)
            self.m_dones = np.array(self.m_dones, dtype=np.float32)
            self.m_segment_lengths = np.array(self.m_segment_lengths, dtype=np.int64)
        else:
            # Preserve trailing obs dimensions so concatenating empty and
            # non-empty manager buffers never raises a rank mismatch.
            self.m_obs_grid = np.empty((0,) + self.w_obs_grid.shape[1:], dtype=self.w_obs_grid.dtype)
            self.m_obs_units = np.empty((0,) + self.w_obs_units.shape[1:], dtype=self.w_obs_units.dtype)
            self.m_obs_global = np.empty((0,) + self.w_obs_global.shape[1:], dtype=self.w_obs_global.dtype)
            self.m_obs_vis = (
                np.empty((0,) + self.w_obs_vis.shape[1:], dtype=self.w_obs_vis.dtype) if self.w_obs_vis is not None else None
            )
            self.m_goals = np.empty((0, 3), dtype=np.float32)
            self.m_log_probs = np.empty((0,), dtype=np.float32)
            self.m_values = np.empty((0,), dtype=np.float32)
            self.m_rewards = np.empty((0,), dtype=np.float32)
            self.m_dones = np.empty((0,), dtype=np.float32)
            self.m_segment_lengths = np.empty((0,), dtype=np.int64)

    def compute_advantages(self, last_w_value, last_m_value, gamma, gae_lambda):
        """Compute GAE advantages for both worker and manager."""
        self.w_advantages, self.w_returns = _compute_gae(
            self.w_rewards, self.w_values, self.w_dones, last_w_value, gamma, gae_lambda
        )
        if len(self.m_rewards) > 0:
            self.m_advantages, self.m_returns = _compute_gae(
                self.m_rewards,
                self.m_values,
                self.m_dones,
                last_m_value,
                gamma,
                gae_lambda,
                segment_lengths=self.m_segment_lengths,
            )
        else:
            self.m_advantages = np.empty((0,), dtype=np.float32)
            self.m_returns = np.empty((0,), dtype=np.float32)


def merge_finalized_buffers(buffers: list["FeudalRolloutBuffer"]) -> "FeudalRolloutBuffer":
    """Concatenate N already-finalized + advantage-computed buffers into one.

    Used by the vectorized rollout (``FeudalRLAgent.collect_rollout_vec``) so
    the existing PPO ``update()`` operates on a single merged buffer regardless
    of how many envs produced it. Each input buffer must have run
    :meth:`finalize` and :meth:`compute_advantages` independently — episode
    boundaries (``dones``) are per-env, so GAE has to run per-env before merge.
    """
    if not buffers:
        raise ValueError("merge_finalized_buffers needs at least one buffer")
    merged = FeudalRolloutBuffer()

    def _cat(field: str, src: list["FeudalRolloutBuffer"] = buffers, axis: int = 0):
        return np.concatenate([getattr(b, field) for b in src], axis=axis)

    # Worker streams.
    for f in (
        "w_obs_grid",
        "w_obs_units",
        "w_obs_global",
        "w_actions",
        "w_log_probs",
        "w_values",
        "w_goals",
        "w_rewards",
        "w_dones",
        "w_advantages",
        "w_returns",
        "w_intrinsic",
        "w_extrinsic",
        "w_reached_goal",
        "w_mask_atype",
        "w_mask_src",
        "w_mask_unit_type",
        "w_mask_target",
    ):
        setattr(merged, f, _cat(f))

    if all(getattr(b, "w_obs_vis", None) is not None for b in buffers):
        merged.w_obs_vis = _cat("w_obs_vis")
    else:
        merged.w_obs_vis = None

    # Manager streams: filter to non-empty buffers so a mix of 0-segment and
    # non-empty buffers never fails concatenation even for legacy 1-D empties.
    mgr_bufs = [b for b in buffers if len(b.m_rewards) > 0]
    if mgr_bufs:
        for f in (
            "m_obs_grid",
            "m_obs_units",
            "m_obs_global",
            "m_goals",
            "m_log_probs",
            "m_values",
            "m_rewards",
            "m_dones",
            "m_segment_lengths",
            "m_advantages",
            "m_returns",
        ):
            setattr(merged, f, _cat(f, src=mgr_bufs))
        if all(getattr(b, "m_obs_vis", None) is not None for b in mgr_bufs):
            merged.m_obs_vis = _cat("m_obs_vis", src=mgr_bufs)
        else:
            merged.m_obs_vis = None
    else:
        merged.m_obs_grid = np.empty((0,) + merged.w_obs_grid.shape[1:], dtype=merged.w_obs_grid.dtype)
        merged.m_obs_units = np.empty((0,) + merged.w_obs_units.shape[1:], dtype=merged.w_obs_units.dtype)
        merged.m_obs_global = np.empty((0,) + merged.w_obs_global.shape[1:], dtype=merged.w_obs_global.dtype)
        merged.m_obs_vis = (
            np.empty((0,) + merged.w_obs_vis.shape[1:], dtype=merged.w_obs_vis.dtype) if merged.w_obs_vis is not None else None
        )
        merged.m_goals = np.empty((0, 3), dtype=np.float32)
        merged.m_log_probs = np.empty((0,), dtype=np.float32)
        merged.m_values = np.empty((0,), dtype=np.float32)
        merged.m_rewards = np.empty((0,), dtype=np.float32)
        merged.m_dones = np.empty((0,), dtype=np.float32)
        merged.m_segment_lengths = np.empty((0,), dtype=np.int64)
        merged.m_advantages = np.empty((0,), dtype=np.float32)
        merged.m_returns = np.empty((0,), dtype=np.float32)

    # Surface end_reasons / reward_breakdown across envs so the trainer can
    # log them the same way as the single-env path.
    merged.end_reasons = []
    merged.reward_breakdown = {}
    for b in buffers:
        merged.invalid_actions += int(getattr(b, "invalid_actions", 0))
        merged.end_reasons.extend(getattr(b, "end_reasons", []))
        for k, v in getattr(b, "reward_breakdown", {}).items():
            merged.reward_breakdown[k] = merged.reward_breakdown.get(k, 0.0) + float(v)
    return merged


def _require_structured_masks(env) -> None:
    """Refuse an env the worker cannot be masked on, or whose ``step`` does not take its actions.

    Without ``structured_action_masks()`` every stage would be sampled
    unmasked, so the worker would mostly produce illegal actions. A
    flat_discrete env (StrategyGameEnv's default) has the
    masks, but its ``step`` takes one table index, not the worker's 6-vector,
    and failed on the first step with a shape error that named neither.
    """
    if not hasattr(env, "structured_action_masks"):
        raise TypeError(
            f"{type(env).__name__} has no structured_action_masks(): the feudal worker samples each stage under "
            "the env's mask for it and cannot run on an env that does not provide them (StrategyGameEnv does)."
        )
    space_type = getattr(env, "action_space_type", None)
    if space_type is not None and space_type != "multi_discrete":
        raise ValueError(
            f"{type(env).__name__} has action_space_type={space_type!r}: the feudal worker emits 6-vector "
            "multi_discrete actions; build the env with action_space_type='multi_discrete' (StrategyGameEnv "
            "defaults to flat_discrete)"
        )


def _reject_legacy_worker_checkpoint(checkpoint: dict) -> None:
    """Raise ``ValueError`` for a checkpoint of the removed 6-head worker.

    Checkpoints written while both workers existed record which one they hold
    under ``autoregressive_worker`` (top level and in ``hyperparams``). One
    that carries no flag is recognised by the 6-head worker's
    ``action_heads.*`` weights.
    """
    hp = checkpoint.get("hyperparams") or {}
    flag = hp.get("autoregressive_worker", checkpoint.get("autoregressive_worker"))
    worker_state = checkpoint.get("worker") or {}
    if (flag is not None and not flag) or any(str(k).startswith("action_heads.") for k in worker_state):
        raise ValueError(
            "This feudal checkpoint was trained with the legacy 6-head worker (autoregressive_worker=False), which "
            "has been removed; only autoregressive-worker checkpoints can be loaded. Retrain the agent, or load "
            "the checkpoint with a commit from before the removal."
        )


@dataclass
class _EnvRolloutState:
    """Per-env mutable rollout state threaded through ``_rollout_step``.

    ``collect_rollout`` keeps exactly one (synced with the agent's
    persistent ``current_goal`` / ``goal_step_counter`` / ``_last_obs``
    before and after the loop); ``collect_rollout_vec`` keeps one per env.
    """

    obs: Any
    goal: "torch.Tensor | None" = None
    goal_counter: int = 0
    manager_open: bool = False
    manager_steps: int = 0
    manager_reward: float = 0.0
    invalid_actions: int = 0
    end_reasons: list[str] = field(default_factory=list)
    reward_breakdown: dict[str, float] = field(default_factory=dict)


class FeudalRLAgent:
    """
    Complete Feudal RL agent with manager and worker.
    Supports both inference (select_action) and training (collect_rollout + update).
    """

    def __init__(
        self,
        observation_space,
        grid_width: int = 20,
        grid_height: int = 20,
        agent_player: int = 1,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.device = device
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.agent_player = agent_player

        # Feature extractor (shared)
        self.feature_extractor = SpatialFeatureExtractor(observation_space, features_dim=512).to(device)

        # Manager network
        self.manager = ManagerNetwork(feature_dim=512, grid_width=grid_width, grid_height=grid_height, num_goal_types=4).to(
            device
        )

        # Worker network. Samples action dimensions in dependency order
        # p(atype) p(src|atype) p(ut|atype, src) p(tgt|atype, src) (the
        # AlphaStar factorization), so each stage is masked exactly.
        self.worker = AutoregressiveWorkerNetwork(
            feature_dim=512,
            goal_embedding_dim=64,
            grid_width=grid_width,
            grid_height=grid_height,
        ).to(device)

        # Current goal (maintained across steps)
        self.current_goal: torch.Tensor | None = None
        self.goal_step_counter = 0
        self.manager_horizon = 10  # Update goal every N steps
        # Which formula pays the worker's goal reward in a rollout (FeudalConfig says what
        # each does). Saved with every checkpoint, so that training continues on it.
        self.intrinsic_reward_form = _DEFAULTS.intrinsic_reward_form
        # The :data:`ENV_SETTING_KEYS` of the env this agent trains in, saved
        # with every checkpoint. The collectors set it from their env.
        self.env_settings: dict[str, float | int] = {}

    def select_action(
        self,
        observation: dict[str, np.ndarray],
        deterministic: bool = False,
        *,
        structured_masks: StructuredActionMasks,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """
        Select action using manager-worker hierarchy.

        Args:
            structured_masks: ``StructuredActionMasks`` for the state that
                ``observation`` describes (``env.structured_action_masks()``,
                or ``build_structured_masks`` on a bare game state). Each
                stage of the worker's factorization is masked with them, so
                an illegal action cannot be sampled or argmax'd. Manager
                goals are not masked (goal space is unconstrained by env
                legality).

        Returns:
            action: Primitive action array
            goal: Current goal (for logging/debugging)
        """
        obs_tensor = self._obs_to_tensor(observation)

        # Extract features
        with torch.no_grad():
            features = self.feature_extractor(obs_tensor)

            # Update goal if needed
            if self.current_goal is None or self.goal_step_counter >= self.manager_horizon:
                if deterministic:
                    # Use mode of distribution
                    goal_x_logits, goal_y_logits, goal_type_logits, _ = self.manager(features)
                    goal_x = goal_x_logits.argmax(dim=1)
                    goal_y = goal_y_logits.argmax(dim=1)
                    goal_type = goal_type_logits.argmax(dim=1)
                    self.current_goal = torch.stack([goal_x, goal_y, goal_type], dim=1)
                else:
                    self.current_goal, _, _ = self.manager.sample_goal(features)

                self.goal_step_counter = 0

            # Worker selects action conditioned on goal
            assert self.current_goal is not None
            provider = StructuredMaskProvider(
                structured_masks,
                grid_height=self.grid_height,
                grid_width=self.grid_width,
                device=self.device,
            )
            action, _, _, _ = self.worker.sample_action_with_provider(
                features, self.current_goal, provider, deterministic=deterministic
            )

            self.goal_step_counter += 1

        return action.cpu().numpy()[0], self.current_goal.cpu().numpy()[0]

    def reset_goal(self):
        """Reset current goal (call at episode start)."""
        self.current_goal = None
        self.goal_step_counter = 0

    # ------------------------------------------------------------------
    # Training methods
    # ------------------------------------------------------------------

    def setup_training(self, learning_rate: float = 3e-4, manager_lr_scale: float = 1.0, worker_lr_scale: float = 1.0):
        """Initialize optimizers for worker and manager.

        The feature extractor is owned by the worker optimizer only. Putting
        it in both optimizers gives each Adam its own ``(m, v)`` moments for
        the same parameters, so two stale moment estimates fight each other
        every epoch and gradient clipping is computed on disjoint param sets.
        Instead, the worker drives the encoder and the manager update detaches
        features (see :meth:`update`) so manager gradients don't reach the
        encoder at all -- the encoder is updated by exactly one optimizer per
        step, and ``zero_grad`` clears every parameter that has a live grad.
        """
        # Worker optimizer: updates feature extractor + worker.
        self.worker_optimizer = torch.optim.Adam(
            [
                {"params": self.feature_extractor.parameters(), "lr": learning_rate},
                {"params": self.worker.parameters(), "lr": learning_rate * worker_lr_scale},
            ]
        )
        # Manager optimizer: updates ONLY the manager. Manager loss is
        # backpropped through detached features so the encoder is untouched.
        self.manager_optimizer = torch.optim.Adam(
            [
                {"params": self.manager.parameters(), "lr": learning_rate * manager_lr_scale},
            ]
        )
        self.feature_extractor.train()
        self.manager.train()
        self.worker.train()
        self._last_obs: dict[str, np.ndarray] | None = None

    def _obs_to_tensor(self, obs: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        """Convert a single observation dict to batched tensor dict on device.

        Includes keys needed by the feature extractor (grid, units,
        global_features, and visibility when present), filtering out
        action_mask, action_descriptors, etc.
        """
        return {k: torch.as_tensor(v).unsqueeze(0).float().to(self.device) for k, v in obs.items() if k in _OBS_KEYS}

    def _batch_obs_to_tensor(self, grid, units, global_feat, visibility=None):
        """Convert pre-stacked numpy arrays to tensor dict on device."""
        batch = {
            "grid": torch.as_tensor(grid).float().to(self.device),
            "units": torch.as_tensor(units).float().to(self.device),
            "global_features": torch.as_tensor(global_feat).float().to(self.device),
        }
        if visibility is not None:
            batch["visibility"] = torch.as_tensor(visibility).float().to(self.device)
        return batch

    def collect_rollout(
        self,
        env,
        n_steps: int,
        gamma: float,
        gae_lambda: float,
        worker_reward_alpha: float = _DEFAULTS.worker_reward_alpha,
        reward_scale: float = _DEFAULTS.reward_scale,
        intrinsic_reward_scale: float = _DEFAULTS.intrinsic_reward_scale,
        should_stop: Callable[[], bool] | None = None,
    ) -> FeudalRolloutBuffer:
        """
        Collect n_steps of experience using the feudal hierarchy.

        The env must provide ``structured_action_masks()`` (StrategyGameEnv
        does; ``TypeError`` otherwise). The stage-conditional masks applied at
        each step are stashed in the buffer so ``update()`` re-applies the
        same masking — keeping PPO's importance-sampling ratio well-defined.

        The worker is trained on ``intrinsic_reward_scale * intrinsic +
        worker_reward_alpha * reward_scale * extrinsic`` and the manager on
        ``reward_scale * extrinsic``; the defaults are ``FeudalConfig``'s.
        :attr:`intrinsic_reward_form` selects the formula of ``intrinsic``.

        End reasons, reward breakdowns and the number of rejected actions
        from ``info`` are accumulated on the returned buffer
        (``buf.end_reasons``, ``buf.reward_breakdown``,
        ``buf.invalid_actions``) so the training loop can surface diagnostics
        that mirror the PPO notebook's eval cards.

        ``should_stop`` is asked before every step. Once it returns True the
        rollout ends there: the buffer comes back with ``partial = True``,
        not finalized, and must not be passed to :meth:`update`.
        """
        _require_structured_masks(env)
        self.env_settings = env_settings_of(env)
        buf = FeudalRolloutBuffer()
        # Auto-initialize the rolling obs on first call so callers don't have
        # to remember to set ``agent._last_obs`` after every env.reset().
        if self._last_obs is None:
            self._last_obs, _ = env.reset()
            self.reset_goal()

        # Wrap the agent's persistent scalar state for the shared step core;
        # written back after the loop so ``select_action`` / the next rollout
        # see exactly what the pre-refactor code left behind.
        state = _EnvRolloutState(
            obs=self._last_obs,
            goal=self.current_goal,
            goal_counter=self.goal_step_counter,
        )

        self.feature_extractor.eval()
        self.manager.eval()
        self.worker.eval()

        for _ in range(n_steps):
            if should_stop is not None and should_stop():
                buf.partial = True
                break
            obs_tensor = self._obs_to_tensor(state.obs)
            with torch.no_grad():
                features = self.feature_extractor(obs_tensor)
            self._rollout_step(
                env,
                state,
                buf,
                features,
                gamma=gamma,
                worker_reward_alpha=worker_reward_alpha,
                reward_scale=reward_scale,
                intrinsic_reward_scale=intrinsic_reward_scale,
            )

        # Close any pending manager segment
        if state.manager_open and state.manager_steps > 0:
            buf.end_manager_segment(state.manager_reward, done=False, segment_length=state.manager_steps)

        # Bootstrap last values for GAE
        with torch.no_grad():
            obs_tensor = self._obs_to_tensor(state.obs)
            features = self.feature_extractor(obs_tensor)
            last_w_value, last_m_value = self._bootstrap_env_values(features, state)

        self._last_obs = state.obs
        self.current_goal = state.goal
        self.goal_step_counter = state.goal_counter

        if not buf.partial:
            buf.finalize()
            buf.compute_advantages(last_w_value, last_m_value, gamma, gae_lambda)
        buf.end_reasons = state.end_reasons
        buf.reward_breakdown = state.reward_breakdown
        buf.invalid_actions = state.invalid_actions

        self.feature_extractor.train()
        self.manager.train()
        self.worker.train()

        return buf

    def _rollout_step(
        self,
        env,
        state: _EnvRolloutState,
        buf: FeudalRolloutBuffer,
        features: torch.Tensor,
        *,
        gamma: float = 0.99,
        worker_reward_alpha: float,
        reward_scale: float,
        intrinsic_reward_scale: float = 1.0,
    ) -> None:
        """Advance one env by one step — the shared core of both collectors.

        ``features`` is the feature-extractor output for ``state.obs``
        (shape ``(1, feat_dim)``), computed by the caller (batched across
        envs in the vec path). Mutates ``state`` and appends to ``buf``.
        """
        with torch.no_grad():
            # Check if manager needs to set a new goal
            need_new_goal = state.goal is None or state.goal_counter >= self.manager_horizon

            if need_new_goal:
                # Close previous manager segment if one was opened in this buffer
                if state.manager_open and state.manager_steps > 0:
                    buf.end_manager_segment(state.manager_reward, done=False, segment_length=state.manager_steps)
                # Always reset segment accumulators when opening a new manager
                # segment so prefix steps before the first manager decision in
                # this rollout can never bleed into the newly opened segment.
                state.manager_reward = 0.0
                state.manager_steps = 0

                # Sample new goal (single forward pass returns goal, log_prob, value)
                goal, m_log_prob, m_value = self.manager.sample_goal(features)
                buf.add_manager_step(state.obs, goal.cpu().numpy()[0], m_log_prob.item(), m_value.squeeze(-1).item())
                state.goal = goal
                state.goal_counter = 0
                state.manager_open = True

            # Worker selects action conditioned on goal, each stage under the
            # env's mask for it.
            provider = StructuredMaskProvider(
                env.structured_action_masks(),
                grid_height=self.grid_height,
                grid_width=self.grid_width,
                device=self.device,
            )
            action, w_log_prob, w_value, cond_masks = self.worker.sample_action_with_provider(features, state.goal, provider)
            step_masks_np = {k: v.cpu().numpy().squeeze(0) for k, v in cond_masks.items()}

        # Step environment
        action_np = action.cpu().numpy()[0]
        next_obs, ext_reward, terminated, truncated, info = env.step(action_np)
        done = terminated or truncated
        # Scale extrinsic rewards before they enter the buffer: reward_scale
        # << 1 keeps value-function targets in a numerically sane range
        # when the env's terminal magnitude (+/-1000) would otherwise dwarf
        # the value head's MSE budget.
        if reward_scale != 1.0:
            ext_reward = float(ext_reward) * reward_scale

        # Surface info diagnostics so the training loop can show them.
        for k, v in info.get("reward_breakdown", {}).items():
            state.reward_breakdown[k] = state.reward_breakdown.get(k, 0.0) + float(v)
        if info.get("valid_action") is False:
            state.invalid_actions += 1

        # Compute intrinsic reward (with previous obs for combat/capture progress).
        # Both observations are scored under the goal this action was taken for, so
        # neither a goal change on the next step nor an episode reset enters it.
        assert state.goal is not None
        goal_np = state.goal.cpu().numpy()[0]
        if self.intrinsic_reward_form == "level":
            raw_int_reward = compute_intrinsic_reward(next_obs, goal_np, prev_state=state.obs)
        else:
            raw_int_reward = goal_progress_reward(state.obs, next_obs, goal_np, gamma, terminated=terminated)
        int_reward = raw_int_reward * intrinsic_reward_scale
        gx, gy = int(goal_np[0]), int(goal_np[1])
        next_units = next_obs["units"]
        reached_goal = bool(
            0 <= gy < next_units.shape[0] and 0 <= gx < next_units.shape[1] and next_units[gy, gx, NUM_UNIT_TYPES + 0] > 0.5
        )

        # TimeLimit truncation (truncated=True, terminated=False): bootstrap
        # V(next_obs) into the step/segment reward while still setting done=True
        # so the episode boundary cuts GAE recursion without zeroing future value.
        w_bootstrap = 0.0
        m_bootstrap = 0.0
        if truncated and not terminated:
            with torch.no_grad():
                next_obs_t = self._obs_to_tensor(next_obs)
                next_feat = self.feature_extractor(next_obs_t)
                _, next_w_val = self.worker(next_feat, state.goal)
                _, _, _, next_m_val = self.manager(next_feat)
                w_bootstrap = gamma * next_w_val.item()
                m_bootstrap = next_m_val.item()

        # Store worker transition
        buf.add_worker_step(
            state.obs,
            action_np,
            w_log_prob.item(),
            w_value.squeeze(-1).item(),
            goal_np,
            ext_reward,
            int_reward,
            done,
            worker_reward_alpha,
            masks=step_masks_np,
            bootstrap_value=w_bootstrap,
            reached_goal=reached_goal,
        )

        # Semi-MDP discounted intra-segment reward matching gamma^{k_t} in _compute_gae.
        if state.manager_open:
            state.manager_reward += (gamma**state.manager_steps) * ext_reward
            state.manager_steps += 1
        state.goal_counter += 1

        if done:
            if state.manager_open and state.manager_steps > 0:
                seg_reward = state.manager_reward
                if truncated and not terminated:
                    seg_reward += (gamma**state.manager_steps) * m_bootstrap
                buf.end_manager_segment(seg_reward, done=True, segment_length=state.manager_steps)
            state.manager_reward = 0.0
            state.manager_steps = 0
            state.manager_open = False
            reason = info.get("end_reason")
            if reason is not None:
                state.end_reasons.append(reason)
            state.obs, _ = env.reset()
            state.goal = None
            state.goal_counter = 0
        else:
            state.obs = next_obs

    def _bootstrap_env_values(self, features: torch.Tensor, state: _EnvRolloutState) -> tuple[float, float]:
        """Worker/manager value bootstrap for GAE at rollout end.

        Caller must hold ``torch.no_grad()``. Does not mutate ``state.goal``
        when the episode just ended (``state.goal is None``) so the next
        rollout opens a fresh manager segment on step 0 of the new episode.
        """
        bootstrap_goal = state.goal
        if bootstrap_goal is None:
            bootstrap_goal, _, _ = self.manager.sample_goal(features)
        _, last_w_value = self.worker(features, bootstrap_goal)
        _, _, _, last_m_value = self.manager(features)
        return last_w_value.item(), last_m_value.item()

    def collect_rollout_vec(
        self,
        envs: list,
        n_steps: int,
        gamma: float,
        gae_lambda: float,
        worker_reward_alpha: float = _DEFAULTS.worker_reward_alpha,
        reward_scale: float = _DEFAULTS.reward_scale,
        intrinsic_reward_scale: float = _DEFAULTS.intrinsic_reward_scale,
        should_stop: Callable[[], bool] | None = None,
    ) -> FeudalRolloutBuffer:
        """Vectorized variant of :meth:`collect_rollout` over N envs.

        Each env carries its own goal / segment state across rollouts while
        sharing the agent's networks. ``n_steps`` is per-env (so the merged
        buffer holds ``n_envs * n_steps`` worker transitions). Returns a
        single buffer formed by concatenating per-env buffers after each has
        had ``finalize`` + ``compute_advantages`` applied — GAE has to be
        computed per-env because dones are per-env episode boundaries.

        Single-env semantics are preserved when ``len(envs) == 1``; the
        scalar ``current_goal`` / ``goal_step_counter`` / ``_last_obs``
        attributes are not touched (the per-env path uses per-env lists),
        so a vec rollout doesn't disturb subsequent ``select_action`` calls.

        ``should_stop`` is asked before every vector step, as in
        :meth:`collect_rollout`; a stopped rollout returns an empty buffer
        with ``partial = True``.
        """
        n_envs = len(envs)
        if n_envs == 0:
            raise ValueError("collect_rollout_vec needs at least one env")

        for e in envs:
            _require_structured_masks(e)
        self.env_settings = env_settings_of(envs[0])

        # Per-env persistent state across rollouts.
        if not hasattr(self, "_last_obs_vec") or len(getattr(self, "_last_obs_vec", []) or []) != n_envs:
            # Auto-init on first vec call (or when n_envs changed).
            self._last_obs_vec = [e.reset()[0] for e in envs]
            self._vec_goals: list[torch.Tensor | None] = [None] * n_envs
            self._vec_goal_counters: list[int] = [0] * n_envs
        elif len(getattr(self, "_vec_goals", [])) != n_envs or len(getattr(self, "_vec_goal_counters", [])) != n_envs:
            self._vec_goals = [None] * n_envs
            self._vec_goal_counters = [0] * n_envs
        states = [
            _EnvRolloutState(obs=o, goal=g, goal_counter=c)
            for o, g, c in zip(self._last_obs_vec, self._vec_goals, self._vec_goal_counters)
        ]
        bufs = [FeudalRolloutBuffer() for _ in range(n_envs)]

        def _batched_features() -> torch.Tensor:
            vis = np.stack([s.obs["visibility"] for s in states]) if "visibility" in states[0].obs else None
            batched_obs = self._batch_obs_to_tensor(
                np.stack([s.obs["grid"] for s in states]),
                np.stack([s.obs["units"] for s in states]),
                np.stack([s.obs["global_features"] for s in states]),
                visibility=vis,
            )
            return self.feature_extractor(batched_obs)  # (n_envs, feat_dim)

        self.feature_extractor.eval()
        self.manager.eval()
        self.worker.eval()

        stopped = False
        for _ in range(n_steps):
            if should_stop is not None and should_stop():
                stopped = True
                break
            # Batch obs across envs for one feature-extractor forward pass.
            with torch.no_grad():
                features = _batched_features()

            for env_idx in range(n_envs):
                self._rollout_step(
                    envs[env_idx],
                    states[env_idx],
                    bufs[env_idx],
                    features[env_idx : env_idx + 1],
                    gamma=gamma,
                    worker_reward_alpha=worker_reward_alpha,
                    reward_scale=reward_scale,
                    intrinsic_reward_scale=intrinsic_reward_scale,
                )

        # Close any pending manager segments.
        for state, buf in zip(states, bufs):
            if state.manager_open and state.manager_steps > 0:
                buf.end_manager_segment(state.manager_reward, done=False, segment_length=state.manager_steps)

        # Bootstrap last values for GAE — per env.
        last_values: list[tuple[float, float]] = []
        with torch.no_grad():
            features = _batched_features()
            for env_idx in range(n_envs):
                last_values.append(self._bootstrap_env_values(features[env_idx : env_idx + 1], states[env_idx]))

        self._last_obs_vec = [s.obs for s in states]
        self._vec_goals = [s.goal for s in states]
        self._vec_goal_counters = [s.goal_counter for s in states]

        if stopped:
            merged = FeudalRolloutBuffer()
            merged.partial = True
        else:
            # Per-env finalize + GAE; then concatenate into the merged buffer.
            for buf, state, (last_w, last_m) in zip(bufs, states, last_values):
                buf.finalize()
                buf.compute_advantages(last_w, last_m, gamma, gae_lambda)
                buf.end_reasons = state.end_reasons
                buf.reward_breakdown = state.reward_breakdown
                buf.invalid_actions = state.invalid_actions
            merged = merge_finalized_buffers(bufs)

        self.feature_extractor.train()
        self.manager.train()
        self.worker.train()

        return merged

    def update(
        self,
        buf: FeudalRolloutBuffer,
        n_epochs: int,
        batch_size: int,
        clip_range: float,
        ent_coef: float,
        vf_coef: float,
        max_grad_norm: float,
        should_stop: Callable[[], bool] | None = None,
    ) -> dict[str, float]:
        """
        Run PPO update for both manager and worker.

        Manager features are extracted once from the pre-update encoder and
        manager PPO epochs run before the worker updates the shared encoder,
        keeping both policies' initial PPO ratios exact (``ratio == 1`` at
        step 0) with zero encoder drift.

        ``should_stop`` is asked before every minibatch; once it returns True
        the remaining minibatches are skipped (the weights keep the steps
        already taken) and the metrics average over the ones that ran.

        Returns dict of loss metrics.
        """
        if getattr(buf, "partial", False):
            raise ValueError("update() got a partial rollout buffer (its collector was stopped early); discard it")
        import torch.nn.functional as F  # pylint: disable=import-outside-toplevel

        worker_params = list(self.feature_extractor.parameters()) + list(self.worker.parameters())
        # Manager grads stop at the detached pre-update features, so the
        # encoder is intentionally absent from the clip set.
        manager_params = list(self.manager.parameters())

        n_worker = len(buf.w_rewards)
        n_manager = len(buf.m_rewards)
        w_batch_size = min(batch_size, n_worker)
        m_batch_size = min(batch_size, max(n_manager, 1))

        # Convert to tensors
        w_actions_t = torch.as_tensor(buf.w_actions).to(self.device)
        w_old_lp = torch.as_tensor(buf.w_log_probs).to(self.device)
        w_adv = torch.as_tensor(buf.w_advantages).to(self.device)
        w_ret = torch.as_tensor(buf.w_returns).to(self.device)
        w_goals_t = torch.as_tensor(buf.w_goals).float().to(self.device)
        if n_manager > 0:
            m_goals_t = torch.as_tensor(buf.m_goals).float().to(self.device)
            m_old_lp = torch.as_tensor(buf.m_log_probs).to(self.device)
            m_adv = torch.as_tensor(buf.m_advantages).to(self.device)
            m_ret = torch.as_tensor(buf.m_returns).to(self.device)

        # Normalize advantages. With < 2 samples std is 0 (or undefined) and
        # the normalization just amplifies a single value's noise — skip in
        # that degenerate case.
        if n_worker > 1:
            w_adv = (w_adv - w_adv.mean()) / (w_adv.std() + 1e-8)
        if n_manager > 1:
            m_adv = (m_adv - m_adv.mean()) / (m_adv.std() + 1e-8)

        # Accumulators for averaged metrics
        w_policy_loss_sum = 0.0
        w_value_loss_sum = 0.0
        w_entropy_sum = 0.0
        w_grad_norm_sum = 0.0
        w_batch_count = 0
        m_policy_loss_sum = 0.0
        m_value_loss_sum = 0.0
        m_entropy_sum = 0.0
        m_grad_norm_sum = 0.0
        m_batch_count = 0

        # --- Manager update (runs BEFORE worker mutates feature_extractor) ---
        # Precompute detached manager features once with the exact rollout-time
        # encoder weights so manager PPO ratios start at 1.0 (zero encoder drift)
        # and the CNN isn't re-run redundantly across manager epochs.
        if n_manager > 0:
            m_vis_arr = getattr(buf, "m_obs_vis", None)
            m_feat_chunks: list[torch.Tensor] = []
            with torch.no_grad():
                for start in range(0, n_manager, max(m_batch_size, 256)):
                    end = min(start + max(m_batch_size, 256), n_manager)
                    chunk_obs = self._batch_obs_to_tensor(
                        buf.m_obs_grid[start:end],
                        buf.m_obs_units[start:end],
                        buf.m_obs_global[start:end],
                        visibility=m_vis_arr[start:end] if m_vis_arr is not None else None,
                    )
                    m_feat_chunks.append(self.feature_extractor(chunk_obs).detach())
            m_all_features = torch.cat(m_feat_chunks, dim=0)

            for _epoch in range(n_epochs):
                m_indices = np.random.permutation(n_manager)
                for start in range(0, n_manager, m_batch_size):
                    if should_stop is not None and should_stop():
                        break
                    idx = m_indices[start : start + m_batch_size]
                    features = m_all_features[idx]
                    b_goals = m_goals_t[idx]
                    b_old_lp = m_old_lp[idx]
                    b_adv = m_adv[idx]
                    b_ret = m_ret[idx]

                    new_lp, entropy, values = self.manager.evaluate_goal(features, b_goals)

                    ratio = torch.exp(new_lp - b_old_lp)
                    surr1 = ratio * b_adv
                    surr2 = torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * b_adv
                    policy_loss = -torch.min(surr1, surr2).mean()
                    value_loss = F.mse_loss(values.squeeze(-1), b_ret)
                    mean_entropy = entropy.mean()

                    loss = policy_loss + vf_coef * value_loss - ent_coef * mean_entropy

                    self.manager_optimizer.zero_grad()
                    loss.backward()
                    m_grad_norm = torch.nn.utils.clip_grad_norm_(manager_params, max_grad_norm)
                    self.manager_optimizer.step()

                    m_policy_loss_sum += policy_loss.item()
                    m_value_loss_sum += value_loss.item()
                    m_entropy_sum += mean_entropy.item()
                    m_grad_norm_sum += float(m_grad_norm)
                    m_batch_count += 1

        # --- Worker update (owns feature_extractor + worker) ---
        w_vis_arr = getattr(buf, "w_obs_vis", None)
        for _epoch in range(n_epochs):
            w_indices = np.random.permutation(n_worker)
            for start in range(0, n_worker, w_batch_size):
                if should_stop is not None and should_stop():
                    break
                idx = w_indices[start : start + w_batch_size]
                b_obs = self._batch_obs_to_tensor(
                    buf.w_obs_grid[idx],
                    buf.w_obs_units[idx],
                    buf.w_obs_global[idx],
                    visibility=w_vis_arr[idx] if w_vis_arr is not None else None,
                )
                b_actions = w_actions_t[idx]
                b_old_lp = w_old_lp[idx]
                b_adv = w_adv[idx]
                b_ret = w_ret[idx]
                b_goals = w_goals_t[idx]

                features = self.feature_extractor(b_obs)
                # Replay the conditional masks actually applied at sample
                # time so PPO ratios are computed under identical mask supports.
                b_masks = {
                    "atype": torch.as_tensor(buf.w_mask_atype[idx]).to(self.device),
                    "src": torch.as_tensor(buf.w_mask_src[idx]).to(self.device),
                    "unit_type": torch.as_tensor(buf.w_mask_unit_type[idx]).to(self.device),
                    "target": torch.as_tensor(buf.w_mask_target[idx]).to(self.device),
                }
                new_lp, entropy, values = self.worker.evaluate_action(features, b_goals, b_actions, masks=b_masks)

                ratio = torch.exp(new_lp - b_old_lp)
                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * b_adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(values.squeeze(-1), b_ret)
                mean_entropy = entropy.mean()

                # ent_coef * (-entropy) subtracts entropy from loss, encouraging exploration
                loss = policy_loss + vf_coef * value_loss - ent_coef * mean_entropy

                self.worker_optimizer.zero_grad()
                loss.backward()
                # clip_grad_norm_ returns the pre-clip total norm — capture
                # it so the training loop can spot exploding/vanishing
                # gradients early.
                w_grad_norm = torch.nn.utils.clip_grad_norm_(worker_params, max_grad_norm)
                self.worker_optimizer.step()

                w_policy_loss_sum += policy_loss.item()
                w_value_loss_sum += value_loss.item()
                w_entropy_sum += mean_entropy.item()
                w_grad_norm_sum += float(w_grad_norm)
                w_batch_count += 1

        metrics = {
            "worker_policy_loss": w_policy_loss_sum / max(w_batch_count, 1),
            "worker_value_loss": w_value_loss_sum / max(w_batch_count, 1),
            "worker_entropy": w_entropy_sum / max(w_batch_count, 1),
            "worker_grad_norm": w_grad_norm_sum / max(w_batch_count, 1),
            "manager_policy_loss": m_policy_loss_sum / max(m_batch_count, 1),
            "manager_value_loss": m_value_loss_sum / max(m_batch_count, 1),
            "manager_entropy": m_entropy_sum / max(m_batch_count, 1),
            "manager_grad_norm": m_grad_norm_sum / max(m_batch_count, 1),
        }

        return metrics

    def save_checkpoint(self, path, training_state: dict | None = None):
        """Atomically save weights, optimizer state, runtime config, and an
        optional ``training_state`` blob (timesteps / best metric / etc) so
        long-running training can resume cleanly after a crash or preemption.

        ``hyperparams`` carries the constructor settings + ``manager_horizon``
        and ``intrinsic_reward_form`` so a loader can reconstruct the agent in
        the same shape (grid size, manager horizon, fog_of_war) without the
        caller having to remember what the checkpoint was trained with, and :attr:`env_settings` (the
        training env's observation scales and per-turn action budget), which
        ``ModelBot`` reads to play the checkpoint as it was trained.
        """
        from reinforcetactics.cloud.storage import PARTIAL_SUFFIX  # pylint: disable=import-outside-toplevel

        final = Path(path)
        final.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_extractor": self.feature_extractor.state_dict(),
            "manager": self.manager.state_dict(),
            "worker": self.worker.state_dict(),
            "worker_optimizer": self.worker_optimizer.state_dict() if hasattr(self, "worker_optimizer") else None,
            "manager_optimizer": self.manager_optimizer.state_dict() if hasattr(self, "manager_optimizer") else None,
            "hyperparams": {
                "grid_width": self.grid_width,
                "grid_height": self.grid_height,
                "agent_player": self.agent_player,
                "manager_horizon": self.manager_horizon,
                "intrinsic_reward_form": self.intrinsic_reward_form,
                "fog_of_war": bool(getattr(self.feature_extractor, "has_visibility", False)),
                **self.env_settings,
            },
        }
        if training_state is not None:
            payload["training_state"] = training_state
        partial = final.with_name(final.name + PARTIAL_SUFFIX)
        try:
            torch.save(payload, partial)
            os.replace(partial, final)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise

    def load_checkpoint(self, path, *, restore_agent_player: bool = True) -> dict | None:
        """Load weights, optimizer state, and the agent's saved hyperparams.

        ``path`` may be a filesystem path or an already-loaded checkpoint dict
        (avoids a second ``torch.load`` when a caller probed ``hyperparams``
        first). When ``restore_agent_player`` is False, keeps the agent's
        constructed ``agent_player`` (e.g. ``ModelBot`` playing as seat 2 with
        a checkpoint trained in seat 1).

        Returns the saved ``training_state`` dict if one was stored at save
        time (so the training script can pick up timesteps/best-metric where
        it left off), or ``None`` for older checkpoints.

        Refuses a checkpoint of the removed 6-head worker (``ValueError``; see
        :func:`_reject_legacy_worker_checkpoint`). Restores ``manager_horizon``
        and ``intrinsic_reward_form`` (and verifies grid dimensions match) so
        callers don't have to re-set runtime config after loading. A checkpoint
        that records no form was trained on ``"level"``, the only one then.
        """
        checkpoint = path if isinstance(path, dict) else torch.load(path, map_location=self.device, weights_only=True)
        _reject_legacy_worker_checkpoint(checkpoint)
        hp = checkpoint.get("hyperparams") or {}
        # Grid dims are baked into the feature-extractor's linear shape and
        # the AR head's per-cell logits — refuse rather than produce a
        # silent shape mismatch later.
        for dim_name in ("grid_width", "grid_height"):
            saved = hp.get(dim_name)
            if saved is not None and saved != getattr(self, dim_name):
                raise ValueError(
                    f"Checkpoint {dim_name}={saved} but agent was constructed with "
                    f"{dim_name}={getattr(self, dim_name)}. Reconstruct the agent "
                    f"with matching grid dims before loading."
                )
        self.feature_extractor.load_state_dict(checkpoint["feature_extractor"])
        self.manager.load_state_dict(checkpoint["manager"])
        self.worker.load_state_dict(checkpoint["worker"])
        if checkpoint.get("worker_optimizer") and hasattr(self, "worker_optimizer"):
            self.worker_optimizer.load_state_dict(checkpoint["worker_optimizer"])
        if checkpoint.get("manager_optimizer") and hasattr(self, "manager_optimizer"):
            self.manager_optimizer.load_state_dict(checkpoint["manager_optimizer"])
        # Restore runtime config that lives outside the network state_dicts.
        if "manager_horizon" in hp:
            self.manager_horizon = int(hp["manager_horizon"])
        self.intrinsic_reward_form = hp.get("intrinsic_reward_form", "level")
        if restore_agent_player and "agent_player" in hp:
            self.agent_player = int(hp["agent_player"])
        # Kept so that saving again without a rollout in between does not drop them.
        self.env_settings = {key: hp[key] for key in ENV_SETTING_KEYS if hp.get(key) is not None}
        return checkpoint.get("training_state")

    def has_finite_weights(self) -> bool:
        """Whether every parameter of the feature extractor, manager and worker is finite (no NaN or inf)."""
        modules = (self.feature_extractor, self.manager, self.worker)
        return all(bool(torch.isfinite(p).all()) for module in modules for p in module.parameters())

    def evaluate(
        self,
        env,
        n_episodes: int = 10,
        should_stop: Callable[[], bool] | None = None,
        *,
        deterministic: bool = True,
        seats: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """
        Evaluate the agent over ``n_episodes``, or over that many from each of ``seats``.

        ``deterministic`` takes the manager's and the worker's argmax; False
        samples both, which is the policy PPO trains. ``seats`` sets the
        env's seat before each episode (``set_agent_seat``) and puts it back
        afterwards; without it the env's own seat is played.

        The env must provide ``structured_action_masks()`` (``TypeError``
        otherwise) and be multi_discrete (``ValueError`` otherwise). Returns ``mean_reward``, ``std_reward`` and ``win_rate``
        over the episodes played, their number (``episodes``), their
        ``mean_length`` in steps and ``invalid_action_rate``: the fraction of
        steps the env rejected. A policy stuck on one rejected action shows
        there as a rate near 1 with every episode ``max_steps`` long.
        ``wins``, ``losses`` and ``draws`` (a game without a winner) are
        counts, and ``by_seat`` holds them for each seat played (``"1"``,
        ``"2"``) with their rates.

        The agent's own goal state (the goal and horizon counter of the
        rollout :meth:`collect_rollout` is in the middle of), each
        network's train/eval mode and torch's random state are put back
        afterwards.

        ``should_stop`` is asked before every step; once it returns True the
        evaluation ends and the result covers the finished episodes only
        (``episodes`` < ``n_episodes``; the means are 0.0 when there is none).
        """
        _require_structured_masks(env)
        modules = (self.feature_extractor, self.manager, self.worker)
        was_training = [module.training for module in modules]
        rollout_goal, rollout_goal_counter = self.current_goal, self.goal_step_counter
        for module in modules:
            module.eval()

        records: list[dict[str, Any]] = []
        invalid = 0
        stopped = False
        previous_seat = getattr(env, "agent_seat", None)

        # Sampling must not change what a training run draws next.
        on_gpu = torch.device(self.device).type == "cuda"
        rng_state = torch.cuda.get_rng_state(self.device) if on_gpu else torch.get_rng_state()

        try:
            for seat_to_play in [seat for seat in seats or (None,) for _ in range(n_episodes)]:
                if seat_to_play is not None:
                    env.set_agent_seat(seat_to_play)
                obs, _ = env.reset()
                self.reset_goal()
                ep_reward = 0.0
                ep_length = 0
                ep_invalid = 0
                done = False
                # Initialize so the post-loop ``info.get("winner")`` lookup is
                # well-defined even if the episode terminates with zero steps
                # (env reset returning ``done=True`` is unusual but possible).
                info: dict = {}

                while not done:
                    if should_stop is not None and should_stop():
                        stopped = True
                        break
                    action, _ = self.select_action(
                        obs, deterministic=deterministic, structured_masks=env.structured_action_masks()
                    )
                    obs, reward, terminated, truncated, info = env.step(action)
                    ep_reward += reward
                    ep_length += 1
                    ep_invalid += info.get("valid_action") is False
                    done = terminated or truncated
                if stopped:
                    break

                invalid += ep_invalid
                # The env's seat for this episode: with agent_seat="random" it is
                # drawn per reset, so the agent's construction-time seat is not
                # necessarily the one it just played.
                seat = getattr(getattr(env, "unwrapped", env), "agent_player", self.agent_player)
                winner = info.get("winner")
                outcome = "draws" if winner is None else "wins" if winner == seat else "losses"
                records.append({"seat": int(seat), "outcome": outcome, "reward": ep_reward, "length": ep_length})
        finally:
            if on_gpu:
                torch.cuda.set_rng_state(rng_state, self.device)
            else:
                torch.set_rng_state(rng_state)
            if seats is not None and previous_seat is not None:
                env.set_agent_seat(previous_seat)
            self.current_goal, self.goal_step_counter = rollout_goal, rollout_goal_counter
            for module, training in zip(modules, was_training):
                module.train(training)

        summary = _outcome_summary(records)
        steps = sum(record["length"] for record in records)
        return {
            "mean_reward": summary["avg_reward"],
            "std_reward": float(np.std([record["reward"] for record in records])) if records else 0.0,
            "win_rate": summary["win_rate"],
            "episodes": float(len(records)),
            "mean_length": steps / max(len(records), 1),
            "invalid_action_rate": invalid / max(steps, 1),
            **{outcome: summary[outcome] for outcome in ("wins", "losses", "draws")},
            "by_seat": {
                str(seat): _outcome_summary([record for record in records if record["seat"] == seat])
                for seat in sorted({record["seat"] for record in records})
            },
        }


def compute_intrinsic_reward(
    next_state: dict[str, np.ndarray],
    goal: np.ndarray,
    prev_state: dict[str, np.ndarray] | None = None,
) -> float:
    """
    The ``"level"`` form of the worker's goal reward, paid in full on every step.

    A unit that stays on the goal keeps earning, so this form pays more for
    standing on a goal than for achieving it. It is kept for checkpoints
    trained on it; :func:`goal_progress_reward` is the default.

    The reward is goal-type-aware:
      0=attack:  reward engaging and damaging/eliminating enemy units near goal
      1=defend:  reward own unit presence at goal (friendly structure area)
      2=capture: reward reaching or capturing a neutral/enemy structure at goal
      3=expand:  reward spreading units toward goal location

    Args:
        next_state: Resulting state observation (agent-relative).
        goal: (3,) array [goal_x, goal_y, goal_type]
        prev_state: Optional preceding state observation (agent-relative) used
            to measure combat damage/kills near attack goals and ownership
            flips on capture goals.

    Returns:
        Intrinsic reward
    """
    goal_x, goal_y, goal_type = int(goal[0]), int(goal[1]), int(goal[2])

    units = next_state["units"]  # (H, W, UNIT_CHANNELS), agent-relative
    grid = next_state["grid"]  # (H, W, GRID_CHANNELS), agent-relative

    # Channel layout from rl.observation: the first NUM_UNIT_TYPES
    # channels are the type one-hot, then [self, opp, own_acted, hp,
    # paralyze, haste, defence_buff, attack_buff]. Likewise grid:
    # NUM_TILE_TYPES one-hot, then [self_owner, opp_owner, structure_hp].
    # ``agent_player`` is not needed: we read the "self" / "opp"
    # channels directly off the agent-relative observation.
    self_owner_unit_ch = NUM_UNIT_TYPES + 0
    opp_owner_unit_ch = NUM_UNIT_TYPES + 1
    hp_unit_ch = NUM_UNIT_TYPES + 3
    self_owner_tile_ch = NUM_TILE_TYPES + 0

    player_units = units[:, :, self_owner_unit_ch] > 0.5
    opponent_units = units[:, :, opp_owner_unit_ch] > 0.5

    if not player_units.any():
        return -10.0

    player_positions = np.argwhere(player_units)

    # Base distance reward: proximity of closest own unit to goal
    distances = np.abs(player_positions[:, 0] - goal_y) + np.abs(player_positions[:, 1] - goal_x)
    min_distance = distances.min()
    distance_reward = float(-min_distance * 0.1)

    # Bonus if unit reached goal
    unit_at_goal = (goal_y, goal_x) in map(tuple, player_positions)
    if unit_at_goal:
        distance_reward += 5.0

    in_bounds = 0 <= goal_y < grid.shape[0] and 0 <= goal_x < grid.shape[1]

    # Goal-type-specific bonus
    if goal_type == 0:
        # Attack: reward engaging enemies near the goal (capped single bonus so
        # surviving enemy count never incentivizes keeping enemies alive) plus
        # real combat damage / kills near the goal when prev_state is supplied.
        if opponent_units.any():
            opp_positions = np.argwhere(opponent_units)
            opp_to_goal = np.abs(opp_positions[:, 0] - goal_y) + np.abs(opp_positions[:, 1] - goal_x)
            near_opp = opp_positions[opp_to_goal <= 3]
            if len(near_opp) > 0:
                # Pairwise Manhattan distance between own units and nearby enemies.
                dists_to_opp = np.abs(player_positions[:, None, 0] - near_opp[None, :, 0]) + np.abs(
                    player_positions[:, None, 1] - near_opp[None, :, 1]
                )
                if dists_to_opp.min() <= 2:
                    distance_reward += 1.0
        if prev_state is not None and "units" in prev_state:
            prev_units = prev_state["units"]
            if prev_units.shape == units.shape:
                h, w = units.shape[:2]
                yy, xx = np.ogrid[:h, :w]
                near_goal_mask = (np.abs(yy - goal_y) + np.abs(xx - goal_x)) <= 3
                prev_opp = prev_units[:, :, opp_owner_unit_ch] > 0.5
                prev_near = prev_opp & near_goal_mask
                next_near = opponent_units & near_goal_mask
                # Bound local reductions by global reductions so an enemy walking
                # out of radius 3 never produces a false kill/damage bonus.
                local_kills = int(prev_near.sum()) - int(next_near.sum())
                global_kills = int(prev_opp.sum()) - int(opponent_units.sum())
                kills = max(0, min(local_kills, global_kills))
                if kills > 0:
                    distance_reward += kills * 3.0
                if units.shape[-1] > hp_unit_ch:
                    local_hp_drop = float(prev_units[:, :, hp_unit_ch][prev_near].sum()) - float(
                        units[:, :, hp_unit_ch][next_near].sum()
                    )
                    global_hp_drop = float(prev_units[:, :, hp_unit_ch][prev_opp].sum()) - float(
                        units[:, :, hp_unit_ch][opponent_units].sum()
                    )
                    hp_drop = max(0.0, min(local_hp_drop, global_hp_drop))
                    if hp_drop > 0.0:
                        distance_reward += hp_drop * 2.0
    elif goal_type == 1:
        # Defend: bonus for having a unit at the goal location (hold position)
        if unit_at_goal:
            distance_reward += 3.0
        # Extra bonus if goal sits on a friendly-owned tile.
        if in_bounds and grid[goal_y, goal_x, self_owner_tile_ch] > 0.5:
            distance_reward += 2.0
    elif goal_type == 2:
        # Capture: bonus for reaching or capturing a non-owned structure tile.
        # Standing on an already self-owned structure (e.g. own HQ) pays 0.
        if unit_at_goal and in_bounds:
            # Capturable structures = building / HQ / tower in TILE_TYPE_ORDER.
            capturable_idxs = [TILE_TYPE_ORDER.index(t) for t in ("b", "h", "t")]
            tile_one_hot = grid[goal_y, goal_x, :NUM_TILE_TYPES]
            if tile_one_hot[capturable_idxs].max() > 0.5:
                is_self_owned = grid[goal_y, goal_x, self_owner_tile_ch] > 0.5
                if not is_self_owned:
                    distance_reward += 4.0
                elif (
                    prev_state is not None
                    and "grid" in prev_state
                    and prev_state["grid"].shape == grid.shape
                    and prev_state["grid"][goal_y, goal_x, self_owner_tile_ch] <= 0.5
                ):
                    distance_reward += 6.0
    elif goal_type == 3:
        # Expand: reward spread — count units in a radius around the goal
        in_radius = distances <= 4
        distance_reward += float(in_radius.sum()) * 0.5

    return float(distance_reward)


def goal_potential(state: dict[str, np.ndarray], goal: np.ndarray) -> float:
    """
    How far ``state`` has got towards ``goal``: the potential of :func:`goal_progress_reward`.

    -0.1 per cell between the goal and the nearest own unit (a side with no
    unit counts as one cell further away than the board allows) and +5 once
    a unit is on it. Defend adds +3 for a unit on the goal and +2 while the
    goal tile is the agent's own; expand adds +0.5 per own unit within 4
    cells. The level form's bonuses for a structure not captured yet and
    for a live enemy nearby are left out: achieving the goal would end them.

    Args:
        state: State observation (agent-relative).
        goal: (3,) array [goal_x, goal_y, goal_type]
    """
    goal_x, goal_y, goal_type = int(goal[0]), int(goal[1]), int(goal[2])
    units, grid = state["units"], state["grid"]

    positions = np.argwhere(units[:, :, NUM_UNIT_TYPES + 0] > 0.5)
    distances = np.abs(positions[:, 0] - goal_y) + np.abs(positions[:, 1] - goal_x)
    nearest = int(distances.min()) if len(distances) else units.shape[0] + units.shape[1] - 1
    unit_at_goal = nearest == 0

    potential = -0.1 * nearest
    if unit_at_goal:
        potential += 5.0
    if goal_type == 1:
        if unit_at_goal:
            potential += 3.0
        if grid[goal_y, goal_x, NUM_TILE_TYPES + 0] > 0.5:
            potential += 2.0
    elif goal_type == 3:
        potential += 0.5 * int((distances <= 4).sum())
    return potential


def goal_event_bonus(prev_state: dict[str, np.ndarray], next_state: dict[str, np.ndarray], goal: np.ndarray) -> float:
    """
    What the step from ``prev_state`` to ``next_state`` achieved of ``goal``, paid once: +6 when a
    capture goal's structure becomes the agent's, +3 per enemy killed within 3 cells of an attack goal.

    Under fog of war an enemy also leaves the observation when the agent loses sight of its cell. Only one
    that is gone from a cell the agent still sees counts as killed, which includes one that walked from
    there into the fog on its own turn.
    """
    goal_x, goal_y, goal_type = int(goal[0]), int(goal[1]), int(goal[2])
    if goal_type == 2:
        was_own, is_own = (s["grid"][goal_y, goal_x, NUM_TILE_TYPES + 0] > 0.5 for s in (prev_state, next_state))
        return 6.0 if is_own and not was_own else 0.0
    if goal_type == 0:
        prev_enemies, next_enemies = (s["units"][:, :, NUM_UNIT_TYPES + 1] > 0.5 for s in (prev_state, next_state))
        if "visibility" in next_state:
            prev_enemies = prev_enemies & (next_state["visibility"] == VISIBLE)
        yy, xx = np.ogrid[: prev_enemies.shape[0], : prev_enemies.shape[1]]
        near_goal = np.abs(yy - goal_y) + np.abs(xx - goal_x) <= 3
        # No more than the board lost: an enemy that walked away from the goal was not killed.
        kills = min(
            int((prev_enemies & near_goal).sum()) - int((next_enemies & near_goal).sum()),
            int(prev_enemies.sum()) - int(next_enemies.sum()),
        )
        return 3.0 * max(kills, 0)
    return 0.0


def goal_progress_reward(
    prev_state: dict[str, np.ndarray],
    next_state: dict[str, np.ndarray],
    goal: np.ndarray,
    gamma: float,
    *,
    terminated: bool,
) -> float:
    """
    The ``"potential"`` form of the worker's goal reward: progress towards ``goal`` in one step.

    ``gamma * phi(next_state) - phi(prev_state)`` with :func:`goal_potential`
    as phi, plus :func:`goal_event_bonus`. Over the steps one goal is held
    the differences add up to what its first and last states are worth, so
    staying on the goal earns nothing more. phi is 0 in a terminal state. A
    truncated episode keeps phi(next_state), as its value is bootstrapped.

    Args:
        prev_state: State observation the action was taken in (agent-relative).
        next_state: Resulting state observation (agent-relative).
        goal: (3,) array [goal_x, goal_y, goal_type]
        gamma: The learner's discount per step.
        terminated: Whether ``next_state`` ended the game.
    """
    next_potential = 0.0 if terminated else goal_potential(next_state, goal)
    return gamma * next_potential - goal_potential(prev_state, goal) + goal_event_bonus(prev_state, next_state, goal)
