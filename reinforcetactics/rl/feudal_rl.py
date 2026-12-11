"""
Feudal Reinforcement Learning Architecture
Manager-Worker hierarchy for strategy games
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from reinforcetactics.rl.gym_env import StructuredActionMasks
from reinforcetactics.rl.observation import NUM_TILE_TYPES, NUM_UNIT_TYPES, TILE_TYPE_ORDER

# Keys used from the observation dict for feature extraction.
# Visibility is included when present (fog_of_war=True); other keys
# (action_mask, action_descriptors, etc.) are excluded.
_OBS_KEYS = ("grid", "units", "global_features", "visibility")


def _apply_action_masks(
    action_logits: list[torch.Tensor],
    action_masks: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Set logits at masked-out (False) positions to -inf so Categorical
    sampling can never pick them. Each mask is bool, shape (B, dim_i) or
    (dim_i,); the latter is broadcast across the batch. Any row whose mask is
    entirely False (no legal action in that dim) is left unmasked per-row —
    setting every logit in a row to -inf would NaN the softmax.
    """
    if len(action_masks) != len(action_logits):
        raise ValueError(f"Got {len(action_masks)} masks for {len(action_logits)} action heads")
    masked = []
    for logits, mask in zip(action_logits, action_masks):
        if mask is None:
            masked.append(logits)
            continue
        mask_t = mask.to(dtype=torch.bool, device=logits.device)
        if mask_t.dim() == 1:
            mask_t = mask_t.unsqueeze(0).expand_as(logits)
        # Guard per-row so a single all-False row in a batch cannot NaN softmax.
        has_any = mask_t.any(dim=-1, keepdim=True)
        effective_mask = torch.where(has_any, mask_t, torch.ones_like(mask_t))
        masked.append(logits.masked_fill(~effective_mask, float("-inf")))
    return masked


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


# ``SpatialFeatureExtractor`` was lifted into ``reinforcetactics.rl.extractors``
# so MaskablePPO (via ``policy_kwargs.features_extractor_class``) and the
# feudal trainer share one implementation. Re-exported here for
# backwards-compat with anything that imports it from this module.
from reinforcetactics.rl.extractors import SpatialFeatureExtractor  # noqa: F401, E402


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


class WorkerNetwork(nn.Module):
    """
    Worker network for low-level action execution.
    Conditioned on manager's goal.
    """

    def __init__(
        self,
        feature_dim: int = 512,
        goal_embedding_dim: int = 64,
        action_space_dims: list[int] | None = None,
    ):
        super().__init__()

        if action_space_dims is None:
            action_space_dims = [10, 8, 20, 20, 20, 20]  # 10 action types, 8 unit types

        self.action_space_dims = action_space_dims

        # Goal embedding
        self.goal_embedding = nn.Sequential(
            nn.Linear(3, goal_embedding_dim),  # goal is (x, y, type)
            nn.ReLU(),
            nn.Linear(goal_embedding_dim, goal_embedding_dim),
            nn.ReLU(),
        )

        # Combined processing
        combined_dim = feature_dim + goal_embedding_dim
        self.mlp = nn.Sequential(nn.Linear(combined_dim, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU())

        # Action heads (one for each dimension)
        self.action_heads = nn.ModuleList([nn.Linear(256, dim) for dim in action_space_dims])

        # Value head
        self.value_head = nn.Linear(256, 1)

    def forward(
        self,
        features: torch.Tensor,
        goal: torch.Tensor,
        action_masks: list[torch.Tensor] | None = None,
    ) -> tuple[list, torch.Tensor]:
        """
        Forward pass.

        Args:
            features: (batch, feature_dim)
            goal: (batch, 3) - [goal_x, goal_y, goal_type]
            action_masks: Optional list of 6 boolean tensors aligned with
                ``action_space_dims``. Each tensor has shape (batch, dim_i)
                or (dim_i,) (broadcast). Disallowed actions get -inf logit
                so Categorical sampling never picks them. End-turn (a single
                always-legal action) is the safety net the env guarantees.

        Returns:
            action_logits: List of (batch, action_dim) tensors (post-mask)
            value: (batch, 1)
        """
        # Embed goal
        goal_emb = self.goal_embedding(goal.float())

        # Combine features and goal
        combined = torch.cat([features, goal_emb], dim=1)
        x = self.mlp(combined)

        # Compute action logits
        action_logits = [head(x) for head in self.action_heads]

        if action_masks is not None:
            action_logits = _apply_action_masks(action_logits, action_masks)

        # Compute value
        value = self.value_head(x)

        return action_logits, value

    def sample_action(
        self,
        features: torch.Tensor,
        goal: torch.Tensor,
        action_masks: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample an action. ``action_masks`` is forwarded to ``forward``.

        Returns:
            action: (batch, len(action_space_dims))
            log_prob: (batch,)
            value: (batch, 1)
        """
        action_logits, value = self.forward(features, goal, action_masks=action_masks)

        # Sample from each dimension
        actions = []
        log_probs = []

        for logits in action_logits:
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()
            actions.append(a)
            log_probs.append(dist.log_prob(a))

        action = torch.stack(actions, dim=1)
        log_prob = torch.stack(log_probs, dim=1).sum(dim=1)

        return action, log_prob, value

    def evaluate_action(
        self,
        features: torch.Tensor,
        goal: torch.Tensor,
        action: torch.Tensor,
        action_masks: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate a given action. When ``action_masks`` is provided it must
        match the masks used at sample time — otherwise the new log_prob is
        computed under a different distribution than the old one and PPO's
        importance-sampling ratio is biased.

        Returns:
            log_prob: (batch,)
            entropy: (batch,)
            value: (batch, 1)
        """
        action_logits, value = self.forward(features, goal, action_masks=action_masks)

        log_probs = []
        entropies = []

        for i, logits in enumerate(action_logits):
            dist = torch.distributions.Categorical(logits=logits)
            a = action[:, i].long()
            log_probs.append(dist.log_prob(a))
            entropies.append(dist.entropy())

        log_prob = torch.stack(log_probs, dim=1).sum(dim=1)
        entropy = torch.stack(entropies, dim=1).sum(dim=1)

        return log_prob, entropy, value


class AutoregressiveActionHead(nn.Module):
    """
    AlphaStar-style autoregressive head over the env's 6-tuple action
    [action_type, unit_type, src_x, src_y, tgt_x, tgt_y].

    Joint distribution factorizes as
        p(atype) * p(src_xy | atype) * p(unit_type | atype, src) * p(tgt_xy | atype, src).

    Replaces the WorkerNetwork's product-of-marginals 6-head independent
    Categoricals. The independent product cannot represent dependencies
    between dimensions (e.g. "if action_type=move, source must be one of
    *my* units"), which is exactly what the existing per-dimension mask
    over-approximates.

    All sub-head masks are optional; when present they zero out illegal
    logits prior to softmax. Mask plumbing into the rollout buffer is a
    follow-up — at this stage the head is structurally autoregressive but
    can be used unmasked.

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
    Drop-in replacement for ``WorkerNetwork`` with an AlphaStar-style
    autoregressive policy head.

    Same external API as ``WorkerNetwork`` (``forward``, ``sample_action``,
    ``evaluate_action``) so ``FeudalRLAgent`` can swap between the two via
    a constructor flag without touching its rollout/update code.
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

        # Mirror WorkerNetwork's action_space_dims for diagnostic compatibility.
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
        Mirrors ``WorkerNetwork.forward`` for interface compatibility.

        The autoregressive head cannot expose a flat list of independent
        per-dimension logits, so the first return value is None (the AR
        head's ``sample`` / ``evaluate`` methods are the supported API).
        Returns ``(None, value)``.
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

    When ``store_masks`` is True (autoregressive worker mode), each worker
    step also stores the four conditional AR masks that were applied at
    sample time. The PPO update replays them through ``evaluate_action`` so
    new and old log-probs are computed under identical mask supports.
    """

    def __init__(self, store_masks: bool = False):
        self.store_masks = store_masks
        self.reset()

    def reset(self):
        """Clear all stored data."""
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
        # Per-dim action masks for the legacy 6-head WorkerNetwork: list of
        # 6-tuples (each entry a np.bool array sized to that worker dim), or
        # an empty list if the env didn't provide masks. Stored so update()
        # can re-apply the same masking and keep PPO ratios well-defined.
        self.w_action_masks: list[tuple[np.ndarray, ...]] = []
        # Conditional AR mask storage for AutoregressiveWorkerNetwork (only
        # populated when store_masks=True). One per worker step; each holds
        # the four conditional masks that were applied at sample time.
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
        action_masks=None,
        masks: dict[str, np.ndarray] | None = None,
        bootstrap_value: float = 0.0,
        reached_goal: bool | None = None,
    ):
        """Add a single worker step to the buffer.

        ``masks`` is required when ``store_masks`` is True and must contain the
        four conditional AR masks (``atype``, ``src``, ``unit_type``, ``target``)
        that were applied at sample time. Stored verbatim for replay during
        the PPO update.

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
        if action_masks is not None:
            self.w_action_masks.append(tuple(np.asarray(m, dtype=bool) for m in action_masks))
        if self.store_masks:
            if masks is None:
                raise ValueError("FeudalRolloutBuffer(store_masks=True) requires masks per worker step")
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

    @property
    def has_action_masks(self) -> bool:
        """True iff the rollout captured per-dim worker masks for every step.

        Works both before and after ``finalize()``. Pre-finalize the field is
        a list of per-step tuples (length matches w_rewards). Post-finalize
        it is a tuple of stacked arrays (length 6, matching the action dims).
        """
        if isinstance(self.w_action_masks, tuple):
            return len(self.w_action_masks) > 0
        return len(self.w_action_masks) == len(self.w_rewards) and len(self.w_action_masks) > 0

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
        # Pivot from list-of-tuples to tuple-of-arrays so each dim can be
        # batch-indexed: w_action_masks[dim_i] is shape (N, dim_size_i).
        # Skipped (left as []) when no masks were captured — update() then
        # falls back to the un-masked code path.
        if self.has_action_masks:
            n_dims = len(self.w_action_masks[0])
            self.w_action_masks = tuple(np.stack([step_masks[d] for step_masks in self.w_action_masks]) for d in range(n_dims))

        if self.store_masks and len(self.w_mask_atype) > 0:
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
    merged = FeudalRolloutBuffer(store_masks=buffers[0].store_masks)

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
    ):
        setattr(merged, f, _cat(f))

    if all(getattr(b, "w_obs_vis", None) is not None for b in buffers):
        merged.w_obs_vis = _cat("w_obs_vis")
    else:
        merged.w_obs_vis = None

    # Per-dim worker masks (legacy 6-head): each env's buffer either has the
    # tuple-of-stacked-arrays form or an empty list. Skip merge if any env
    # didn't capture them — the update path's mask-aware branch only runs when
    # all rollout steps have masks.
    if all(isinstance(b.w_action_masks, tuple) and len(b.w_action_masks) > 0 for b in buffers):
        n_dims = len(buffers[0].w_action_masks)
        merged.w_action_masks = tuple(np.concatenate([b.w_action_masks[d] for b in buffers], axis=0) for d in range(n_dims))
    else:
        merged.w_action_masks = []

    # AR conditional masks (only populated when store_masks=True).
    if merged.store_masks and all(getattr(b, "w_mask_atype", None) is not None and len(b.w_mask_atype) > 0 for b in buffers):
        for f in ("w_mask_atype", "w_mask_src", "w_mask_unit_type", "w_mask_target"):
            setattr(merged, f, _cat(f))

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
        merged.end_reasons.extend(getattr(b, "end_reasons", []))
        for k, v in getattr(b, "reward_breakdown", {}).items():
            merged.reward_breakdown[k] = merged.reward_breakdown.get(k, 0.0) + float(v)
    return merged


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
        autoregressive_worker: bool = False,
    ):
        self.device = device
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.agent_player = agent_player
        self.autoregressive_worker = autoregressive_worker

        # Feature extractor (shared)
        self.feature_extractor = SpatialFeatureExtractor(observation_space, features_dim=512).to(device)

        # Manager network
        self.manager = ManagerNetwork(feature_dim=512, grid_width=grid_width, grid_height=grid_height, num_goal_types=4).to(
            device
        )

        # Worker network. The autoregressive variant samples action dimensions
        # in dependency order p(atype) p(src|atype) p(ut|atype, src) p(tgt|atype, src),
        # which is the AlphaStar factorization and a prerequisite for replacing
        # the per-dimension over-approximation mask with a per-stage exact mask.
        if autoregressive_worker:
            self.worker = AutoregressiveWorkerNetwork(
                feature_dim=512,
                goal_embedding_dim=64,
                grid_width=grid_width,
                grid_height=grid_height,
            ).to(device)
        else:
            self.worker = WorkerNetwork(
                feature_dim=512,
                goal_embedding_dim=64,
                action_space_dims=[10, 8, grid_width, grid_height, grid_width, grid_height],
            ).to(device)

        # Current goal (maintained across steps)
        self.current_goal: torch.Tensor | None = None
        self.goal_step_counter = 0
        self.manager_horizon = 10  # Update goal every N steps

    def select_action(
        self,
        observation: dict[str, np.ndarray],
        deterministic: bool = False,
        action_masks: tuple[np.ndarray, ...] | None = None,
        structured_masks: StructuredActionMasks | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """
        Select action using manager-worker hierarchy.

        Args:
            action_masks: Optional 6-tuple of per-dimension bool numpy arrays
                from ``env.action_masks()`` (multi_discrete mode). Applied to
                the worker's logits when the worker is the legacy 6-head
                ``WorkerNetwork`` so illegal actions cannot be sampled or
                argmax'd. Manager goals are not masked (goal space is
                unconstrained by env legality).
            structured_masks: Optional ``StructuredActionMasks`` from
                ``env.structured_action_masks()``. Required for exact masking
                when the worker is the autoregressive variant — the per-stage
                provider uses these to mask each stage of the AR factorization
                at sample time. Without it the AR worker falls back to
                unmasked sampling (legal only by chance).

        Returns:
            action: Primitive action array
            goal: Current goal (for logging/debugging)
        """
        obs_tensor = self._obs_to_tensor(observation)
        worker_masks = self._masks_to_tensors(action_masks)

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
            if self.autoregressive_worker:
                if structured_masks is not None:
                    provider = StructuredMaskProvider(
                        structured_masks,
                        grid_height=self.grid_height,
                        grid_width=self.grid_width,
                        device=self.device,
                    )
                    action, _, _, _ = self.worker.sample_action_with_provider(
                        features, self.current_goal, provider, deterministic=deterministic
                    )
                else:
                    action, _, _ = self.worker.sample_action(features, self.current_goal, deterministic=deterministic)
            elif deterministic:
                action_logits, _ = self.worker(features, self.current_goal, action_masks=worker_masks)
                action = torch.stack([logits.argmax(dim=1) for logits in action_logits], dim=1)
            else:
                action, _, _ = self.worker.sample_action(features, self.current_goal, action_masks=worker_masks)

            self.goal_step_counter += 1

        return action.cpu().numpy()[0], self.current_goal.cpu().numpy()[0]

    def _masks_to_tensors(self, action_masks: tuple[np.ndarray, ...] | None) -> list[torch.Tensor] | None:
        """Convert a tuple of per-dim numpy bool masks (from env.action_masks())
        into a list of torch tensors on self.device, matching the worker's
        action_space_dims. Returns None if no masks supplied.
        """
        if action_masks is None:
            return None
        return [torch.as_tensor(m, dtype=torch.bool, device=self.device) for m in action_masks]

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
        worker_reward_alpha: float = 0.5,
        reward_scale: float = 1.0,
        intrinsic_reward_scale: float = 1.0,
    ) -> FeudalRolloutBuffer:
        """
        Collect n_steps of experience using the feudal hierarchy.

        When the env exposes ``action_masks()`` (multi_discrete StrategyGameEnv),
        per-dim masks are captured at each step, applied to the worker's
        logits, and stashed in the buffer so ``update()`` re-applies the
        same masking — keeping PPO's importance-sampling ratio well-defined.

        End reasons and reward breakdowns from ``info`` are accumulated on
        the returned buffer (``buf.end_reasons``, ``buf.reward_breakdown``)
        so the training loop can surface diagnostics that mirror the
        PPO notebook's eval cards.
        """
        # In autoregressive mode the buffer also stores per-step conditional
        # masks so the PPO update can re-evaluate log-probs under the same
        # mask supports that were applied at sample time.
        use_ar_masks = self.autoregressive_worker and hasattr(env, "structured_action_masks")
        if self.autoregressive_worker and not use_ar_masks:
            # AR sampling without structured masks falls back to unmasked
            # Categoricals at every stage, so the worker will spam invalid
            # actions and waste training signal. Warn loudly once.
            import warnings  # pylint: disable=import-outside-toplevel

            warnings.warn(
                "FeudalRLAgent(autoregressive_worker=True) is collecting rollouts on an env "
                "without structured_action_masks(); AR sampling will run unmasked and the "
                "worker will frequently sample illegal actions.",
                RuntimeWarning,
                stacklevel=2,
            )
        buf = FeudalRolloutBuffer(store_masks=use_ar_masks)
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

        # When the AR worker captures stage-conditional masks we don't also
        # need the per-dim 6-tuple — the PPO update path keys off store_masks.
        env_supports_masks = hasattr(env, "action_masks") and not use_ar_masks

        self.feature_extractor.eval()
        self.manager.eval()
        self.worker.eval()

        for _ in range(n_steps):
            obs_tensor = self._obs_to_tensor(state.obs)
            with torch.no_grad():
                features = self.feature_extractor(obs_tensor)
            self._rollout_step(
                env,
                state,
                buf,
                features,
                gamma=gamma,
                use_ar_masks=use_ar_masks,
                env_supports_masks=env_supports_masks,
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

        buf.finalize()
        buf.compute_advantages(last_w_value, last_m_value, gamma, gae_lambda)
        buf.end_reasons = state.end_reasons
        buf.reward_breakdown = state.reward_breakdown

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
        use_ar_masks: bool,
        env_supports_masks: bool,
        worker_reward_alpha: float,
        reward_scale: float,
        intrinsic_reward_scale: float = 1.0,
    ) -> None:
        """Advance one env by one step — the shared core of both collectors.

        ``features`` is the feature-extractor output for ``state.obs``
        (shape ``(1, feat_dim)``), computed by the caller (batched across
        envs in the vec path). Mutates ``state`` and appends to ``buf``.
        """
        step_masks_np = env.action_masks() if env_supports_masks else None
        worker_mask_tensors = self._masks_to_tensors(step_masks_np)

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

            # Worker selects action conditioned on goal. Three paths:
            #   - AR worker + env supports structured masks: stage-conditional masking.
            #   - AR worker, no structured masks: unmasked AR sampling (caller warned).
            #   - Legacy 6-head worker: per-dim masks from env.action_masks() if present.
            ar_step_masks_np: dict[str, np.ndarray] | None = None
            if use_ar_masks:
                provider = StructuredMaskProvider(
                    env.structured_action_masks(),
                    grid_height=self.grid_height,
                    grid_width=self.grid_width,
                    device=self.device,
                )
                action, w_log_prob, w_value, cond_masks = self.worker.sample_action_with_provider(
                    features, state.goal, provider
                )
                ar_step_masks_np = {k: v.cpu().numpy().squeeze(0) for k, v in cond_masks.items()}
            elif self.autoregressive_worker:
                action, w_log_prob, w_value = self.worker.sample_action(features, state.goal)
            else:
                action, w_log_prob, w_value = self.worker.sample_action(features, state.goal, action_masks=worker_mask_tensors)

        # Step environment
        action_np = action.cpu().numpy()[0]
        next_obs, ext_reward, terminated, truncated, info = env.step(action_np)
        done = terminated or truncated
        # Scale extrinsic rewards before they enter the buffer. Default
        # 1.0 leaves behavior unchanged; setting reward_scale << 1 keeps
        # value-function targets in a numerically sane range when the
        # env's terminal magnitude (e.g. ±5000) would otherwise dwarf
        # the value head's MSE budget.
        if reward_scale != 1.0:
            ext_reward = float(ext_reward) * reward_scale

        # Surface info diagnostics so the training loop can show them.
        for k, v in info.get("reward_breakdown", {}).items():
            state.reward_breakdown[k] = state.reward_breakdown.get(k, 0.0) + float(v)

        # Compute intrinsic reward (with previous obs for combat/capture progress)
        assert state.goal is not None
        goal_np = state.goal.cpu().numpy()[0]
        raw_int_reward = compute_intrinsic_reward(next_obs, goal_np, prev_state=state.obs)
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
            action_masks=step_masks_np,
            masks=ar_step_masks_np,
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
        worker_reward_alpha: float = 0.5,
        reward_scale: float = 1.0,
        intrinsic_reward_scale: float = 1.0,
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
        """
        n_envs = len(envs)
        if n_envs == 0:
            raise ValueError("collect_rollout_vec needs at least one env")

        # AR mode: every env must expose structured_action_masks for masks
        # to be captured. If any env lacks it we fall back to unmasked AR
        # (with a warning, mirroring single-env behavior).
        use_ar_masks = self.autoregressive_worker and all(hasattr(e, "structured_action_masks") for e in envs)
        if self.autoregressive_worker and not use_ar_masks:
            import warnings  # pylint: disable=import-outside-toplevel

            warnings.warn(
                "FeudalRLAgent(autoregressive_worker=True) collect_rollout_vec called with envs "
                "that don't all expose structured_action_masks(); AR sampling will run unmasked.",
                RuntimeWarning,
                stacklevel=2,
            )

        env_supports_masks = all(hasattr(e, "action_masks") for e in envs) and not use_ar_masks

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
        bufs = [FeudalRolloutBuffer(store_masks=use_ar_masks) for _ in range(n_envs)]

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

        for _ in range(n_steps):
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
                    use_ar_masks=use_ar_masks,
                    env_supports_masks=env_supports_masks,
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

        # Per-env finalize + GAE; then concatenate into the merged buffer.
        for buf, state, (last_w, last_m) in zip(bufs, states, last_values):
            buf.finalize()
            buf.compute_advantages(last_w, last_m, gamma, gae_lambda)
            buf.end_reasons = state.end_reasons
            buf.reward_breakdown = state.reward_breakdown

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
    ) -> dict[str, float]:
        """
        Run PPO update for both manager and worker.

        Manager features are extracted once from the pre-update encoder and
        manager PPO epochs run before the worker updates the shared encoder,
        keeping both policies' initial PPO ratios exact (``ratio == 1`` at
        step 0) with zero encoder drift.

        Returns dict of loss metrics.
        """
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
        # Per-dim worker masks: tuple of bool tensors (N, dim_i). These are
        # only used inside the inner training loop where we slice by mini-
        # batch index. None when collect_rollout couldn't capture masks
        # (e.g. test envs without action_masks()).
        if buf.has_action_masks:
            w_masks_t = tuple(torch.as_tensor(m, dtype=torch.bool, device=self.device) for m in buf.w_action_masks)
        else:
            w_masks_t = None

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
                if buf.store_masks:
                    # Autoregressive worker: replay the conditional masks
                    # actually applied at sample time so PPO ratios are
                    # computed under identical mask supports.
                    b_ar_masks = {
                        "atype": torch.as_tensor(buf.w_mask_atype[idx]).to(self.device),
                        "src": torch.as_tensor(buf.w_mask_src[idx]).to(self.device),
                        "unit_type": torch.as_tensor(buf.w_mask_unit_type[idx]).to(self.device),
                        "target": torch.as_tensor(buf.w_mask_target[idx]).to(self.device),
                    }
                    new_lp, entropy, values = self.worker.evaluate_action(features, b_goals, b_actions, masks=b_ar_masks)
                elif self.autoregressive_worker:
                    # Unmasked AR fallback (env lacked structured_action_masks):
                    # AutoregressiveWorkerNetwork takes ``masks=``, not ``action_masks=``.
                    new_lp, entropy, values = self.worker.evaluate_action(features, b_goals, b_actions, masks=None)
                else:
                    b_masks = [m[idx] for m in w_masks_t] if w_masks_t is not None else None
                    new_lp, entropy, values = self.worker.evaluate_action(features, b_goals, b_actions, action_masks=b_masks)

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
        so a loader can reconstruct the agent in the same shape (grid size,
        worker head, manager horizon, fog_of_war) without the caller having to
        remember what the checkpoint was trained with.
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
            "autoregressive_worker": self.autoregressive_worker,
            "hyperparams": {
                "grid_width": self.grid_width,
                "grid_height": self.grid_height,
                "agent_player": self.agent_player,
                "autoregressive_worker": self.autoregressive_worker,
                "manager_horizon": self.manager_horizon,
                "fog_of_war": bool(getattr(self.feature_extractor, "has_visibility", False)),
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

        Refuses to load if the checkpoint was trained with the opposite worker
        head (autoregressive vs legacy 6-head); the state_dicts have
        incompatible shapes and a silent mismatch would misconfigure the agent.
        Restores ``manager_horizon`` (and verifies grid dimensions match) so
        callers don't have to re-set runtime config after loading.
        """
        checkpoint = path if isinstance(path, dict) else torch.load(path, map_location=self.device, weights_only=True)
        ckpt_ar = checkpoint.get("autoregressive_worker")
        if ckpt_ar is not None and ckpt_ar != self.autoregressive_worker:
            raise ValueError(
                f"Checkpoint has autoregressive_worker={ckpt_ar} but agent was constructed "
                f"with autoregressive_worker={self.autoregressive_worker}. Reconstruct the "
                f"agent with the matching flag before loading."
            )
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
        if restore_agent_player and "agent_player" in hp:
            self.agent_player = int(hp["agent_player"])
        return checkpoint.get("training_state")

    def evaluate(self, env, n_episodes: int = 10) -> dict[str, float]:
        """
        Evaluate the agent over n_episodes.

        Returns dict with mean_reward, std_reward, win_rate.
        """
        self.feature_extractor.eval()
        self.manager.eval()
        self.worker.eval()

        rewards = []
        wins = 0

        for _ in range(n_episodes):
            obs, _ = env.reset()
            self.reset_goal()
            ep_reward = 0.0
            done = False
            # Initialize so the post-loop ``info.get("winner")`` lookup is
            # well-defined even if the episode terminates with zero steps
            # (env reset returning ``done=True`` is unusual but possible).
            info: dict = {}

            while not done:
                if self.autoregressive_worker and hasattr(env, "structured_action_masks"):
                    action, _ = self.select_action(obs, deterministic=True, structured_masks=env.structured_action_masks())
                else:
                    masks = env.action_masks() if hasattr(env, "action_masks") else None
                    action, _ = self.select_action(obs, deterministic=True, action_masks=masks)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                done = terminated or truncated

            rewards.append(ep_reward)
            # The env's seat for this episode: with agent_seat="random" it is
            # drawn per reset, so the agent's construction-time seat is not
            # necessarily the one it just played.
            seat = getattr(getattr(env, "unwrapped", env), "agent_player", self.agent_player)
            if info.get("winner") == seat:
                wins += 1

        self.feature_extractor.train()
        self.manager.train()
        self.worker.train()

        rewards_arr = np.array(rewards)
        return {
            "mean_reward": float(rewards_arr.mean()),
            "std_reward": float(rewards_arr.std()),
            "win_rate": wins / max(n_episodes, 1),
        }


def compute_intrinsic_reward(
    next_state: dict[str, np.ndarray],
    goal: np.ndarray,
    prev_state: dict[str, np.ndarray] | None = None,
) -> float:
    """
    Compute intrinsic reward for worker based on goal achievement.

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
