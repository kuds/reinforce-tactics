"""
AlphaZero neural network for Reinforce Tactics.

Dual-head architecture:
- Shared residual CNN backbone that processes the spatial game state
- Policy head: lightweight convolutional policy head (with a global-pooled
  end-turn logit bias) outputting per-cell action logits over either the
  legacy 10-plane layout or the collision-free 18-plane rich layout
  (8 per-unit-type ``create_unit`` planes + separate ``heal`` / ``cure``)
- Value head: outputs a scalar in [-1, 1] estimating the expected outcome

The network consumes the same observation format as StrategyGameEnv (see
``reinforcetactics.rl.observation``): one-hot, agent-relative ``grid`` and
``units`` tensors, optional ``visibility`` planes under fog of war, plus a
small global-features vector. The exact channel counts are pulled from
``rl.observation`` so the network sizes itself correctly if the encoding
ever changes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from reinforcetactics.rl.observation import GLOBAL_FEATURES_DIM, GRID_CHANNELS, UNIT_CHANNELS

# Policy plane counts:
# - Legacy 10-plane layout matches ACTION_KEY_MAP + end_turn at plane 5.
# - Rich 18-plane layout gives each of the 8 unit types its own create_unit
#   plane (0..7) and separates heal (11) from cure (12), with end_turn at 13.
LEGACY_NUM_ACTION_PLANES = 10
RICH_NUM_ACTION_PLANES = 18
LEGACY_END_TURN_PLANE = 5
RICH_END_TURN_PLANE = 13


class ResidualBlock(nn.Module):
    """Pre-activation residual block with batch normalization."""

    def __init__(self, channels: int):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(x))
        out = self.conv1(out)
        out = F.relu(self.bn2(out))
        out = self.conv2(out)
        return out + residual


class AlphaZeroNet(nn.Module):
    """
    AlphaZero-style dual-head network for Reinforce Tactics.

    Architecture:
        Input -> Conv -> N ResidualBlocks -> (PolicyHead, ValueHead)

    By default (``policy_head_type="conv"``), the policy head is fully
    convolutional (``Conv2d(channels, 32, 1) -> BN -> ReLU -> Conv2d(32, P, 1)``)
    plus a small global-pooled bias for the ``end_turn`` slot, avoiding the
    51.2M-parameter dense projection of the legacy ``policy_head_type="fc"``
    layout while preserving translation equivariance and exact output shapes.

    The value head outputs a scalar in [-1, 1] representing the expected
    game outcome from the current player's perspective.
    """

    _SUPPORTED_POLICY_HEADS = ("conv", "fc")

    def __init__(
        self,
        grid_height: int = 20,
        grid_width: int = 20,
        num_action_types: int = LEGACY_NUM_ACTION_PLANES,
        num_res_blocks: int = 6,
        channels: int = 128,
        global_features_dim: int = GLOBAL_FEATURES_DIM,
        grid_channels: int = GRID_CHANNELS,
        unit_channels: int = UNIT_CHANNELS,
        policy_head_type: str = "conv",
        fog_of_war: bool = False,
    ):
        super().__init__()
        if policy_head_type not in self._SUPPORTED_POLICY_HEADS:
            raise ValueError(f"policy_head_type must be one of {self._SUPPORTED_POLICY_HEADS}, got {policy_head_type!r}")

        self.grid_height = grid_height
        self.grid_width = grid_width
        self.num_action_types = num_action_types
        self.num_res_blocks = num_res_blocks
        self.channels = channels
        self.policy_head_type = policy_head_type
        self.fog_of_war = bool(fog_of_war)
        self.action_space_size = num_action_types * grid_width * grid_height
        self.end_turn_plane = RICH_END_TURN_PLANE if num_action_types == RICH_NUM_ACTION_PLANES else LEGACY_END_TURN_PLANE

        # Spatial input = grid one-hot + unit one-hot [+ 2 FOW visibility planes]
        # + global features broadcast to spatial dims.
        n_input_channels = grid_channels + unit_channels + (2 if self.fog_of_war else 0) + global_features_dim
        self.global_features_dim = global_features_dim
        self.grid_channels = grid_channels
        self.unit_channels = unit_channels

        # Initial convolution
        self.input_conv = nn.Sequential(
            nn.Conv2d(n_input_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )

        # Residual tower
        self.res_blocks = nn.Sequential(*[ResidualBlock(channels) for _ in range(num_res_blocks)])

        # Policy head
        if policy_head_type == "conv":
            self.policy_head = nn.Sequential(
                nn.Conv2d(channels, 32, kernel_size=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.Conv2d(32, num_action_types, kernel_size=1),
            )
            self.end_turn_head: nn.Linear | None = nn.Linear(channels, 1)
            self.policy_fc: nn.Linear | None = None
        else:
            # Legacy dense policy head kept solely for loading pre-conv checkpoints.
            self.policy_head = nn.Sequential(
                nn.Conv2d(channels, 32, kernel_size=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(),
            )
            self.end_turn_head = None
            self.policy_fc = nn.Linear(32 * grid_height * grid_width, self.action_space_size)

        # Value head
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(),
        )
        self.value_fc = nn.Sequential(
            nn.Linear(grid_height * grid_width, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Tanh(),
        )

    @staticmethod
    def _visibility_planes(visibility: torch.Tensor) -> torch.Tensor:
        """Encode (B, H, W) visibility {0=unexplored, 1=shrouded, 2=visible} as 2 binary planes."""
        is_explored = (visibility >= 1.0).to(dtype=torch.float32)
        is_visible = (visibility >= 2.0).to(dtype=torch.float32)
        return torch.stack([is_explored, is_visible], dim=-1)

    def forward(
        self,
        grid: torch.Tensor,
        units: torch.Tensor,
        global_features: torch.Tensor,
        visibility: torch.Tensor | None = None,
    ):
        """
        Forward pass.

        Args:
            grid: (B, H, W, GRID_CHANNELS) one-hot terrain + agent-relative
                owner + structure HP tensor.
            units: (B, H, W, UNIT_CHANNELS) one-hot unit type + agent-relative
                owner + HP tensor.
            global_features: (B, GLOBAL_FEATURES_DIM) scalar features.
            visibility: Optional (B, H, W) fog-of-war visibility map used when
                ``self.fog_of_war`` is True.

        Returns:
            policy_logits: (B, action_space_size) raw logits
            value: (B, 1) scalar value in [-1, 1]
        """
        batch_size = grid.shape[0]
        h, w = grid.shape[1], grid.shape[2]

        # Combine spatial features: (B, H, W, C) -> (B, C, H, W)
        planes = [grid, units]
        if self.fog_of_war:
            if visibility is not None:
                vis_planes = self._visibility_planes(visibility).to(device=grid.device, dtype=grid.dtype)
            else:
                vis_planes = torch.ones((batch_size, h, w, 2), device=grid.device, dtype=grid.dtype)
            planes.append(vis_planes)
        spatial = torch.cat(planes, dim=-1).permute(0, 3, 1, 2)

        # Broadcast global features across spatial dims.
        global_expanded = global_features.unsqueeze(-1).unsqueeze(-1)
        global_expanded = global_expanded.expand(batch_size, self.global_features_dim, h, w)

        x = torch.cat([spatial, global_expanded], dim=1)

        # Shared backbone
        x = self.input_conv(x)
        x = self.res_blocks(x)

        # Policy head
        if self.policy_head_type == "conv":
            p = self.policy_head(x)  # (B, num_action_types, H, W)
            if self.end_turn_head is not None and 0 <= self.end_turn_plane < self.num_action_types:
                et_bias = self.end_turn_head(x.mean(dim=(2, 3))).squeeze(-1)  # (B,)
                p = p.clone()
                p[:, self.end_turn_plane, 0, 0] = p[:, self.end_turn_plane, 0, 0] + et_bias
            policy_logits = p.reshape(batch_size, -1)
        else:
            assert self.policy_fc is not None
            p = self.policy_head(x)
            p = p.reshape(batch_size, -1)
            policy_logits = self.policy_fc(p)

        # Value head
        v = self.value_head(x)
        v = v.reshape(batch_size, -1)
        value = self.value_fc(v)

        return policy_logits, value

    def predict(
        self,
        grid: torch.Tensor,
        units: torch.Tensor,
        global_features: torch.Tensor,
        action_mask: torch.Tensor,
        visibility: torch.Tensor | None = None,
    ):
        """
        Predict policy probabilities and value, applying action mask.

        Args:
            grid: (B, H, W, GRID_CHANNELS)
            units: (B, H, W, UNIT_CHANNELS)
            global_features: (B, GLOBAL_FEATURES_DIM)
            action_mask: (B, action_space_size) binary mask of legal actions
            visibility: Optional (B, H, W) visibility map when ``fog_of_war=True``.

        Returns:
            policy_probs: (B, action_space_size) masked & normalized probabilities
            value: (B, 1) scalar value in [-1, 1]
        """
        policy_logits, value = self.forward(grid, units, global_features, visibility=visibility)

        # Per-row safe mask guard so an all-zero row never produces NaN.
        mask_bool = action_mask > 0
        has_any = mask_bool.any(dim=-1, keepdim=True)
        effective_mask = torch.where(has_any, mask_bool, torch.ones_like(mask_bool))
        masked_logits = policy_logits.masked_fill(~effective_mask, -1e8)

        policy_probs = F.softmax(masked_logits, dim=-1)
        return policy_probs, value
