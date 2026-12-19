"""
AlphaZero neural network for Reinforce Tactics.

Dual-head architecture:
- Shared residual CNN backbone that processes the spatial game state
- Policy head: lightweight convolutional policy head (with a global-pooled
  end-turn logit bias) outputting per-cell action logits over the 18-plane
  layout (8 per-unit-type ``create_unit`` planes + separate ``heal`` /
  ``cure``; see ``rl.mcts.RICH_ACTION_PLANE_MAP``)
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

# The policy layout: each of the 8 unit types has its own create_unit plane
# (0..7), heal (11) is separate from cure (12), and end_turn is plane 13.
# This is the only layout. The 10-plane layout it replaced (one shared
# create_unit plane, heal and cure on one plane) and the dense "fc" policy
# head were removed; ``alphazero_trainer.infer_alphazero_arch`` refuses a
# checkpoint saved with either.
RICH_NUM_ACTION_PLANES = 18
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

    The policy head is fully convolutional
    (``Conv2d(channels, 32, 1) -> BN -> ReLU -> Conv2d(32, P, 1)`` with
    ``P = RICH_NUM_ACTION_PLANES``) plus a small global-pooled bias for the
    ``end_turn`` slot, so its size does not depend on the grid.

    The value head outputs a scalar in [-1, 1] representing the expected
    game outcome from the current player's perspective.
    """

    def __init__(
        self,
        grid_height: int = 20,
        grid_width: int = 20,
        num_res_blocks: int = 6,
        channels: int = 128,
        global_features_dim: int = GLOBAL_FEATURES_DIM,
        grid_channels: int = GRID_CHANNELS,
        unit_channels: int = UNIT_CHANNELS,
        fog_of_war: bool = False,
    ):
        super().__init__()

        self.grid_height = grid_height
        self.grid_width = grid_width
        self.num_res_blocks = num_res_blocks
        self.channels = channels
        self.fog_of_war = bool(fog_of_war)
        self.action_space_size = RICH_NUM_ACTION_PLANES * grid_width * grid_height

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
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, RICH_NUM_ACTION_PLANES, kernel_size=1),
        )
        self.end_turn_head = nn.Linear(channels, 1)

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
        p = self.policy_head(x)  # (B, RICH_NUM_ACTION_PLANES, H, W)
        et_bias = self.end_turn_head(x.mean(dim=(2, 3))).squeeze(-1)  # (B,)
        p = p.clone()
        p[:, RICH_END_TURN_PLANE, 0, 0] = p[:, RICH_END_TURN_PLANE, 0, 0] + et_bias
        policy_logits = p.reshape(batch_size, -1)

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
