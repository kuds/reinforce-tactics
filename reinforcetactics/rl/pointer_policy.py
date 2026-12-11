"""Action-conditioned spatial pointer policy for ``flat_discrete`` MaskablePPO.

Standard SB3 ``MultiInputPolicy`` flattens the spatial board through a global
MLP into ``Discrete(max_flat_actions)`` fixed output logits. Because
``flat_discrete`` packs legal actions into variable slot indices ``0..k-1``
depending on the current board state, a fixed linear head suffers from slot
index shifting across turns and maps.

:class:`SpatialPointerPolicy` fixes this by:

1. Encoding the board with a spatial residual CNN (:class:`SpatialResNetBackbone`)
   that preserves per-cell embeddings ``(B, C, H, W)`` alongside a live-cell
   masked-mean/max global summary ``(B, G)`` fused with ``global_features``.
2. Scoring each candidate action slot ``i`` independently via
   :class:`ActionPointerHead`, which gathers the spatial embeddings at the
   action's ``(from_x, from_y)`` and ``(to_x, to_y)`` cells from
   ``obs["action_descriptors"]`` (shape ``(max_flat_actions, 6)``) and fuses
   them with action-type, unit-type, relative displacement, and global context.

This yields exact permutation equivariance over candidate action slots, zero
index-shifting across turns or map sizes (with ``pad_to_size``), and full
compatibility with ``MaskablePPO``, :class:`TurnDiscountedMaskablePPO`,
``SelfPlayEnv``, :class:`ModelBot`, and behavior cloning.
"""

from __future__ import annotations

import importlib
from functools import partial
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium import spaces
from sb3_contrib.common.maskable.distributions import MaskableDistribution
from sb3_contrib.common.maskable.policies import MaskableMultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.type_aliases import PyTorchObs, Schedule

from reinforcetactics.rl.observation import NUM_TILE_TYPES

# Dedicated unit-type embedding slot used for all non-create actions so they
# do not collide with Warrior (index 0) in the descriptor tuple.
_NO_UNIT_TYPE_IDX = 8
_NUM_ACTION_TYPES = 10
_NUM_UNIT_TYPE_SLOTS = 9


def _group_norm_groups(channels: int) -> int:
    """Choose a GroupNorm group count that divides ``channels`` cleanly."""
    for g in (8, 4, 2):
        if channels % g == 0:
            return g
    return 1


class _ResidualBlock(nn.Module):
    """3x3 spatial residual block using GroupNorm (batch-size independent)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = _group_norm_groups(channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, channels)

    def forward(self, x: torch.Tensor, live_mask: torch.Tensor) -> torch.Tensor:
        residual = x
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.silu(h + residual) * live_mask


class SpatialResNetBackbone(BaseFeaturesExtractor):
    """Residual CNN encoder producing both a per-cell feature map and global context.

    Reads ``grid`` ``(H, W, C_g)``, ``units`` ``(H, W, C_u)``,
    ``global_features`` ``(G_in,)``, and optional ``visibility`` ``(H, W)``
    (fog of war). Padded cells (identifiable by all-zero tile-type one-hots in
    ``grid[..., :NUM_TILE_TYPES]``) are masked out after every spatial block
    and excluded from global mean/max pooling.
    """

    _coords: torch.Tensor

    def __init__(
        self,
        observation_space: spaces.Dict,
        channels: int = 64,
        num_res_blocks: int = 4,
        global_hidden_dim: int = 128,
        coord_conv: bool = True,
    ) -> None:
        if not isinstance(observation_space, spaces.Dict):
            raise TypeError(f"SpatialResNetBackbone requires a Dict observation_space, got {type(observation_space).__name__}")
        for required in ("grid", "units", "global_features"):
            if required not in observation_space.spaces:
                raise ValueError(f"SpatialResNetBackbone requires {required!r} in observation_space")

        super().__init__(observation_space, features_dim=int(global_hidden_dim))

        grid_shape = observation_space.spaces["grid"].shape
        units_shape = observation_space.spaces["units"].shape
        global_shape = observation_space.spaces["global_features"].shape
        if grid_shape is None or len(grid_shape) != 3 or units_shape is None or len(units_shape) != 3:
            raise ValueError(f"Expected 3D grid/units spaces, got grid={grid_shape}, units={units_shape}")
        if global_shape is None or len(global_shape) != 1:
            raise ValueError(f"Expected 1D global_features space, got {global_shape}")

        self.grid_height = int(grid_shape[0])
        self.grid_width = int(grid_shape[1])
        self.channels = int(channels)
        self.num_res_blocks = int(num_res_blocks)
        self.global_hidden_dim = int(global_hidden_dim)
        self.coord_conv = bool(coord_conv)
        self.has_visibility = "visibility" in observation_space.spaces

        grid_ch = int(grid_shape[2])
        units_ch = int(units_shape[2])
        global_in = int(global_shape[0])

        in_channels = grid_ch + units_ch + global_in
        if self.has_visibility:
            in_channels += 3
        if self.coord_conv:
            in_channels += 2

        self.stem_conv = nn.Conv2d(in_channels, self.channels, kernel_size=3, padding=1, bias=False)
        self.stem_norm = nn.GroupNorm(_group_norm_groups(self.channels), self.channels)
        self.res_blocks = nn.ModuleList([_ResidualBlock(self.channels) for _ in range(self.num_res_blocks)])

        self.global_fc = nn.Linear(2 * self.channels + global_in, self.global_hidden_dim)
        self.global_norm = nn.LayerNorm(self.global_hidden_dim)

        if self.coord_conv:
            ys = torch.linspace(-1.0, 1.0, steps=self.grid_height) if self.grid_height > 1 else torch.zeros(1)
            xs = torch.linspace(-1.0, 1.0, steps=self.grid_width) if self.grid_width > 1 else torch.zeros(1)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            coords = torch.stack([xx, yy], dim=0).unsqueeze(0)  # (1, 2, H, W)
            self.register_buffer("_coords", coords, persistent=False)

    def forward_spatial(self, observations: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode observations into ``(spatial_map (B, C, H, W), global_ctx (B, G))``."""
        grid = observations["grid"].float()  # (B, H, W, C_g)
        units = observations["units"].float()  # (B, H, W, C_u)
        global_feat = observations["global_features"].float()  # (B, G_in)

        batch_size, height, width, _ = grid.shape
        # Real cells have a one-hot tile type in grid[..., :NUM_TILE_TYPES];
        # zero-padded cells sum to 0.
        live_mask = (grid[..., :NUM_TILE_TYPES].sum(dim=-1) > 0.5).to(dtype=grid.dtype).unsqueeze(1)  # (B, 1, H, W)

        planes: list[torch.Tensor] = [
            grid.permute(0, 3, 1, 2),
            units.permute(0, 3, 1, 2),
            global_feat.unsqueeze(-1).unsqueeze(-1).expand(batch_size, -1, height, width),
        ]
        if self.has_visibility:
            vis = observations["visibility"].to(dtype=torch.long)  # (B, H, W) in {0, 1, 2}
            vis_onehot = torch.stack(
                [
                    (vis == 0).to(dtype=grid.dtype),
                    (vis == 1).to(dtype=grid.dtype),
                    (vis == 2).to(dtype=grid.dtype),
                ],
                dim=1,
            )
            planes.append(vis_onehot)
        if self.coord_conv:
            coords = self._coords.to(device=grid.device, dtype=grid.dtype).expand(batch_size, -1, -1, -1)
            planes.append(coords)

        x = torch.cat(planes, dim=1) * live_mask
        h = F.silu(self.stem_norm(self.stem_conv(x))) * live_mask
        for block in self.res_blocks:
            h = block(h, live_mask)

        live_count = live_mask.sum(dim=(2, 3))  # (B, 1)
        mean_pool = (h * live_mask).sum(dim=(2, 3)) / live_count.clamp(min=1.0)
        masked_h = h.masked_fill(live_mask < 0.5, -1e9)
        max_pool = masked_h.amax(dim=(2, 3))
        max_pool = torch.where(live_count > 0.5, max_pool, torch.zeros_like(max_pool))

        pooled = torch.cat([mean_pool, max_pool, global_feat], dim=-1)
        global_ctx = F.silu(self.global_norm(self.global_fc(pooled)))
        return h, global_ctx

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return global context vector (satisfies SB3 ``BaseFeaturesExtractor``)."""
        _, global_ctx = self.forward_spatial(observations)
        return global_ctx


class ActionPointerHead(nn.Module):
    """Permutation-equivariant candidate-action scorer over spatial embeddings.

    Each candidate slot ``a`` carries a 6-integer descriptor
    ``[action_type, unit_type, from_x, from_y, to_x, to_y]``.

    To avoid spurious spatial coupling:

    * ``end_turn`` (``action_type == 5``) masks out both source and target
      spatial gathers and relative displacement, scoring purely from global
      board context and the ``end_turn`` embedding.
    * ``create_unit`` (``action_type == 0``) masks out source gather and
      relative displacement, gathering only the target spawn-building cell
      alongside the requested ``unit_type`` embedding.
    * All non-create actions map ``unit_type`` to a dedicated "none" embedding
      slot (index 8) rather than Warrior (index 0).
    """

    def __init__(
        self,
        channels: int,
        global_dim: int,
        action_hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        hidden = int(action_hidden_dim)
        mid = max(hidden // 2, 16)

        # Pre-project spatial features via 1x1 convs ONCE per board (H*W cells)
        # before gathering per action (up to max_flat_actions slots).
        self.src_conv = nn.Conv2d(channels, hidden, kernel_size=1, bias=False)
        self.tgt_conv = nn.Conv2d(channels, hidden, kernel_size=1, bias=False)
        self.global_proj = nn.Linear(global_dim, hidden)
        self.atype_embed = nn.Embedding(_NUM_ACTION_TYPES, hidden)
        self.utype_embed = nn.Embedding(_NUM_UNIT_TYPE_SLOTS, hidden)
        self.rel_proj = nn.Linear(3, hidden, bias=False)

        self.norm = nn.LayerNorm(hidden)
        self.hidden_proj = nn.Linear(hidden, mid)
        self.out_proj = nn.Linear(mid, 1)

    def forward(
        self,
        spatial_map: torch.Tensor,
        global_ctx: torch.Tensor,
        descriptors: torch.Tensor,
        action_masks: np.ndarray | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute per-candidate logits of shape ``(B, max_flat_actions)``.

        When ``action_masks`` is provided, only legal slots (``mask == True``)
        are gathered and passed through the MLP; masked-out padding slots are
        left at ``0.0`` (and subsequently masked to ``-inf`` by the categorical
        distribution). This yields identical legal logits and gradients while
        avoiding wasted compute on padded slots.
        """
        batch_size, _, height, width = spatial_map.shape
        n_actions = descriptors.shape[1]

        src_proj = self.src_conv(spatial_map)  # (B, D, H, W)
        tgt_proj = self.tgt_conv(spatial_map)  # (B, D, H, W)
        g_proj = self.global_proj(global_ctx)  # (B, D)

        if action_masks is not None:
            mask_t = torch.as_tensor(action_masks, device=descriptors.device, dtype=torch.bool)
            if mask_t.ndim == 1:
                mask_t = mask_t.unsqueeze(0)
            if mask_t.shape == (batch_size, n_actions):
                b_idx, a_idx = torch.nonzero(mask_t, as_tuple=True)
                if b_idx.numel() == 0:
                    return spatial_map.new_zeros((batch_size, n_actions))

                desc = descriptors[b_idx, a_idx].to(dtype=torch.long)  # (M, 6)
                atype = desc[:, 0].clamp(0, _NUM_ACTION_TYPES - 1)
                utype = desc[:, 1].clamp(0, 7)
                fx = desc[:, 2].clamp(0, width - 1)
                fy = desc[:, 3].clamp(0, height - 1)
                tx = desc[:, 4].clamp(0, width - 1)
                ty = desc[:, 5].clamp(0, height - 1)

                src_h = src_proj[b_idx, :, fy, fx]  # (M, D)
                tgt_h = tgt_proj[b_idx, :, ty, tx]  # (M, D)

                has_src = ((atype != 0) & (atype != 5)).unsqueeze(-1).to(dtype=src_h.dtype)
                has_tgt = (atype != 5).unsqueeze(-1).to(dtype=tgt_h.dtype)

                src_h = src_h * has_src
                tgt_h = tgt_h * has_tgt

                e_atype = self.atype_embed(atype)
                eff_utype = torch.where(atype == 0, utype, torch.full_like(utype, _NO_UNIT_TYPE_IDX))
                e_utype = self.utype_embed(eff_utype)

                dx = (tx - fx).to(dtype=src_h.dtype) / float(max(width - 1, 1))
                dy = (ty - fy).to(dtype=src_h.dtype) / float(max(height - 1, 1))
                dist = ((tx - fx).abs() + (ty - fy).abs()).to(dtype=src_h.dtype) / float(max(width + height - 2, 1))
                rel_h = self.rel_proj(torch.stack([dx, dy, dist], dim=-1)) * has_src

                h = src_h + tgt_h + g_proj[b_idx] + e_atype + e_utype + rel_h
                h = F.silu(self.norm(h))
                h = F.silu(self.hidden_proj(h))
                valid_logits = self.out_proj(h).squeeze(-1)  # (M,)

                logits = torch.zeros((batch_size, n_actions), device=spatial_map.device, dtype=valid_logits.dtype)
                return logits.index_put((b_idx, a_idx), valid_logits)

        desc = descriptors.to(dtype=torch.long)
        atype = desc[..., 0].clamp(0, _NUM_ACTION_TYPES - 1)
        utype = desc[..., 1].clamp(0, 7)
        fx = desc[..., 2].clamp(0, width - 1)
        fy = desc[..., 3].clamp(0, height - 1)
        tx = desc[..., 4].clamp(0, width - 1)
        ty = desc[..., 5].clamp(0, height - 1)

        hidden = src_proj.shape[1]
        src_flat = src_proj.permute(0, 2, 3, 1).reshape(batch_size, height * width, hidden)
        tgt_flat = tgt_proj.permute(0, 2, 3, 1).reshape(batch_size, height * width, hidden)

        src_idx = (fy * width + fx).unsqueeze(-1).expand(batch_size, n_actions, hidden)
        tgt_idx = (ty * width + tx).unsqueeze(-1).expand(batch_size, n_actions, hidden)

        src_h = torch.gather(src_flat, 1, src_idx)
        tgt_h = torch.gather(tgt_flat, 1, tgt_idx)

        has_src = ((atype != 0) & (atype != 5)).unsqueeze(-1).to(dtype=src_h.dtype)
        has_tgt = (atype != 5).unsqueeze(-1).to(dtype=tgt_h.dtype)

        src_h = src_h * has_src
        tgt_h = tgt_h * has_tgt

        e_atype = self.atype_embed(atype)
        eff_utype = torch.where(atype == 0, utype, torch.full_like(utype, _NO_UNIT_TYPE_IDX))
        e_utype = self.utype_embed(eff_utype)

        dx = (tx - fx).to(dtype=src_h.dtype) / float(max(width - 1, 1))
        dy = (ty - fy).to(dtype=src_h.dtype) / float(max(height - 1, 1))
        dist = ((tx - fx).abs() + (ty - fy).abs()).to(dtype=src_h.dtype) / float(max(width + height - 2, 1))
        rel_h = self.rel_proj(torch.stack([dx, dy, dist], dim=-1)) * has_src

        g_h = g_proj.unsqueeze(1)
        h = src_h + tgt_h + g_h + e_atype + e_utype + rel_h
        h = F.silu(self.norm(h))
        h = F.silu(self.hidden_proj(h))
        return self.out_proj(h).squeeze(-1)


class SpatialPointerPolicy(MaskableMultiInputActorCriticPolicy):
    """MaskablePPO actor-critic policy with a spatial ResNet and pointer action head.

    Requires ``action_space`` to be ``Discrete(max_flat_actions)`` and
    ``observation_space`` to be a ``Dict`` containing ``grid``, ``units``,
    ``global_features``, and ``action_descriptors`` (enabled via
    ``StrategyGameEnv(action_space_type="flat_discrete", include_action_descriptors=True)``).
    """

    def __init__(
        self,
        observation_space: spaces.Dict,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        net_arch: list[int] | dict[str, list[int]] | None = None,
        activation_fn: type[nn.Module] = nn.SiLU,
        ortho_init: bool = True,
        features_extractor_class: type[BaseFeaturesExtractor] = SpatialResNetBackbone,
        features_extractor_kwargs: dict[str, Any] | None = None,
        share_features_extractor: bool = True,
        normalize_images: bool = False,
        optimizer_class: type[torch.optim.Optimizer] = torch.optim.Adam,
        optimizer_kwargs: dict[str, Any] | None = None,
        *,
        channels: int = 64,
        num_res_blocks: int = 4,
        global_hidden_dim: int = 128,
        action_hidden_dim: int = 64,
        coord_conv: bool = True,
    ) -> None:
        if not isinstance(observation_space, spaces.Dict) or "action_descriptors" not in observation_space.spaces:
            raise ValueError(
                "SpatialPointerPolicy requires observation_space to contain 'action_descriptors'. "
                "Set env.include_action_descriptors=True (with action_space_type='flat_discrete')."
            )
        if not isinstance(action_space, spaces.Discrete):
            raise ValueError(f"SpatialPointerPolicy requires a Discrete (flat_discrete) action_space, got {action_space!r}")

        self.channels = int(channels)
        self.num_res_blocks = int(num_res_blocks)
        self.global_hidden_dim = int(global_hidden_dim)
        self.action_hidden_dim = int(action_hidden_dim)
        self.coord_conv = bool(coord_conv)

        fe_kwargs = dict(features_extractor_kwargs or {})
        fe_kwargs.setdefault("channels", self.channels)
        fe_kwargs.setdefault("num_res_blocks", self.num_res_blocks)
        fe_kwargs.setdefault("global_hidden_dim", self.global_hidden_dim)
        fe_kwargs.setdefault("coord_conv", self.coord_conv)

        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            lr_schedule=lr_schedule,
            net_arch=net_arch,
            activation_fn=activation_fn,
            ortho_init=ortho_init,
            features_extractor_class=features_extractor_class,
            features_extractor_kwargs=fe_kwargs,
            share_features_extractor=share_features_extractor,
            normalize_images=normalize_images,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
        )

    def _build(self, lr_schedule: Schedule) -> None:
        """Build pointer actor head, value MLP head, orthogonal init, and optimizer."""
        self.pointer_head = ActionPointerHead(
            channels=self.channels,
            global_dim=self.global_hidden_dim,
            action_hidden_dim=self.action_hidden_dim,
        )

        # Build critic head from net_arch["vf"] if provided, else one hidden layer.
        if isinstance(self.net_arch, dict) and "vf" in self.net_arch:
            vf_dims = list(self.net_arch["vf"])
        elif isinstance(self.net_arch, list):
            vf_dims = list(self.net_arch)
        else:
            vf_dims = [self.global_hidden_dim]

        vf_layers: list[nn.Module] = []
        last_dim = self.global_hidden_dim
        for dim in vf_dims:
            vf_layers.append(nn.Linear(last_dim, int(dim)))
            vf_layers.append(self.activation_fn())
            last_dim = int(dim)
        self.value_mlp = nn.Sequential(*vf_layers)
        self.value_net = nn.Linear(last_dim, 1)

        if self.ortho_init:
            backbone_modules: list[nn.Module] = [self.pi_features_extractor]
            if not self.share_features_extractor:
                backbone_modules.append(self.vf_features_extractor)
            for mod in backbone_modules:
                mod.apply(partial(self.init_weights, gain=np.sqrt(2)))
            self.pointer_head.apply(partial(self.init_weights, gain=np.sqrt(2)))
            self.pointer_head.out_proj.apply(partial(self.init_weights, gain=0.01))
            self.value_mlp.apply(partial(self.init_weights, gain=np.sqrt(2)))
            self.value_net.apply(partial(self.init_weights, gain=1.0))

        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),  # type: ignore[call-arg]
            **self.optimizer_kwargs,
        )

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(
            {
                "share_features_extractor": self.share_features_extractor,
                "normalize_images": self.normalize_images,
                "channels": self.channels,
                "num_res_blocks": self.num_res_blocks,
                "global_hidden_dim": self.global_hidden_dim,
                "action_hidden_dim": self.action_hidden_dim,
                "coord_conv": self.coord_conv,
            }
        )
        return data

    def _encode(self, obs: PyTorchObs, extractor: BaseFeaturesExtractor) -> tuple[torch.Tensor, torch.Tensor]:
        assert isinstance(obs, dict)
        assert isinstance(extractor, SpatialResNetBackbone)
        return extractor.forward_spatial(obs)

    def _distribution_from_spatial(
        self,
        spatial_map: torch.Tensor,
        global_ctx: torch.Tensor,
        obs: PyTorchObs,
        action_masks: np.ndarray | torch.Tensor | None = None,
    ) -> MaskableDistribution:
        assert isinstance(obs, dict)
        logits = self.pointer_head(spatial_map, global_ctx, obs["action_descriptors"], action_masks=action_masks)
        distribution = self.action_dist.proba_distribution(action_logits=logits)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        return distribution

    def forward(  # type: ignore[override]
        self,
        obs: PyTorchObs,
        deterministic: bool = False,
        action_masks: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.share_features_extractor:
            spatial_map, global_ctx = self._encode(obs, self.features_extractor)
            vf_ctx = global_ctx
        else:
            spatial_map, global_ctx = self._encode(obs, self.pi_features_extractor)
            _, vf_ctx = self._encode(obs, self.vf_features_extractor)

        values = self.value_net(self.value_mlp(vf_ctx))
        distribution = self._distribution_from_spatial(spatial_map, global_ctx, obs, action_masks)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))  # type: ignore[misc]
        return actions, values, log_prob

    def evaluate_actions(  # type: ignore[override]
        self,
        obs: PyTorchObs,
        actions: torch.Tensor,
        action_masks: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self.share_features_extractor:
            spatial_map, global_ctx = self._encode(obs, self.features_extractor)
            vf_ctx = global_ctx
        else:
            spatial_map, global_ctx = self._encode(obs, self.pi_features_extractor)
            _, vf_ctx = self._encode(obs, self.vf_features_extractor)

        distribution = self._distribution_from_spatial(spatial_map, global_ctx, obs, action_masks)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(self.value_mlp(vf_ctx))
        return values, log_prob, distribution.entropy()

    def get_distribution(
        self,
        obs: PyTorchObs,
        action_masks: np.ndarray | None = None,
    ) -> MaskableDistribution:
        spatial_map, global_ctx = self._encode(obs, self.pi_features_extractor)
        return self._distribution_from_spatial(spatial_map, global_ctx, obs, action_masks)

    def predict_values(self, obs: PyTorchObs) -> torch.Tensor:
        _, vf_ctx = self._encode(obs, self.vf_features_extractor)
        return self.value_net(self.value_mlp(vf_ctx))


KNOWN_POLICY_ALIASES: dict[str, type[MaskableMultiInputActorCriticPolicy]] = {
    "SpatialPointerPolicy": SpatialPointerPolicy,
}
BUILTIN_SB3_POLICIES: tuple[str, ...] = ("MultiInputPolicy", "MlpPolicy", "CnnPolicy")


def resolve_policy_spec(policy: str | type) -> str | type:
    """Resolve a ``ppo.policy`` config value into an SB3 policy name or class.

    Accepts built-in SB3 policy names (``"MultiInputPolicy"``), short aliases
    (``"SpatialPointerPolicy"``), dotted import paths
    (``"pkg.module.PolicyClass"``), or already-resolved policy classes.
    """
    if not isinstance(policy, str):
        return policy
    if policy in BUILTIN_SB3_POLICIES:
        return policy
    if policy in KNOWN_POLICY_ALIASES:
        return KNOWN_POLICY_ALIASES[policy]
    if "." in policy:
        module_path, attr = policy.rsplit(".", 1)
        module = importlib.import_module(module_path)
        return getattr(module, attr)
    valid = (*BUILTIN_SB3_POLICIES, *KNOWN_POLICY_ALIASES)
    raise ValueError(f"Unknown ppo.policy {policy!r}; expected one of {valid} or a dotted 'pkg.module.Class' path")


def policy_requires_action_descriptors(policy: str | type) -> bool:
    """Return True when ``policy`` expects ``obs['action_descriptors']``."""
    if isinstance(policy, str):
        if policy in BUILTIN_SB3_POLICIES:
            return False
        if policy in KNOWN_POLICY_ALIASES:
            return issubclass(KNOWN_POLICY_ALIASES[policy], SpatialPointerPolicy)
        if policy.endswith(".SpatialPointerPolicy"):
            return True
        if "." in policy:
            resolved = resolve_policy_spec(policy)
            return isinstance(resolved, type) and issubclass(resolved, SpatialPointerPolicy)
        return False
    return isinstance(policy, type) and issubclass(policy, SpatialPointerPolicy)
