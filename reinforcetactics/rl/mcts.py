"""
Monte Carlo Tree Search (MCTS) for AlphaZero-style planning.

Uses a neural network to guide tree search with the PUCT selection formula.
Handles the multi-action-per-turn nature of Reinforce Tactics by treating
each individual action (including end_turn) as a tree edge.

Key design decisions:
- Each legal action gets a collision-free canonical ``ActionKey`` edge in
  the search tree (distinguishing all 8 unit types on ``create_unit``,
  separating ``heal`` from ``cure``, and preserving distinct source units
  targeting the same tile), mapped onto either the rich 18-plane policy
  layout or the legacy 10-plane layout.
- Cloned search states are re-seeded with an independent search RNG so MCTS
  never peeks at the live game's future combat rolls, and hidden enemy units
  / unexplored structure owners are scrubbed under fog of war.
- Supports optional tree reuse (``reuse_tree=True`` / ``advance_root``) and
  batched leaf evaluation with virtual loss (``eval_batch_size > 1``).
"""

import logging
import math
import random
from collections import Counter
from typing import Any, Optional

import numpy as np
import torch

from reinforcetactics.rl.alphazero_net import (
    LEGACY_END_TURN_PLANE,
    LEGACY_NUM_ACTION_PLANES,
    RICH_END_TURN_PLANE,
    RICH_NUM_ACTION_PLANES,
)
from reinforcetactics.rl.gym_env import ACTION_KEY_MAP, UNIT_TYPE_TO_IDX, _action_pos, build_per_dim_masks
from reinforcetactics.rl.observation import build_observation

logger = logging.getLogger(__name__)

# Rich 18-plane layout:
#   0..7:  create_unit (one plane per unit type in ALL_UNIT_TYPES order)
#   8:     move
#   9:     attack
#   10:    seize
#   11:    heal
#   12:    cure
#   13:    end_turn (canonical at (0, 0))
#   14:    paralyze
#   15:    haste
#   16:    defence_buff
#   17:    attack_buff
RICH_ACTION_PLANE_MAP: dict[str, int] = {
    "move": 8,
    "attack": 9,
    "seize": 10,
    "heal": 11,
    "cure": 12,
    "end_turn": RICH_END_TURN_PLANE,
    "paralyze": 14,
    "haste": 15,
    "defence_buff": 16,
    "attack_buff": 17,
}

ActionKey = tuple[Any, ...]


def end_turn_flat_index(grid_width: int, grid_height: int, num_action_types: int = LEGACY_NUM_ACTION_PLANES) -> int:
    """Return the canonical flat action index for ``end_turn``."""
    plane = RICH_END_TURN_PLANE if num_action_types == RICH_NUM_ACTION_PLANES else LEGACY_END_TURN_PLANE
    return plane * grid_width * grid_height


def _action_plane(key: str, action: dict[str, Any], num_action_types: int) -> int:
    """Map a legal action to its spatial policy plane index."""
    if num_action_types == RICH_NUM_ACTION_PLANES:
        if key == "create_unit":
            return UNIT_TYPE_TO_IDX.get(str(action.get("unit_type", "W")), 0)
        return RICH_ACTION_PLANE_MAP[key]
    if key == "end_turn":
        return LEGACY_END_TURN_PLANE
    return ACTION_KEY_MAP[key][0]


def _make_action_key(key: str, action: dict[str, Any], src_fields: Any, tgt_fields: Any) -> ActionKey:
    """Build a collision-free hashable key for a legal action."""
    if key == "end_turn":
        return ("end_turn",)
    tx, ty = _action_pos(action, tgt_fields)
    if key == "create_unit":
        return ("create_unit", str(action.get("unit_type", "W")), tx, ty)
    if src_fields is not None:
        sx, sy = _action_pos(action, src_fields)
    else:
        sx, sy = tx, ty
    return (key, sx, sy, tx, ty)


def _clone_state_for_mcts(
    game_state,
    search_rng: random.Random,
    *,
    sanitize_fog_for_player: int | None = None,
):
    """Clone ``game_state`` safely for MCTS simulation.

    Always re-seeds ``clone.rng`` from ``search_rng`` so tree search never
    peeks at the live game's future combat RNG rolls (e.g. Rogue evade).
    When ``fog_of_war`` is active and ``sanitize_fog_for_player`` is provided,
    strips hidden enemy units and replaces non-visible structure states with
    what ``sanitize_fog_for_player`` has observed so search stays strictly
    within the player's information set.
    """
    clone = game_state.clone_for_search()
    clone.rng = random.Random(search_rng.getrandbits(64))
    clone.seed = None

    if sanitize_fog_for_player is not None and getattr(clone, "fog_of_war", False):
        player = sanitize_fog_for_player
        # Remove enemy units that are not currently visible to ``player``.
        visible_units = []
        for unit in clone.units:
            if unit.player == player or clone.are_allies(player, unit.player):
                visible_units.append(unit)
            elif clone.fog.is_visible(unit.x, unit.y, player):
                visible_units.append(unit)
        clone.units = visible_units

        # Scrub non-visible structures to ``player``'s last known state.
        for row in clone.grid.tiles:
            for tile in row:
                if not tile.is_capturable():
                    continue
                if clone.fog.is_visible(tile.x, tile.y, player):
                    continue
                known = clone.fog.known_structure(player, tile.x, tile.y)
                if known is not None:
                    tile.player = known.owner
                    if known.health is not None:
                        tile.health = known.health
                else:
                    tile.player = None
                    if tile.max_health is not None:
                        tile.health = tile.max_health

        clone._invalidate_cache()

    return clone


class MCTSNode:
    """
    A node in the MCTS tree.

    Each node represents a game state. Edges to children represent collision-free
    legal actions (keyed by ``ActionKey``), while ``action`` records the
    corresponding flat policy index for policy-target aggregation.
    """

    __slots__ = [
        "parent",
        "action",
        "action_key",
        "children",
        "visit_count",
        "value_sum",
        "prior",
        "base_prior",
        "virtual_loss_count",
        "game_state",
        "player",
        "is_terminal",
        "failed_action",
        "_legal_actions_cache",
        "_legal_entries_cache",
        "_action_info",
    ]

    def __init__(
        self,
        game_state,
        parent: Optional["MCTSNode"] = None,
        action: int | None = None,
        prior: float = 0.0,
        action_key: ActionKey | None = None,
    ):
        self.parent = parent
        self.action = action  # flat policy index that led to this node
        self.action_key = action_key  # collision-free structured key
        self.children: dict[ActionKey, MCTSNode] = {}  # action_key -> child node
        self.visit_count: int = 0
        self.value_sum: float = 0.0
        self.prior: float = prior
        self.base_prior: float = prior
        self.virtual_loss_count: int = 0
        self.game_state = game_state
        self.player: int = game_state.current_player if game_state else 0
        self.is_terminal: bool = game_state.game_over if game_state else False
        self.failed_action: bool = False
        self._legal_actions_cache: dict[int, dict] | None = None
        self._legal_entries_cache: list[tuple[ActionKey, int, dict]] | None = None
        self._action_info: dict[str, Any] | None = None

    @property
    def q_value(self) -> float:
        """Mean action value Q = W / N."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    @property
    def is_expanded(self) -> bool:
        return len(self.children) > 0

    def get_legal_action_entries(
        self,
        grid_width: int,
        grid_height: int,
        num_action_types: int = LEGACY_NUM_ACTION_PLANES,
    ) -> list[tuple[ActionKey, int, dict[str, Any]]]:
        """Return all legal actions as collision-free ``(action_key, flat_idx, info)`` tuples.

        Preserves every unit type on ``create_unit``, distinguishes ``cure`` from
        ``heal``, and keeps every legal source unit targeting the same cell.
        """
        if self._legal_entries_cache is not None:
            return self._legal_entries_cache

        legal_actions = self.game_state.get_legal_actions(player=self.player)
        area = grid_width * grid_height
        entries: list[tuple[ActionKey, int, dict[str, Any]]] = []
        seen_keys: set[ActionKey] = set()

        for key, (_legacy_idx, src_fields, tgt_fields) in ACTION_KEY_MAP.items():
            for action in legal_actions.get(key, []):
                tx, ty = _action_pos(action, tgt_fields)
                if not (0 <= tx < grid_width and 0 <= ty < grid_height):
                    continue
                akey = _make_action_key(key, action, src_fields, tgt_fields)
                if akey in seen_keys:
                    continue
                seen_keys.add(akey)
                plane = _action_plane(key, action, num_action_types)
                flat_idx = plane * area + ty * grid_width + tx
                entries.append((akey, flat_idx, {"key": key, "action": action}))

        # End turn is always legal at the canonical (0, 0) index of the end-turn plane.
        et_idx = end_turn_flat_index(grid_width, grid_height, num_action_types)
        entries.append((("end_turn",), et_idx, {"key": "end_turn", "action": {}}))

        self._legal_entries_cache = entries
        return entries

    def get_legal_flat_actions(
        self,
        grid_width: int,
        grid_height: int,
        num_action_types: int = LEGACY_NUM_ACTION_PLANES,
    ) -> dict[int, dict]:
        """
        Get legal actions mapped to flat action indices.

        Returns:
            Dict mapping flat_index -> first legal action dict for that index.
            Each action dict has 'key' (action type string) and 'action' (details).
        """
        if self._legal_actions_cache is not None:
            return self._legal_actions_cache

        flat_map: dict[int, dict] = {}
        for _akey, flat_idx, info in self.get_legal_action_entries(grid_width, grid_height, num_action_types=num_action_types):
            if flat_idx not in flat_map:
                flat_map[flat_idx] = info

        self._legal_actions_cache = flat_map
        return flat_map


def _find_unit_at(game_state, x: int, y: int):
    """Find a unit at the given position in the game state."""
    for unit in game_state.units:
        if unit.x == x and unit.y == y:
            return unit
    return None


def _resolve_action_refs(game_state, action_key: str, action_data: dict) -> dict:
    """Re-resolve unit/tile references to point to objects in the given game state.

    After cloning, action_data still references objects from the original state.
    This function creates a new action_data dict with references resolved against
    the new (cloned) game state.
    """
    if action_key in ("create_unit", "end_turn"):
        return dict(action_data)

    resolved = dict(action_data)

    if action_key == "move":
        unit = _find_unit_at(game_state, action_data["unit"].x, action_data["unit"].y)
        if unit is None:
            raise ValueError(f"Cannot resolve unit at ({action_data['unit'].x}, {action_data['unit'].y})")
        resolved["unit"] = unit

    elif action_key == "attack":
        attacker = _find_unit_at(game_state, action_data["attacker"].x, action_data["attacker"].y)
        target = _find_unit_at(game_state, action_data["target"].x, action_data["target"].y)
        if attacker is None or target is None:
            raise ValueError("Cannot resolve attacker or target for attack action")
        resolved["attacker"] = attacker
        resolved["target"] = target

    elif action_key == "seize":
        unit = _find_unit_at(game_state, action_data["unit"].x, action_data["unit"].y)
        if unit is None:
            raise ValueError("Cannot resolve unit for seize action")
        resolved["unit"] = unit
        tile = game_state.grid.get_tile(action_data["tile"].x, action_data["tile"].y)
        resolved["tile"] = tile

    elif action_key == "heal":
        healer = _find_unit_at(game_state, action_data["healer"].x, action_data["healer"].y)
        target = _find_unit_at(game_state, action_data["target"].x, action_data["target"].y)
        if healer is None or target is None:
            raise ValueError("Cannot resolve healer or target for heal action")
        resolved["healer"] = healer
        resolved["target"] = target

    elif action_key == "cure":
        curer = _find_unit_at(game_state, action_data["curer"].x, action_data["curer"].y)
        target = _find_unit_at(game_state, action_data["target"].x, action_data["target"].y)
        if curer is None or target is None:
            raise ValueError("Cannot resolve curer or target for cure action")
        resolved["curer"] = curer
        resolved["target"] = target

    elif action_key == "paralyze":
        paralyzer = _find_unit_at(game_state, action_data["paralyzer"].x, action_data["paralyzer"].y)
        target = _find_unit_at(game_state, action_data["target"].x, action_data["target"].y)
        if paralyzer is None or target is None:
            raise ValueError("Cannot resolve paralyzer or target for paralyze action")
        resolved["paralyzer"] = paralyzer
        resolved["target"] = target

    elif action_key in ("haste", "defence_buff", "attack_buff"):
        sorcerer = _find_unit_at(game_state, action_data["sorcerer"].x, action_data["sorcerer"].y)
        target = _find_unit_at(game_state, action_data["target"].x, action_data["target"].y)
        if sorcerer is None or target is None:
            raise ValueError(f"Cannot resolve sorcerer or target for {action_key} action")
        resolved["sorcerer"] = sorcerer
        resolved["target"] = target

    return resolved


def _execute_action_on_state(game_state, action_key: str, action_data: dict) -> bool:
    """Execute a structured action on a game state (mutates in place).

    Returns True iff the engine accepted and executed the action.
    """
    result = game_state.apply_action(action_key, action_data)
    return bool(result.accepted)


def _build_flat_action_mask(
    game_state,
    grid_width: int,
    grid_height: int,
    num_action_types: int = LEGACY_NUM_ACTION_PLANES,
) -> np.ndarray:
    """Build a flat binary mask over ``num_action_types * grid_width * grid_height``."""
    area = grid_width * grid_height
    if num_action_types == LEGACY_NUM_ACTION_PLANES:
        mask, *_ = build_per_dim_masks(
            game_state,
            grid_width,
            grid_height,
            flat_action_size=num_action_types * area,
        )
        return mask

    mask = np.zeros(num_action_types * area, dtype=np.float32)
    legal_actions = game_state.get_legal_actions(player=game_state.current_player)
    for key, (_legacy_idx, _src_fields, tgt_fields) in ACTION_KEY_MAP.items():
        for action in legal_actions.get(key, []):
            tx, ty = _action_pos(action, tgt_fields)
            if 0 <= tx < grid_width and 0 <= ty < grid_height:
                plane = _action_plane(key, action, num_action_types)
                mask[plane * area + ty * grid_width + tx] = 1.0
    mask[end_turn_flat_index(grid_width, grid_height, num_action_types)] = 1.0
    return mask


def _obs_from_game_state(
    game_state,
    grid_width: int,
    grid_height: int,
    num_action_types: int = LEGACY_NUM_ACTION_PLANES,
):
    """
    Extract observation tensors from a GameState for neural network evaluation.

    The observation is built from the perspective of ``game_state.current_player``
    so the network sees an agent-relative view (own gold/units first). This
    matches the value convention in ``_evaluate`` — value is from the current
    player's perspective.

    Returns:
        (grid, units, global_features, action_mask) as numpy arrays.
    """
    mask = _build_flat_action_mask(game_state, grid_width, grid_height, num_action_types=num_action_types)
    obs = build_observation(
        game_state,
        perspective_player=game_state.current_player,
        action_mask=mask,
    )
    return obs["grid"], obs["units"], obs["global_features"], obs["action_mask"]


def _obs_with_visibility_from_game_state(
    game_state,
    grid_width: int,
    grid_height: int,
    num_action_types: int = LEGACY_NUM_ACTION_PLANES,
):
    """Like ``_obs_from_game_state`` but also returns the optional FOW ``visibility`` plane."""
    mask = _build_flat_action_mask(game_state, grid_width, grid_height, num_action_types=num_action_types)
    obs = build_observation(
        game_state,
        perspective_player=game_state.current_player,
        action_mask=mask,
    )
    return obs["grid"], obs["units"], obs["global_features"], obs["action_mask"], obs.get("visibility")


class MCTS:
    """
    Monte Carlo Tree Search guided by a neural network.

    Implements the AlphaZero variant:
    - Selection via PUCT (Polynomial Upper Confidence Trees) with optional
      virtual loss for batched leaf evaluation
    - Expansion & evaluation via the neural network (no rollouts)
    - Collision-free legal action edges (all unit types, heal vs cure, multi-source)
    - Dirichlet noise at the root for exploration
    - Optional subtree reuse across consecutive moves
    """

    def __init__(
        self,
        network: "torch.nn.Module",
        grid_width: int = 20,
        grid_height: int = 20,
        num_simulations: int = 100,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.3,
        dirichlet_epsilon: float = 0.25,
        device: str = "cpu",
        num_action_types: int | None = None,
        eval_batch_size: int = 1,
        virtual_loss: float = 1.0,
        reuse_tree: bool = False,
        seed: int | None = None,
    ):
        """
        Args:
            network: AlphaZeroNet instance for policy & value prediction.
            grid_width: Width of the game grid.
            grid_height: Height of the game grid.
            num_simulations: Number of MCTS simulations per move.
            c_puct: Exploration constant in PUCT formula.
            dirichlet_alpha: Alpha parameter for Dirichlet noise at root.
            dirichlet_epsilon: Weight of Dirichlet noise vs. network prior.
            device: Torch device ('cpu' or 'cuda').
            num_action_types: Policy plane count (inferred from ``network`` if None).
            eval_batch_size: Number of leaves to batch per neural network forward pass.
            virtual_loss: Virtual loss applied to in-flight paths during batched eval.
            reuse_tree: Retain and advance search subtree across consecutive moves.
            seed: Optional RNG seed for search combat re-seeding & root noise.
        """
        self.network = network
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon
        self.device = device
        self.num_action_types = int(
            num_action_types
            if num_action_types is not None
            else getattr(network, "num_action_types", LEGACY_NUM_ACTION_PLANES)
        )
        self.fog_of_war = bool(getattr(network, "fog_of_war", False))
        self.eval_batch_size = max(1, int(eval_batch_size))
        self.virtual_loss = float(virtual_loss)
        self.reuse_tree = bool(reuse_tree)
        self._search_rng = random.Random(seed)
        self._np_rng = np.random.default_rng(seed)
        self._root: MCTSNode | None = None
        self._last_root: MCTSNode | None = None
        self._last_action_key: ActionKey | None = None

    def reset_tree(self) -> None:
        """Discard any cached search tree."""
        self._root = None
        self._last_root = None
        self._last_action_key = None

    def advance_root(self, action_key: ActionKey | None = None) -> bool:
        """Advance cached tree root to the child for ``action_key``.

        Returns True if the subtree was preserved, False if reset.
        """
        key = action_key if action_key is not None else self._last_action_key
        if key is None or self._last_root is None:
            self._root = None
            return False
        child = self._last_root.children.get(key)
        if child is None or child.is_terminal:
            self._root = None
            return False
        child.parent = None
        self._root = child
        return True

    @staticmethod
    def _can_reuse_root(root: MCTSNode, game_state) -> bool:
        """Check whether cached ``root`` is structurally consistent with ``game_state``."""
        if root.is_terminal or root.game_state is None:
            return False
        if root.player != game_state.current_player:
            return False
        if root.game_state.turn_number != game_state.turn_number:
            return False
        if len(root.game_state.units) != len(game_state.units):
            return False
        if root.game_state.player_gold != game_state.player_gold:
            return False
        # Verify unit positions, HP, and action flags match (catches stochastic combat divergence).
        cached_sig = sorted(
            (u.player, u.type, u.x, u.y, u.health, u.can_move, u.can_attack, u.has_moved, u.paralyzed_turns, u.is_hasted)
            for u in root.game_state.units
        )
        live_sig = sorted(
            (u.player, u.type, u.x, u.y, u.health, u.can_move, u.can_attack, u.has_moved, u.paralyzed_turns, u.is_hasted)
            for u in game_state.units
        )
        return cached_sig == live_sig

    @torch.no_grad()
    def _evaluate_batch(self, game_states: list) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate a batch of game states in a single neural network forward pass."""
        grids = []
        units_list = []
        gfs = []
        masks = []
        vis_list = []
        use_vis = self.fog_of_war

        for gs in game_states:
            grid, units, gf, mask, vis = _obs_with_visibility_from_game_state(
                gs,
                self.grid_width,
                self.grid_height,
                num_action_types=self.num_action_types,
            )
            grids.append(grid)
            units_list.append(units)
            gfs.append(gf)
            masks.append(mask)
            if use_vis:
                if vis is None:
                    vis = np.full((self.grid_height, self.grid_width), 2, dtype=np.uint8)
                vis_list.append(vis)

        grid_t = torch.as_tensor(np.asarray(grids), dtype=torch.float32, device=self.device)
        units_t = torch.as_tensor(np.asarray(units_list), dtype=torch.float32, device=self.device)
        gf_t = torch.as_tensor(np.asarray(gfs), dtype=torch.float32, device=self.device)
        mask_t = torch.as_tensor(np.asarray(masks), dtype=torch.float32, device=self.device)

        if use_vis:
            vis_t = torch.as_tensor(np.asarray(vis_list), dtype=torch.float32, device=self.device)
            policy_probs, values = self.network.predict(grid_t, units_t, gf_t, mask_t, visibility=vis_t)
        else:
            policy_probs, values = self.network.predict(grid_t, units_t, gf_t, mask_t)

        return policy_probs.cpu().numpy(), values.squeeze(-1).cpu().numpy()

    @torch.no_grad()
    def _evaluate(self, game_state) -> tuple[np.ndarray, float]:
        """
        Evaluate a game state with the neural network.

        Returns:
            (policy_probs, value) where policy_probs is over the flat action space
            and value is from the current player's perspective.
        """
        probs_batch, values_batch = self._evaluate_batch([game_state])
        return probs_batch[0], float(values_batch[0])

    def _prepare_root(self, game_state, add_noise: bool) -> MCTSNode:
        """Create or reuse the search root and ensure it is expanded."""
        sanitized = _clone_state_for_mcts(
            game_state,
            self._search_rng,
            sanitize_fog_for_player=game_state.current_player,
        )
        root: MCTSNode | None = None
        if self.reuse_tree and self._root is not None and self._can_reuse_root(self._root, sanitized):
            root = self._root
            root.game_state = sanitized
            root._legal_actions_cache = None  # noqa: SLF001
            root._legal_entries_cache = None  # noqa: SLF001
        else:
            root = MCTSNode(game_state=sanitized)

        if not root.is_expanded and not root.is_terminal:
            policy_probs, _ = self._evaluate(root.game_state)
            legal_entries = root.get_legal_action_entries(
                self.grid_width,
                self.grid_height,
                num_action_types=self.num_action_types,
            )
            self._expand_node(root, policy_probs, legal_entries)

        # Reset priors to base priors, then optionally mix Dirichlet noise at root.
        if root.children:
            if add_noise:
                noise = self._np_rng.dirichlet([self.dirichlet_alpha] * len(root.children))
                for i, child in enumerate(root.children.values()):
                    child.prior = (1.0 - self.dirichlet_epsilon) * child.base_prior + self.dirichlet_epsilon * float(noise[i])
            else:
                for child in root.children.values():
                    child.prior = child.base_prior

        return root

    def search(self, game_state, add_noise: bool = True) -> tuple[np.ndarray, float]:
        """
        Run MCTS from the given game state.

        Args:
            game_state: Current GameState to search from.
            add_noise: Whether to add Dirichlet noise at root (True during
                       self-play, False during evaluation).

        Returns:
            (action_probs, root_value) where action_probs is a distribution
            over the flat action space based on visit counts, and root_value
            is the mean value estimate at the root.
        """
        root = self._prepare_root(game_state, add_noise=add_noise)

        if self.eval_batch_size <= 1:
            self._run_simulations_sequential(root)
        else:
            self._run_simulations_batched(root)

        self._last_root = root
        if self.reuse_tree:
            self._root = root

        # Aggregate visit counts by flat policy index for network training targets.
        action_space_size = self.num_action_types * self.grid_width * self.grid_height
        action_probs = np.zeros(action_space_size, dtype=np.float32)
        total_visits = sum(c.visit_count for c in root.children.values())
        if total_visits > 0:
            for child in root.children.values():
                if child.action is not None and 0 <= child.action < action_space_size:
                    action_probs[child.action] += child.visit_count / total_visits

        return action_probs, root.q_value

    def _run_simulations_sequential(self, root: MCTSNode) -> None:
        """Run MCTS simulations one leaf evaluation at a time."""
        for _ in range(self.num_simulations):
            node = root
            search_path = [node]

            while node.is_expanded and not node.is_terminal:
                _akey, child = self._select_child(node)
                if child is None:
                    break
                node = child
                search_path.append(node)

            if node.is_terminal:
                value = self._terminal_value(node, root.player)
            else:
                policy_probs, value = self._evaluate(node.game_state)
                legal_entries = node.get_legal_action_entries(
                    self.grid_width,
                    self.grid_height,
                    num_action_types=self.num_action_types,
                )
                if legal_entries:
                    self._expand_node(node, policy_probs, legal_entries)
                if node.player != root.player:
                    value = -value

            self._backup(search_path, value, root.player)

    def _run_simulations_batched(self, root: MCTSNode) -> None:
        """Run MCTS simulations with virtual loss and batched neural network evaluation."""
        remaining = self.num_simulations
        while remaining > 0:
            batch_n = min(self.eval_batch_size, remaining)
            pending: list[tuple[MCTSNode, list[MCTSNode]]] = []
            unique_leaves: list[MCTSNode] = []
            unique_index: dict[int, int] = {}

            for _ in range(batch_n):
                node = root
                search_path = [node]

                while node.is_expanded and not node.is_terminal:
                    _akey, child = self._select_child(node)
                    if child is None:
                        break
                    node = child
                    search_path.append(node)

                if node.is_terminal:
                    value = self._terminal_value(node, root.player)
                    self._backup(search_path, value, root.player)
                    continue

                # Apply virtual loss along path so other trajectories in this
                # batch explore distinct leaves.
                for pnode in search_path:
                    pnode.virtual_loss_count += 1
                pending.append((node, search_path))
                nid = id(node)
                if nid not in unique_index:
                    unique_index[nid] = len(unique_leaves)
                    unique_leaves.append(node)

            if unique_leaves:
                probs_batch, values_batch = self._evaluate_batch([n.game_state for n in unique_leaves])

                for leaf_idx, leaf in enumerate(unique_leaves):
                    if not leaf.is_expanded and not leaf.is_terminal:
                        legal_entries = leaf.get_legal_action_entries(
                            self.grid_width,
                            self.grid_height,
                            num_action_types=self.num_action_types,
                        )
                        if legal_entries:
                            self._expand_node(leaf, probs_batch[leaf_idx], legal_entries)

                for leaf, search_path in pending:
                    for pnode in search_path:
                        pnode.virtual_loss_count = max(0, pnode.virtual_loss_count - 1)
                    leaf_idx = unique_index[id(leaf)]
                    value = float(values_batch[leaf_idx])
                    if leaf.player != root.player:
                        value = -value
                    self._backup(search_path, value, root.player)

            remaining -= batch_n

    def _expand_node(
        self,
        node: MCTSNode,
        policy_probs: np.ndarray,
        legal_entries: list[tuple[ActionKey, int, dict[str, Any]]] | dict[int, dict],
    ) -> None:
        """Expand a node by creating child nodes for all legal actions."""
        # Accept either collision-free entry list or legacy dict[int, dict].
        if isinstance(legal_entries, dict):
            entries: list[tuple[ActionKey, int, dict[str, Any]]] = [
                (("flat", flat_idx), flat_idx, info) for flat_idx, info in legal_entries.items()
            ]
        else:
            entries = legal_entries

        # When multiple distinct legal actions share a policy index (e.g. two
        # friendly units able to attack the same cell, or 8 unit types under
        # the legacy 10-plane head), divide that plane cell's prior equally so
        # every legal edge receives non-zero prior mass and priors sum to ~1.
        flat_counts = Counter(flat_idx for _akey, flat_idx, _info in entries)

        for action_key, flat_idx, action_info in entries:
            raw_prior = float(policy_probs[flat_idx]) if flat_idx < len(policy_probs) else 0.0
            prior = raw_prior / max(flat_counts[flat_idx], 1)
            child = MCTSNode(
                game_state=None,
                parent=node,
                action=flat_idx,
                prior=prior,
                action_key=action_key,
            )
            child._action_info = action_info  # noqa: SLF001
            node.children[action_key] = child

    def _select_child(self, node: MCTSNode) -> tuple[ActionKey | None, MCTSNode | None]:
        """Select the child with highest PUCT score (accounting for virtual loss)."""
        best_score = -float("inf")
        best_action: ActionKey | None = None
        best_child: MCTSNode | None = None

        sqrt_parent = math.sqrt(node.visit_count + node.virtual_loss_count + 1)

        for action_key, child in node.children.items():
            n_eff = child.visit_count + child.virtual_loss_count
            if n_eff > 0:
                if child.visit_count > 0:
                    w_parent = child.value_sum if child.player == node.player else -child.value_sum
                else:
                    w_parent = 0.0
                q = (w_parent - self.virtual_loss * child.virtual_loss_count) / n_eff
            else:
                q = 0.0

            exploration = self.c_puct * child.prior * sqrt_parent / (1 + n_eff)
            score = q + exploration

            if score > best_score:
                best_score = score
                best_action = action_key
                best_child = child

        # Lazy state creation: if child doesn't have a game state yet, create it
        if best_child is not None and best_child.game_state is None:
            best_child.game_state = _clone_state_for_mcts(node.game_state, self._search_rng)
            action_info = best_child._action_info  # noqa: SLF001
            failed = False
            try:
                assert action_info is not None
                resolved = _resolve_action_refs(
                    best_child.game_state,
                    action_info["key"],
                    action_info["action"],
                )
                accepted = _execute_action_on_state(
                    best_child.game_state,
                    action_info["key"],
                    resolved,
                )
                if not accepted:
                    logger.debug("MCTS action rejected by engine: %s", action_info["key"])
                    failed = True
            except Exception:
                logger.debug("MCTS action execution failed for %s", action_info["key"] if action_info else None)
                failed = True

            best_child.player = best_child.game_state.current_player
            if failed:
                # Preserve terminal failure flag instead of overwriting with game_over=False.
                best_child.is_terminal = True
                best_child.failed_action = True
            else:
                best_child.is_terminal = best_child.game_state.game_over

        return best_action, best_child

    def _backup(self, search_path: list[MCTSNode], value: float, root_player: int) -> None:
        """Propagate the value back up the search path."""
        for node in search_path:
            node.visit_count += 1
            # Value is always stored from the node's own player's perspective
            if node.player == root_player:
                node.value_sum += value
            else:
                node.value_sum -= value

    def _terminal_value(self, node: MCTSNode, root_player: int) -> float:
        """Get the terminal value from the root player's perspective."""
        if node.failed_action:
            actor = node.parent.player if node.parent is not None else node.player
            return -1.0 if actor == root_player else 1.0
        gs = node.game_state
        if gs is None or gs.winner is None:
            return 0.0  # Draw
        if gs.winner == root_player:
            return 1.0
        return -1.0

    def select_action_with_info(
        self,
        game_state,
        temperature: float = 1.0,
        add_noise: bool = True,
    ) -> tuple[int, np.ndarray, dict[str, Any] | None]:
        """Run MCTS and return ``(flat_action, action_probs, resolved_action_info)``.

        Unlike ``select_action`` + ``get_action_info``, ``resolved_action_info``
        points directly to the exact collision-free edge chosen by MCTS (exact
        unit type on ``create_unit``, ``cure`` vs ``heal``, and exact source
        unit), resolved against the live ``game_state``.
        """
        action_probs, _ = self.search(game_state, add_noise=add_noise)
        root = self._last_root
        et_idx = end_turn_flat_index(self.grid_width, self.grid_height, self.num_action_types)

        if root is None or not root.children:
            self._last_action_key = ("end_turn",)
            return et_idx, action_probs, {"key": "end_turn", "action": {}}

        children_items = list(root.children.items())
        chosen_key: ActionKey
        chosen_child: MCTSNode

        if temperature == 0:
            # Pick the flat index with the highest total visit probability so
            # ``flat_action == int(np.argmax(action_probs))`` always holds, then
            # select the highest-visit collision-free edge within that index.
            best_flat = int(np.argmax(action_probs))
            matching = [(k, c) for k, c in children_items if c.action == best_flat]
            if matching:
                chosen_key, chosen_child = max(matching, key=lambda item: (item[1].visit_count, item[1].prior))
            else:
                chosen_key, chosen_child = max(children_items, key=lambda item: (item[1].visit_count, item[1].prior))
        else:
            visits = np.array([c.visit_count for _k, c in children_items], dtype=np.float64)
            if visits.sum() <= 0:
                chosen_key = ("end_turn",)
                chosen_child = root.children.get(chosen_key, children_items[0][1])
            else:
                if temperature != 1.0:
                    # Stabilized exponentiation in log-space avoids overflow/underflow
                    # when temperature is small (e.g. 0.1).
                    pos_mask = visits > 0
                    scaled = np.zeros_like(visits)
                    log_v = np.log(visits[pos_mask]) / float(temperature)
                    log_v -= log_v.max()
                    scaled[pos_mask] = np.exp(log_v)
                    probs = scaled / scaled.sum()
                else:
                    probs = visits / visits.sum()
                idx = int(self._np_rng.choice(len(children_items), p=probs))
                chosen_key, chosen_child = children_items[idx]

        self._last_action_key = chosen_key
        flat_action = chosen_child.action if chosen_child.action is not None else et_idx

        resolved_info: dict[str, Any] | None = None
        raw_info = chosen_child._action_info  # noqa: SLF001
        if raw_info is not None:
            try:
                resolved_data = _resolve_action_refs(game_state, raw_info["key"], raw_info["action"])
                resolved_info = {"key": raw_info["key"], "action": resolved_data}
            except Exception:
                resolved_info = self.get_action_info(game_state, flat_action)
        return flat_action, action_probs, resolved_info

    def select_action(self, game_state, temperature: float = 1.0, add_noise: bool = True) -> tuple[int, np.ndarray]:
        """
        Run MCTS and select an action.

        Args:
            game_state: Current GameState.
            temperature: Controls exploration vs. exploitation.
                         >0 for proportional to visit counts,
                         0 for greedy (argmax).
            add_noise: Whether to add Dirichlet noise at root.

        Returns:
            (selected_flat_action, action_probs) where action_probs is the
            full MCTS policy distribution.
        """
        flat_action, action_probs, _info = self.select_action_with_info(
            game_state,
            temperature=temperature,
            add_noise=add_noise,
        )
        return flat_action, action_probs

    def get_action_info(self, game_state, flat_action: int) -> dict | None:
        """
        Resolve a flat action index to a structured action using legal actions.

        Args:
            game_state: Current GameState.
            flat_action: Flat action index.

        Returns:
            Dict with 'key' and 'action', or None if not found.
        """
        node = MCTSNode(game_state=game_state)
        legal_flat = node.get_legal_flat_actions(
            self.grid_width,
            self.grid_height,
            num_action_types=self.num_action_types,
        )
        return legal_flat.get(flat_action)
