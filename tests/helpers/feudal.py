"""Mask fixtures for feudal tests that do not run a real ``StrategyGameEnv``."""

import numpy as np

from reinforcetactics.rl.gym_env import StructuredActionMasks

NUM_ACTION_TYPES = 10
NUM_UNIT_TYPES = 8
END_TURN = 5


def all_legal_masks(grid_height: int, grid_width: int) -> StructuredActionMasks:
    """Structured masks that allow every action (what a mock env returns)."""
    return StructuredActionMasks(
        atype=np.ones(NUM_ACTION_TYPES, dtype=bool),
        source=np.ones((NUM_ACTION_TYPES, grid_height, grid_width), dtype=bool),
    )


def end_turn_only_masks(grid_height: int, grid_width: int) -> StructuredActionMasks:
    """Structured masks whose only legal action is end_turn at (0, 0) -> (0, 0)."""
    atype = np.zeros(NUM_ACTION_TYPES, dtype=bool)
    atype[END_TURN] = True
    source = np.zeros((NUM_ACTION_TYPES, grid_height, grid_width), dtype=bool)
    source[END_TURN, 0, 0] = True
    target = np.zeros((grid_height, grid_width), dtype=bool)
    target[0, 0] = True
    return StructuredActionMasks(atype=atype, source=source, target={(END_TURN, 0, 0): target})


def step_masks(grid_height: int, grid_width: int) -> dict[str, np.ndarray]:
    """The four per-stage masks one worker step stores in ``FeudalRolloutBuffer`` (all legal)."""
    return {
        "atype": np.ones(NUM_ACTION_TYPES, dtype=bool),
        "src": np.ones(grid_height * grid_width, dtype=bool),
        "unit_type": np.ones(NUM_UNIT_TYPES, dtype=bool),
        "target": np.ones(grid_height * grid_width, dtype=bool),
    }
