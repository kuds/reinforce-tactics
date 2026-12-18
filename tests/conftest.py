"""Pytest configuration and shared fixtures for testing."""

import logging
import os
import sys
import threading
import warnings

import numpy as np
import pytest

from reinforcetactics import logsetup
from reinforcetactics.core.grid import TileGrid
from reinforcetactics.core.tile import Tile
from reinforcetactics.core.unit import Unit


@pytest.fixture(autouse=True)
def _isolate_logging_setup():
    """Keep logsetup state and RT_LOG_* variables from leaking between tests.

    No log files unless a test asks for them (subprocesses inherit
    RT_LOG_FILES=0 too), and no SDK debug switch (OPENAI_LOG, ANTHROPIC_LOG)
    from the developer's shell. Afterwards logsetup.reset() undoes handlers, levels,
    hooks and context, and the RT_LOG_* variables are restored exactly, even if
    the test set one through os.environ (a notebook cell exporting
    RT_LOG_LEVEL) rather than monkeypatch. A reset() that misses something
    fails the test that leaked it, not a later one.
    """

    def isolated(key: str) -> bool:
        return key.startswith("RT_LOG_") or key in {"OPENAI_LOG", "ANTHROPIC_LOG"}

    saved = {k: v for k, v in os.environ.items() if isolated(k)}
    for key in saved:
        del os.environ[key]
    os.environ["RT_LOG_FILES"] = "0"
    try:
        yield
    finally:
        logsetup.reset()
        for key in [k for k in os.environ if isolated(k)]:
            del os.environ[key]
        os.environ.update(saved)
    hooks = (sys.excepthook, threading.excepthook, warnings.showwarning, *logging.getLogger().handlers)
    leaked = [h for h in hooks if getattr(h, "_rt_owned", False)]
    assert not leaked and logsetup.current_context() == {}, f"logsetup.reset() left {leaked or 'context'} behind"
    state = {"secrets": logsetup._secrets, "log_once keys": logsetup._once, "an open scope": logsetup._scope_open.get()}
    left = [name for name, value in state.items() if value]
    assert not left, f"logsetup.reset() left {', '.join(left)} behind"


@pytest.fixture
def warrior():
    """Create a test warrior unit."""
    return Unit("W", 5, 5, 1)


@pytest.fixture
def mage():
    """Create a test mage unit."""
    return Unit("M", 3, 3, 1)


@pytest.fixture
def cleric():
    """Create a test cleric unit."""
    return Unit("C", 4, 4, 1)


@pytest.fixture
def archer():
    """Create a test archer unit."""
    return Unit("A", 5, 5, 1)


@pytest.fixture
def enemy_warrior():
    """Create an enemy warrior unit."""
    return Unit("W", 6, 5, 2)


@pytest.fixture
def grass_tile():
    """Create a grass tile."""
    return Tile("p", 0, 0)


@pytest.fixture
def water_tile():
    """Create a water tile."""
    return Tile("w", 1, 1)


@pytest.fixture
def tower_tile():
    """Create a tower tile owned by player 1."""
    return Tile("t_1", 2, 2)


@pytest.fixture
def hq_tile():
    """Create an HQ tile owned by player 1."""
    return Tile("h_1", 3, 3)


@pytest.fixture
def building_tile():
    """Create a building tile owned by player 2."""
    return Tile("b_2", 4, 4)


@pytest.fixture
def mock_grid():
    """Create a simple mock grid for testing."""
    # Create a 10x10 grid with grass tiles
    map_data = np.array([["p" for _ in range(10)] for _ in range(10)], dtype=object)
    # Add some water tiles
    map_data[0][0] = "w"
    map_data[1][1] = "w"
    return TileGrid(map_data)
