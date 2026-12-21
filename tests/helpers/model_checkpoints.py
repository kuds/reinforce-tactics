"""An untrained MaskablePPO checkpoint in a run-directory layout, for tests of the checkpoint players.

Untrained weights are enough wherever the subject is the contract around
the policy (what is read from the checkpoint, how actions are sampled and
carried out), not its strength.
"""

import json
from pathlib import Path
from typing import Any

BEGINNER_MAP = "maps/1v1/beginner.csv"
# What the checkpoint is "trained" with unless a test overrides it.
TRAINED_ENV = {"enabled_units": ["W", "A"], "max_turns": 8}


def save_tiny_maskable_ppo(
    directory: Path,
    *,
    action_space_type: str = "flat_discrete",
    name: str = "model.zip",
    record: bool = True,
    **env_kwargs: Any,
) -> Path:
    """Save an untrained MaskablePPO for the beginner map under ``directory`` and return its path.

    ``record`` also writes the ``config.json`` a notebook or self-play run
    leaves next to its checkpoints (``saved_policy.recorded_env_kwargs``
    reads it), holding the env settings the model was built with.
    """
    from sb3_contrib import MaskablePPO

    from reinforcetactics.rl.masking import make_maskable_env

    settings: dict[str, Any] = {"map_file": BEGINNER_MAP, "action_space_type": action_space_type, **TRAINED_ENV, **env_kwargs}
    if action_space_type == "flat_discrete":
        settings.setdefault("max_flat_actions", 128)
    env = make_maskable_env(opponent="noop", seed=0, **settings)
    model = MaskablePPO(
        "MultiInputPolicy", env, n_steps=8, batch_size=8, n_epochs=1, policy_kwargs={"net_arch": [16]}, seed=0, device="cpu"
    )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    model.save(str(path))
    env.close()
    if record:
        (directory / "config.json").write_text(json.dumps({"env_kwargs": settings}), encoding="utf-8")
    return path
