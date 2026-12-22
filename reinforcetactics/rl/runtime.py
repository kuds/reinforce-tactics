"""
Run setup every trainer shares: device, torch threads, seeding, and the PPO model.

Each of these used to be written out per trainer and had drifted: four
copies of the ``auto`` device rule, a thread limit only the curriculum
runner had, a different seeding recipe per script (one of them seeded
nothing on the masked path), and five hand-built ``MaskablePPO(...)`` calls
with different seed, verbosity and ``policy_kwargs`` handling.

- :func:`resolve_device`: the one ``auto`` rule; :func:`check_device`
  refuses a device torch cannot parse.
- :func:`limit_torch_threads`: cap torch's intra-op threads. With batch-1
  rollouts the default thread pool burns 2-3x the CPU for the same wall
  time, and oversubscribes a machine that runs several seeds or
  ``SubprocVecEnv`` workers.
- :func:`seed_everything`: Python, NumPy and torch global RNGs.
- :func:`build_ppo`: a PPO / MaskablePPO model from a ``PPOConfig``.

torch and Stable-Baselines3 are imported inside the functions, so importing
this module stays cheap.
"""

from __future__ import annotations

import importlib
import numbers
import random
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from reinforcetactics.rl.config import PPOConfig


def resolve_device(requested: str | None) -> str:
    """Turn a requested torch device into a concrete one.

    ``None`` or ``"auto"`` becomes ``"cuda"`` when CUDA is available and
    ``"cpu"`` otherwise (also when torch is not installed). Anything else is
    returned unchanged. ``auto`` never picks ``mps``: results differ there,
    so an Apple GPU has to be asked for by name.
    """
    if requested is not None and requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def check_device(requested: str | None) -> None:
    """Refuse a requested ``ppo.device`` torch cannot parse, before a run creates anything.

    ``None`` and ``"auto"`` pass (:func:`resolve_device` picks one). Only
    the spelling is checked: ``cuda`` passes on a machine without CUDA.

    Raises:
        ValueError: naming the device and the ones torch takes.
    """
    if requested is None or requested == "auto":
        return
    import torch

    try:
        torch.device(requested)
    except (RuntimeError, TypeError, ValueError):
        raise ValueError(f"ppo.device {requested!r} is not a torch device (expected auto, cpu, cuda, cuda:N or mps)") from None


def limit_torch_threads(n: int | None) -> int:
    """Set torch's intra-op thread count to ``n`` and return the count in effect.

    ``None`` leaves torch's own choice (every core) in place.

    Raises:
        ValueError: ``n`` is not an integer >= 1.
    """
    import torch

    if n is not None:
        if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 1:
            raise ValueError(f"torch threads must be an integer >= 1, got {n!r}")
        torch.set_num_threads(int(n))
    return int(torch.get_num_threads())


def seed_everything(seed: int | None) -> None:
    """Seed the global RNGs of Python's ``random``, NumPy and torch (CPU and CUDA).

    The same three calls as SB3's ``set_random_seed(seed)``. ``None`` seeds
    nothing. Envs and SB3 models carry their own generators: seed those
    through the env factories' ``seed`` and :func:`build_ppo`'s ``seed``.
    """
    if seed is None:
        return
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# The ``policy_kwargs`` entries SB3 needs a class for.
_CLASS_KEYS: tuple[str, ...] = ("features_extractor_class", "activation_fn", "optimizer_class")


def _resolve_dotted(path: str, key: str) -> Any:
    """Import ``"pkg.module.Attr"``, the value of ``policy_kwargs[key]``, and return the attribute."""
    if "." not in path or not all(path.split(".")):
        raise ValueError(f"{key} string {path!r} is not dotted; expected 'pkg.module.Attr'")
    module_path, attr = path.rsplit(".", 1)
    try:
        return getattr(importlib.import_module(module_path), attr)
    except (AttributeError, ImportError) as exc:
        kind = AttributeError if isinstance(exc, AttributeError) else ImportError
        raise kind(f"{key} cannot be imported: {exc}") from exc


def resolve_policy_kwargs(policy_kwargs: dict[str, Any] | None) -> dict[str, Any] | None:
    """Resolve the class references a config spells as strings inside ``policy_kwargs``.

    YAML cannot carry a class object, so ``features_extractor_class``,
    ``activation_fn`` (``torch.nn.Tanh``) and ``optimizer_class``
    (``torch.optim.AdamW``) are written as dotted paths and imported here.
    ``bootstrap.preflight_config`` calls this too, so a curriculum run
    reports a bad path when its config is checked. Other entries, and
    ``None`` / an empty dict, pass through.

    Raises:
        ValueError: a path without a dot or with an empty part, or an
            ``activation_fn`` / ``optimizer_class`` that names something other
            than a class (the function ``torch.nn.functional.relu``, say).
        AttributeError, ImportError: a path that names nothing.
    """
    if not policy_kwargs:
        return policy_kwargs
    resolved = dict(policy_kwargs)
    for key in _CLASS_KEYS:
        value = resolved.get(key)
        if not isinstance(value, str):
            continue
        resolved[key] = _resolve_dotted(value, key)
        if key != "features_extractor_class" and not isinstance(resolved[key], type):
            raise ValueError(f"{key} must name a class, and {value!r} is not one")
    return resolved


def ppo_class(ppo: PPOConfig, *, masked: bool = True) -> type:
    """The algorithm class a ``PPOConfig`` asks for.

    ``MaskablePPO``, or ``TurnDiscountedMaskablePPO`` with
    ``ppo.turn_discounting``; plain ``PPO`` when ``masked`` is False.

    Raises:
        ValueError: ``ppo.turn_discounting`` with ``masked=False`` (only the
            maskable learner can discount per game-turn).
    """
    if not masked:
        if ppo.turn_discounting:
            raise ValueError("ppo.turn_discounting needs the maskable learner; plain PPO discounts per step")
        from stable_baselines3 import PPO

        return PPO
    if ppo.turn_discounting:
        from reinforcetactics.rl.ppo_extensions import TurnDiscountedMaskablePPO

        return TurnDiscountedMaskablePPO
    from sb3_contrib import MaskablePPO

    return MaskablePPO


def build_ppo(
    ppo: PPOConfig,
    env: Any,
    *,
    seed: int | None,
    tensorboard_log: str | None = None,
    device: str | None = None,
    policy_kwargs: dict[str, Any] | None = None,
    verbose: int = 0,
    masked: bool = True,
) -> Any:
    """Construct a fresh PPO model from a ``PPOConfig``: the one place a trainer builds its learner.

    The class is :func:`ppo_class`, the policy ``ppo.policy`` (an SB3 name,
    an alias such as ``SpatialPointerPolicy`` or a dotted path), and the
    hyperparameters ``ppo.as_sb3_kwargs()`` with ``policy_kwargs`` resolved
    (:func:`resolve_policy_kwargs`).

    Args:
        ppo: The config section.
        env: The (vectorized) training env.
        seed: The run seed. SB3 seeds its own RNG use, the action space and
            the env with it, which makes the initial weights and the
            rollouts reproducible. Required so that no caller leaves it out
            by accident; ``None`` builds an unseeded model. Not for a model
            restored with ``.load()``.
        tensorboard_log: TensorBoard directory, or ``None`` for none.
        device: Overrides ``ppo.device``. ``auto`` is resolved by
            :func:`resolve_device` either way.
        policy_kwargs: Overrides ``ppo.policy_kwargs`` (resolved the same way).
        verbose: SB3 verbosity. 0 by default: 1 prints a rollout / train
            table every iteration. TensorBoard logging does not depend on it.
        masked: ``False`` builds plain ``PPO`` for an env without action masks.
    """
    from reinforcetactics.rl.pointer_policy import resolve_policy_spec

    kwargs = ppo.as_sb3_kwargs()
    kwargs["policy_kwargs"] = resolve_policy_kwargs(kwargs.get("policy_kwargs") if policy_kwargs is None else policy_kwargs)
    kwargs["device"] = resolve_device(kwargs.get("device") if device is None else device)
    return ppo_class(ppo, masked=masked)(
        resolve_policy_spec(ppo.policy),
        env,
        seed=seed,
        verbose=verbose,
        tensorboard_log=tensorboard_log,
        **kwargs,
    )
