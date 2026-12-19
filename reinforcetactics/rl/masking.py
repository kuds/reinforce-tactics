"""
Environment factories and action masking for Reinforce Tactics.

Every training / evaluation env in the RL pipeline is put together by
:func:`build_env`: one ``StrategyGameEnv``, the same wrapper order, the same
seeding. The public factories are thin wrappers over it:

- :func:`make_maskable_env`: one env for ``MaskablePPO`` (evaluation, replays);
- :func:`make_maskable_vec_env`: ``n_envs`` Monitor-wrapped workers, seeded
  ``seed + rank`` (a generated map, ``map_file=None``, comes from ``seed``
  and is the same for every worker);
- ``self_play.make_self_play_env`` / ``make_self_play_vec_env``: the same
  stack with a ``SelfPlayEnv`` on top.

The env parameters are not spelled out again here. Each factory takes
``**env_kwargs`` and accepts exactly ``StrategyGameEnv``'s keywords
(:data:`ENV_KWARG_NAMES`), so a new env parameter is available everywhere
the moment the env has it. ``EnvConfig.to_env_kwargs`` builds that mapping
from a config.

Usage:
    from reinforcetactics.rl.masking import make_maskable_env, make_maskable_vec_env

    # flat_discrete: every masked-in action is legal (what the curriculum
    # and self-play configs train with). The env's own default is
    # multi_discrete, whose per-dimension masks still admit invalid actions.
    env_kwargs = dict(map_file="maps/1v1/beginner.csv", opponent="bot", action_space_type="flat_discrete")

    # Single environment
    env = make_maskable_env(seed=0, **env_kwargs)

    # Vectorized environments for faster training
    vec_env = make_maskable_vec_env(n_envs=4, seed=0, **env_kwargs)

    # Train with MaskablePPO
    from sb3_contrib import MaskablePPO
    model = MaskablePPO("MultiInputPolicy", vec_env, verbose=1)
    model.learn(total_timesteps=100000)
"""

import inspect
import sys
from collections.abc import Callable, Collection, Iterable, Mapping
from typing import Any, TypeVar, cast

import gymnasium as gym
import numpy as np

from reinforcetactics import logsetup
from reinforcetactics.rl.gym_env import ACTION_KEY_MAP, StrategyGameEnv, flat_action_table

_ENV_PARAMETERS = {
    name: param for name, param in inspect.signature(StrategyGameEnv.__init__).parameters.items() if name != "self"
}
# Every keyword the env factories accept: StrategyGameEnv's own parameters.
ENV_KWARG_NAMES: frozenset[str] = frozenset(_ENV_PARAMETERS)

# Env parameters whose ``None`` means "the env's own default" (the default
# itself is not None): the observation scales and the flat_discrete table
# version. A config or a recorded run may carry None for them.
_NONE_MEANS_ENV_DEFAULT = frozenset({"gold_scale", "turn_scale", "unit_count_scale", "flat_action_version"})

_END_TURN = (5, 0, 0, 0, 0, 0)
# Action-type index -> name, in the layout of ``ACTION_KEY_MAP`` (heal and
# cure share index 4; end_turn has no engine key).
_ACTION_TYPE_NAMES: dict[int, str] = {5: "end_turn"}
for _key, (_idx, _src, _tgt) in ACTION_KEY_MAP.items():
    _ACTION_TYPE_NAMES.setdefault(_idx, _key)
_MASK_DIMENSIONS = ("action_type", "unit_type", "from_x", "from_y", "to_x", "to_y")

_F = TypeVar("_F", bound=Callable[..., Any])


def check_env_kwargs(env_kwargs: Mapping[str, Any], *, where: str, reserved: Collection[str] = ()) -> dict[str, Any]:
    """Check a factory's ``**env_kwargs`` and return what ``StrategyGameEnv`` should receive.

    Args:
        env_kwargs: Keywords meant for ``StrategyGameEnv``.
        where: The calling factory's name, for the error message.
        reserved: Env keywords this factory sets itself and so does not accept.

    Returns:
        ``env_kwargs`` without the :data:`_NONE_MEANS_ENV_DEFAULT` entries
        that are None.

    Raises:
        TypeError: A keyword ``StrategyGameEnv`` does not take (a typo would
            otherwise train the default silently), or a reserved one.
    """
    unknown = sorted(set(env_kwargs) - ENV_KWARG_NAMES)
    if unknown:
        raise TypeError(
            f"{where}() got unexpected keyword argument(s) {unknown}; "
            f"env keywords are StrategyGameEnv's: {sorted(ENV_KWARG_NAMES)}"
        )
    taken = sorted(set(env_kwargs) & set(reserved))
    if taken:
        raise TypeError(f"{where}() sets {taken} itself and does not accept {'it' if len(taken) == 1 else 'them'}")
    return {k: v for k, v in env_kwargs.items() if not (v is None and k in _NONE_MEANS_ENV_DEFAULT)}


def _documents_env_kwargs(func: _F) -> _F:
    """Give ``func``'s ``**env_kwargs`` StrategyGameEnv's parameter list in ``inspect.signature`` and ``help()``."""
    own = [p for p in inspect.signature(func).parameters.values() if p.kind is not inspect.Parameter.VAR_KEYWORD]
    names = {p.name for p in own}
    forwarded = [p.replace(kind=inspect.Parameter.KEYWORD_ONLY) for name, p in _ENV_PARAMETERS.items() if name not in names]
    func.__signature__ = inspect.Signature(own + forwarded)  # type: ignore[attr-defined]
    return func


class ActionMaskedEnv(gym.Wrapper):
    """
    Exposes a ``StrategyGameEnv``'s action masks the way sb3-contrib's
    MaskablePPO reads them: ``action_masks()`` returns one concatenated
    boolean array instead of the env's tuple of per-dimension arrays.

    Attribute reads and writes are forwarded to the wrapped env (see
    ``__getattr__`` / ``__setattr__``).
    """

    def __init__(self, env: StrategyGameEnv):
        super().__init__(env)

        # From here on, writes to names the wrapper does not own are
        # forwarded to the wrapped env (see ``__setattr__``). Set through
        # ``object.__setattr__`` so the flag itself is not subject to the
        # forwarding rule it switches on.
        object.__setattr__(self, "_attrs_forwarded", True)

    def __getattr__(self, name):
        """Delegate attribute access to the wrapped environment.

        ``__getattr__`` only runs after normal lookup failed. During
        unpickling / ``copy.deepcopy`` the instance is created without
        running ``__init__``, so ``self.env`` does not exist yet and an
        unguarded ``getattr(self.env, name)`` re-enters ``__getattr__('env')``
        until RecursionError. Dunder lookups (``__setstate__``,
        ``__deepcopy__``, ...) are protocol probes on *this* object and must
        not be answered by the wrapped env either.
        """
        env = self.__dict__.get("env")
        if env is None or name.startswith("__"):
            raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}")
        return getattr(env, name)

    def __setattr__(self, name: str, value: Any) -> None:
        """Forward writes of the wrapped env's attributes; refuse unknown ones.

        ``gym.Wrapper`` forwards neither reads nor writes, and this class
        forwards reads (``__getattr__``). Without a matching write rule,
        ``masked_env.agent_player = 2`` would read back as 2 through the
        wrapper while the ``StrategyGameEnv`` that actually scores rewards,
        builds masks and executes actions kept player 1 -- exactly how
        SelfPlayEnv's seat swap used to be lost. So once construction is
        done:

        * names the wrapper itself owns (instance attributes set in
          ``__init__``, or class-level descriptors such as gym.Wrapper's
          ``action_space`` property) are set on the wrapper;
        * names that exist on the wrapped env are set there;
        * anything else raises instead of silently creating a wrapper-only
          attribute that the env never sees.
        """
        if not self.__dict__.get("_attrs_forwarded", False) or name in self.__dict__ or hasattr(type(self), name):
            super().__setattr__(name, value)
            return
        env = self.__dict__["env"]
        if hasattr(env, name):
            setattr(env, name, value)
            return
        raise AttributeError(
            f"Cannot set {name!r}: neither {type(self).__name__} nor the wrapped "
            f"{type(env).__name__} has that attribute. Set it on env.unwrapped explicitly "
            "if a new attribute on the base env is really intended."
        )

    def action_masks(self) -> np.ndarray:
        """
        Get action masks in the format expected by MaskablePPO.

        For MultiDiscrete spaces, returns a concatenated 1D boolean array
        of all dimension masks.

        Returns:
            Concatenated boolean mask array
        """
        masks = self.env.action_masks()
        # Concatenate all dimension masks into a single array
        return np.concatenate([m.astype(np.bool_) for m in masks])

    def get_action_masks_tuple(self):
        """
        Get action masks as a tuple of arrays (one per dimension).

        This is the native format from the environment.
        """
        return self.env.action_masks()


def build_env(
    *,
    seed: int | None = None,
    mask: bool = True,
    monitor: bool = False,
    wrapper: Callable[[gym.Env], gym.Env] | None = None,
    **env_kwargs: Any,
) -> gym.Env:
    """Build one env: the single place the wrapper order and the seeding are decided.

    ``StrategyGameEnv(**env_kwargs)``, then, in this order:

    1. :class:`ActionMaskedEnv` (``mask``), so MaskablePPO finds
       ``action_masks()``;
    2. ``wrapper(env)``, e.g. ``SelfPlayEnv``;
    3. ``reset(seed=seed)`` when a seed is given, through the wrappers so
       far, so a wrapper's own draws (SelfPlayEnv's seat) are part of the
       seeded stream;
    4. SB3's ``Monitor`` (``monitor``), outermost: it adds the ``episode``
       key to ``info`` at episode end, the only source of SB3's
       ``rollout/ep_rew_mean`` / ``ep_len_mean``. SB3 wraps a single env it
       is handed in a Monitor itself but not the workers of a hand-built
       VecEnv, so :func:`make_env_fn` turns this on. Mask lookups pass
       through it: ``env_method("action_masks")`` walks the wrapper stack.

    Args:
        seed: Seed for the construction-time ``reset``; ``None`` skips it.
        mask: Wrap in :class:`ActionMaskedEnv` (False for a plain-PPO env).
        monitor: Wrap in ``Monitor``.
        wrapper: Optional extra wrapper, applied above the mask wrapper.
        **env_kwargs: ``StrategyGameEnv`` keywords (:data:`ENV_KWARG_NAMES`).
            ``None`` for an observation scale or ``flat_action_version``
            keeps the env's default.
    """
    base = StrategyGameEnv(**check_env_kwargs(env_kwargs, where="build_env"))
    env: gym.Env = ActionMaskedEnv(base) if mask else base
    if wrapper is not None:
        env = wrapper(env)
    if seed is not None:
        env.reset(seed=seed)
    if monitor:
        from stable_baselines3.common.monitor import Monitor

        env = Monitor(env)
    return env


def make_env_fn(
    rank: int,
    seed: int,
    *,
    mask: bool = True,
    monitor: bool = True,
    wrapper: Callable[[gym.Env], gym.Env] | None = None,
    **env_kwargs: Any,
) -> Callable[[], gym.Env]:
    """A VecEnv worker's constructor: :func:`build_env` seeded ``seed + rank``, Monitor-wrapped by default.

    A generated map (``map_file=None``) is drawn from ``seed``, not from
    ``seed + rank``, unless ``map_seed`` is given: every worker of a pool
    trains on the same terrain, and the run seed decides which. An env
    built outside the pool for the same run (evaluation, replays) needs
    ``map_seed=seed`` to get that map; its own ``seed`` only seeds
    ``reset``.

    ``env_kwargs`` are checked here, in the caller's process: inside a
    ``SubprocVecEnv`` worker a bad keyword only surfaces as a broken pipe.
    """
    check_env_kwargs(env_kwargs, where="make_env_fn")
    if env_kwargs.get("map_file") is None and env_kwargs.get("map_seed") is None:
        env_kwargs["map_seed"] = seed

    def _init() -> gym.Env:
        return build_env(seed=seed + rank, mask=mask, monitor=monitor, wrapper=wrapper, **env_kwargs)

    return _init


def build_vec_env(env_fns: Iterable[Callable[[], gym.Env]], *, use_subprocess: bool = True) -> Any:
    """A ``SubprocVecEnv`` (several workers and ``use_subprocess``) or a ``DummyVecEnv`` over ``env_fns``.

    Subprocess workers set up logging before they build their env
    (``logsetup.wrap_worker_fns``).
    """
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    fns = list(env_fns)
    if use_subprocess and len(fns) > 1:
        return SubprocVecEnv(logsetup.wrap_worker_fns(fns, kind="env"))
    return DummyVecEnv(fns)


@_documents_env_kwargs
def make_maskable_env(*, seed: int | None = None, **env_kwargs: Any) -> ActionMaskedEnv:
    """
    Create a single environment ready for use with MaskablePPO.

    Args:
        seed: Optional seed for reproducibility. When provided, the env is
            reset with it at construction, so its ``np_random`` (and a
            random opponent's RNG) are seeded.
        **env_kwargs: ``StrategyGameEnv`` keywords (``map_file``,
            ``opponent``, ``max_steps``, ``action_space_type``,
            ``agent_seat``, ``render_mode``, ...; see that class). ``None``
            for ``gold_scale`` / ``turn_scale`` / ``unit_count_scale`` /
            ``flat_action_version`` keeps the env's default. Without a
            ``map_file`` the env generates one random map; pass
            ``map_seed`` (the run seed) to choose it, ``seed`` does not.

    Returns:
        ``ActionMaskedEnv(StrategyGameEnv)``, without a Monitor.

    Example:
        # flat_discrete: exact per-action masks, no invalid actions.
        env = make_maskable_env(map_file="maps/1v1/beginner.csv", opponent="bot",
                                action_space_type="flat_discrete")

        # multi_discrete (the env's default): per-dimension masks, which
        # still admit combinations the engine refuses.
        env = make_maskable_env(map_file="maps/1v1/beginner.csv", opponent="bot")

        # Reproducible eval against a random opponent:
        env = make_maskable_env(map_file="maps/1v1/beginner.csv", opponent="random", seed=42)
    """
    check_env_kwargs(env_kwargs, where="make_maskable_env")
    return cast(ActionMaskedEnv, build_env(seed=seed, **env_kwargs))


@_documents_env_kwargs
def make_maskable_vec_env(n_envs: int = 4, *, seed: int = 0, use_subprocess: bool = True, **env_kwargs: Any) -> Any:
    """
    Create vectorized environments for parallel training with MaskablePPO.

    Each worker is ``Monitor(ActionMaskedEnv(StrategyGameEnv))``, reset with
    ``seed + rank`` at construction.

    Args:
        n_envs: Number of parallel environments
        seed: Random seed (each env gets seed + rank). Without a
            ``map_file`` it is also the ``map_seed``: all workers share one
            random 20x20 map drawn from it (see :func:`make_env_fn`).
        use_subprocess: Use SubprocVecEnv (True) or DummyVecEnv (False); one
            env always runs in-process.
        **env_kwargs: ``StrategyGameEnv`` keywords, the same for every
            worker (see :func:`make_maskable_env`). ``render_mode`` is not
            accepted: vectorized envs do not render.

    Returns:
        Vectorized environment ready for MaskablePPO

    Example:
        vec_env = make_maskable_vec_env(n_envs=8, map_file="maps/1v1/beginner.csv", opponent="bot",
                                         action_space_type="flat_discrete")
        model = MaskablePPO("MultiInputPolicy", vec_env)
        model.learn(total_timesteps=1000000)
    """
    check_env_kwargs(env_kwargs, where="make_maskable_vec_env", reserved=("render_mode",))
    return build_vec_env(
        (make_env_fn(rank, seed, **env_kwargs) for rank in range(n_envs)),
        use_subprocess=use_subprocess,
    )


def validate_action_mask(env: gym.Env) -> dict[str, Any]:
    """
    Check the env's current action mask against the engine's legal actions.

    Works on a bare ``StrategyGameEnv`` and on anything wrapping one (the
    envs the factories return), in both action-space modes, for the agent's
    seat. Call it at an agent decision point (after ``reset`` / ``step``).

    * ``flat_discrete``: the mask is exact, so the offered table must equal
      the legal action set. Legal actions the table lacks are an error
      unless ``max_flat_actions`` truncated it, which is a warning.
    * ``multi_discrete``: the per-dimension masks over-approximate, so every
      legal action must be allowed in all six dimensions, and how many
      combinations the masks admit is reported as a warning.

    In both modes an action type is enabled exactly when it has a legal
    action, and a wrapper's ``action_masks()`` must be the base env's masks
    concatenated. Once the per-turn action budget is spent, end_turn is the
    only legal action.

    Returns:
        ``{"valid", "errors", "warnings", "mask_summary"}``; ``mask_summary``
        maps each action-type name (``create_unit``, ``move``, ...,
        ``end_turn``) to ``{"mask_enabled", "has_legal_actions", "n_legal"}``.
    """
    base = env.unwrapped
    if not isinstance(base, StrategyGameEnv):
        raise TypeError(f"validate_action_mask needs a StrategyGameEnv underneath; got {type(base).__name__}")

    masks = base.action_masks()  # in flat_discrete this also (re)builds the table the mask indexes
    if base._budget_exhausted():
        legal = {_END_TURN}
    else:
        table = flat_action_table(base.game_state, base.agent_player, sys.maxsize, version=base.flat_action_version)
        legal = {tuple(int(v) for v in action) for action in table.actions}

    errors: list[str] = []
    warnings: list[str] = []

    if base.action_space_type == "flat_discrete":
        (mask,) = masks
        offered_list = [tuple(int(v) for v in action) for action in base._current_actions]
        offered = set(offered_list)
        n_offered = len(offered_list)
        if not (mask[:n_offered].all() and not mask[n_offered:].any()):
            errors.append(f"flat mask enables {int(mask.sum())} indices but the action table has {n_offered} entries")
        if len(offered) != n_offered:
            errors.append(f"flat action table lists {n_offered - len(offered)} action(s) twice")
        illegal = sorted(offered - legal)
        if illegal:
            errors.append(f"{len(illegal)} offered action(s) are not legal, e.g. {illegal[0]}")
        missing = sorted(legal - offered)
        if missing and base._flat_truncated:
            warnings.append(
                f"{len(missing)} of {len(legal)} legal actions are not offered: "
                f"the table was truncated to max_flat_actions={base.max_flat_actions}"
            )
        elif missing:
            errors.append(f"{len(missing)} legal action(s) are not offered, e.g. {missing[0]}")
        enabled_types = {action[0] for action in offered}
    else:
        for action in sorted(legal):
            blocked = [name for name, dim, value in zip(_MASK_DIMENSIONS, masks, action, strict=True) if not dim[value]]
            if blocked:
                errors.append(f"legal action {action} is masked out in dimension(s) {blocked}")
        admitted = int(np.prod([int(dim.sum()) for dim in masks], dtype=object))
        if admitted > len(legal):
            warnings.append(
                f"per-dimension masks admit {admitted} action combinations for {len(legal)} legal actions "
                "(multi_discrete masks over-approximate; flat_discrete masks are exact)"
            )
        enabled_types = {int(index) for index in np.flatnonzero(masks[0])}

    mask_summary: dict[str, dict[str, Any]] = {}
    for index, name in sorted(_ACTION_TYPE_NAMES.items()):
        n_legal = sum(1 for action in legal if action[0] == index)
        enabled = index in enabled_types
        mask_summary[name] = {"mask_enabled": enabled, "has_legal_actions": n_legal > 0, "n_legal": n_legal}
        if enabled and not n_legal:
            errors.append(f"action type '{name}' is enabled in the mask but has no legal action")

    if env is not base:
        wrapped = env.get_wrapper_attr("action_masks")()
        parts = wrapped if isinstance(wrapped, tuple) else (wrapped,)
        flat = np.concatenate([np.asarray(part, dtype=bool).ravel() for part in parts])
        expected = np.concatenate([np.asarray(part, dtype=bool) for part in masks])
        if flat.shape != expected.shape or not np.array_equal(flat, expected):
            errors.append("the wrapper's action_masks() is not the base env's masks concatenated")

    return {"valid": not errors, "errors": errors, "warnings": warnings, "mask_summary": mask_summary}
