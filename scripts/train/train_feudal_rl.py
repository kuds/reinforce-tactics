"""
Train the feudal (manager-worker) agent.

Usage:
    # The shipped config
    python scripts/train/train_feudal_rl.py --config configs/feudal/feudal_rl.yaml

    # Flags only, against the scripted bot on one map
    python scripts/train/train_feudal_rl.py --map-file maps/1v1/beginner.csv --total-timesteps 1000000

    # Self-play against snapshots of the agent, then continue the run
    python scripts/train/train_feudal_rl.py --opponent self --map-file maps/1v1/beginner.csv
    python scripts/train/train_feudal_rl.py --opponent self --resume logs/feudal_rl_<ts>/final_model.pt

This script trains the feudal agent only. Flat MaskablePPO is trained by
scripts/train/train_bootstrap.py (configs/ppo/maskable_ppo.yaml is a
one-stage starter config for it).
"""

import argparse
import json
import signal
from datetime import datetime
from pathlib import Path

import torch

# Local imports
from reinforcetactics import logsetup
from reinforcetactics.game.bot_registry import accepted_names
from reinforcetactics.rl.config import EnvConfig
from reinforcetactics.rl.gym_env import StrategyGameEnv, accepted_opponents

_FLAT_PPO_POINTER = (
    "This script trains the feudal agent only. For flat MaskablePPO use scripts/train/train_bootstrap.py "
    "(configs/ppo/maskable_ppo.yaml is a one-stage starter config for it)."
)


def _env_kwargs_from_cfg(cfg_env: "EnvConfig | None", args) -> dict:
    """Resolve env constructor kwargs from argparse + a loaded ``cfg.env``.

    Scalar kwargs (``opponent``, ``max_steps``, ``map_file``, ``max_turns``)
    come from ``args`` so the bootstrap-style precedence holds — argparse
    defaults are seeded from YAML via ``config_to_argparse_defaults`` and
    CLI flags override. Non-scalar / dict-shaped kwargs (``reward_config``,
    ``engine_overrides``, ``enabled_units``, ``opponent_kwargs``, the
    observation-scale knobs, ``pad_to_size``) come from ``cfg_env`` because
    they can't be passed cleanly through argparse.

    ``gamma`` is the trainer's discount (``--gamma`` / ``ppo.gamma``): the
    env's potential-based shaping ``gamma * Phi(s') - Phi(s)`` is only
    policy-invariant for the discount the learner uses. It used to be left
    out, so the envs shaped with 0.99 whatever the learner's discount was.
    """
    kwargs: dict = {
        "opponent": args.opponent,
        "max_steps": args.max_steps,
        "map_file": getattr(args, "map_file", None),
        "max_turns": getattr(args, "max_turns", None),
        "render_mode": None,
    }
    if getattr(args, "gamma", None) is not None:
        kwargs["gamma"] = args.gamma
    if cfg_env is not None:
        kwargs.update(
            {
                "reward_config": cfg_env.reward_config,
                "enabled_units": cfg_env.enabled_units,
                "action_space_type": cfg_env.action_space_type,
                "max_flat_actions": cfg_env.max_flat_actions,
                "max_actions_per_turn": cfg_env.max_actions_per_turn,
                "engine_overrides": cfg_env.engine_overrides,
                "gold_scale": cfg_env.gold_scale,
                "turn_scale": cfg_env.turn_scale,
                "unit_count_scale": cfg_env.unit_count_scale,
                "opponent_kwargs": cfg_env.opponent_kwargs,
                "pad_to_size": cfg_env.pad_to_size,
                "fog_of_war": cfg_env.fog_of_war,
                # 1 (default), 2 or "random": StrategyGameEnv applies it
                # with set_agent_seat, and every maskable builder forwards it.
                "agent_seat": cfg_env.agent_seat,
            }
        )
        if cfg_env.flat_action_version is not None:
            kwargs["flat_action_version"] = cfg_env.flat_action_version
    return kwargs


def _run_record(args) -> dict:
    """``vars(args)`` as JSON-safe data for ``config.json``.

    ``config`` is the effective config as a plain dict (``args._cfg``: the
    ``--config`` file with every flag written in, so it agrees with the
    top-level values) and ``config_path`` is the ``--config`` path. The
    record used to hold the file as loaded under ``config``, in place of the
    path, so ``max_steps`` and ``config.env.max_steps`` could disagree.
    """
    record = {k: v for k, v in vars(args).items() if k not in ("_cfg", "config")}
    record["config_path"] = args.config
    record["config"] = args._cfg.to_dict()
    return record


def _make_strategy_env(args, *, seed: int | None = None):
    """Build a plain :class:`StrategyGameEnv` honoring ``args._cfg.env``.

    Bridges the bare ``StrategyGameEnv(map_file=None, opponent=..., max_steps=...)``
    construction that the feudal trainer used to do with the full env
    schema in :class:`reinforcetactics.rl.config.EnvConfig`. Mirrors the
    factory pattern in :func:`reinforcetactics.rl.bootstrap._default_train_env_factory`
    so balance overrides (``engine_overrides``), reward shaping, unit
    rosters, and observation scales are first-class for feudal runs too.
    """
    cfg = getattr(args, "_cfg", None)
    cfg_env = cfg.env if cfg is not None else None
    env = StrategyGameEnv(**_env_kwargs_from_cfg(cfg_env, args))
    if seed is not None:
        env.reset(seed=seed)
    return env


def _start_run_log(args, log_dir: Path) -> None:
    """Put the run in the log context and open its log file under ``<run dir>/logs/``."""
    parent = logsetup.inherited_context()  # a launcher's run and seed win
    logsetup.set_context(run=parent.get("run", log_dir.name), seed=parent.get("seed", args.seed))
    logsetup.add_log_file(log_dir / "logs", "train")


def _make_training_state(
    total_timesteps,
    best_eval_reward,
    best_eval_win_rate,
    last_eval_step,
    last_ckpt_step,
    last_snapshot_step=0,
):
    """Pack the resumeable counters/best-metric state into a checkpoint dict.

    Including ``last_snapshot_step`` lets self-play resume cleanly: the
    snapshot cadence picks up where it left off rather than firing
    immediately on the first post-resume update.
    """
    return {
        "total_timesteps": int(total_timesteps),
        "best_eval_reward": float(best_eval_reward),
        "best_eval_win_rate": float(best_eval_win_rate),
        "last_eval_step": int(last_eval_step),
        "last_ckpt_step": int(last_ckpt_step),
        "last_snapshot_step": int(last_snapshot_step),
    }


def train_feudal_rl(args):
    """Train Feudal RL agent with Manager-Worker hierarchy."""
    import random

    import numpy as np
    from torch.utils.tensorboard import SummaryWriter

    from reinforcetactics.rl.feudal_rl import FeudalRLAgent

    print("\n" + "=" * 60)
    print("Training Feudal RL Agent (Manager-Worker Hierarchy)")
    print("=" * 60 + "\n")

    # Seed everything that drives the feudal training path. SB3's
    # set_random_seed isn't used by collect_rollout / update, so we have to
    # seed torch, numpy, and python directly here.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Create output directories
    log_dir = Path(args.log_dir) / f"feudal_rl_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    log_dir.mkdir(parents=True, exist_ok=True)
    _start_run_log(args, log_dir)

    checkpoint_dir = log_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    (log_dir / "best_model").mkdir(exist_ok=True)

    # Create environments. ``--n-envs > 1`` activates vectorized rollouts via
    # ``FeudalRLAgent.collect_rollout_vec``; per-env state lives inside the
    # agent so the envs themselves can be plain StrategyGameEnv instances.
    # ``_make_strategy_env`` honours every field on ``cfg.env`` (reward_config,
    # engine_overrides, enabled_units, ...) when ``--config`` was supplied.
    env = _make_strategy_env(args, seed=args.seed)
    eval_env = _make_strategy_env(args, seed=args.seed + 10_000)
    vec_envs: list = []
    if args.n_envs > 1:
        # Each env gets a distinct seed so rollouts aren't perfectly correlated.
        for i in range(args.n_envs):
            vec_envs.append(_make_strategy_env(args, seed=args.seed + i + 1))

    # Create agent
    agent = FeudalRLAgent(
        observation_space=env.observation_space,
        grid_width=env.grid_width,
        grid_height=env.grid_height,
        agent_player=getattr(env, "agent_player", 1),
        device=args.device,
    )
    agent.manager_horizon = args.manager_horizon

    # Setup training
    agent.setup_training(
        learning_rate=args.learning_rate,
        manager_lr_scale=args.manager_lr_scale,
        worker_lr_scale=args.worker_lr_scale,
    )

    # collect_rollout auto-initializes _last_obs on first call, so no need
    # to prime it here.
    agent.reset_goal()

    # Resume from a prior checkpoint if requested. We restore weights +
    # optimizer state via load_checkpoint, then pull timesteps and the best
    # eval metric out of the returned training_state blob so the run picks
    # up where it left off (eval cadence, best-model tracking, LR schedule).
    resume_state: dict = {}
    if args.resume:
        print(f"Resuming from {args.resume}")
        resume_state = agent.load_checkpoint(args.resume) or {}
        if not resume_state:
            print("  (no training_state in checkpoint — starting counters from 0)")

    # ----- Self-play setup -----
    # When ``--opponent self``, the env's opponent is a snapshot of the agent
    # under training, refreshed every ``--opponent-snapshot-freq`` env steps.
    # A small rolling pool (``--opponent-pool-size`` snapshots) provides
    # diversity — each fresh episode samples one from the pool. Bootstrapping
    # uses RandomBot for the very first episode (no snapshot exists yet).
    self_play_enabled = args.opponent == "self"
    snapshot_dir = log_dir / "snapshots"
    snapshot_pool: list = []  # list of Path, most-recent first
    last_snapshot_step = int(resume_state.get("last_snapshot_step", 0))

    def _add_snapshot(timestep: int) -> None:
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        snap = snapshot_dir / f"opp_{timestep}.pt"
        agent.save_checkpoint(str(snap))
        snapshot_pool.insert(0, snap)
        # Trim — drop the oldest beyond the pool budget. unlink failures are
        # fine to swallow (e.g. file already removed by another process).
        while len(snapshot_pool) > max(args.opponent_pool_size, 1):
            old = snapshot_pool.pop()
            try:
                old.unlink()
            except OSError:
                pass

    def _build_self_play_opponent(game_state, opponent_player):
        """Factory passed to env.set_self_play_opponent_factory.

        Returns a fresh Bot bound to the given game_state. Picks uniformly
        from the snapshot pool; if the pool is empty (first episode) falls
        back to RandomBot so the first agent rollout still has activity.
        """
        from reinforcetactics.game.bot import RandomBot  # pylint: disable=import-outside-toplevel
        from reinforcetactics.game.model_bot import ModelBot  # pylint: disable=import-outside-toplevel

        if not snapshot_pool:
            return RandomBot(game_state, player=opponent_player)
        snap = random.choice(snapshot_pool)
        try:
            return ModelBot(game_state, player=opponent_player, model_path=str(snap))
        except Exception as exc:  # pragma: no cover — defensive
            print(f"Failed to load self-play snapshot {snap}: {exc}; using RandomBot")
            return RandomBot(game_state, player=opponent_player)

    if self_play_enabled:
        # Every env that plays episodes needs the factory: an opponent='self'
        # env without one has no opponent at all. The vectorized rollout envs
        # (n_envs > 1) used to be left out, so collect_rollout_vec trained
        # every one of them against nothing.
        env.set_self_play_opponent_factory(_build_self_play_opponent)
        for vec_env in vec_envs:
            vec_env.set_self_play_opponent_factory(_build_self_play_opponent)
        # Take an initial snapshot so episode #1 already has a real opponent
        # (otherwise the first ``opponent_snapshot_freq`` steps would train
        # against RandomBot only, which is the same trap the bootstrap notebook
        # exists to escape).
        _add_snapshot(0)
        # Reset (with the seeds they were built with) so the first episodes
        # bind a snapshot opponent.
        env.reset(seed=args.seed)
        for i, vec_env in enumerate(vec_envs):
            vec_env.reset(seed=args.seed + i + 1)
        # Eval keeps using the originally-requested eval opponent (typically
        # 'random' or 'bot') — we don't want eval scores to drift with the
        # self-play opponent strength.
        if args.eval_opponent != "self":
            eval_env_opp = args.eval_opponent
            # Recreate eval env so it tracks the requested fixed opponent.
            # Mutate the opponent locally so _make_strategy_env picks it up,
            # then restore so downstream training keeps the requested
            # training-time opponent. ``args.opponent`` is the only knob the
            # helper reads from args for opponent selection.
            orig_opp = args.opponent
            args.opponent = eval_env_opp
            try:
                eval_env = _make_strategy_env(args, seed=args.seed + 10_000)  # noqa: F841 — overrides outer eval_env
            finally:
                args.opponent = orig_opp
        print(f"Self-play enabled: snapshot every {args.opponent_snapshot_freq:,} steps, pool={args.opponent_pool_size}")

    writer = SummaryWriter(str(log_dir / "tensorboard"))

    def _log(metrics: dict, step: int):
        for k, v in metrics.items():
            writer.add_scalar(k, v, step)

    def _set_lr(progress_remaining: float) -> float:
        """Apply the chosen LR schedule across both optimizer's param groups.

        progress_remaining ∈ [1.0, 0.0]. Returns the scheduled multiplier
        (1.0 means full base LR) so it can be logged.
        """
        if args.lr_schedule == "linear":
            mult = max(progress_remaining, 0.0)
        else:  # constant
            mult = 1.0
        for opt in (agent.worker_optimizer, agent.manager_optimizer):
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * mult
        return mult

    # Stash the initial LR on every param group so the schedule has a stable
    # base to multiply against. (Order matters: must run before update 0.)
    for opt in (agent.worker_optimizer, agent.manager_optimizer):
        for group in opt.param_groups:
            group.setdefault("initial_lr", group["lr"])

    total_timesteps = int(resume_state.get("total_timesteps", 0))
    best_eval_reward = float(resume_state.get("best_eval_reward", float("-inf")))
    best_eval_win_rate = float(resume_state.get("best_eval_win_rate", -1.0))
    last_eval_step = int(resume_state.get("last_eval_step", total_timesteps))
    last_ckpt_step = int(resume_state.get("last_ckpt_step", total_timesteps))
    if args.n_envs < 1 or args.n_steps < 1:
        raise ValueError("n_envs and n_steps must both be positive")
    steps_per_update = args.n_envs * args.n_steps
    remaining_steps = max(0, args.total_timesteps - total_timesteps)
    # Finish a short rollout when the budget allows fewer than n_steps per env.
    per_env_steps, leftover = divmod(remaining_steps, args.n_envs)
    num_updates = (per_env_steps + args.n_steps - 1) // args.n_steps
    if leftover:
        print(f"Leaving {leftover} transition(s) unused: one vector step advances {args.n_envs} environments.")

    intrinsic_reward_scale = float(getattr(args, "intrinsic_reward_scale", 1.0))

    print(f"Manager horizon:        {args.manager_horizon}")
    print(f"Worker reward alpha:    {args.worker_reward_alpha}")
    print(f"Reward scale:           {args.reward_scale}")
    print(f"Intrinsic reward scale: {intrinsic_reward_scale}")
    print(f"LR schedule:            {args.lr_schedule}")
    print(f"Updates to run:         {num_updates}  (starting at {total_timesteps} transitions)")
    print(f"Steps per full update:  {steps_per_update}\n")

    stop_requested = False

    def _request_stop(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"\nReceived signal {signum}; finishing current update and saving checkpoint...")

    prev_sigterm = None
    prev_sigint = None
    installed_signals = False
    try:
        prev_sigterm = signal.signal(signal.SIGTERM, _request_stop)
        prev_sigint = signal.signal(signal.SIGINT, _request_stop)
        installed_signals = True
    except (ValueError, OSError):
        # Signal handlers can only be registered on the main thread.
        pass

    try:
        for update_idx in range(num_updates):
            if stop_requested:
                break
            rollout_steps = min(args.n_steps, per_env_steps - update_idx * args.n_steps)
            # Apply LR schedule based on progress through total budget.
            progress_remaining = 1.0 - (total_timesteps / max(args.total_timesteps, 1))
            lr_mult = _set_lr(progress_remaining)

            # Collect rollout. With n_envs > 1 use the vectorized path; the
            # merged buffer holds n_envs * n_steps worker transitions.
            if args.n_envs > 1:
                buf = agent.collect_rollout_vec(
                    vec_envs,
                    n_steps=rollout_steps,
                    gamma=args.gamma,
                    gae_lambda=args.gae_lambda,
                    worker_reward_alpha=args.worker_reward_alpha,
                    reward_scale=args.reward_scale,
                    intrinsic_reward_scale=intrinsic_reward_scale,
                )
            else:
                buf = agent.collect_rollout(
                    env,
                    n_steps=rollout_steps,
                    gamma=args.gamma,
                    gae_lambda=args.gae_lambda,
                    worker_reward_alpha=args.worker_reward_alpha,
                    reward_scale=args.reward_scale,
                    intrinsic_reward_scale=intrinsic_reward_scale,
                )
            total_timesteps += rollout_steps * args.n_envs

            # PPO update
            losses = agent.update(
                buf,
                n_epochs=args.n_epochs,
                batch_size=args.batch_size,
                clip_range=args.clip_range,
                ent_coef=args.ent_coef,
                vf_coef=args.vf_coef,
                max_grad_norm=args.max_grad_norm,
            )

            # Self-play: take a fresh snapshot of the agent every
            # ``opponent_snapshot_freq`` steps. Future episodes (after the next
            # env reset) sample from the updated pool via the registered factory.
            if self_play_enabled and total_timesteps - last_snapshot_step >= args.opponent_snapshot_freq:
                _add_snapshot(total_timesteps)
                last_snapshot_step = total_timesteps

            # Train metrics: losses + per-rollout summary diagnostics. Surface
            # the env-side reward_breakdown components so the same per-component
            # diagnostics the PPO notebook shows are visible in TensorBoard.
            metrics: dict = {f"train/{k}": v for k, v in losses.items()}
            metrics["train/manager_segments"] = len(buf.m_rewards)
            metrics["train/worker_mean_reward"] = float(buf.w_rewards.mean())
            metrics["train/episode_dones"] = float(buf.w_dones.sum())
            metrics["train/lr_mult"] = lr_mult
            # Intrinsic / extrinsic reward split: tells us whether the worker is
            # being driven mostly by the manager's goal shaping (high intrinsic)
            # or the env's terminal/per-step reward (high extrinsic). Helps
            # calibrate worker_reward_alpha.
            if hasattr(buf, "w_intrinsic"):
                metrics["train/worker_intrinsic_mean"] = float(buf.w_intrinsic.mean())
                metrics["train/worker_extrinsic_mean"] = float(buf.w_extrinsic.mean())
                # Goal-achievement rate: fraction of worker steps where an own unit
                # reached the manager's goal cell. Track to validate the hierarchy
                # is actually doing useful work.
                metrics["train/goal_reached_rate"] = float(buf.w_reached_goal.mean())
            for k, v in getattr(buf, "reward_breakdown", {}).items():
                metrics[f"train/reward_{k}"] = float(v)
            # End-reason histogram per rollout (one counter per reason).
            for reason in getattr(buf, "end_reasons", []):
                key = f"train/end_reason_{reason}"
                metrics[key] = metrics.get(key, 0.0) + 1.0
            _log(metrics, total_timesteps)

            # Progress logging
            if (update_idx + 1) % 10 == 0:
                reasons = getattr(buf, "end_reasons", [])
                reason_str = ",".join(reasons) if reasons else "—"
                print(
                    f"[{total_timesteps:,}] w_policy={losses.get('worker_policy_loss', 0):.3f} "
                    f"m_policy={losses.get('manager_policy_loss', 0):.3f} "
                    f"w_entropy={losses.get('worker_entropy', 0):.3f} "
                    f"w_grad={losses.get('worker_grad_norm', 0):.2f} "
                    f"end={reason_str}"
                )

            # Periodic evaluation. Use a high-watermark (last_eval_step) instead
            # of modular arithmetic so the trigger is robust when n_steps doesn't
            # divide eval_freq cleanly (and won't repeat-fire if eval_freq < n_steps).
            if total_timesteps - last_eval_step >= args.eval_freq or update_idx == num_updates - 1:
                last_eval_step = total_timesteps
                eval_results = agent.evaluate(eval_env, n_episodes=args.n_eval_episodes)
                _log(
                    {
                        "eval/mean_reward": eval_results["mean_reward"],
                        "eval/std_reward": eval_results["std_reward"],
                        "eval/win_rate": eval_results["win_rate"],
                    },
                    total_timesteps,
                )
                print(
                    f"  EVAL [{total_timesteps:,}] reward={eval_results['mean_reward']:.1f} "
                    f"win_rate={eval_results['win_rate']:.2f}"
                )

                # Best-model selection: prefer higher win_rate, break ties on
                # mean_reward. For win/loss-dominant envs win_rate is the more
                # meaningful score; reward fluctuates with shaping noise.
                wr = eval_results["win_rate"]
                mr = eval_results["mean_reward"]
                improved = (wr > best_eval_win_rate) or (wr == best_eval_win_rate and mr > best_eval_reward)
                if improved:
                    best_eval_win_rate = wr
                    best_eval_reward = mr
                    agent.save_checkpoint(
                        str(log_dir / "best_model" / "best_feudal.pt"),
                        training_state=_make_training_state(
                            total_timesteps,
                            best_eval_reward,
                            best_eval_win_rate,
                            last_eval_step,
                            last_ckpt_step,
                            last_snapshot_step,
                        ),
                    )
                    print(f"     [BEST] win_rate={best_eval_win_rate:.2f} reward={best_eval_reward:.1f}")

            # Periodic checkpoint (also high-watermark gated).
            if total_timesteps - last_ckpt_step >= args.checkpoint_freq:
                last_ckpt_step = total_timesteps
                agent.save_checkpoint(
                    str(checkpoint_dir / f"feudal_{total_timesteps}.pt"),
                    training_state=_make_training_state(
                        total_timesteps,
                        best_eval_reward,
                        best_eval_win_rate,
                        last_eval_step,
                        last_ckpt_step,
                        last_snapshot_step,
                    ),
                )
    finally:
        if installed_signals:
            signal.signal(signal.SIGTERM, prev_sigterm)
            signal.signal(signal.SIGINT, prev_sigint)
        # Always save final/preemption checkpoint and config atomically.
        agent.save_checkpoint(
            str(log_dir / "final_model.pt"),
            training_state=_make_training_state(
                total_timesteps, best_eval_reward, best_eval_win_rate, last_eval_step, last_ckpt_step, last_snapshot_step
            ),
        )
        config = _run_record(args)
        config_path = log_dir / "config.json"
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        writer.close()

    status_msg = "Training interrupted cleanly!" if stop_requested else "Training complete!"
    print(f"\n{status_msg} Model saved to {log_dir / 'final_model.pt'}")

    return log_dir


_ARG_TO_CONFIG_PATH = {
    "opponent": "env.opponent",
    "n_envs": "env.n_envs",
    "map_file": "env.map_file",
    "max_turns": "env.max_turns",
    "total_timesteps": "total_timesteps",
    "seed": "seed",
    "device": "ppo.device",
    "learning_rate": "ppo.learning_rate",
    "n_steps": "ppo.n_steps",
    "batch_size": "ppo.batch_size",
    "n_epochs": "ppo.n_epochs",
    "gamma": "ppo.gamma",
    "gae_lambda": "ppo.gae_lambda",
    "clip_range": "ppo.clip_range",
    "ent_coef": "ppo.ent_coef",
    "vf_coef": "ppo.vf_coef",
    "max_grad_norm": "ppo.max_grad_norm",
    "manager_horizon": "feudal.manager_horizon",
    "worker_reward_alpha": "feudal.worker_reward_alpha",
    "manager_lr_scale": "feudal.manager_lr_scale",
    "worker_lr_scale": "feudal.worker_lr_scale",
    "reward_scale": "feudal.reward_scale",
    "intrinsic_reward_scale": "feudal.intrinsic_reward_scale",
    "lr_schedule": "ppo.lr_schedule",
    "max_steps": "env.max_steps",
    "opponent_snapshot_freq": "self_play.snapshot_freq",
    "opponent_pool_size": "self_play.pool_size",
    "eval_opponent": "self_play.eval_opponent",
    "eval_freq": "eval.eval_freq",
    "n_eval_episodes": "eval.n_eval_episodes",
    "checkpoint_freq": "eval.checkpoint_freq",
    "log_dir": "logging.log_dir",
}

# Config fields the run reads: the argparse-mapped ones and the env fields
# ``_env_kwargs_from_cfg`` forwards. Anything else a --config sets away from
# its default is reported (an error with --strict).
_ENV_FIELDS_FROM_CFG = frozenset(
    {
        "env.reward_config",
        "env.enabled_units",
        "env.action_space_type",
        "env.max_flat_actions",
        "env.flat_action_version",
        "env.max_actions_per_turn",
        "env.engine_overrides",
        "env.gold_scale",
        "env.turn_scale",
        "env.unit_count_scale",
        "env.opponent_kwargs",
        "env.pad_to_size",
        "env.fog_of_war",
        "env.agent_seat",
    }
)
# Read only in self-play (--opponent self): the snapshot cadence, the
# snapshot pool and the fixed eval opponent. With a scripted training
# opponent they used to count as read, so --strict passed a config whose
# self_play section did nothing.
_SELF_PLAY_FIELDS = frozenset({"self_play.snapshot_freq", "self_play.pool_size", "self_play.eval_opponent"})
_COMMON_FIELDS = (frozenset(_ARG_TO_CONFIG_PATH.values()) - _SELF_PLAY_FIELDS) | _ENV_FIELDS_FROM_CFG | {"feudal.*"}


def consumed_config_fields(opponent: str | None = None) -> frozenset[str]:
    """The config fields a run against ``opponent`` reads."""
    return _COMMON_FIELDS | _SELF_PLAY_FIELDS if opponent == "self" else _COMMON_FIELDS


# The widest set a run reads (with --opponent self); :func:`consumed_config_fields` gives a run's own.
CONSUMED_CONFIG_FIELDS: frozenset[str] = consumed_config_fields("self")
CONSUMED_ALGORITHMS: tuple[str, ...] = ("feudal",)
IGNORED_FIELD_HINTS: dict[str, str] = {
    "algorithm": "this script trains the feudal agent whatever the label; flat MaskablePPO is train_bootstrap.py",
    "warm_start_path": "use --resume to continue a feudal checkpoint",
    "curriculum.*": "read only by train_bootstrap.py",
    "env.use_subprocess": "the feudal trainer steps its envs in this process",
    "ppo.policy_kwargs": "not forwarded by this script",
    "self_play.*": "read only with --opponent self (snapshot_freq, pool_size, eval_opponent)",
    "eval.seed_offset": "read only by train_bootstrap.py",
    "eval.resample_eval_seeds": "read only by train_bootstrap.py",
    "eval.best_eligible_after": "read only by train_bootstrap.py",
    "alphazero.*": "read only by train_alphazero.py",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line (``argv``, default ``sys.argv``) into the training args.

    With ``--config``, the config's values become the defaults and the
    fields the run does not read are reported (an ``IgnoredConfigFieldError``
    with ``--strict``). The effective config (the file with every flag
    written in) rides along as ``args._cfg``.

    A flag the run would never read is a usage error: the self-play flags
    without ``--opponent self``, and a ``--resume`` path that does not exist.
    """
    # Pre-parse --config so YAML values become the parser's defaults; CLI
    # flags still override because argparse prefers user-supplied values.
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, default=None, help="Path to YAML/JSON training config")
    pre_args, _ = pre_parser.parse_known_args(argv)

    parser = argparse.ArgumentParser(
        description="Train the feudal (manager-worker) agent for Reinforce Tactics",
        epilog=_FLAT_PPO_POINTER,
        parents=[pre_parser],
    )

    parser.add_argument(
        "--strict",
        action="store_true",
        help="Make config fields this run does not read an error (default: a warning)",
    )

    # Environment args
    parser.add_argument(
        "--opponent",
        type=str,
        default="bot",
        choices=accepted_opponents(),
        help="Opponent: a scripted bot from the registry, or 'self' (self-play against snapshots of the agent)",
    )
    parser.add_argument(
        "--map-file",
        type=str,
        default=None,
        help="Path to map CSV. None = random map. YAML ``env.map_file`` is the more flexible knob.",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Max game turns before auto-draw. None = unlimited. YAML ``env.max_turns`` is the more flexible knob.",
    )
    parser.add_argument("--n-envs", type=int, default=4, help="Number of parallel environments")

    # Training args
    parser.add_argument("--total-timesteps", type=int, default=10000000, help="Total training timesteps")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", help="Device: cpu, cuda, or auto")

    # PPO hyperparameters
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--n-steps", type=int, default=2048, help="Number of steps per update")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--n-epochs", type=int, default=10, help="Number of epochs per update")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda")
    parser.add_argument("--clip-range", type=float, default=0.2, help="PPO clip range")
    parser.add_argument("--ent-coef", type=float, default=0.05, help="Entropy coefficient")
    parser.add_argument("--vf-coef", type=float, default=0.5, help="Value function coefficient")
    parser.add_argument("--max-grad-norm", type=float, default=0.5, help="Max gradient norm")

    # Feudal RL hyperparameters
    parser.add_argument("--manager-horizon", type=int, default=10, help="Worker steps between manager goal updates")
    parser.add_argument(
        "--worker-reward-alpha",
        type=float,
        default=0.5,
        help="Weight of extrinsic reward in worker reward (0=intrinsic only, 1=extrinsic only)",
    )
    parser.add_argument(
        "--manager-lr-scale", type=float, default=1.0, help="Manager learning rate multiplier relative to base LR"
    )
    parser.add_argument(
        "--worker-lr-scale", type=float, default=1.0, help="Worker learning rate multiplier relative to base LR"
    )
    parser.add_argument(
        "--reward-scale",
        type=float,
        default=1.0,
        help="Multiplier applied to extrinsic rewards inside collect_rollout. "
        "Set to e.g. 0.001 when terminal magnitudes (±5000) blow up value targets.",
    )
    parser.add_argument(
        "--intrinsic-reward-scale",
        type=float,
        default=1.0,
        help="Multiplier applied to worker intrinsic goal-shaping rewards inside collect_rollout. "
        "Balances intrinsic shaping against scaled extrinsic rewards.",
    )
    parser.add_argument(
        "--lr-schedule",
        type=str,
        default="constant",
        choices=["constant", "linear"],
        help="LR schedule: constant or linear-anneal-to-zero across the total budget.",
    )
    parser.add_argument("--max-steps", type=int, default=500, help="Max env steps per episode")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a checkpoint to resume from (restores weights, optimizers, and total_timesteps / best-metric counters).",
    )
    parser.add_argument(
        "--opponent-snapshot-freq",
        type=int,
        default=10000,
        help="Self-play only: snapshot the agent every N env steps; subsequent "
        "episodes sample opponents from the rolling pool.",
    )
    parser.add_argument(
        "--opponent-pool-size",
        type=int,
        default=5,
        help="Self-play only: max number of agent snapshots kept as opponents. Each episode samples one uniformly at reset.",
    )
    parser.add_argument(
        "--eval-opponent",
        type=str,
        default="random",
        choices=accepted_names(),
        help="Self-play only: scripted opponent to use for periodic evaluation. "
        "Defaults to 'random' so eval scores don't drift with training opponent strength.",
    )

    # Evaluation args
    parser.add_argument("--eval-freq", type=int, default=10000, help="Evaluation frequency")
    parser.add_argument("--n-eval-episodes", type=int, default=10, help="Number of evaluation episodes")
    parser.add_argument("--checkpoint-freq", type=int, default=50000, help="Checkpoint save frequency")

    # Logging args
    parser.add_argument("--log-dir", type=str, default="./logs", help="Logging directory")
    logsetup.add_log_level_argument(parser)

    loaded_cfg = None
    if pre_args.config:
        from reinforcetactics.rl.config import config_to_argparse_defaults, load_config

        loaded_cfg = load_config(pre_args.config)
        defaults = config_to_argparse_defaults(loaded_cfg, _ARG_TO_CONFIG_PATH)
        parser.set_defaults(**defaults)

    args = parser.parse_args(argv)
    from reinforcetactics.rl.cli_config import explicit_dests
    from reinforcetactics.rl.config import apply_overrides, check_ignored_config_fields, effective_config

    # A flag the run never reads is a usage error, as a config field it never
    # reads is reported: these used to be accepted and dropped without a word.
    if args.opponent != "self":
        given = explicit_dests(parser, argv)
        unread = sorted(
            option
            for action in parser._actions
            if action.dest in given and _ARG_TO_CONFIG_PATH.get(action.dest) in _SELF_PLAY_FIELDS
            for option in action.option_strings[:1]
        )
        if unread:
            parser.error(
                f"{', '.join(unread)}: read only in self-play (--opponent self); this run trains against "
                f"--opponent {args.opponent}"
            )
    if args.resume and not Path(args.resume).is_file():
        parser.error(f"--resume: checkpoint not found: {args.resume}")

    if loaded_cfg is not None:
        check_ignored_config_fields(
            loaded_cfg,
            consumed_config_fields(args.opponent),
            entry_point="train_feudal_rl.py",
            strict=args.strict,
            algorithms=CONSUMED_ALGORITHMS,
            hints=IGNORED_FIELD_HINTS,
        )
    # The flags override the validated config's values: validate what the
    # run will actually use (a bad value is a usage error), and run with the
    # validated values as coerced (write_back).
    try:
        effective = effective_config(loaded_cfg, args, _ARG_TO_CONFIG_PATH, write_back=True)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    # Carry the effective config (the file, or the defaults, with every flag
    # written in) so the env constructors can read the non-scalar fields
    # argparse cannot express (reward_config, engine_overrides, enabled_units,
    # opponent_kwargs) and config.json records what ran. The loaded file used
    # to be carried instead, so the record held the file's value next to the
    # flag's. ``algorithm`` is a label; this script trains one thing.
    args._cfg = apply_overrides(effective, {"algorithm": "feudal"})
    return args


def main(argv: list[str] | None = None):
    """Main entry point for training script."""
    args = parse_args(argv)
    logsetup.configure_logging(args.log_level, default="INFO")

    # Set device
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
        args._cfg.ppo.device = args.device  # config.json records the device that ran

    print(f"\n🚀 Starting feudal training on {args.device}")
    print(f"Total timesteps: {args.total_timesteps:,}")
    print(f"Parallel envs: {args.n_envs}")

    log_dir = train_feudal_rl(args)

    print("\n✅ Training complete!")
    print(f"Logs saved to: {log_dir}")


if __name__ == "__main__":
    main()
