# Feudal RL Setup Review

## Overall Assessment
The architecture is in good shape: clean Manager/Worker split with a shared
encoder driven by a single optimizer (manager grads detach from the encoder),
segment-length-aware GAE, full mask plumbing for both the legacy 6-head and
the AlphaStar-style autoregressive worker, and a YAML/CLI surface that exposes
the full feature set of `FeudalRLAgent`.

This pass closes the gaps the previous review flagged. What follows is the
current state — what's fixed, what's still open, and the priority of the
remaining work.

---

## Fixed in this pass

| Issue | Where | Notes |
|---|---|---|
| Unused `state` arg in `compute_intrinsic_reward` | `feudal_rl.py:1599` | Signature now `(next_state, goal)`; `agent_player` removed (obs is agent-relative). |
| `_last_obs` not safely initialized | `feudal_rl.py:1219` | `collect_rollout` auto-resets the env on first call when `_last_obs is None`. |
| `evaluate` may reference unbound `info` | `feudal_rl.py:1605` | `info = {}` initialized before the `while not done` loop. |
| Worker advantage normalization with `n_worker <= 1` | `feudal_rl.py:1418` | Now guarded the same way `m_adv` was. |
| AR worker silent when env lacks `structured_action_masks` | `feudal_rl.py:1226` | One-shot `RuntimeWarning`; falls back to unmasked AR sampling explicitly. |
| Wasted per-dim mask capture in AR mode | `feudal_rl.py:1248` | `env_supports_masks` is now AND-ed with `not use_ar_masks`. |
| Checkpoints lost runtime config (`manager_horizon`, `agent_player`) | `feudal_rl.py:1525` | `save_checkpoint` writes a `hyperparams` dict; `load_checkpoint` restores `manager_horizon`/`agent_player` and refuses to load if grid dims mismatch. |
| Stale backward-compat branch in `load_checkpoint` | `feudal_rl.py` | Dead `optimizer` fallback removed. |
| `autoregressive_worker` unreachable from training script | `train_feudal_rl.py:401`, `configs/feudal/feudal_rl.yaml:30` | New `--autoregressive-worker` CLI flag and `feudal.autoregressive_worker` YAML key, plumbed into `FeudalRLAgent(...)`. |
| Missing seeding in feudal training path | `train_feudal_rl.py:198-205` | Seeds python `random`, numpy, torch, CUDA, and both env resets. |
| W&B logged-but-unused in feudal mode | `train_feudal_rl.py:255-265` | New `_log()` helper writes every metric to TensorBoard *and* W&B (when enabled). |
| `reward_breakdown` / `end_reasons` not surfaced | `train_feudal_rl.py:282-291` | Per-component reward sums and per-rollout end-reason counters logged each update. |
| `max_steps` hardcoded | `train_feudal_rl.py` | New `--max-steps` CLI flag, mirrored in YAML under `env.max_steps`. |

Tests added in `tests/test_feudal_rl_integration.py`:
- `test_checkpoint_restores_manager_horizon`
- `test_checkpoint_rejects_grid_dim_mismatch`
- `test_collect_rollout_auto_initializes_last_obs`
- `test_ar_worker_warns_without_structured_masks`
- Existing `test_feature_extractor_*` test renamed to reflect the
  worker-only ownership of the encoder.

The notebook `notebooks/feudal_rl_training.ipynb` is updated to match the new
APIs (no manual `_last_obs` priming, new `compute_intrinsic_reward` signature,
checkpoint-roundtrip validation now also asserts `manager_horizon` survived).

---

## Pass 3: system integration (Tier 1 #1 + Tier 2)

The remaining functionality gaps that blocked feudal from being a first-class
trainer in the project — tournament/GUI integration, self-play, multi-env
rollout, AR validation, and intrinsic-reward visibility — are now closed.

| Issue | Where | Notes |
|---|---|---|
| ModelBot couldn't load feudal `.pt` | `reinforcetactics/game/model_bot.py:51-174` | `_load_model` dispatches on `.zip` vs `.pt`. Feudal path reconstructs `FeudalRLAgent` from the checkpoint's `hyperparams` blob and refuses on grid-dim mismatch. `take_turn` routes through stage-conditional / per-dim masks built from the live `game_state`. |
| Tournament didn't see feudal checkpoints | `reinforcetactics/tournament/bots.py:389-416` | `discover_model_bots` globs `*.pt` alongside `*.zip`; `_test_model_file` accepts either `bot.model` or `bot.is_feudal`. Fixed a long-standing broken hardcoded `6x6_beginner.csv` path while there. |
| Mask-builder coupling to env | `reinforcetactics/rl/gym_env.py:60-203` | `build_per_dim_masks` and `build_structured_masks` factored into pure functions taking `(game_state, grid_w, grid_h, ...)`. Env methods now thin wrappers; ModelBot uses the same canonical layout. |
| No self-play for feudal | `gym_env.py:262-279` (env), `train_feudal_rl.py:248-322` (script) | `set_self_play_opponent_factory` lets the trainer rebind the env opponent on each reset. Trainer adds `--opponent self`, `--opponent-snapshot-freq`, `--opponent-pool-size`, `--eval-opponent`. Snapshots roll over a fixed-size pool; opponents are loaded as `ModelBot` instances. Eval keeps a fixed opponent so scores don't drift. |
| Single-env rollout was the throughput bottleneck | `feudal_rl.py:1438-1612` (`collect_rollout_vec`), `feudal_rl.py:1002-1062` (`merge_finalized_buffers`) | Vectorized rollout over N envs with per-env goal / segment state and a single batched feature-extractor forward per step. Per-env GAE; merged via concatenation post-finalize. Trainer uses it whenever `--n-envs > 1`. |
| AR worker had no validation harness | `scripts/ab_feudal_ar.py` | A/B harness trains legacy + AR variants from the same seed with identical hyperparameters. Prints a side-by-side eval table (win-rate, mean reward, goal-reached rate) and a final-step verdict. ROADMAP Phase 3.7. |
| Intrinsic-reward calibration was blind | `feudal_rl.py:837-902` (buffer fields), `train_feudal_rl.py:434-465` (logging) | Buffer now stores per-step `w_intrinsic`, `w_extrinsic`, `w_reached_goal`. Trainer logs `train/worker_intrinsic_mean`, `train/worker_extrinsic_mean`, `train/goal_reached_rate` — telling you whether the worker is being shaped by the manager or the env, and what fraction of steps actually achieve the goal. |

Tests added: feudal `.pt` loader (extension dispatch, AR vs legacy, grid-mismatch
guard, take_turn smoke), tournament discovery (`*.pt` pickup + bogus-checkpoint
reject), self-play factory hook (factory called per reset; safe no-op without
factory). 398 tests in the feudal-relevant suites pass.

---

## Pass 2: training-loop functionality

This pass closed the operational gaps that were blocking actual training
runs (value-loss explosion, no resume, brittle eval scheduling, no LR
schedule, no grad-norm visibility).

| Issue | Where | Notes |
|---|---|---|
| Value-loss explosion from raw reward magnitudes | `feudal_rl.py:1278`, `train_feudal_rl.py:401` | `collect_rollout` accepts `reward_scale`; new `--reward-scale` CLI flag (and `feudal.reward_scale` YAML key). With Direction-A `±5000` terminals, `reward_scale=0.001` keeps `vf_coef * value_loss` in the same ballpark as the policy/entropy terms. |
| Resume-from-checkpoint not wired | `train_feudal_rl.py:248-256`, `feudal_rl.py:1525,1583` | `save_checkpoint` accepts a `training_state` dict; `load_checkpoint` returns it. Training script's `--resume PATH` restores weights, optimizer state, `total_timesteps`, `best_eval_*`, and the eval/checkpoint high-watermarks so cadence picks up cleanly. |
| Brittle eval/checkpoint scheduling (`% eval_freq < n_steps`) | `train_feudal_rl.py:354,392` | Replaced with high-watermark gating (`total_timesteps - last_eval_step >= eval_freq`), plus a forced eval on the final update. Robust to any `n_steps` that doesn't divide `eval_freq` evenly. |
| No LR scheduling | `train_feudal_rl.py:268-289`, `configs/feudal/feudal_rl.yaml:24` | New `--lr-schedule {constant,linear}` with linear-anneal-to-zero across `total_timesteps`. Multiplier is logged as `train/lr_mult`. |
| No per-network gradient-norm visibility | `feudal_rl.py:1479,1503` | `update()` now returns `worker_grad_norm` and `manager_grad_norm` (the pre-clip total norms returned by `clip_grad_norm_`). Surfaced to TensorBoard / W&B and printed in the per-update progress line. |
| Best-checkpoint criterion was reward-only | `train_feudal_rl.py:367-385` | Best model now picked on `(win_rate, mean_reward)` tuple — wins are dominant in this env's reward shape; mean-reward is a tiebreak. |

Tests added in `tests/test_feudal_rl_integration.py`:
- `test_checkpoint_training_state_roundtrip`
- `test_checkpoint_without_training_state_returns_none`
- `test_reward_scale_shrinks_extrinsic_signal`
- `test_update_reports_gradient_norms`

The notebook now exposes `REWARD_SCALE = 0.001`, threads it through both
sanity-check and training rollouts, and the metrics figure plots both
gradient norms (log scale) and value losses (log scale) so the value-target
range is immediately visible.

Since then the scales have one default, `FeudalConfig`'s: `reward_scale = 0.001`
and `intrinsic_reward_scale = 0.1` (the flags, `configs/feudal/feudal_rl.yaml`
and a bare `collect_rollout()` all read it). The flag default used to be
`reward_scale = 1.0` with the goal reward unscaled, which on
`maps/1v1/beginner.csv` gave worker value losses near 20,000 at the first
update against about 1 at the defaults. The worker's reward is the sum
`intrinsic_reward_scale * intrinsic + worker_reward_alpha * reward_scale * extrinsic`:
`worker_reward_alpha` weighs the env reward only and is not a mix. The
trainer logs `train/invalid_action_rate`, warns once when an entropy falls
below a tenth of its first update's or a gradient norm stays above 20 times
the clip for two updates in a row, and stops with an error on non-finite
weights. On SIGTERM or Ctrl-C it saves `interrupted_model.pt` and exits 143
or 130; `final_model.pt` is written only by a run that reached its total.

The goal reward used to be paid in full on every step a unit stood on the
goal cell. At the default scales, with the goal fixed on the enemy HQ of
`maps/1v1/starter.csv`, a scripted unit collected a discounted worker return
of 85.7 for standing on it for the rest of a 500-step episode and 7.3 for
capturing it. The default is now `feudal.intrinsic_reward_form: potential`
(`--intrinsic-reward-form`): each step pays `gamma * phi(s') - phi(s)` under
the goal the step was taken for, a capture or a kill at the goal pays once,
and phi is 0 when the game ends. The same two behaviours then return 0.1 and
1.2. A checkpoint records its form. One that names none was trained on the
old form (`level`), and `--resume` continues it there unless
`--intrinsic-reward-form` says otherwise.

HQ captures per update of 8,192 steps, on `maps/1v1/starter.csv` against
`noop` from seat 1 (`--n-envs 4`, 24,576 steps, everything else at the
defaults); every capture is a win for the agent:

| Seed | Goal reward | Update 1 | Update 2 | Update 3 | Worker gradient norm (clip 0.5) |
|---|---|---|---|---|---|
| 5 | `level` | 77 | 65 | 54 | 22 to 32 |
| 5 | `potential` | 77 | 92 | 108 | 0.4 to 1.0 |
| 6 | `level` | 75 | 75 | 56 | 23 to 31 |
| 6 | `potential` | 75 | 78 | 83 | 0.5 to 0.9 |
| 5 | none (`--intrinsic-reward-scale 0`) | 77 | 115 | 182 | 0.4 to 0.9 |

Captures fell with the old form and rise with the new one, by little for
seed 6. The one run without any goal reward learned faster than either, so
nothing here shows that the goal reward helps on this map. The greedy policy
of all four runs with a goal reward won neither of its two eval games.

`configs/feudal/feudal_rl.yaml` used to start on a generated 20x20 map against
SimpleBot (now `feudal_rl_20x20.yaml`), where an untrained agent won none of
85 games. It now starts on the starter map against `noop`, from both seats. In
one run of 65,536 steps (seed 5) captures per update went 61, 79, 89, 91, 93,
96, 106, 90, and at the end the sampled and the greedy policy each won all 10
eval games. At 32,768 steps the sampled policy won all 10 and the greedy one
none.

That is not enough to play a bot that fights back. The table has the sampled
policy's wins, draws and losses on the starter map with a 60-turn cap, half
of the games from each seat:

| Opponent | Untrained | After the 65,536 steps against `noop` |
|---|---|---|
| `random`, `max_actions: 1` | 37 / 3 / 0 | 38 / 2 / 0 |
| `random`, `max_actions: 2` | 16 / 24 / 0 | 27 / 13 / 0 |
| `random`, `max_actions: 4` | 4 / 26 / 10 | 7 / 26 / 7 |
| `random` (20 actions) | 0 / 0 / 60 | 0 / 0 / 60 |
| `simple` | 0 / 21 / 39 | 0 / 19 / 41 |

So the documented next phase plays `random` with 2 actions a turn. The run was
continued there for 32,768 steps with two seeds. The agent won 60%, 85%, 78%
and 75% of the training games of the four updates with seed 5, and 79%, 71%,
71% and 58% with seed 6. The sampled policy won 11 and 16 of the 20 final eval
games, against 27 of 40 before (the table above), so these runs do not show
that the phase improves it. Continued against 4 actions a turn it mostly drew,
and against `simple` it lost nearly every decided game, with no rise in wins in
the 32,768 and 24,576 steps tried.

`--resume` also keeps the checkpoint's learning rate, LR scales and manager
horizon, and records them in the new run's `config.json`. A flag that names
one takes effect; loading the checkpoint used to undo it without a word.

An eval plays `n_eval_episodes` from each seat the run trains, with the
sampled policy and then with the greedy one, and prints wins, draws and
losses per seat for both. `best_model/best_feudal.pt` is picked on the
sampled policy, the one PPO trains; it was picked on the greedy one, which
won no eval game in runs whose training episodes ended in wins.
`eval.eval_deterministic`, `eval.eval_both_modes` and `eval.eval_seats` are
read as in the curriculum. A `--resume` against another opponent, map or
seat list starts the best score over.

`train_feudal_rl.py` draws the agent's seat per episode, with or without a
`--config` file; it used to train seat 1 only. A run from before that,
continued with its old flags, trains both seats unless `--agent-seat 1` is
given. A run started from the old `feudal_rl.yaml` continues with
`feudal_rl_20x20.yaml`, which keeps seat 1.

---

## Still open

> Since this review: the legacy 6-head worker, the `autoregressive_worker` flag /
> `--autoregressive-worker` and `scripts/ab_feudal_ar.py` were removed. The
> autoregressive worker is the only worker, an env without
> `structured_action_masks()` is an error rather than an unmasked fallback, and
> item 1's A/B is moot.

These are research / exploration items, not blockers. All system-integration
gaps from the prior pass are closed.

### Functionality

1. **Run the AR A/B at scale.** `scripts/ab_feudal_ar.py` is wired up but
   nobody has produced a verdict yet. Same goes for an
   `--worker-reward-alpha` sweep using the new `train/goal_reached_rate`
   diagnostic to find the intrinsic-vs-extrinsic sweet spot.
2. **Subprocess vec envs.** The current vectorized rollout runs envs
   sequentially in-process. For env-bound runs a `SubprocVecEnv`-style
   wrapper would buy real wall-clock speedup; the per-env state inside
   `FeudalRLAgent` already supports it.
3. **No goal-coverage exploration bonus.** Manager exploration is entropy-
   only; nothing rewards covering the goal space.
4. **No curriculum on `manager_horizon`.** Fixed throughout training;
   shorter early, longer later is plausible.
5. **No early stopping on plateau.** Would save compute on long runs.
6. **Show that the goal reward helps at all.** On the starter map one run
   without it learned faster than the runs with it (table above). Sweep
   `--intrinsic-reward-scale`, 0 included, over several seeds and on a map
   where the manager's goals should matter.

### Quality-of-life

1. **No goal-distribution heatmap.** Goal-type histograms reach TensorBoard,
   but spatial coverage (which `(x, y)` cells the manager picks) is not
   visualized.
2. **No `from_config` / `to_config` on `FeudalRLAgent`.** Checkpoints now
   carry the runtime subset, but a full config serializer would simplify
   hyperparameter sweeps.

---

## Priority Summary

| Priority | Issue | Type |
|----------|-------|------|
| Medium | Run AR A/B + intrinsic-reward sweep | Validation |
| Low | Subprocess vec envs | Perf |
| Low | Goal-coverage exploration / heatmap | Gap / QoL |
| Low | Curriculum on manager_horizon | Gap |
| Low | Early stopping | Gap |
| Low | `from_config` / `to_config` serializer | QoL |
