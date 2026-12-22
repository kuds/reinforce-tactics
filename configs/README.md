# Training configs

YAML configs for the training scripts in `train/`. Replaces previous
hardcoded hyperparameter dicts.

## Layout

Configs are grouped by algorithm:

| Path | Algorithm | Notes |
|------|-----------|-------|
| `ppo/maskable_ppo.yaml` | MaskablePPO | Starter: the curriculum's first stage on its own (SimpleBot on the 6x6 starter map), for `train_bootstrap.py` |
| `ppo/bootstrap.yaml` | MaskablePPO | Full multi-stage curriculum (entry point for production training) |
| [`ppo/bootstrap_pointer.yaml`](ppo/bootstrap_pointer.yaml) | MaskablePPO | The full curriculum with `SpatialPointerPolicy`, which scores each legal action from its descriptor, in place of the flat head; nothing else differs |
| [`ppo/bootstrap_advanced_bridge.yaml`](ppo/bootstrap_advanced_bridge.yaml) | MaskablePPO | Full curriculum with a 25% public Advanced bridge on Beginner and a pure-Advanced promotion gate |
| [`ppo/advanced_bridge_handoff.yaml`](ppo/advanced_bridge_handoff.yaml) | MaskablePPO | Start at the bridge from a confirmed Beginner checkpoint and train the remaining 15 stages with their full budgets |
| [`ppo/advanced_bridge_pilot.yaml`](ppo/advanced_bridge_pilot.yaml) | MaskablePPO | One-stage, 65,536-step bridge experiment for a compatible incoming policy ([protocol and results](../benchmarks/ppo_advanced_bridge/README.md)) |
| [`ppo/bootstrap_bc_finetune.yaml`](ppo/bootstrap_bc_finetune.yaml) | MaskablePPO | Six stages from a behaviour-cloned warm start, against `difficulty_advanced` from the start ([below](#continuing-from-a-cloned-warm-start)); needs a clone, and its stage list has not been run |
| `feudal/feudal_rl.yaml` | Feudal RL | Manager-Worker hierarchy: the first phase, on the 6x6 starter map against the passive `noop` bot |
| `feudal/feudal_rl_20x20.yaml` | Feudal RL | One generated 20x20 map against SimpleBot from the first step; an untrained agent won none of 85 games on three such maps |
| `self_play/self_play.yaml` | Self-play | With opponent pool |
| `self_play/self_play_phase_b.yaml` | Self-play | For a checkpoint of `ppo/bootstrap_phase_b.yaml`: the same policy, discounting and rewards |
| `alphazero/alphazero_small.yaml` | AlphaZero | Small run on the 6x6 starter map; start here |
| `alphazero/alphazero.yaml` | AlphaZero | MCTS + policy/value network on random 20x20 maps; sized for a GPU |
| `imitation/bc_beginner_warmstart.yaml` | Behavior cloning | Demonstration scenarios on the 6x6 maps; the default of `train_bootstrap.py --build-bc` |
| `imitation/bc_skirmish_warmstart.yaml` | Behavior cloning | Demonstration scenarios on Skirmish (8x8), for `ppo/skirmish_bc_selfplay.yaml` |
| [`imitation/bc_master_warmstart.yaml`](imitation/bc_master_warmstart.yaml) | Behavior cloning | `difficulty_master` demonstrations on the curriculum's five maps, for `ppo/bootstrap_pointer.yaml` |
| `imitation/bc_scenarios.yaml` | Behavior cloning | Ability-focused scenarios on Crossroads (15x15) with restricted rosters; multi_discrete configs only |

The sweep archive `ppo/bootstrap_sweep/` (59 per-experiment variants, v01 to
v54) was removed. The files had stopped reproducing the runs they were named
after, because the schema defaults they relied on have since changed; the
record of a run is its own `resolved_config.yaml`. The last commit that
contains the archive is `8d9b90e`
(`git show 8d9b90e:configs/ppo/bootstrap_sweep/v52a_maxturn_scaled_draw.yaml`).

## Usage

Training scripts accept `--config` and any CLI flag overrides:

```bash
# Starter: one MaskablePPO stage (exit 0 = promoted, 3 = out of budget)
python scripts/train/train_bootstrap.py --config configs/ppo/maskable_ppo.yaml \
    --strict --output-dir runs/maskable_ppo_starter
# The same on a 2-core machine, with another seed
python scripts/train/train_bootstrap.py --config configs/ppo/maskable_ppo.yaml \
    --strict --output-dir runs/maskable_ppo_seed42 --seed 42 \
    --set env.n_envs=2 --set eval.n_eval_envs=2

python scripts/train/train_feudal_rl.py --config configs/feudal/feudal_rl.yaml \
    --total-timesteps 50000 --seed 42
# The next phase continues that run against a RandomBot that takes 2 actions a turn, up to 400000 steps in all
python scripts/train/train_feudal_rl.py --config configs/feudal/feudal_rl.yaml \
    --resume logs/feudal_rl_<run>/final_model.pt \
    --opponent random --opponent-kwargs '{"max_actions": 2}' --total-timesteps 400000
```

MaskablePPO is trained by `train_bootstrap.py` (a curriculum of one or more
stages) and `train_self_play.py`; `train_feudal_rl.py` trains the feudal
agent only. The unmasked PPO baseline (`ppo/ppo_baseline.yaml`,
`train_feudal_rl.py --mode flat`) was removed: without masks it spent its
evaluation episodes on invalid actions. `main.py --mode train` (unmasked
PPO/A2C/DQN from flags, with no config, seed or run directory) was removed
too. The starter command above is what the training image and
`scripts/cloud/submit_vertex_job.sh` run when no command is given.

Load programmatically:

```python
from reinforcetactics.rl.config import load_config, apply_overrides

cfg = load_config("configs/ppo/maskable_ppo.yaml")
cfg = apply_overrides(cfg, {"ppo.learning_rate": 1e-4})
cfg.validate()
```

## Schema

See dataclasses in `reinforcetactics/rl/config.py` for the full schema.
Top-level sections: `env`, `ppo`, `feudal`, `self_play`, `alphazero`,
`curriculum`, `eval`, `logging`. Validation is strict:

- Unknown keys raise `ValueError`.
- Every value is coerced to its field's type (`learning_rate: 3e-4`, which
  PyYAML reads as a string, becomes a float) and range-checked.
- `reward_config` keys must be ones the env reads (`KNOWN_REWARD_KEYS`).
- Opponents must be named exactly as `bot_registry.accepted_names()` lists
  them (plus `self` for `env.opponent`), and `opponent_kwargs` must be
  constructor arguments of that bot, coerced to its types and range-checked
  (RandomBot's `max_actions` is an integer >= 1).
- `env.enabled_units` is `null` (all units) or a non-empty list of unit codes,
  and `env.engine_overrides` is resolved the way every game will resolve it.
- `env.per_turn_potential` and `ppo.turn_discounting` must be set together
  (both `true` or both `false`) unless every potential weight (`income_diff`,
  `unit_diff`, `structure_control`, `seize_progress_potential`) is 0 in the
  reward config every env runs with: each stage's (its `reward_config` over
  `env.reward_config`) for a curriculum config with stages, and
  `env.reward_config` for every other config: the shaping is only
  policy-invariant when the env pays it on the boundary the learner
  discounts on. An error for the curriculum, PPO, self-play and mixed
  trainers. `train_feudal_rl.py` and `train_alphazero.py` read neither
  setting whatever the config's `algorithm` label, so they do not judge the
  pair: a config of theirs that sets either one gets their report of the
  fields the run ignores (below; an error with `--strict`).

`env.map_file: null` means one random 20x20 map, generated once and kept for
every episode, not a new map per episode. The env factories draw it from the
run seed (`masking.make_env_fn`), so all workers of a run share it and the
same seed gives the same map; the seed is saved with the policy
(`policy_env_settings["map_seed"]`; a feudal checkpoint's `training_state`),
and a resumed self-play or feudal run keeps the generated map its checkpoint
recorded, whatever its own seed.

No training script reads every field. Each one reports the fields a config
sets away from their defaults that the run ignores (for example
`total_timesteps` or `logging.*` for `train_bootstrap.py`, `curriculum.*` for
`train_feudal_rl.py`, the pool settings for a
`train_self_play.py` run without `use_opponent_pool`), as a warning by default
and as an error with `--strict`. The report follows the run's mode:
`train_self_play.py` reads `env.opponent` / `self_play.bot_ratio` only in
mixed mode, and `train_feudal_rl.py` reads `self_play.*` only with
`--opponent self` (its self-play flags without `--opponent self`, a
`--resume` path that does not exist or is not a feudal checkpoint, and an
`env.action_space_type` other than
`multi_discrete` are usage errors). `run_curriculum` (the notebook path) warns too. Every
config here runs under `--strict`.

Command-line flags that override a config value are validated like the
config itself, so `--gamma 1.5` is a usage error. Every trainer
(`train_bootstrap.py`, `train_self_play.py`, `train_feudal_rl.py`,
`train_alphazero.py`) reports a config value that does not load or validate
(an unknown or retired key, a value out of range, a file that is not YAML or
not there), a `--set` value that does not (in the two that take `--set`,
`train_bootstrap.py` and `train_alphazero.py`), and with `--strict` a field
the run does not read, as a usage error: one `<script>: error: ...` message
on stderr, no traceback, exit 2, nothing written. So does
`scripts/build_bc_warmstart.py` for a curriculum config or scenario file
that does not load or validate. `train_bootstrap.py`, `train_self_play.py`
and `build_bc_warmstart.py` read both `env.per_turn_potential` and
`ppo.turn_discounting` whatever the config's `algorithm` label says, so a
config labelled `feudal` or `alphazero` that sets one without the other
(with a potential weight left non-zero) is a usage error there too, in one
line, also on a resume whose `--set` or `--config` makes a paired run so.
`run_seeds.py` refuses a new group with it the same way (every seed runs
`train_bootstrap.py`), and `run_curriculum` and, for a new run, the
`ppo_training` notebook raise it. A run an earlier version started that
way, whose own record has the two apart, still resumes, with one note. In
`train_bootstrap.py`, `--set KEY=null` (or `~`) unsets a field,
and a `warm_start_path` or `--bc-scenarios` file that does not exist is a
usage error too. So is a map file a BC scenario names that does not exist,
in `train_bootstrap.py --build-bc` and `build_bc_warmstart.py` alike, and in
the other trainers a map file (`--map-file`, `env.map_file`) that does not
exist or a device torch cannot parse. On `--resume
RUN` without `--config`, `--strict` judges the `--set` keys (those set away
from their defaults, as for a config's fields), not the run's own record. A
`warm_start_path` that does not load into the network
the config builds, or BC scenarios the first stage's env cannot use, ends
with exit 1, also before anything is written (and under `--check-only`).

### Stage evaluation opponents

A curriculum stage's `opponent` and `opponent_kwargs` select its training episodes. By default it evaluates against the same opponent with the same arguments. Set `eval_opponent` to select the opponent for checkpoint selection, promotion and fresh confirmation. Supply its constructor arguments through `eval_opponent_kwargs`. A stage can override the global `eval.seat_aggregate` with `eval_seat_aggregate: min` to require both evaluated seats to pass. Select both seats in `eval.eval_seats`. [Worked example](ppo/bootstrap_advanced_bridge.yaml)

To change the measured opponent or seats after an interrupted stage has recorded evaluation results, start a fresh output directory with `warm_start_path` set to its checkpoint. This keeps the two opponents’ screening streaks and confirmations independent.

### Action space

`env.action_space_type` defaults to `flat_discrete`: an action is an index into the position's legal-action table, and its mask is exact, so a masked policy never plays an invalid action. `multi_discrete` is the six-dimensional space; its per-dimension masks still admit actions the engine refuses. The feudal worker emits `multi_discrete` actions, so `train_feudal_rl.py` defaults to it with or without a config.

**Breaking change in 0.3.5:** the default used to be `multi_discrete`. A config that leaves the field out now trains `flat_discrete`; to keep the old space, state `env.action_space_type: multi_discrete`. Every run record states the field, so `--resume RUN` keeps the run's space. Repeating the launch command of a run started under the old default (`--resume-if-exists`) with a config that leaves the field out is refused before anything runs, naming `env.action_space_type`; add the line to the config. `--force` does not get past it, since a resume cannot change a checkpoint's action space; the run's record is left as it was. A run whose `resolved_config.yaml` was lost resumes with `--config <its config> --force` only if that config states the run's `env.action_space_type`: the resume reads the space of the checkpoint it continues and refuses another one, naming it, before anything is written. `run_seeds.py` does the same for a seed group started that way: its launch command without `--group` is refused rather than starting a new group from step 0, and `--group G` names the field, with `--force` too (every seed's trainer would refuse the other space); add the line to the config and continue with `--group G`, or pass `--new-group` to start a `flat_discrete` group. A config that leaves the field out and sets `warm_start_path` to a `multi_discrete` checkpoint is refused before anything is written, with the same advice. A bare `StrategyGameEnv()` or `EnvConfig()` builds the latest flat table (see below). A saved policy loads with its own space and table version, and `evaluate_checkpoint.py --config` with an older YAML that leaves the field out follows the checkpoint's space. The behaviour-cloning recorders (`collect_demonstrations`, `collect_demonstrations_multi`, `record_episode`) also default to `flat_discrete`. `build_bc_warmstart.py` and `train_bootstrap.py --build-bc` take the space from the curriculum's first stage.

### Flat policy checkpoints

For a new `flat_discrete` bootstrap or self-play run, `env.flat_action_version: null` selects version 4. Its action indices follow the version 3 table. Unit observation channel 10 reports which actions each own unit can still take. The legal-action mask alone cannot identify which unit may move when two units have the same number of destinations.

| Own unit's remaining actions | Channel 10 |
| --- | ---: |
| Move and attack | 0 |
| Move only | 1/3 |
| Attack only | 2/3 |
| Neither | 1 |

Opponent units and empty tiles have a zero in this channel. Resuming with the default setting and evaluating a saved model use its checkpoint version. Versions 1 through 3 retain their original binary exhaustion signal. Set `flat_action_version: 3` for a new-run comparison using the earlier observation and the same action ordering.

### PPO stability settings

`ppo.target_kl`, `ppo.clip_range_vf` and `ppo.normalize_advantage` are Stable-Baselines3's own settings with its defaults (`null`, `null`, `true`), so a config that leaves them out trains as before, and a resume applies them like the other `ppo` values. `train_bootstrap.py` reads them; `train_self_play.py` and `train_feudal_rl.py` do not, and report them as ignored. `clip_range_vf` is a distance in reward units: a value of the size used for returns near 1 all but stops the critic when returns are near 50, as with the shipped reward configs.

Inside `ppo.policy_kwargs`, `features_extractor_class`, `activation_fn` and `optimizer_class` are dotted paths (`torch.nn.Tanh`, `torch.optim.AdamW`). `train_bootstrap.py` refuses a path that does not name a class when it checks the config, also under `--check-only`; `train_self_play.py` finds it when it builds the model.

`train_bootstrap.py` warns about a stage whose learning rate reaches 0 before its budget ends, because the rest of the stage then trains nothing. `ppo.lr_schedule: linear` does that to every stage with an `anneal_horizon` below its `max_timesteps`; a stage's own `learning_rate: {start: 3.0e-4, end: 3.0e-5, schedule: linear}` does not.

TensorBoard shows `train/grad_norm`, the mean gradient norm of an update's minibatches before clipping, and `train/grad_clipped_fraction`, the share of them above `ppo.max_grad_norm`. `train_metrics.csv` does not have them.

### Continuing from a cloned warm start

Behaviour cloning trains the encoder and the actor and leaves the critic untrained. When PPO starts from such a clone, the gradient of the first value losses, which are large, goes through the shared encoder and overwrites it. Two settings protect the clone, both off by default:

- `ppo.target_kl` ends an update once the policy has moved about that far from the one that collected the rollout. An early stop ends the critic's epochs too.
- `warm_start_critic_steps: N` trains only the value head for the first N env steps of a run that loaded a warm start (`warm_start_path` or `--build-bc`), then trains the whole policy. The phase covers whole rollouts, counts toward the first stage's budget, ends with that stage at the latest, and continues after an interrupt and `--resume`. A run without a warm start skips it with a warning.

Both were measured on one clone of `difficulty_master`, with the pointer policy of `ppo/bootstrap_phase_b.yaml` padded to 6x6, training against SimpleBot on the 6x6 starter map. The table has its sampled win rate against MediumBot (40 games per point, both seats) before PPO and after each of the first three updates, for two seeds. Rollouts were 4,096 steps, a quarter of the shipped length, and the critic phase was four rollouts (16,384 steps) before the first of the three updates, so those runs also had more training steps.

| Settings | Seed 7 | Seed 42 |
| --- | --- | --- |
| Shipped (`ent_coef` 0.10) | 1.00, .65, .38, .43 | 1.00, .80, .70, .58 |
| `target_kl` 0.03 | 1.00, .98, 1.00, .80 | 1.00, .98, .93, .85 |
| `target_kl` 0.03 and critic phase | 1.00, 1.00, .98, .98 | 1.00, 1.00, 1.00, 1.00 |
| The same with `ent_coef` 0.01 | 1.00, 1.00, .98, .95 | 1.00, 1.00, 1.00, 1.00 |

With `target_kl` alone the critic hardly learned: its value loss stayed above 2,000, against 70 to 290 in the updates after a critic phase. The smaller entropy coefficient made no visible difference within three updates. Even with both settings the policy still moves away from the clone (a KL divergence of 0.15 to 0.36 from it after three updates, against 1.17 to 1.23 with the shipped settings). Nothing longer than three updates was measured, nor any run against an opponent the clone does not already beat.

`ppo/bootstrap_bc_finetune.yaml` uses both settings. Its thresholds follow the rule in `ppo/bootstrap.yaml`, but its stage list, thresholds and budgets are untested. The measured clone was built with an `end_turn` weight of 1 (`--bc-end-turn-weight 1`, or `--end-turn-weight 1` for `build_bc_warmstart.py`); the default is 30.

### Inheritance and stage addressing

A config can be a diff against another one (`load_config` resolves it; the
run's `resolved_config.yaml` records the fully expanded result):

```yaml
extends: ../bootstrap.yaml          # relative to this file (or absolute); chains up to 8 deep
env:
  reward_config: {turn_penalty: -0.5}   # mappings merge key by key
  engine_overrides: {__replace__: true, damage_model: hp_scaled}   # replace instead of merging
curriculum:
  stage_defaults: {max_retries: 2}      # every stage that leaves the field unset or null
  stages:                               # merged by name: a known name deep-merges, a new one is appended
    - {name: skirmish_random_15, promotion_win_rate: 0.6}
  drop_stages: [starter_simple]         # applied (and removed) at this file's level
  stage_order: [...]                    # optional: a permutation of the remaining stages
```

Anything that is not a mapping (lists included) replaces, and `null` sets
null. A stage without a `name`, a repeated name, an unknown name in
`drop_stages`, or a `stage_order` that is not a permutation is an error.
`stage_defaults` fills field by field: a stage's own `reward_config` is kept
whole, not merged with the default's.

`train_bootstrap.py --set` addresses stages and keys inside mapping fields:

```bash
--set 'curriculum.stages[beginner_simple].promotion_win_rate=0.6'
--set 'curriculum.stages[*].patience=1'
--set env.reward_config.turn_penalty=-0.5         # null deletes the key
--set ppo.policy_kwargs.features_extractor_kwargs.pool=flatten
```

An unknown stage name is an error that lists the stages; every value is then
validated like the file's (reward keys included). `--seed N` is `--set seed=N`.
