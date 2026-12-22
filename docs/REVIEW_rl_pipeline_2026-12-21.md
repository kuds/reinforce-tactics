# Reinforcement learning pipeline review - 2026-12-21

Scope: the training pipeline end to end: the Gymnasium env and its action and observation encodings, reward shaping, the PPO curriculum, evaluation and promotion, self-play, feudal RL, AlphaZero, behaviour cloning, the training notebooks, and the code that only these use. The base is `main` at `d8918b8`; [#462](https://github.com/kuds/reinforce-tactics/pull/462), merged during the review, is taken into account.

The question was what makes models hard to train here, what is inconsistent between the trainers, and what code can go. The [full review of 2026-12-19](REVIEW_full_2026-12-19.md) had already covered the code two days earlier, so this one adds evidence from running the pipeline: short training runs, thousands of evaluation games, and small experiments. Items that review lists as known and open are not repeated without new evidence.

Method: reviewers covered nine areas and reported 104 findings. A second round tried to refute each one, usually by reproducing it, and a last pass looked for what the first round had missed. The re-check confirmed 64 of 108 checked ids as stated and 44 with corrections to scope, severity or figures. None was refuted outright, but several headline claims were cut back; [what did not hold up](#claims-that-did-not-hold-up) lists them. All training runs were short (up to 164,000 steps, one CPU thread each) and used the configs before #462, so nothing here shows how a full curriculum run ends.

## Summary

1. **The first 16 of the 24 curriculum stages can be won without learning anything.** The default action table is sorted, and a rule that always plays the first legal entry won 314 of 320 games on those stages. The default network learns that rule, so high win rates there do not show learned tactics.
2. **The default policy cannot tell what its actions mean.** It has 512 output slots, and the table behind them is rebuilt every step. On the same demonstrations a policy that reads the action descriptions picks the right action 62% of the time against 14-15% for the default.
3. **The strongest starting point found is a clone, and nothing shipped used it.** A pointer policy cloned from the `difficulty_master` bot, with no RL, won 197 of 200 sampled games on five maps. PPO at the shipped settings then made such clones worse.
4. **Several settings silently did something else than asked**, mostly when one run continues another: a self-play hand-off ignored `--seed`, dropped turn-level discounting, and in the notebook trained zero steps on resume.
5. **Feudal RL paid its worker about 13 times more for standing on the enemy headquarters than for capturing it**, and the default AlphaZero run needs about three months of CPU time.

The fixes made with this review are listed under [What was changed](#what-was-changed).

## What makes training hard

### 1. A fixed rule wins the early stages

`flat_discrete` offers up to 512 legal actions, sorted by action type, then position, with `end_turn` last. Always playing entry 0 therefore means: build a unit if possible, then move or attack with every unit, and never end the turn early. No network is involved.

| Opponents | Result of always playing entry 0 |
|---|---|
| Stages 1-16 (starter, beginner, intermediate), 20 games each | 314 of 320 won; lowest stage 16 of 20 |
| `skirmish_balanced_random` | 10 of 20 won |
| The other four skirmish stages, 6 games each | 6 of 24 won |
| The three corner_points stages, 6 games each | 5 of 18 won |
| `difficulty_advanced`, 12 games each from the Beginner and Intermediate maps | 2 of 12 and 0 of 12 won |

Two other checkers found the same independently (159 of 160 and 176 of 176 on parts of the range).

Trained policies end up on this rule. Three `starter_simple` checkpoints of the default network chose entry 0 in 1,085 of 1,085 greedy decisions. In the published [Advanced bridge benchmark](../benchmarks/ppo_advanced_bridge/README.md), all six trained checkpoints played greedy games with the same outcome, turn count and action count in 240 of 240 games, and replaying the rule gave exactly those games in every one of the 240. The greedy rows of that study measure the rule.

The same holds for the starter-stage study in [`validation_run_config.md` §6.1](validation_run_config.md). It reports greedy play at 200, 199, 200 and 200 wins of 200 on stages 2-5, the same for every checkpoint compared. The rule alone, with no network, scores 200, 199, 200 and 200 on those stages with 100 games per seat. Those checkpoints were not available here, so their actions could not be compared directly. The study's change, annealing entropy so that the sampled policy commits, does make the stages pass. But what the policy commits to there may be this rule, so "greedy wins every game" should not be read as skill that the gate hides.

What follows from it:

- A greedy win rate means little unless it is shown beside this rule's win rate on the same seeds. The promotion gate samples actions, which is right; it should not be switched to greedy.
- Compare policy architectures on Skirmish or against the `difficulty_*` bots, where the rule loses.
- The curriculum could use the `difficulty_*` bots earlier. This has not been tried.

### 2. The default network cannot read its actions

Slot 37 can be an attack on one step and a move on the next, and the network is not told which. On held-out demonstrations the default flat head reached a negative log-likelihood of 3.21-3.24 where a uniform guess gives 3.39; the pointer policy, which reads `action_descriptors`, reached 1.31. After 164,000 steps on `starter_simple` the default policies chose kills and captures no more often than chance.

This does not prove that PPO with the flat head fails on the harder maps: no run here got that far. The experiment to do first is the curriculum with only the policy changed, compared on Skirmish.

### 3. Cloning gives a strong start, and PPO undoes it

| Measurement | Result |
|---|---|
| Pointer clone of `difficulty_master`, sampled, fresh seeds, five maps | 197 of 200 won |
| The same clone against `difficulty_advanced` | 0-56% depending on the map |
| A second clone, from the scenario file shipped with this review | 199 of 200 won; 10-77% against `difficulty_advanced` |
| Flat-head clone of the same demonstrations | 1 of 150 won |

What three PPO updates did to the strong clone's sampled win rate against MediumBot on starter (40 games per point; training against SimpleBot, 4,096-step rollouts):

| PPO settings | Seed | Before | Update 1 | Update 2 | Update 3 |
|---|---|---:|---:|---:|---:|
| Shipped | 7 | 100% | 65% | 37.5% | 42.5% |
| Shipped | 42 | 100% | 80% | 70% | 57.5% |
| `target_kl: 0.03` | 7 | 100% | 97.5% | 100% | 80% |
| `target_kl: 0.03` | 42 | 100% | 97.5% | 92.5% | 85% |
| `target_kl: 0.03` after a critic-only phase | 7 | 100% | 100% | 97.5% | 97.5% |
| `target_kl: 0.03` after a critic-only phase | 42 | 100% | 100% | 100% | 100% |

This is one clone from one seed, tested on the maps it was trained on. On left-right mirrored copies of three of those maps it won 119 of 240 games instead of 235 of 240, while its teacher won 100 of 100. It has learned positions as much as tactics. Every curriculum map puts player 1 at the top left, so the gates cannot show this, and whether a PPO-trained policy has the same weakness is unknown.

The first updates hurt because the critic starts untrained while its gradient on the shared encoder is 24-69 times the policy's. Whether PPO then improves on the clone, against opponents the clone does not already beat, has not been tried.

### 4. Large returns dominate the updates

Rewards reach ±1000 in the env's defaults and returns of around ±100 in the shipped configs, and nothing normalises them. Every sampled PPO update was clipped, by factors of about 60 to 1,700, and the gradient norm was not logged. Turn-level discounting raises the spread of advantages by another 2.2-3.9 times, although its docstring said it does not raise variance.

The short comparison below used `starter_simple`; each cell is the sampled win rate over 40 games.

| Setting | Seed | 49k steps | 98k | 147k |
|---|---|---:|---:|---:|
| Shipped | 42 | 20% | 40% | 55% |
| Shipped | 1042 | 35% | 30% | 55% |
| Shipped, rewards divided by 50 | 42 | 30% | 32.5% | 42.5% |
| Shipped, rewards divided by 50 | 1042 | 25% | 42.5% | 67.5% |
| Entropy coefficient 0.01 | 42 | 22.5% | 37.5% | 70% |
| Entropy coefficient 0.01 | 1042 | 30% | 37.5% | 65% |
| Turn discounting only | 42 | 27.5% | 25% | 25% |
| Turn discounting only | 1042 | 32.5% | 32.5% | 30% |
| Turn discounting, rewards divided by 50 | 42 | 25% | 22.5% | 40% |
| Turn discounting, rewards divided by 50 | 1042 | 35% | 35% | 57.5% |
| Pointer policy only | 42 | 40% | 55% | not run |
| Phase B config | 42 | 35% | 42.5% | not run |

With 40 games per cell and two seeds, a difference of 15 points is within noise. The table supports two things. Turn discounting alone stopped the policy from moving: the approximate KL per update fell to about 0.0002 and the win rate stayed near its starting level (25% and 30%). Dividing the rewards by 50 repaired that (KL about 0.007, 40% and 57.5%), but it made no difference to the shipped per-step discounting (55% on average either way). No setting here clearly beats the shipped one, so no default was changed because of it. `bootstrap_phase_b.yaml` uses turn discounting with unscaled rewards, so it is the config to test with smaller rewards.

### 5. The game's outcome is far away

At `gamma: 0.99` per unit action, a win at the end of a long game is almost invisible early on: in scripted Beginner games the result carries less than 10% of its weight at 62% of decisions. Delaying a win to capture more buildings also returns more than winning at once (118-208 against 50). Neither has been shown to lower the win rate. Switching turn discounting on without rescaling rewards is not the answer, for the reason in the previous section.

## Bugs that silently give a wrong result

| Id | What happened | Where |
|---|---|---|
| sp-2 | `--seed` had no effect when self-play started from a curriculum checkpoint: two seeds gave identical weights | `scripts/train/train_self_play.py:646` |
| sp-1 | Self-play from a Phase B checkpoint continued as plain MaskablePPO with per-step discounting and other rewards | `scripts/train/train_self_play.py:640` |
| sp-4 | `ppo_training.ipynb`: resuming a run that began from a checkpoint trained zero steps and saved a final model | `notebooks/ppo_training.ipynb` |
| sp-6 | The same notebook resumed with an empty opponent pool and overwrote a better `best_model.zip` | `notebooks/ppo_training.ipynb` |
| sp-11 | `--reward-config` replaced the whole reward block, which brought the ±1000 defaults back | `scripts/train/train_self_play.py` |
| mdp-4 | `seize_progress_potential` rewarded the agent when the *opponent* was half-way through a capture (43-53% of the credited progress) | `reinforcetactics/rl/gym_env.py:2028` |
| feudal-1 | The feudal worker earned a discounted 89.4 for standing on the enemy headquarters and 6.9 for capturing it | `reinforcetactics/rl/feudal_rl.py:1291` |
| feudal resume | `--resume` ignored `--learning-rate` and `--manager-horizon`, while `config.json` recorded the new values | `scripts/train/train_feudal_rl.py:564` |
| bc-4 | Recorded demonstrations contained unit-readiness flags the training env never shows, in 9-25% of rows | `reinforcetactics/rl/imitation.py` |
| az-3 | An untrained AlphaZero network's games were cut at 400 actions, and every value target was then 0 | `reinforcetactics/rl/alphazero_trainer.py:479` |
| M4 | No test fails when the sign of the policy loss is flipped in the feudal or AlphaZero trainer | `tests/` |

## Gaps

- **Generalisation is not measured** (gap-1). See section 3.
- **`target_kl`, `clip_range_vf` and `normalize_advantage` could not be set** (ppo-5), and an `activation_fn` string passed the strict check and then crashed when the model was built.
- **Evaluators disagree on how they play** (eval-6). The gate samples; self-play, feudal, `eval_agent.py` and tournaments default to greedy. One checkpoint can score 45% in one tool and 100% in another, and the summaries do not say which.
- **Greedy win rates rest on few distinct games** (gap-4): as few as 2 different games among 60 seeds.
- **A curriculum model can play only 6 of the 20 1v1 maps** (gap-2), because the observation is padded to 10x12. The shipped tournament config includes two maps it cannot play.
- **Feudal evaluated greedy play from seat 1 only** (feudal-2, feudal-4), and its documented command started on random 20x20 maps, where an untrained agent won 0 of 38 games (feudal-3).
- **The rollout win rate is not recorded** (eval-5), although it tracks the gate.
- **Cooldowns, the Knight's charge distance and the turn limit are not observed** (mdp-5, mdp-8).
- **Curriculum overhead**: a stage the policy already passes still trains for two evaluation intervals, at least 4.8M steps over 24 stages (gap-3), and evaluation screening, which would save 8-46% of evaluation games, is off in the two main configs (curr-2).
- **AlphaZero has no fixed opponent to measure against** (az-5). On the starter map, search with no network at all beat every network tried, trained or not.

## Consistency and cleanup

The simulator is not the bottleneck (1,300-2,700 steps per second in one process), and duplication between the trainers is small: about ten lines of PPO argument mapping. The cleanup below was checked symbol by symbol, by callers in the package, scripts, notebooks, string lookups and tests. Four of the 16 candidates a dead-code scanner reported would have been mistakes. **None of this has been removed yet.**

| Candidate | Lines | Finding |
|---|---:|---|
| `SaveModelAtomicallyCallback`, `_get_action_mask`, `get_action_mask_flat`, `encode_structured_action`, `make_saved_policy_env`, the test-only `self_play.py` and `mcts.py` helpers, unmasked feudal sampling | about 400 | Used only by tests; safe to delete with those tests (curr-10, eval-9, mdp-10, sp-12, feudal-11, M6) |
| `merge_eval_results` | 259 | Re-aggregating the episode records gives exactly the same result (eval-7) |
| Second feudal rollout collector | 130-150 | Bit-identical to the first (feudal-10) |
| Per-turn potential option and its pairing checks | about 100 | Per-step shaping with the matching gamma is provably equivalent (mdp-6) |
| `TurnDiscountedMaskablePPO.collect_rollouts` copy | about 70 | Can call the sb3-contrib method; keep the class names, saved models need them (ppo-8) |
| `ActionPointerHead.forward` second copy | 38 | Same scores (ppo-9) |
| `_apply_ppo_resume_overrides` | about 40 | What SB3's `load(**kwargs)` already does (sp-13) |
| Post-run helpers in `bootstrap.py` (3,533 lines) | about 320 | Move to a module of their own first (curr-8, curr-9) |

Keep: `discover_bootstrap_runs`, `summarize_run_dirs`, `get_self_play_stats` (called by name), `SelfPlayEnv.get_action_masks_tuple`, `ENV_KWARGS_NOT_IN_CONFIG`, `validate_action_mask`.

Decisions that belong to the owner:

- whether to keep the feudal trainer (about 7,400 lines, no trained checkpoint), best decided after one comparison run with the corrected reward;
- loading DQN and A2C checkpoints, a documented feature with no trainer behind it;
- flat action table versions 1-3, which only old checkpoints need.

## Claims that did not hold up

- **"Greedy wins 80-100%, so the agent already has the skill and the gate hides it."** The greedy policy is the first-entry rule.
- **"Per-turn shaping delays credit and biases learning"** (M1). The delayed part is 0.06% of return variance over 44 games and does not bias the gradient. It is a simplification, not a bug.
- **"Lower entropy fixes `starter_simple`."** Its gain on that stage at 147,000 steps is within noise. On the next two stages, #462 did measure a clear gain from annealing entropy to 0.01, and showed that it comes from sampling closer to the greedy policy.
- **"Ten AlphaZero passes per iteration make the network weaker than its start"** (az-1). True on one of three seeds.
- **"100 simulations are too few on 20x20 maps"** (az-4). Mostly the search's starting value for unvisited actions: with it changed, the same 100 simulations found 20 of 22 kills instead of 9.
- **"Self-play's shipped config drifted from the curriculum"** (M5). A test keeps it in step.

## What was changed

26 of the 118 ids below are fixed and 15 partly fixed. The code fixes come with tests. The self-play, PPO, cloning and feudal packages were each checked by a second reviewer who tried to break them; the reward fix, the mirrored-map option and the AlphaZero changes were checked only by their author. Defaults that changed are marked **default**.

**Env and rewards**

- `seize_progress_potential` follows the side whose unit is on the building: plus for the agent, minus for the opponent, zero if nobody is seizing (mdp-4). Only `bootstrap_phase_b.yaml` sets it.

**PPO and the curriculum**

- `ppo.target_kl`, `ppo.clip_range_vf` and `ppo.normalize_advantage` can be set, with SB3's defaults. `activation_fn` and `optimizer_class` strings are resolved when the config is checked (ppo-5, ops-7).
- `warm_start_critic_steps` trains only the value head for the first steps after a warm start. Off by default (bc-2).
- `configs/ppo/bootstrap_bc_finetune.yaml` uses both to continue from a clone. Its thresholds sit above what the clone wins before any PPO (77%, 73%, 68%, 50%, 62% and 10% of 60 games on its six stages). It has not been run.
- `configs/ppo/bootstrap_pointer.yaml` is `bootstrap.yaml` with only the policy changed (mdp-2). `bootstrap.yaml` keeps its policy.
- The gradient norm and the share of clipped minibatches go to TensorBoard (ops-8). A stage whose learning rate reaches 0 before its budget ends gives a warning (curr-3). The turn-discounting docstring no longer says variance is unchanged (ppo-4).

**Evaluation**

- Eval rows and TensorBoard record `greedy_first_action_rate`, and a stall verdict mentions it above 0.95. The final and the cloning sanity evals print the win rate of the first-action rule beside the model's. The benchmark README and `validation_run_config.md` §6.1 say what their greedy rows measure.
- `evaluate_checkpoint.py --mirrored-maps` also scores a policy on mirrored copies of its maps (gap-1).

**Behaviour cloning**

- Demonstrations are recorded as the training env shows them, so a dataset built from the same scenarios and seeds now differs (bc-4).
- `configs/imitation/bc_master_warmstart.yaml` records `difficulty_master` on the curriculum's five maps (bc-1). A pointer clone built from it won 199 of 200 sampled games over five stages.
- A build that combines the flat head with cloning prints a warning (bc-3).

**Self-play**

- `--seed` takes effect on a hand-off (sp-2), and a checkpoint keeps the discounting it was trained with (sp-1, sp-5). `configs/self_play/self_play_phase_b.yaml` pays the rewards of `bootstrap_phase_b.yaml`.
- **default** `--reward-config` is merged over the config file's rewards instead of replacing them (sp-11), so an old command that passed a partial block trains with other rewards than before.
- `ppo_training.ipynb` resumes a hand-off with its remaining budget, its opponent pool and its best score, and stops if nothing is left to train (sp-4, sp-6). Worker processes use one torch thread (sp-3).

**Feudal RL**

- **default** The goal reward pays for progress plus one bonus for the capture or kill (feudal-1). In the tested position, capturing the headquarters now returns 1.2 and standing on it 0.1. Old checkpoints resume on the old formula. Captures per update no longer fall (77, 92, 108 and 75, 78, 83 over three updates, against 77, 65, 54 and 75, 75, 56 before), but the single run without any goal reward did better still (77, 115, 182).
- **default** `configs/feudal/feudal_rl.yaml` starts on the 6x6 starter map against the passive bot (feudal-3); the old settings are in `feudal_rl_20x20.yaml`. An agent trained on it still wins no game against RandomBot at its default strength or SimpleBot.
- **default** Both seats are trained and scored, and the best model is chosen on the sampled policy (feudal-2, feudal-4). `--resume` applies the learning rate and manager horizon it is given.

**AlphaZero**

- **default** A game cut at the action cap is worth each side's material balance instead of 0 (az-3), and `--device` is `auto`. Old checkpoints keep their setting.
- `configs/alphazero/alphazero_small.yaml` finishes on a CPU, and long phases log their progress (az-2, ops-2).

**Tests**: a flipped policy-loss sign now fails a test in both trainers (M4).

## Suggested next steps

1. Run `configs/ppo/bootstrap_pointer.yaml` and `bootstrap.yaml` with two seeds each and compare them on Skirmish. This decides which policy to build on.
2. Build the `difficulty_master` clone and fine-tune it with `configs/ppo/bootstrap_bc_finetune.yaml`. Score the result with `evaluate_checkpoint.py --mirrored-maps`.
3. If the mirrored score drops, let a stage draw from several maps, mirrored copies included.
4. Test a return normaliser or smaller rewards together with turn discounting over a full stage, not 160,000 steps.
5. Then do the cleanup table, starting with the test-only code.

## What was not checked

- No full curriculum, self-play, feudal or AlphaZero run was done, and nothing was measured on a GPU.
- No fix here has been shown to give a stronger final agent. The fixes make runs do what they say.
- The runs here on `starter_simple` stopped at 164,000 steps, before its gate. #462 records that the stage passes later (its 250,000-step checkpoint was confirmed).
- 155 of the 195 slow interface-matrix tests were not run during the review.
- Training with fog of war, and maps of 14x14 and larger.

## All findings

Severity is the one given in the second check. Locations are at `d8918b8`. "Same as" rows are kept so that ids stay traceable.

| Id | Severity | Status | Finding | Location |
|---|---|---|---|---|
| first-action | high | partly: now measured and reported | A rule that always plays the first listed action, with no network, wins the first 16 of 24 curriculum stages; flat-head checkpoints learn exactly that rule | `reinforcetactics/rl/gym_env.py:672` |
| mdp-2 | high | partly: config added, default unchanged | The default 512-logit head cannot tell what a slot means, because the action table is rebuilt every step; the pointer policy learns the same data far better | `configs/ppo/bootstrap.yaml:201` |
| ppo-2 | high | partly: config added, default unchanged | Same as mdp-2, shown on rule-made target-selection labels | `configs/ppo/bootstrap.yaml:201` |
| bc-1 | high | partly: scenario file added | A sampled pointer-policy clone of difficulty_master clears the curriculum's gates with no RL; no shipped scenario uses that bot | `configs/imitation/bc_beginner_warmstart.yaml:51` |
| bc-2 | high | partly: opt-in protection | The first PPO updates degrade a warm start: random critic, value gradient 24-69 times the policy gradient, no KL limit | `reinforcetactics/rl/bootstrap.py:2395` |
| mdp-3 | high | open | At gamma 0.99 per unit action, the win or loss is nearly invisible early in long games | `configs/ppo/bootstrap.yaml:177` |
| sp-1 | high | fixed | Self-play from a Phase B checkpoint silently drops turn discounting, per-turn shaping and the non-farmable seize reward | `scripts/train/train_self_play.py:640` |
| sp-2 | high | fixed | --seed has no effect when self-play starts from a curriculum checkpoint: two seeds give identical weights | `scripts/train/train_self_play.py:646` |
| sp-4 | high | fixed | ppo_training.ipynb: resuming a run that began from a curriculum checkpoint trains 0 steps and saves a final model | `notebooks/ppo_training.ipynb:548` |
| ops-1 | high | fixed | Same as sp-4 and the first half of sp-6 | `notebooks/ppo_training.ipynb:548` |
| feudal-1 | high | fixed | The feudal worker earns about 13 times more for standing on the enemy HQ than for capturing it, and training unlearns winning | `reinforcetactics/rl/feudal_rl.py:1859-1991` |
| feudal-3 | high | fixed | The documented feudal command starts on a random 20x20 map where the untrained agent never wins | `configs/feudal/feudal_rl.yaml:17-18` |
| az-2 | high | partly: small config added | The default AlphaZero run needs an estimated 96 days of single-thread CPU time and about 6 days to its first checkpoint | `reinforcetactics/rl/alphazero_trainer.py:905` |
| ops-2 | high | fixed | Same as az-2: hours per iteration with nothing logged, and the only trainer whose device defaulted to cpu | `scripts/train/train_alphazero.py:234` |
| az-3 | high | fixed | An untrained network's AlphaZero games are cut at 400 actions, and every value target was then 0 | `reinforcetactics/rl/alphazero_trainer.py:479` |
| gap-1 | high | partly: can be measured | A clone that wins 235 of 240 games on three training maps wins 119 of 240 on their mirrored copies; no run measured this | `configs/ppo/bootstrap.yaml` |
| ppo-3 | medium | partly: entropy annealed on stages 2-3 by #462 | On starter_simple the sampled win rate lags far behind greedy play; entropy is only part of the cause | `configs/ppo/bootstrap.yaml:290` |
| curr-1 | medium | partly: baseline and rate recorded | No run record holds a greedy win rate or says what a high one means | `configs/ppo/bootstrap.yaml:230-231` |
| eval-1 | medium | partly: baseline and rate recorded | Same as curr-1, for the canonical and validation configs | `configs/ppo/bootstrap.yaml:230-231` |
| feudal-2 | medium | fixed | Feudal evaluation is greedy only, so an agent stuck in a loop scores 0% and best-model selection runs on shaping reward | `reinforcetactics/rl/feudal_rl.py:1776-1845` |
| bc-6 | medium | open | A clone of a mixed demonstrator is strong greedily and useless when sampled (32/40 against 0/40) | `reinforcetactics/rl/imitation.py:1931` |
| curr-2 | medium | open | Eval screening is off in the two main configs; it would save 8-46% of eval games at almost no risk | `configs/ppo/bootstrap.yaml:213-219` |
| eval-2 | medium | open | Policy-health tracking runs the feature extractor twice per eval step, making eval 1.25-1.8 times as expensive on CPU | `reinforcetactics/rl/evaluation.py:402` |
| eval-3 | medium | open | The screen compares with the threshold instead of the wins the full eval needs, so it stops too few hopeless evals | `reinforcetactics/rl/callbacks.py:674-705` |
| eval-5 | medium | open | Training rollouts already contain wins, draws and losses, but they are not recorded | `reinforcetactics/rl/callbacks.py:241-253` |
| curr-5 | medium | open | Same as eval-5, with evidence that the rollout win rate tracks the gate | `reinforcetactics/rl/callbacks.py:241-253` |
| mdp-1 | medium | open | Winning now returns less than capturing more buildings first (50 against 118-208) | `configs/ppo/bootstrap.yaml:146` |
| mdp-4 | medium | fixed | seize_progress_potential rewarded the agent when the opponent was seizing | `reinforcetactics/rl/gym_env.py:2029-2033` |
| mdp-5 | medium | open | Ability cooldowns and Knight charge distance are not observed, so identical observations can have different legal actions or damage | `reinforcetactics/core/game_state.py:1959` |
| ppo-1 | medium | open | Unscaled returns mean every PPO update is clipped, by factors of 60 to 1,700 | `configs/ppo/bootstrap.yaml:182` |
| ppo-4 | medium | partly: docstring | Turn-level discounting raises the spread of advantages 2-4 times, contrary to its docstring | `reinforcetactics/rl/ppo_extensions.py:14-19` |
| ppo-5 | medium | fixed | target_kl, clip_range_vf and normalize_advantage cannot be set | `reinforcetactics/rl/config.py:224-261` |
| ops-7 | medium | fixed | Same as ppo-5; also, activation_fn strings pass the strict check and crash at model build | `reinforcetactics/rl/config.py:224` |
| bc-3 | medium | partly: warning only | A flat-head clone is useless in play (1 win in 150), and the BC build says nothing about the mismatch | `scripts/train/train_bootstrap.py:637` |
| ops-4 | medium | open | Feudal and AlphaZero leave no structured eval record | `scripts/train/train_feudal_rl.py:808` |
| ops-6 | medium | open | A Vertex restore skips self-play and feudal checkpoints/, and only bootstrap can auto-resume | `scripts/cloud/vertex_train.py:103` |
| ops-10 | medium | partly: usage text | The first usage examples of train_self_play.py train a different, mostly truncated game | `scripts/train/train_self_play.py:17-24` |
| M4 | medium | fixed | No test shows that any RL trainer improves a policy; a flipped policy-loss sign in feudal or AlphaZero passes the related tests | `tests/` |
| sp-3 | medium | fixed | Self-play workers ignore --torch-threads | `reinforcetactics/rl/masking.py:276` |
| sp-5 | medium | fixed | ppo_training.ipynb pairs a turn-discounted learner with per-step shaping on a Phase B hand-off | `notebooks/ppo_training.ipynb:459` |
| sp-6 | medium | fixed | ppo_training.ipynb resumes with an empty opponent pool and overwrites best_model.zip | `notebooks/ppo_training.ipynb:396` |
| sp-7 | medium | partly: usage text | The documented self-play resume command fails or silently changes the experiment | `scripts/train/train_self_play.py:29-31` |
| sp-8 | medium | open | Self-play never scores the policy it starts from | `scripts/train/train_self_play.py:499-528` |
| sp-10 | medium | open | Opponent turns run one at a time inside env.step, so self-play steps 8-12 times slower than scripted opponents | `reinforcetactics/rl/self_play.py:774-849` |
| sp-11 | medium | fixed | --reward-config replaces the whole reward block, returning to 1000-scale rewards | `scripts/train/train_self_play.py:1033` |
| feudal-4 | medium | fixed | Feudal trains and evaluates seat 1 only | `configs/feudal/feudal_rl.yaml:10` |
| feudal-7 | medium | open | The evaluate commands fail on a feudal checkpoint with a zip KeyError | `reinforcetactics/rl/saved_policy.py:100` |
| feudal-8 | medium | fixed | The feudal notebook reads total_mem, which does not exist, on any GPU machine | `notebooks/feudal_rl_training.ipynb:83` |
| feudal-9 | medium | open | On 20x20 maps most of the feudal trainer's CPU time goes to updates; checkpoints are 174 MB | `reinforcetactics/rl/feudal_rl.py:976` |
| bc-4 | medium | fixed | Recorded demonstrations contain unit-readiness flags the training env never shows | `reinforcetactics/rl/imitation.py:438` |
| ops-11 | medium | open | The Vertex guide recommends that same outdated config as the cloning recipe | `configs/ppo/skirmish_bc_selfplay.yaml:25` |
| az-1 | medium | open | The logged AlphaZero value loss hides a large error on unseen games (0.03 logged, 0.48 on new games); that 10 passes per iteration weakens the net is not shown | `reinforcetactics/rl/alphazero_trainer.py:962` |
| az-4 | medium | open | On 20x20 maps the search misses free kills (9 of 22 found), mainly because unvisited actions are scored 0 | `reinforcetactics/rl/mcts.py:710` |
| az-5 | medium | open | AlphaZero never measures strength against a fixed opponent, and the file its bot plays holds the last weights, not the best | `reinforcetactics/rl/alphazero_trainer.py:879` |
| az-6 | medium | open | With fog of war on, the search thinks it has won when the last visible enemy dies (no shipped config uses fog) | `reinforcetactics/rl/mcts.py:117` |
| az-7 | medium | open | AlphaZero's observation cannot tell a fresh unit from one that has only moved or only attacked | `reinforcetactics/rl/mcts.py:357` |
| az-8 | medium | open | The AlphaZero policy names a target cell but not the acting unit, so about 40% of legal actions share an index | `reinforcetactics/rl/mcts.py:682` |
| gap-2 | medium | open | A curriculum model can play only 6 of the 20 1v1 maps and 2 of the 4 maps in the shipped tournament config | `reinforcetactics/game/model_bot.py:363-368` |
| gap-3 | medium | open | A stage the policy already passes still trains for two eval intervals, at least 4.8M steps over the curriculum | `reinforcetactics/rl/callbacks.py:1345-1370` |
| gap-4 | medium | open | Greedy win rates rest on few distinct games (as few as 2 of 60), and nothing reports it | `reinforcetactics/rl/evaluation.py:1341` |
| eval-6 | low | open | The gate samples, most other evaluators play greedily, and the summaries do not say which | `scripts/train/train_self_play.py:514` |
| eval-4 | low | open | The final sanity eval and evaluate_checkpoint.py play one game at a time | `reinforcetactics/rl/bootstrap.py:3417-3464` |
| eval-10 | low | open | Every stage opens with a full 120-game eval that can count for nothing but a baseline | `reinforcetactics/rl/callbacks.py:490` |
| mdp-6 | low | open | per_turn_potential is correct but indirect; per-step shaping with the matching gamma would remove a setting and about 100 lines of checks | `reinforcetactics/rl/gym_env.py:2100-2107` |
| ppo-7 | low | open | Same as mdp-6 | `reinforcetactics/rl/gym_env.py:2102-2103` |
| M1 | low | open | Same as mdp-6: the delayed credit is 0.06% of return variance and does not bias the policy | `reinforcetactics/rl/gym_env.py:2100-2107` |
| mdp-7 | low | open | Legal-action enumeration tests every unit for every own unit; a range prefilter gives 1.2-1.4 times the env speed | `reinforcetactics/core/legal_actions.py:322` |
| mdp-8 | low | open | The turn limit is not observed and the turn feature flattens late in long games | `reinforcetactics/rl/observation.py:247` |
| mdp-9 | low | open | The maps' rotational symmetry is not used (optional idea; no benefit measured) | `reinforcetactics/rl/observation.py:200-330` |
| mdp-12 | low | open | About 8% of a trained policy's steps on starter have end_turn as the only legal action | `reinforcetactics/rl/gym_env.py:1691` |
| ops-8 | low | fixed | PPO runs do not record the gradient norm or how often it is clipped | `reinforcetactics/rl/callbacks.py:178` |
| ppo-6 | low | fixed | ppo.lr_schedule: linear stops learning at each stage's anneal_horizon | `reinforcetactics/rl/config.py:999-1000` |
| curr-3 | low | fixed | Same as ppo-6: no warning is printed | `reinforcetactics/rl/config.py:999-1000` |
| curr-4 | low | open | A stalled run cannot be continued in place; the printed advice omits that the curriculum restarts at stage 1 | `reinforcetactics/rl/bootstrap.py:1557` |
| curr-6 | low | open | Forgetting across maps is not measured during a run | `reinforcetactics/rl/config.py:718` |
| curr-7 | low | open | A kill while a stall is being written leaves a run that every relaunch refuses | `reinforcetactics/rl/bootstrap.py:1595-1607` |
| eval-8 | low | open | A checkpoint does not store its turn limit or roster, so a copied zip gives no mismatch warning | `reinforcetactics/rl/gym_env.py:1327` |
| eval-11 | low | open | Every tournament game of a stochastic model bot uses the same random stream | `reinforcetactics/tournament/bots.py:222-266` |
| ops-5 | low | open | summarize_seeds accepts runs of other trainers and prints an empty report | `reinforcetactics/experiments/run_state.py:38-39` |
| ops-9 | low | open | The four trainers use the same flags for different things | `scripts/train/train_self_play.py:35` |
| ops-13 | low | open | Config validation accepts batch sizes and step limits that cannot work well | `reinforcetactics/rl/config.py:1246` |
| sp-9 | low | open | Pool win rates count draws as losses, which misleads the optional pfsp and prioritized strategies | `reinforcetactics/rl/self_play.py:317-347` |
| ops-3 | low | open | The self-play script records less than the notebook | `scripts/train/train_self_play.py:499-528` |
| feudal-5 | low | open | The worker hardly reacts to the manager's goal (or to the board) after 20k steps | `reinforcetactics/rl/feudal_rl.py:497-502` |
| feudal-6 | low | partly: warning only | Feudal logs lack a win rate, KL and a gradient-norm warning | `scripts/train/train_feudal_rl.py:790` |
| ops-12 | low | fixed | Same as feudal-8; also an outdated comparability claim | `notebooks/feudal_rl_training.ipynb:83` |
| feudal-13 | low | fixed | The feudal config collects from one env, the bare command from four | `configs/feudal/feudal_rl.yaml:24-27` |
| M5 | low | fixed | Same as feudal-3; the self-play half was wrong, a test keeps that file in step | `configs/feudal/feudal_rl.yaml:17-41` |
| bc-5 | low | open | Demonstrations cannot come from replays or trained models | `reinforcetactics/rl/imitation.py:412-448` |
| bc-7 | low | open | The end_turn weight of 30 is well above the real 5-7 to 1 imbalance; whether it hurts is not shown | `reinforcetactics/rl/imitation.py:2848` |
| bc-8 | low | open | The comment that cloning needs multi_discrete is outdated; the clone-to-self-play route works but is undocumented | `configs/ppo/skirmish_bc_selfplay.yaml:25` |
| sp-14 | low | open | skirmish_bc_selfplay.yaml contains no self-play | `configs/ppo/skirmish_bc_selfplay.yaml:1` |
| bc-10 | low | open | Cloning options differ between the three entry points | `scripts/train/train_bootstrap.py:314-319` |
| mdp-10 | low | open | The type-by-target flat mask and its helpers serve no current action space | `reinforcetactics/rl/gym_env.py:108` |
| mdp-11 | low | open | build_flat_actions defaults to the oldest table version | `reinforcetactics/rl/gym_env.py:677` |
| ppo-8 | low | open | TurnDiscountedMaskablePPO copies 83 lines of sb3-contrib to pass one flag | `reinforcetactics/rl/ppo_extensions.py` |
| ppo-9 | low | open | ActionPointerHead.forward scores actions in two near-copies | `reinforcetactics/rl/pointer_policy.py:260-340` |
| ppo-10 | low | open | MlpPolicy and CnnPolicy pass validation but cannot work; the config docstring example is wrong | `reinforcetactics/rl/config.py:1359` |
| curr-8 | low | open | Resume checks are written out in both the script and the runner | `scripts/train/train_bootstrap.py:964-1039` |
| curr-9 | low | open | bootstrap.py has 3,533 lines and an 880-line function | `reinforcetactics/rl/bootstrap.py` |
| curr-10 | low | open | SaveModelAtomicallyCallback and the eval-replay options are used only by tests | `reinforcetactics/rl/callbacks.py:118` |
| eval-7 | low | open | merge_eval_results re-derives what re-aggregating the episode records gives exactly | `reinforcetactics/rl/evaluation.py:1072` |
| eval-9 | low | open | Three helpers in saved_policy.py and self_play.py are used only by tests | `reinforcetactics/rl/saved_policy.py:87` |
| sp-12 | low | open | Unused helpers in self_play.py | `reinforcetactics/rl/self_play.py` |
| sp-13 | low | open | _apply_ppo_resume_overrides repeats what SB3's load(**kwargs) does | `scripts/train/train_self_play.py:338-374` |
| feudal-10 | low | open | Two feudal rollout collectors give bit-identical results | `reinforcetactics/rl/feudal_rl.py:1121-1219` |
| feudal-11 | low | open | Unmasked feudal sampling code is used only by tests | `reinforcetactics/rl/feudal_rl.py:72` |
| feudal-12 | low | owner's decision | The feudal trainer is about 7,400 lines with no trained checkpoint (owner's decision) | `reinforcetactics/rl/feudal_rl.py` |
| az-11 | low | open | Duplicated helpers and play loops in the AlphaZero code | `reinforcetactics/rl/mcts.py:242` |
| bc-9 | low | open | imitation.py passes 12 settings by hand through six signatures | `reinforcetactics/rl/imitation.py:442` |
| M6 | low | open | Dead-code scan: 10 of 16 candidates can go, 4 would have been mistakes |  |
| az-9 | low | open | Each search clone deep-copies the game's random generator and then replaces it | `reinforcetactics/rl/mcts.py:104` |
| az-10 | low | open | The replay buffer needs about 10 GB at its default size on 20x20 maps | `reinforcetactics/rl/alphazero_trainer.py:230` |
| gap-5 | low | open | Mixed stages give the hard opponent half the episodes but 25-37% of the training steps when the learner loses quickly | `reinforcetactics/game/bot.py:1247` |
| gap-6 | low | open | Each run seed fixes one unbalanced easy/hard split for all nine mixed stages | `reinforcetactics/rl/bootstrap.py:2536` |
| gap-7 | low | open | The Phase B network spends about half its convolution work on padding | `reinforcetactics/rl/pointer_policy.py:145-189` |
| gap-8 | low | open | The mypy result depends on whether types-PyYAML is installed | `reinforcetactics/rl/config.py:65` |
| gap-9 | low | open | The Vertex default machine is smaller than the one the time estimates assume | `scripts/cloud/submit_vertex_job.sh:64-65` |
