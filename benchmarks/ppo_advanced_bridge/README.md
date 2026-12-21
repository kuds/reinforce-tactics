# PPO bridge from Medium to public Advanced

The bridge gives the learner a public Advanced opponent in 25% of Beginner-map training episodes. Promotion depends on winning against that opponent from both seats. This experiment compares the public-Advanced bridge with a control that draws historical Advanced at the same rate. The remaining 75% of episodes use public Medium in both arms. [Opt-in curriculum](../../configs/ppo/bootstrap_advanced_bridge.yaml) · [Fixed-budget pilot](../../configs/ppo/advanced_bridge_pilot.yaml)

## Results

**Neither bridge produced a win or draw against pure public Advanced in four PPO updates.** At every training seed, each final policy lost all 60 games in each seat, in both policy modes. A single 0/60 seat result has a two-sided 95% Wilson upper bound of 6.0%. All checkpoints reused the same evaluation seeds. The independent training comparisons are the three matched seed pairs.

The records below are wins–draws–losses. Each arm sums its three frozen checkpoints. The incoming column scores the common starting checkpoint once.

| Map and evaluated opponent | Policy | Incoming | 25% historical Advanced | 25% public Advanced |
| --- | --- | ---: | ---: | ---: |
| Beginner · public Advanced | Stochastic | 0–0–120 | 0–0–360 | 0–0–360 |
| Beginner · public Advanced | Greedy | 0–0–120 | 0–0–360 | 0–0–360 |
| Beginner · public Medium | Stochastic | 2–1–37 | 56–2–62 | 51–2–67 |
| Beginner · public Medium | Greedy | 40–0–0 | 120–0–0 | 120–0–0 |
| Beginner · historical Advanced | Stochastic | 0–0–40 | 1–1–118 | 1–0–119 |
| Beginner · historical Advanced | Greedy | 39–0–1 | 117–0–3 | 117–0–3 |
| Starter · historical Medium | Stochastic | 7–6–27 | 66–26–28 | 57–21–42 |
| Starter · historical Medium | Greedy | 40–0–0 | 120–0–0 | 120–0–0 |

**The greedy rows are not evidence of learning.** They are the results of one fixed rule that needs no network: always play the first entry of the legal-action table. The numbers above are unchanged; what they measure is this rule. Two checks show it.

- The recorded games alone show that training did not change greedy play. In [games.csv.gz](games.csv.gz), the six trained checkpoints played 240 greedy games each, and all six have the same outcome, number of turns and number of actions in 240 of the 240. In stochastic mode that holds for none of the 240.
- The rule was then played on the same four panels, seeds and seats (`reinforcetactics.rl.evaluation.FirstActionPolicy`, action table version 1). It reproduced the outcome, turns and actions of the trained checkpoints in all 240 games. It also won all 120 games of the entry check below and gave the same record as the greedy policy in every cell of the recruitment diagnostic.

The incoming checkpoint was already close to the rule. Its greedy games have the same outcome in all 240 cases, and also the same turns and actions in 120, of which 119 are against public Advanced. Only the stochastic rows compare what the two arms learned.

```python
import collections, csv, gzip

games = collections.defaultdict(set)
with gzip.open("benchmarks/ppo_advanced_bridge/games.csv.gz", "rt") as stream:
    for row in csv.DictReader(stream):
        if row["mode"] == "greedy" and row["arm"] != "incoming":
            game = (row["map"], row["opponent"], row["seat"], row["evaluation_seed"])
            games[game].add((row["outcome"], row["turns"], row["agent_actions"]))
print(len(games), sum(len(results) == 1 for results in games.values()))  # 240 240
```

Both arms improved stochastic play against Medium on Beginner and Starter. On Starter the public bridge won nine fewer games than the control in aggregate. Across individual training seeds the public bridge’s difference ranged from 30 percentage points lower to 12.5 points higher. Every one of the 3,360 held-out games completed with zero invalid actions. [Per-seat results and checkpoint hashes](results.csv) · [Individual game outcomes, turns and action counts](games.csv.gz)

**The learner had less practice against public Advanced than the episode mix suggests.** Across 196,608 training steps per arm, historical Advanced supplied 26,152 decisions (13.3%) and public Advanced supplied 18,438 (9.4%). Both appeared in about 26.5% of completed training episodes. The public-Advanced games ended sooner. [Training exposure by seed, seat and opponent](exposure.csv)

**Curriculum decision.** Keep the bridge opt-in. The archived policy started below the current predecessor threshold, and this four-update pilot gives no evidence for replacing the canonical progression. To assess the full bridge, use a checkpoint that earned a fresh confirmation on the current `beginner_mixed_50` stage, run matched seeds for the full stage budget, and check pure-Advanced wins and Starter retention at the same training steps. The handoff config starts at the bridge and preserves the remaining 15 stages. [Full-budget handoff](../../configs/ppo/advanced_bridge_handoff.yaml)

## Starting strength on the current rules

In a separate entry check, the frozen incoming policy played the stage immediately before the bridge, `beginner_mixed_50`, which draws Simple or Medium with equal probability. The stochastic policy went **12–30–78** (wins–draws–losses), with 1 win as Player 1 and 11 as Player 2. Its pooled one-sided 95% Wilson lower bound was **0.063**, below the current stage’s **0.53** threshold. The greedy policy won all 120 games, as the first-legal-action rule does. PPO screens the stochastic policy, so this archive would have stalled before the bridge on this block. The 240 entry-check games are separate from the matched comparison.

## Protocol

All six runs started from the same MaskablePPO checkpoint and optimizer state. The archived v52a checkpoint had cleared `beginner_mixed_50` at 2,950,000 training steps under older damage and unit-cost rules. The study used the current game rules, standard roster, original v1 flat action decoder, 512 actions and 10 × 12 observation padding. Its legal action tables and observations matched the archived implementation at 200 sampled positions. Only users with the archived weights can reproduce this exact starting point. Compatible checkpoints can run the same comparison.

| Setting | Value |
| --- | --- |
| Incoming checkpoint SHA-256 | `2382ac7cba1d990a7854b5291ae8c643c80fee2e28c1b9595cf089263c32ed67` |
| Training seeds in each arm | 42, 1042, 2042 |
| Training per checkpoint | 65,536 environment steps, four rollouts of 8 environments × 2,048 steps |
| PPO updates | 10 epochs per rollout, minibatch size 256, learning rate 0.0003, entropy coefficient 0.05 |
| Training and evaluation | CPU, one Torch thread, eight in-process environments, random training seats |
| Software | Python 3.12.14, PyTorch 2.15.0+cpu, Stable-Baselines3 and sb3-contrib 2.9.2, NumPy 2.3.5 |

The study scored the frozen endpoint after the fourth update. Both arms spent the full budget. The benchmark bypasses screening and early stopping during training. The full curriculum selects checkpoints on stochastic play against pure public Advanced and separately confirms the selected checkpoint on fresh games.

Each checkpoint plays the same 480 held-out games. Stochastic evaluation samples from the policy that PPO trains. Greedy evaluation takes its highest-probability legal action, which for these checkpoints is the first legal one (see [Results](#results)). Each seat receives a disjoint block of episode seeds, reused across checkpoints and modes. Master is held out of this comparison.

| Evaluation opponent | Map and turn cap | Games per seat per mode | First seed for P1 | First seed for P2 |
| --- | --- | ---: | ---: | ---: |
| Public Advanced | Beginner, 75 | 60 | 18435000 | 18435060 |
| Public Medium | Beginner, 75 | 20 | 18445000 | 18445020 |
| Historical Advanced | Beginner, 75 | 20 | 18455000 | 18455020 |
| Historical Medium (retention) | Starter, 20 | 20 | 18465000 | 18465020 |

## Reproduce the comparison

From the repository root with the RL dependencies installed, set `CHECKPOINT` to the incoming v1 MaskablePPO archive and `OUT` to a new output directory. In-process batched evaluation and one numerical thread are part of the reproduction protocol.

```bash
export PYTHONHASHSEED=0
study=benchmarks/ppo_advanced_bridge/reproduce.py
python "$study" eval --checkpoint "$CHECKPOINT" --out "$OUT/incoming"
for seed in 42 1042 2042; do
  for arm in control treatment; do
    run="$OUT/${arm}_${seed}"
    python "$study" train --checkpoint "$CHECKPOINT" --arm "$arm" --seed "$seed" --out "$run"
    python "$study" eval --checkpoint "$run/endpoint.zip" --out "$run/panel"
  done
done
```

To check the incoming policy against the current predecessor, use the optional `predecessor` panel. It takes the map, clock, and 50% historical Simple / 50% historical Medium mixture directly from `beginner_mixed_50`. Each mode uses seeds 18475000–18475059 for P1 and 18475060–18475119 for P2.

```bash
python "$study" eval --checkpoint "$CHECKPOINT" --panel predecessor --out "$OUT/predecessor"
```

To run the bridge inside the standard trainer with screening and confirmation enabled, select the full curriculum. Use the pilot config to exercise a fixed budget from a saved checkpoint.

```bash
python scripts/train/train_bootstrap.py --config configs/ppo/advanced_bridge_pilot.yaml \
  --set "warm_start_path=$CHECKPOINT" --seed 42 --strict --output-dir "$OUT/pilot"
```

The pilot allows only one eligible screen at 65,536 steps, so its two-screen promotion rule ends the run with exit code 3. Its fixed-budget weights are in `beginner_public_advanced_bridge_25/stage_final.zip`. A production bridge stage has a three-million-step budget per attempt and screens every 100,000 cumulative steps. [Gate rules and full curriculum command](../../docs/scripted_difficulty.md#impact-on-the-rl-training-pipeline)

## Recruitment diagnostic

A separate 320-game evaluation isolated the two changes from historical to public Advanced. The archived incoming checkpoint played on Beginner with a 75-turn limit. Each opponent and policy mode used the same 20 seeds per seat, 18485000–18485019 for P1 and 18485020–18485039 for P2. The table shows the learner’s wins–draws–losses.

| Opponent | Greedy P1 | Greedy P2 | Stochastic P1 | Stochastic P2 |
| --- | ---: | ---: | ---: | ---: |
| Historical Advanced | 20–0–0 | 20–0–0 | 0–0–20 | 0–0–20 |
| Warrior priority only | 20–0–0 | 20–0–0 | 0–0–20 | 0–0–20 |
| Post-movement recruitment only | 0–0–20 | 0–0–20 | 0–0–20 | 0–0–20 |
| Full public Advanced | 0–0–20 | 0–0–20 | 0–0–20 | 0–0–20 |

Under greedy play, enabling a second recruitment pass after movement changed all 40 matched wins into losses, with either set of purchase priorities. Giving Warriors higher priority while fewer than two were fielded left every greedy outcome unchanged. The first-legal-action rule has the same four greedy records, so these two columns show how that rule fares against each opponent, not how a learned policy does. Neither single-change opponent provided an intermediate win rate for this frozen stochastic policy.

```bash
PYTHONHASHSEED=0 python "$study" ablate --checkpoint "$CHECKPOINT" --out "$OUT/recruitment"
```
