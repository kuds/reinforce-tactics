# Scripted difficulty levels

Choose **Beginner**, **Medium**, **Advanced** or **Master** in the new-game player menu. The same opponents are available in training and tournaments by their identifiers.

| Level | Identifier | What the bot does |
| --- | --- | --- |
| Beginner | `difficulty_beginner` | Recruits, attacks nearby enemies and moves toward captures using the basic scripted strategy. |
| Medium | `difficulty_medium` | Assigns capture targets, coordinates attacks and defends friendly structures under capture. |
| Advanced | `difficulty_advanced` | Adjusts its army to the game phase and visible enemies. It prioritizes Warriors while it has fewer than two, and recruits again when movement frees a production building. |
| Master | `difficulty_master` | Prioritizes Warriors while it has fewer than five. It uses threat estimates for retreat and charge landings and uses haste to complete a second action. |

The historical `simple`, `medium`, `advanced` and `master` identifiers keep the strategies used in saved games, training runs and the calibrated PPO curriculum. To train against a new level, select its `difficulty_*` identifier. A `mixed` stage can draw an easier or harder tier at episode start, which is useful for a particularly large difficulty step.

## Held-out games on the five curriculum maps

The strategies were frozen at `15b4c1a` before testing seeds 351000–351063. Each adjacent pair played both seats on each map at its configured turn limit, for **1,920 games**. All completed without errors or forced end turns. Results below are wins–draws–losses for the higher tier.

| Map (turn limit) | Medium vs Beginner | Advanced vs Medium | Master vs Advanced |
| --- | ---: | ---: | ---: |
| Starter (20) | 65–58–5 | 128–0–0 | 119–0–9 |
| Beginner (75) | 126–2–0 | 128–0–0 | 127–0–1 |
| Intermediate (75) | 128–0–0 | 128–0–0 | 127–0–1 |
| Skirmish (120) | 105–4–19 | 128–0–0 | 118–0–10 |
| Corner Points (200) | 59–31–38 | 128–0–0 | 103–0–25 |
| **All maps** | **483–95–62** | **640–0–0** | **594–0–46** |

With half credit for draws, the three aggregate scores were **82.9%, 100% and 92.8%**. Their conservative 95% intervals were 67.9–93.0%, 94.4–100% and 80.8–98.5%. Each seed contributes one score averaged over both seats and all five maps. The closest matchup was Medium against Beginner on Corner Points at 58.2% (41.3–73.9%). The Medium-to-Advanced jump is large enough to warrant a mixed-opponent stage if these levels are used in PPO.

The GUI uses deterministic tie-breaking. In a separate 180-game check through the GUI bot factory, each higher tier scored above 50% on all five maps. Their aggregate records were 54–6–0, 60–0–0 and 59–0–1. All 30 save/load checks reproduced the winner, final turn and remaining replay actions. These comparisons measure play between bots. Human difficulty and PPO learning speed have separate outcomes.

### Custom unit rosters

When Warriors are disabled, Master favors an affordable combat unit with high durability for its price. In a separate 120-game check on Beginner, Corner Points and The Narrows (seeds 780310–780314, both seats), Master beat Advanced on all four tested rosters. Its win counts out of 30 were 18 with Archer/Mage/Cleric, 25 with Barbarian/Archer/Knight/Rogue/Sorcerer, 22 with Mage/Archer/Knight and 25 with Barbarian/Rogue/Sorcerer. A support-only roster retains the existing support recruitment behavior.

An earlier ten-seed check (33501–33510) found an inversion on that last roster. Advanced won only 6 of 60 games against Medium with Barbarian/Rogue/Sorcerer. Check matchups separately when changing the enabled units.

### Reproduce the standard-roster report

From the repository root, run

```bash
for pair in "beginner medium" "medium advanced" "advanced master"; do
  read -r easier harder <<< "$pair"
  python scripts/eval/bot_ladder.py --config configs/ppo/bootstrap.yaml \
    --opponents "difficulty_$easier" "difficulty_$harder" \
    --seeds 64 --seed-base 351000 --workers 4 --chunk 2 --out-dir "/tmp/rt-tiers/$harder"
done
python scripts/eval/difficulty_report.py /tmp/rt-tiers/{medium,advanced,master}/ladder.json
```

To include the four difficulty levels alongside the historical opponents in the tournament CLI, pass `--include-difficulty-tiers`.

## Full scripted round robin

All 12 registered entries played every other entry on the five curriculum maps, at the shipped turn limits. Each pairing played 25 fresh seeds per map (482000–482024) in both seats. All **16,500 games** finished without errors or forced turns. There were 11,860 eliminations, 3,116 HQ captures and 1,524 clock draws. [Full standings and head-to-head matrix](../benchmarks/scripted_difficulty/README.md) · [Per-map and per-seat CSV](../benchmarks/scripted_difficulty/round_robin.csv) · [Individual game records](../benchmarks/scripted_difficulty/round_robin.json.gz)

**Public Master won every matchup.** It finished first of 12 with 2,732 wins and 18 losses. All 18 losses came against public Advanced, which it beat 232–18. Master won that matchup on all five maps. Corner Points was the closest at 39–11.

**Beginner finished fourth among the four public levels. Historical Simple finished fourth among the four historical tactical bots and ninth in the full field.** Random, Balanced Random and Noop were below it in the standings. The full field includes two pairs of equivalent strategies: Beginner/Simple and public/historical Medium. Pooling equivalent entries and weighting each distinct opposing policy equally put Simple/Beginner seventh of ten. The full report gives both rankings.

Rank alone does not predict every matchup. Simple placed ahead of Random overall but went 16–159–75 against it (wins–draws–losses). On the held-out Funnel Point board, a separate 56-game public tournament with eight tactical entrants saw Master and Advanced split their two games and both finish 13–1. Historical Advanced finished last on that board, at 3–11. The CLI matrix uses wins–losses–draws. [Funnel Point CLI matrix](../benchmarks/scripted_difficulty/funnel_point_matrix.csv)

To verify the saved tournament without replaying it:

```bash
gzip -dc benchmarks/scripted_difficulty/round_robin.json.gz > /tmp/rt-scripted-round-robin.json
python scripts/eval/round_robin_report.py /tmp/rt-scripted-round-robin.json
```

To rerun the tournament:

```bash
python scripts/eval/bot_ladder.py --config configs/ppo/bootstrap.yaml \
  --opponents difficulty_beginner difficulty_medium difficulty_advanced difficulty_master \
    simple medium advanced master random balanced_random mixed noop \
  --seeds 25 --seed-base 482000 --workers 4 --chunk 2 --out-dir /tmp/rt-all-scripted
python scripts/eval/round_robin_report.py /tmp/rt-all-scripted/ladder.json
```

## Impact on the RL training pipeline

The new levels give PPO a graded set of training opponents and a reproducible benchmark. The shipped 24-stage PPO curriculum and its eight-stage validation slice still select their original opponents by name. The public Beginner and Medium use the same strategies as historical Simple and Medium. Public Advanced and Master provide new matchups. Existing checkpoints can play against them directly. Record the opponent identifier alongside the map, turn cap, enabled roster, seed and policy mode when comparing results. [Canonical curriculum](../configs/ppo/bootstrap.yaml) · [Validation slice](../configs/ppo/bootstrap_validation.yaml)

**Bootstrap PPO.** The opt-in curriculum changes two stages on the Beginner map, immediately after `beginner_mixed_50`. On the bridge, each episode draws public Medium with probability 75% or public Advanced with probability 25%. Both seats train. The pure-Advanced stage follows. The other 22 stages retain their original settings. [Bridge curriculum](../configs/ppo/bootstrap_advanced_bridge.yaml)

Screening and checkpoint selection on the bridge use the stochastic policy against **pure public Advanced**. A policy that wins every Medium game and loses every Advanced game could score 75% on the training mix. Its promotion score is zero. The proposed bridge threshold is the one-sided 95% Wilson lower bound of 0.10 in **each** seat. With 60 games per seat, that takes at least 10 wins per seat. After two qualifying screens, the exact checkpoint selected for handoff must clear the same threshold on fresh seeds. The following pure-Advanced stage uses the existing pooled 0.43 threshold, which requires 61 wins across 120 games. Master stays available for a later evaluation.

To run the full opt-in curriculum from the beginning, use

```bash
python scripts/train/train_bootstrap.py --config configs/ppo/bootstrap_advanced_bridge.yaml --strict
```

Use `--check-only` to inspect the stage sequence and budgets. To continue from a checkpoint that cleared the current `beginner_mixed_50` stage, set `CHECKPOINT` to its confirmed archive and start the following 15 stages in a fresh directory.

```bash
python scripts/train/train_bootstrap.py --config configs/ppo/advanced_bridge_handoff.yaml \
  --set "warm_start_path=$CHECKPOINT" --output-dir "$OUT/advanced-bridge" --strict
```

For a short comparison from the same weights, use the one-stage pilot. An interrupted historical run resumes with its recorded curriculum. In the matched three-seed pilot, both bridges lost every pure-Advanced game after 65,536 steps per seed. The archived starting checkpoint also fell below the current predecessor threshold. The bridge remains opt-in pending a full-budget comparison from a current confirmed handoff. [Matched experiment and reproduction commands](../benchmarks/ppo_advanced_bridge/README.md)

**Self-play and imitation.** The shipped self-play config trains against frozen snapshots on Skirmish and evaluates against `bot`, the historical Simple policy. Use `--eval-opponent difficulty_advanced` to change evaluation. To train against it too, use `--mode mixed --bot-ratio 0.25 --bot-opponent difficulty_advanced`; this ratio allocates workers. A behavior-cloning scenario can independently specify `demonstrator: difficulty_master` and `opponent: difficulty_advanced`. The shipped scenarios for Master record it on the five curriculum maps against four opponents, for the curriculum whose policy reads its actions. The builder takes the action space from the curriculum config, and it warns when a flat action head cannot read the actions it is taught. [Self-play configuration](../configs/self_play/self_play.yaml) · [Master demonstrations](../configs/imitation/bc_master_warmstart.yaml) · [Matching curriculum](../configs/ppo/bootstrap_pointer.yaml)
