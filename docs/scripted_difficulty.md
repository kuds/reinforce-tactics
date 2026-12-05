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

**Bootstrap PPO.** First score a saved checkpoint against each pure level in both seats. Public Advanced’s 640 wins in 640 games against Medium make it a substantial change to an existing stage. A bridge can introduce Advanced on a fraction of episodes. At 25% Advanced, winning every Medium game and losing every Advanced game still gives an expected 75% mixed win rate. Track pure-Advanced wins separately before advancing the learner.

This command checks a Beginner-map experiment that introduces public Advanced at 25% of bridge episodes and uses it alone in the following stage:

```bash
python scripts/train/train_bootstrap.py --config configs/ppo/bootstrap.yaml --strict --check-only \
  --set 'curriculum.stages[beginner_mixed_med_adv_50].opponent_kwargs.hard=difficulty_advanced' \
  --set 'curriculum.stages[beginner_mixed_med_adv_50].opponent_kwargs.p_hard=0.25' \
  --set 'curriculum.stages[beginner_advanced].opponent=difficulty_advanced'
```

To decide whether to adopt it, fork the same compatible checkpoint for each of three spaced training seeds. Give both branches the same interaction budget and 25% hard-opponent exposure. Use historical Advanced in the control and public Advanced in the other branch. Evaluate both on identical held-out episodes against pure public Advanced, historical Advanced, and earlier map tops, in greedy and stochastic modes. Compare per-seat wins, draws, losses and steps spent. Retain Master as a held-out opponent while testing this transition. The evaluation command and seed protocol are in the [runbook](validation_run.md#evaluate-a-checkpoint-on-held-out-episodes).

**Self-play and imitation.** The shipped self-play config trains against frozen snapshots on Skirmish and evaluates against `bot`, the historical Simple policy. Use `--eval-opponent difficulty_advanced` to change evaluation. To train against it too, use `--mode mixed --bot-ratio 0.25 --bot-opponent difficulty_advanced`; this ratio allocates workers. A behavior-cloning scenario can independently specify `demonstrator: difficulty_master` and `opponent: difficulty_advanced`. Its MultiDiscrete action head differs from the flat action head used by canonical PPO. [Self-play configuration](../configs/self_play/self_play.yaml) · [Imitation scenarios](../configs/imitation/bc_skirmish_warmstart.yaml)

A 40-step PPO warm-start smoke run wrote a checkpoint against the new mix and completed 16 held-out games across four opponents, both seats and both policy modes. It verifies the training and evaluation paths. The effect on learned win rate and training time still needs the matched comparison.
