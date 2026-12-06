# Hanabi training results

On **1,024 fresh two-player deals**, the strongest trained pair averaged **22.74/25**, compared with **19.84 for Group** and **15.67 for Lantern**. It scored 25 on 178 deals and never fused out. Its gain over Lantern was **7.07 points** (whole-deal paired 95% interval **6.89 to 7.24**). The pair uses an explicit slot convention. With an unbriefed Group bot it averaged **0.92** and fused out on 90.4% of games.

**For a person trying a local game, start with the mixed-partner specialist.** It scored 22.02 with itself, 21.25 with Group, 17.56 with Lantern, 17.63 with Spark, and 14.53 with Literal, the partner held out throughout fitting and selection. It beat Adaptive with all four fixed partners. These are bot games. The [literature review](literature.md) explains why a human trial needs both score and preference measures.

From this worktree, start the browser with one of the following commands and open `http://127.0.0.1:8765`. Each loads the checkpoint used in the official tournament. The shared-code partner previews what a clue signals about card positions, including clues that match no cards.

```sh
# Trained to cooperate with different partners.
python3 -m hanabi.server --model specialist-mixed=docs/training-20261205/models/teammate.json

# Shared slot convention. Best with a partner who knows the code.
python3 -m hanabi.server --model protocolvalue=docs/training-20261205/models/selfplay.json

# Standalone neural move scorer. Requires NumPy.
python3 -m hanabi.server --model distill=docs/training-20261205/models/neural.npz
```

Two players share a score out of 25. A third misplay scores zero. These experiments use the browser rules, including clues that touch no cards. The checkpoints consume an acting player's view, including the visible partner hand and public history. The simulations use private cards only inside the game engine, for offline supervised labels, or to score a completed rollout.

## Held-out team scores

Each cell is the mean official score out of 25 on the same 1,024 unseen decks. A self-play cell pairs two copies of the named player. Every distinct mixed team played 2,048 games, alternating seats on each deck. Group uses the written play/save conventions, Lantern counts visible cards, Spark also risks uncertain plays, and Literal requires direct evidence before playing.

| Player | Self-play | With Group | With Lantern | With Spark | With Literal |
|---|---:|---:|---:|---:|---:|
| Self-play finalist | 22.74 | 0.92 | 6.77 | 6.83 | 5.25 |
| Neural move scorer | 22.48 | 21.39 | 13.07 | 12.82 | 10.97 |
| Mixed-partner specialist | 22.02 | 21.25 | 17.56 | 17.63 | 14.53 |
| Adaptive | 20.48 | 20.25 | 16.17 | 16.14 | 13.90 |
| Group | 19.84 | 19.84 | 8.04 | 8.12 | 6.24 |
| Lantern | 15.67 | 8.04 | 15.67 | 15.78 | 13.16 |

| Self-play | Perfect 25 | Fused out | Paired points over Group [95% interval] |
|---|---:|---:|---:|
| Self-play finalist | 17.4% | 0.0% | +2.90 [+2.73, +3.06] |
| Neural move scorer | 18.7% | 0.0% | +2.64 [+2.47, +2.82] |
| Mixed-partner specialist | 15.1% | 0.0% | +2.17 [+1.99, +2.35] |
| Adaptive | 3.3% | 0.0% | +0.63 [+0.46, +0.81] |
| Group | 2.4% | 0.0% | Reference |
| Lantern | 0.0% | 0.0% | -4.17 [-4.38, -3.96] |

| Fixed partner | Specialist gain over Adaptive [95% interval] | Specialist fuse-outs | Adaptive fuse-outs |
|---|---:|---:|---:|
| Group | +1.00 [+0.88, +1.12] | 0.2% | 0.0% |
| Lantern | +1.39 [+1.26, +1.53] | 0.0% | 0.0% |
| Spark | +1.48 [+1.35, +1.62] | 0.0% | 0.0% |
| Literal | +0.63 [+0.49, +0.79] | 0.0% | 0.0% |

### Recurrent controls

These checkpoints used 196,608 actions per training stage. Scratch and warm RL used the same training seed, action budget and sampled inference. The pretrained control is the actual seed-11 starting checkpoint for the warm run. The separate greedy control is the best greedy imitation seed on validation.

| Self-play control | Mean / 25 | Fused out |
|---|---:|---:|
| Scratch RL, seed 11 | 0.62 | 33.0% |
| Imitation before warm RL, seed 11 | 0.00 | 100.0% |
| Imitation + RL, seed 11 | 2.11 | 21.4% |
| Greedy imitation, seed 37 | 0.32 | 89.3% |

### Where the remaining points went

Replaying the frozen self-play games reproduced every final score and ending. At the terminal board, a color is blocked above the first unplayed rank whose copies are all in the discard pile. The other unbuilt points were still physically possible when the game ended. Some could already have been out of reach in the turns available. All quantities below are points per deal.

| Player | Lost to blocked colors | Unbuilt below remaining color ceilings | Board points forfeited to a fuse |
|---|---:|---:|---:|
| Self-play finalist | 1.47 | 0.79 | 0.00 |
| Neural move scorer | 1.84 | 0.68 | 0.00 |
| Mixed-partner specialist | 2.11 | 0.88 | 0.00 |
| Adaptive | 3.19 | 1.33 | 0.00 |
| Group | 3.99 | 1.17 | 0.00 |
| Lantern | 6.22 | 3.10 | 0.00 |

Of the self-play finalist’s 2,314 missing points, **1,503 (65%)** were blocked by the loss of a last copy. An unplayed five alone accounted for 676 of those points. This makes choosing when to spend a clue to protect a five a more specific training target than increasing the weight on every discard.

[Complete scorecard](scorecard.json) · [Per-deal team results](final-teams.json.gz) · [Per-deal controls](final-controls.json.gz) · [Model freeze and qualification results](selection.json) · [Terminal boards](terminal-boards.json)


## An example of what the neural student learned

Red was at 2. The partner held white 5, red 5, red 4, yellow 5, and red 3, oldest to newest. Group would spend a token to clue the three 5s. The student instead clued **3**, pointing to the playable red 3. The partner played it. After the 5 clue the same partner discarded it. With the same deck and frozen student taking all later turns, the 3 clue finished at **21**, the 5 clue at **15**. This example was selected from validation games to illustrate one decision. The matched test scorecard measures how often the policies helped over many deals. [Machine-readable position and branch outcomes](clue-example.json)

## What changed during training

- The small recurrent network could learn to predict common Group moves yet repeatedly failed in complete games. Three ordinary imitation checkpoints scored 0.00–0.34 in greedy self-play on 128 validation deals. Reinforcement learning from their weights reached 0.57–2.20 with sampled actions. A matched from-scratch control reached 0.00–0.68.
- A neural player scoring each legal move with public features for clue focus, chop, playability and card scarcity learned to match Group. A learned ranker then compared the terminal consequences of different clues on identical deals. Its student learned from those decisions, with extra weight on examples where the teacher disagreed with Group.
- The unfamiliar-partner model learned which deviations improve final score with a literal teammate. Its mixed mode observes public moves to decide when a partner is likely to understand the Group conventions. Spark was excluded from fitting and used during validation. The named Literal heuristic was reserved for the official test.
- A separate pair of agents shared a slot code using the browser's empty-clue rule. The available message meanings were designed explicitly. Simulation scores selected the code parameters, and counterfactual training learned when to depart from its default move. This family assumes both players know the code.

## Reproducibility

The [experiment plan](../../plans/model-strength-2026-12-05.md) records the decision points and action budgets. Training, model selection and official test deals use separate seed domains. Mixed teams play both seats on each deck. Uncertainty intervals resample whole decks, averaging both seat orders first. They describe the frozen checkpoints on the sampled deals. Human-team results have not been measured. The selection manifest identifies each frozen checkpoint by SHA-256. The two panels contain 54,272 recorded games, including 1,024 copies of the shared Group self-play control. The verifier rechecks deck generation, checkpoints, outcomes, action counts, means, and paired intervals. A separate replay matched every score and ending in the 6,144 self-play games.

```sh
python3 docs/training-20261205/verify.py
```

## Train a new clue ranker

This is the shortest independent experiment to repeat. The trainer forks each simulated position, tries an alternative clue on the same hidden deal, and compares the two terminal team scores. At inference the ranker sees only the acting seat's observation. Use a fresh output directory for each experiment. NumPy is needed for the fit.

```sh
mkdir -p reports/my-ranker
python3 -m hanabi.clue_ranker --positions 16384 --seed 72 --workers 4 \
  --output reports/my-ranker/player.json
python3 -m hanabi.overnight_eval --candidate ranker@0:player=reports/my-ranker/player.json \
  --baselines group adaptive --partners self group lantern spark \
  --split validation --seed 433 --deals 128 --workers 4 --output reports/my-ranker/validation.json
```

To train the move-scoring neural player, fit the Group student, use the preceding ranker to generate the improved teacher, distill that teacher, and fine-tune with terminal score differences. The seeds and work budgets below are those of the neural finalist. Set the three BLAS thread-count environment variables to 1 when running many CPU simulation workers. The CUDA fits use PyTorch.

```sh
python3 -m hanabi.action_student --device cuda --steps 65536 --seed 37 --output reports/my-ranker/anchor
python3 -m hanabi.ranker_iteration --initial reports/my-ranker/player.json --initial-margin 0 \
  --positions 32768 --workers 6 --seed 912 --output reports/my-ranker/teacher.json
python3 -m hanabi.distill_ranker --teacher reports/my-ranker/teacher.json --margin 0 \
  --anchor reports/my-ranker/anchor/final.npz --steps 196608 --seed 62 --workers 4 \
  --device cuda --holdout 4096 --output reports/my-ranker/student
python3 -m hanabi.distill_rl --initial reports/my-ranker/student/final.npz --deals 4096 \
  --seed 83 --workers 4 --device cuda --temperature 2 --kl 1 --rate .0005 \
  --output reports/my-ranker/refined
```

## Inferring a hidden card

We trained three residual networks on the public decisions of a strong self-play pair. Each adjusts the exact card-counting probabilities using what was clued, played or discarded. An impossible card retains zero probability. The acting player never sees its card labels. The 2,048 training deals, 256 model-selection deals, 512 prediction-test deals and 256 gameplay-comparison deals were distinct.

On 167,775 held-out card observations the selected network identified the exact card **38.66%** of the time, up from **30.01%** using literal deductions alone. Log loss fell from 1.790 to 1.612, and playability Brier score fell from 0.0978 to 0.0497. Yet using the predictions to reconsider discards scored **22.39**, exactly level with the unchanged ranker on the separate 256-deal gameplay comparison. The score stayed the same on 254 deals, rose by one point on one, and fell by one point on one. The paired 95% interval was −0.012 to +0.012 points. The literal-discard control averaged 22.29. The prediction model remains available for research into clues and plays. [Checkpoint](models/card-belief.npz) · [Prediction and gameplay receipts](card-belief.json)

## Which change helped the mixed team?

A separate 256-deal validation experiment crossed two changes at a common action margin of 0.15. The first changed the action values learned against Lantern. The second changed the public partner-style classifier and its switching threshold from 0.45 to 0.40. All four combinations shared the same underlying Group-style ranker.

| Action values | Partner recognition | Self-play | With Group | With Lantern | With Spark |
|---|---|---:|---:|---:|---:|
| Earlier | Earlier | 20.74 | 20.47 | 17.10 | 17.18 |
| Earlier | Refit | 21.93 | 21.20 | 17.03 | 17.09 |
| Refit | Earlier | 21.33 | 21.10 | 17.78 | 17.77 |
| Refit | Refit | 22.12 | 21.28 | 17.75 | 17.68 |

With the original recognizer fixed, refitting the action values gained **0.67 with Lantern and 0.59 with Spark**. With the original action values fixed, the new recognizer gained **1.19 in self-play and 0.73 with Group**, with slight declines against the other two partners. These effects explain why improving the moves the agent makes with a literal partner and recognizing a convention-aware partner are distinct training targets. [Paired differences and intervals](style-components.json) · [Validation games](style-ablation.json.gz)

<details>
<summary>Reproduce the mixed-partner fit</summary>

Start with the clue teacher produced above. The initial style recognizer observes Group and Lantern. The second includes the trained Group-style teacher as an example. The second action-value fit follows its predecessor's policy on the simulated continuations. We trained that version with a stored margin of 0.30, evaluated 0.15, 0.30, and 0.50, and archived the selected 0.15 in the checkpoint. To score a retrained checkpoint at the selected margin, use `specialist-mixed@0.15` in the evaluator.

```sh
python3 -m hanabi.partner_model --deals 4096 --seed 731 --workers 2 --output reports/my-ranker/style.json
python3 -m hanabi.literal_specialist --positions 32768 --alternatives 6 --seed 132 --workers 7 \
  --ranker reports/my-ranker/teacher.json --ranker-margin 0 --partner-model reports/my-ranker/style.json \
  --group-threshold .45 --output reports/my-ranker/specialist.json
python3 -m hanabi.partner_model --deals 8192 --seed 733 --workers 4 \
  --group-expert reports/my-ranker/teacher.json --expert-margin 0 --output reports/my-ranker/style-expert.json
python3 -m hanabi.literal_specialist --initial reports/my-ranker/specialist.json --positions 32768 \
  --alternatives 6 --seed 133 --workers 6 --ranker reports/my-ranker/teacher.json --ranker-margin 0 \
  --partner-model reports/my-ranker/style-expert.json --group-threshold .4 --margin .30 \
  --output reports/my-ranker/teammate.json
```

</details>

## Training budget and timings

The run recorded **160,414,064 executed simulator actions**. GPU training completed **13 candidate fits and 128,768 optimizer updates**. The simulation used CPU workers. The ledger counts shared rollout prefixes and reused datasets once, and reports another 333,489 actions from local pilots separately. The final fourfold shared-code scale-up alone used 60,671,362 actions and scored 22.53 beside the smaller model's 22.54 on validation. That was the stopping point. [Training ledger](training.json)

Two timing experiments show where each processor helps. For 128 training batches of the card-identity network, the GPU took **0.095 seconds** and four CPU threads took **0.162 seconds**, with data already resident. A full four-epoch fit of the smaller action-value network took **1.68 seconds** on the GPU and **1.30 seconds** on four CPU threads, including loading data, validation and saving. Each figure is the median of three timed trials after warm-up. The experiments used Python 3.12.3, PyTorch 2.14.1+cu130 and NumPy 2.5.4. [Card-network timing](belief-timing.json) · [Full-fit timing](hardware-timing.json)

## How much the clue rule matters

The published Hanabi Learning Environment requires at least one card to match a clue. We replayed the frozen finalists on a separate 256-deal validation block and changed only this rule. The shared-code player went from **22.71 to 21.52** when empty clues were disabled (paired change −1.19, 95% interval −1.44 to −0.95). The neural player went from **22.50 to 22.52**, and the mixed-partner specialist from **22.07 to 22.01**. Empty clues account for a measurable part of the shared code’s advantage. [Rule comparison](clue-rules.json) · [HLE clue legality](https://github.com/google-deepmind/hanabi-learning-environment/blob/master/hanabi_learning_environment/hanabi_lib/hanabi_state.cc#L176-L200)

<details>
<summary>Reproduce the shared-code finalist</summary>

```sh
mkdir -p reports/my-code
python3 -m hanabi.protocol --seed 1701 --population 96 --deals 80 --confirm-deals 320 \
  --workers 6 --output reports/my-code/protocol.json
python3 -m hanabi.protocol_value --initial reports/my-code/protocol.json --deals 32768 \
  --roots-per-deal 4 --alternatives 8 --workers 5 --ridge 16 --margin .15 --seed 954 \
  --output reports/my-code/player.json
```

The initial 8,192-deal fit permitted six alternatives per sampled position. Both the 32,768-deal and 131,072-deal fits permitted eight. Only the largest two isolate the deal budget and training seed from the alternative count.

</details>
