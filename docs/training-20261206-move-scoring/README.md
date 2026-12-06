# Learning to score moves in multiplayer Hanabi

The three-player student trained by the wider teacher averaged **19.80/25** on 256 fresh deals. It improved by **0.47 points** over the same-size student from the smaller teacher, with a paired 95% interval of **+0.25 to +0.68**. It also gained **0.14 to 0.22 points** across the four reserved partner lineups, with zero fuse-outs in self-play or mixed play. The checkpoint contains 268,498 parameters and the archive is 1,001,657 bytes. [Three-player checkpoint](models/3p-distilled/)

## Why the new scorer helped

In the earlier imitation experiments the flat outputs lost all three fuses in 247 of 256 three-player games and 244 of 256 four-player games. Applying a literal play guard raised the scores to 11.15 and 10.42, with no fuse-outs. The remaining gap to the old teacher, which scored 16.84 and 16.94, showed that the students also needed better clue and discard choices.

The new scorer evaluates each possible play, discard and clue with shared weights. It sees which teammate a clue would reach, which plays it would make clear, and whether it marks a last useful copy. A controlled imitation experiment used the same priority-clue teacher and 1,572,864 training actions for each architecture at each table size. A fresh evaluation used 256 physical decks for each player count.

| Self-play policy | Three players | Four players |
| --- | ---: | ---: |
| Previous trained checkpoint | 17.03 | 16.45 |
| Flat imitation student | 0.00 | 0.00 |
| Shared move scorer | 19.50 | 18.55 |
| Shared move scorer with intervening events | 19.38 | 18.61 |
| Priority-clue teacher | 19.56 | 18.74 |
| SmartBot | 23.01 | 22.07 |
| InfoBot | 24.20 | 24.89 |

The four-player history checkpoint improved self-play by **2.16 points** over the previous checkpoint on the same decks. It improved each reserved mixed lineup by **0.57 to 0.66 points** when it took one seat. The history input alone produced a small score difference in this ablation. [Four-player history checkpoint](models/4p-history/)

The reserved lineup partners use different clue and discard styles. They share the simulator's literal card deductions. For every physical deck, the benchmark rotates the candidate through every seat and compares it against the same clockwise lineup. External bots play homogeneous tables on the same decks. [Scorecard](scorecard.json)

## Teacher width

The width-128 and width-256 teachers started from the same priority-clue ranking and trained on the same mixture of self-play and mixed lineups. Both teachers at three players completed 2,097,152 training actions. The four-player optimizer crashed after its completed 1,048,576-action checkpoint, so both widths at four players were compared at that budget. All students had width 128 and trained on 589,824 actions. Checkpoints were chosen using validation scores before the second test block.

| Student's teacher | Three-player self-play | Four-player self-play |
| --- | ---: | ---: |
| Width 128 | 19.33 | 18.25 |
| Width 256 | 19.80 | 18.40 |
| Paired gain | +0.47 [0.25, 0.68] | +0.15 [−0.05, 0.35] |

At four players, the wider teacher's student improved the previous checkpoint by **0.52 to 0.76 points** in the reserved lineups, with zero fuse-outs. The pairing differences between the two students stayed within sampling uncertainty. The student archive is 1,069,334 bytes and contains 286,674 parameters. [Four-player distilled checkpoint](models/4p-distilled/)

## Four-player target

The target is **23.5/25** in self-play, with a separate test of whether the policy improves unfamiliar tables. The InfoBot teacher averaged **24.87** across 4,096 training games. It reached 25 on 3,696 of them and never fused out. The training simulator checked the legality and termination of all 211,261 moves and verified every final score. [Synthetic action tape](infobot-4p-tape.npz)

The width-256 InfoBot imitation pilot exhausted its fuses on every validation deal at epoch 96, even as agreement on teacher trajectories rose to 48.1%. Public card counts and literal clues did not guarantee a playable card for **87.9%** of the teacher's plays. The teacher uses clues to encode additional information under a shared convention. The next experiment should supervise which cards that convention says are playable, then measure whether the student can use those signals without confusing teammates who clue literally. [Pinned InfoBot source](https://github.com/Quuxplusone/Hanabi/blob/daef9de823119cf930237dfadc1ac4f98234361f/InfoBot.cc)

## Reproduce

Run from the repository root with the [pinned training runtime](../../scripts/accelerated_hanabi/README.md).

```sh
scripts=scripts/accelerated_hanabi
data=docs/training-20261206-move-scoring
python "$scripts/evaluate_multiplayer_league.py" --players 3 \
  --candidate "student=$data/models/3p-distilled" --split test --partners held-out \
  --seed 8612079 --deals 256 --output reports/recheck-distilled-3p.json
python "$scripts/clone_multiplayer_tape.py" "$data/infobot-4p-tape.npz" \
  reports/recheck-infobot-4p --players 4 --seed 64904 --width 256 --batch 128 --epochs 96
```
