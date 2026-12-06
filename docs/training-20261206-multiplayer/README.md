# Three- and four-player Hanabi training

The selected models scored **17.08/25 at three players** and **16.48/25 at four players** in self-play. Neither team lost all its fuses on the 512 held-out decks for its table size. Both models use a literal public-information prior and a recurrent network trained to adjust its move rankings. [Scorecard](scorecard.json)

## Held-out self-play

| Policy | Three players | Four players |
| --- | ---: | ---: |
| Trained recurrent policy with literal prior | 17.08 | 16.48 |
| Literal prior alone | 17.01 | 16.76 |
| Priority-clue heuristic | 19.66 | 18.62 |
| Best from-scratch recurrent policy | 4.53 | 4.75 |
| SmartBot | 22.92 | 21.48 |
| InfoBot | 24.31 | 24.89 |

The learned three-player ranking gained 0.06 points over its literal prior, with a paired 95% interval from −0.14 to +0.28. The four-player ranking lost 0.28 points, with a paired interval from −0.48 to −0.09. SmartBot and InfoBot played their own homogeneous teams on the identical physical deals. They use shared conventions. [Public bot implementations](https://github.com/Quuxplusone/Hanabi/tree/daef9de823119cf930237dfadc1ac4f98234361f)

## Playing with other styles

Each entry replaces one seat and averages every seat assignment. The other seats all use copies of the named policy. That gives 1,536 games per pairing at three players and 2,048 at four.

| Other seats | Three players | Four players |
| --- | ---: | ---: |
| Literal policies | 17.14 | 16.62 |
| Priority-clue policies | 18.62 | 17.95 |
| Independently trained from-scratch policy | 5.90 | 5.63 |

With priority-clue teammates, the learned seat cost 0.32 points at both table sizes compared with putting a literal seat in the same lineup. Both teams completed those pairings without a fuse-out. The independently trained teammates were weak in self-play too, averaging 4.70 at three players and 4.86 at four. Their scores measure compatibility with these particular checkpoints. The benchmark used simulated teammates.

## Checkpoints

| Players | Public observation values | Action slots | Parameters | Checkpoint size | Prior scale |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 956 | 30 | 258,207 | 962,841 bytes | .35 |
| 4 | 1,041 | 38 | 270,119 | 1,006,779 bytes | .8 |

The policy uses a width-128 GRU with one memory per seat. Three-player games deal five cards to each seat. Four-player games deal four. Clues must touch a card, and the third misplay scores zero. The literal guard uses public card counts and the acting seat's clues to filter uncertain plays. The prior scale is part of the policy when loading the [three-player checkpoint](models/hanabi-3p.npz) or [four-player checkpoint](models/hanabi-4p.npz).

Four from-scratch runs collected 33.55 million training actions. The two demonstration runs collected 10.49 million labeled actions and scored below 1 on validation. The three guided runs collected 15.73 million actions. Checkpoints were selected on validation root `8612061`. Held-out root `8612062` was opened after selection. Independent checks covered 1,132 turns across both player counts, including 46 four-player clues with action IDs above 31, final rounds, and fuse-outs. Swapping an acting seat's unseen card with a future draw left its input and legal mask identical.

## Reproduce the evaluation

Use the [pinned training runtime](../../scripts/accelerated_hanabi/README.md). Run the benchmark from the repository root with the repository and JaxMARL on `PYTHONPATH`.

```sh
archive=docs/training-20261206-multiplayer/models
for table in '3 .35' '4 .8'; do
  set -- $table
  python scripts/accelerated_hanabi/evaluate_multiplayer.py \
    --players "$1" --public-prior "$2" --candidate "$archive/hanabi-$1p.npz" \
    --baseline "$archive/baseline-$1p.npz" --partner "independent=$archive/independent-$1p.npz" \
    --split test --seed 8612062 --deals 512 --per-deal --output "reports/multiplayer-$1p.json"
done
```
