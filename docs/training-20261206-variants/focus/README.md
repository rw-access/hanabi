# Play-now clues across Classic and Rainbow

One **4,237-byte** model improved held-out self-play across Classic, Rainbow, and two unseen sixth-suit rules. It uses the same 960-parameter move scorer across all four rule packs in the [two-player variant simulator](../README.md). The scorer learns which clue, discard, or play to choose. The rules for sending and interpreting clues stay fixed during training and inference. [Frozen checkpoint](focus-shared.npz)

## How the clue works

A clue can signal an immediate play on the newest card that it touches for the first time. A rank clue that touches the recipient's oldest untouched card saves that card. A clue that only touches previously marked cards has its literal effect. The sender and recipient make these distinctions from the same public clue touches, stack heights, and card notes.

With an empty board, a red clue could touch an older Red 1 and a newer Rainbow 3. If both cards are unmarked, the focus would be Rainbow 3. The sender omits the clue because that card cannot play. If Rainbow 3 was already marked, Red 1 becomes the new focus. Each rule pack supplies the masks that determine which cards are touched. Two different color clues still intersect normally in Rainbow. [Publisher's variant rules](https://rnrgames.com/hanabi) · [H-Group's Rainbow conventions](https://hanabi.github.io/variant-specific/rainbow)

R&R's Rainbow adds a sixth firework and uses ordinary color clues to touch multicolor cards. Hanab Live also has a curated five-suit Rainbow. Its source declares wildcard color clues for Rainbow, singleton counts for Black, and wildcard rank clues for Pink. The H-Group two-player guide explicitly includes a six-suit Rainbow version. [Hanab Live curated variants](https://github.com/Hanabi-Live/hanabi-live/blob/main/packages/data/src/json/curatedVariants.json) · [Hanab Live suit definitions](https://github.com/Hanabi-Live/hanabi-live/blob/main/packages/game/src/json/suits.json) · [H-Group two-player guide](https://github.com/hanabi/hanabi.github.io/blob/main/misc/2-player.md)

## Evaluation

Two save weights competed on 96 matched validation deals each in Classic and Rainbow. The average fraction of the maximum score selected the teacher. On those deals the chosen teacher averaged 20.92 and 23.96. The original literal teacher averaged 15.30 and 17.19. The student imitated the chosen teacher on 8,192 decisions, split evenly between Classic and Rainbow, and averaged 21.11 and 23.98 on validation. Both focus policies use the same public play decoder and clue guard. [Settings and checkpoint freeze](freeze.json)

| Variant | Literal teacher | Original shared model | Focus teacher | Focus shared model |
| --- | ---: | ---: | ---: | ---: |
| Classic / 25 | 15.84 | 16.01 | 20.66 | **20.74** |
| Rainbow / 30 | 17.32 | 17.20 | 24.05 | **24.09** |
| Six suits / 30 | 17.23 | 17.62 | 24.62 | **24.78** |
| Short sixth suit / 30 | 15.77 | 16.24 | 21.95 | **21.92** |

Each team played two identical copies on 128 fresh matched decks per variant. The ordinary sixth suit and the short sixth suit were outside training and selection. The student gained **4.73 points** over the original student on Classic, with a paired 95% interval of **+4.22 to +5.30**, and **6.90** on Rainbow, with an interval of **+6.20 to +7.55**. The student's difference from the focus teacher stayed within 0.17 points on every variant, and all four paired intervals included zero. [Per-deal results and paired intervals](scorecard.json)

There were zero fuse-outs. The simulator confirmed that all **15,559** decoded play-now moves in the two focus test groups succeeded. Four targeted tests check the Rainbow bystander cases, swaps between hidden cards and undrawn cards, and decoded plays under each rule pack. This result measures the strength of the shared convention with two copies that agree on its meaning.

## Playing with a literal partner

The literal teacher uses card matches and public counts to rank clues. The focus model reads an immediate-play signal into some of those clues. On a separate panel of 128 physical decks, the focus model and the original shared model each took both seats with this partner.

| Team | Classic mean / 25 | Classic fuse-outs | Rainbow mean / 30 | Rainbow fuse-outs |
| --- | ---: | ---: | ---: | ---: |
| Literal teacher pair | 15.87 | 0 / 128 | 17.28 | 0 / 128 |
| Original shared model with Literal | 15.76 | 0 / 256 | 17.38 | 0 / 256 |
| Focus model with Literal | 11.36 | 80 / 256 | 5.38 | 183 / 256 |

The focus model made every third misplay. It misplayed 460 of 1,199 cards it took as play signals in Classic and 670 of 1,395 in Rainbow. In the first Rainbow deal, a yellow clue touched a playable Yellow 1 and Rainbow 1 alongside a newer Rainbow 3. The focus model played Rainbow 3 while its stack was empty. The outgoing clue guard protects two focus partners because each sender has agreed to use it. [Mixed games by deal and seat](crossplay.json.gz)

## Receiving clues on the last fuse

On one fuse, the receiving check accepts a play signal only when the exact literal hand calculation proves the card is playable. It keeps the clue's literal information and reranks the other moves with the frozen weights. The outgoing rule stays the same.

| Team on another 128 physical decks per variant | Classic mean / 25 | Classic fuse-outs | Rainbow mean / 30 | Rainbow fuse-outs |
| --- | ---: | ---: | ---: | ---: |
| Original shared model with Literal | 15.98 | 0 / 256 | 17.02 | 0 / 256 |
| Focus model with Literal | 11.74 | 70 / 256 | 4.64 | 190 / 256 |
| Focus model with the receiving check and Literal | **15.89** | **0 / 256** | **17.05** | **0 / 256** |

The check gained **4.15 points** in Classic with a paired 95% interval of **+3.34 to +5.02**, and **12.41** in Rainbow with an interval of **+11.34 to +13.46**. The guarded scores were within 0.10 points of the original shared model with Literal. The focus model still misread 373 play signals in Classic and 484 in Rainbow before the last fuse.

Every pure self-play outcome matched with the check enabled and disabled. Both settings averaged **20.45** on Classic and **23.77** on Rainbow over 128 decks each. These comparisons cover the same frozen weights and one unfamiliar literal partner. [Last-fuse outcomes by deal and seat](last-fuse.json.gz)

The same checkpoint also has a follow-up comparing an adaptive receiving rule with fixed last-fuse and strict literal checks. [Adaptive receiving experiment](adaptive/README.md)

[Pink (6 Suits) transfer test](pink/README.md) evaluates the same checkpoint with wildcard number clues.

## Reproduce

Run from the repository root with NumPy available.

```sh
variant=docs/training-20261206-variants
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=".:$variant/pilot" \
  python "$variant/focus/focus_experiment.py" "$variant/models/shared.npz" reports/variant-focus
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=".:$variant/pilot" \
  python "$variant/focus/focus_crossplay.py" "$variant/focus/focus-shared.npz" \
  "$variant/models/shared.npz" reports/variant-focus-crossplay.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=".:$variant/pilot" \
  python "$variant/focus/receive_guard.py" "$variant/focus/focus-shared.npz" \
  "$variant/models/shared.npz" reports/variant-focus-last-fuse.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=".:$variant/pilot" \
  python -m unittest discover -s "$variant/focus" -p 'test_*.py'
```
