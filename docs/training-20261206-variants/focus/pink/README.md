# Pink (6 Suits) with the frozen shared model

The same **4,237-byte** shared model averaged **22.41/30** with a copy of itself on 128 fresh two-player Pink deals. The weights were fitted on Classic and Rainbow. [Frozen model](../focus-shared.npz)

| Policy in both seats | Mean / 30 | Fuse-outs |
| --- | ---: | ---: |
| Literal teacher | 14.81 | 0 / 128 |
| Original shared model | 15.05 | 0 / 128 |
| Focus teacher | 22.34 | 0 / 128 |
| Focus shared model | **22.41** | **0 / 128** |

The shared focus model gained **7.35 points** over the original shared model on the same deals, with a paired 95% interval of **+6.71 to +8.02**. Its difference from the focus teacher was **+0.06**, with an interval of **−0.20 to +0.34**. All 2,019 play signals decoded by the focus student led to successful plays. [Matched per-deal results](scorecard.json)

## Rules and convention

This is Hanab Live variant **106**, recipe `r-y-g-b-p-pi`. It has 60 cards across Red, Yellow, Green, Blue, Purple and Pink, with a maximum score of 30. Every number clue touches each Pink card plus the ordinary cards of the named rank. A Pink color clue touches Pink cards alone. Pink cards keep their printed rank when played. The pilot uses touch-required clues. [Hanab Live variant catalog](https://github.com/Hanabi-Live/hanabi-live/blob/5d67b43a240b8c9582d0408f09abd02c971d16a9/packages/game/src/json/variants.json#L62-L67) · [Variant 106 and score maximum](https://new.playhanabi.com/variant/106) · [Hanab Live suit definitions](https://github.com/Hanabi-Live/hanabi-live/blob/main/packages/game/src/json/suits.json) · [Clue mechanics](https://github.com/Hanabi-Live/hanabi-live/blob/main/packages/game/src/rules/clues.ts)

Pink fits the existing literal model through a different clue mask. The focus team still uses the shared play-now convention from the previous experiment. For example, its convention permits a number 4 clue to focus a playable Pink 1. H-Group's Pink Promise expects a number clue that focuses a Pink card to name its actual rank. These self-play scores apply to the local focus convention. [H-Group Pink Promise](https://hanabi.github.io/variant-specific/pink#pink-promise)

Six tests cover wildcard rank hits and misses, the distinct Pink color clue, actual play ranks, the 30-point finish, safe focus selection, and private-card swap invariance. The test and benchmark use a standalone rules pack.

A follow-up tests whether including Pink decisions in training changes the shared model’s score. [Joint and Pink-only comparison](joint/README.md)

## Reproduce

Run from the repository root with NumPy available.

```sh
variant=docs/training-20261206-variants
focus="$variant/focus"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=".:$variant/pilot:$focus" \
  nice -n 12 python "$focus/pink/pink_panel.py" "$focus/focus-shared.npz" \
  "$variant/models/shared.npz" reports/variant-pink.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=".:$variant/pilot:$focus" \
  python -m unittest discover -s "$focus/pink" -p 'test_*.py'
```
