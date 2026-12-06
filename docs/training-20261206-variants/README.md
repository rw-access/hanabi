# One compact two-player policy across Hanabi variants

One compact policy learned to play Classic and Rainbow and could also play two six-suit variants that it had never seen in training. The policy reads clue membership and deck composition from the variant rules. Its action scorer has **960 parameters**, **3,840 bytes** of float32 weights, and a **4,239-byte** compressed checkpoint. [Shared checkpoint](models/shared.npz)

## Held-out two-player results

| Variant | Literal teacher | Shared | Classic-only | Rainbow-only |
| --- | ---: | ---: | ---: | ---: |
| Classic / 25 | 15.77 | **15.94** | 15.66 | 15.61 |
| Rainbow / 30 | 17.52 | **17.63** | 17.00 | 17.68 |
| Six suits / 30 | 17.77 | **17.85** | 18.11 | 17.88 |
| Short sixth suit / 30 | 16.27 | **17.02** | 16.38 | 16.41 |

Each team used two identical copies on the same 128 held-out decks per variant. All teams had zero fuse-outs. The three students had the same parameter count and 8,192 training decisions each. The shared model saw equal numbers of Classic and Rainbow decisions. The two ordinary six-suit variants stayed outside training.

On Rainbow, joint training gained **0.63 points** over the Classic-only fit with a paired 95% interval of **+0.09 to +1.14**. Its difference from the Rainbow-only fit was **−0.05**, with an interval of **−0.54 to +0.41**. On the short sixth suit the shared policy gained **0.64** over Classic-only, with an interval of **+0.23 to +1.05**. These intervals are per comparison. The pilot measures reuse across rules with a simple teacher and copies of the same policy. [Per-deal scores and checkpoint fingerprints](scorecard.json)

## Rules

| Variant | Cards | Maximum score | Color clues |
| --- | ---: | ---: | --- |
| Classic | 50 | 25 | Five ordinary colors |
| Rainbow | 60 | 30 | Five ordinary colors, each also touches Rainbow |
| Six suits | 60 | 30 | Six ordinary colors with the normal copy counts |
| Short sixth suit | 55 | 30 | Six ordinary colors with one of each rank in the sixth suit |

Rainbow uses the publisher's six-suit wild-clue variant. A red clue can touch Red and Rainbow cards. Missing that clue excludes both suits. Two different positive color clues on one card identify its suit as Rainbow. It still plays onto its own stack. Hanab Live offers Rainbow as a suit replacement as well as in six-suit games. [R&R Games variants](https://rnrgames.com/hanabi) · [Hanab Live rules](https://github.com/Hanabi-Live/hanabi-live/blob/main/docs/variants.md)

## Model and validation

The game supplies a mask of all card identities that each clue touches and the starting copies of each identity. Each hand slot has a mask of the identities still compatible with its clues. The policy gets its own masks, the visible partner hand, discards and stacks. It computes exact copy-aware own-card probabilities with the same counting routine used by the classic engine. It ranks each allowed move using features derived from those probabilities, the particular clue's effect, and the remaining moves and resources. This pilot uses touch-required clues.

The browser's current recurrent actor uses five suit channels and a fixed 20-action output. Six distinct colors need a 21st action. Rainbow keeps 20 moves and changes what a color clue can touch. A variant-aware recurrent model can score each candidate with one shared head. The browser and room server would also need to load equivalent rules and store the variant with saved deals and replays. Hanab Live's Pink and colorless suits change the clue masks again. Its community guide places Rainbow, Black and colorless variants early in its learning path. [Hanab Live rules](https://github.com/Hanabi-Live/hanabi-live/blob/main/docs/variants.md) · [H-Group learning path](https://hanabi.github.io/learning-path)

The tests replay 32 classic deals against the existing engine, compare classic belief weights, and check Rainbow touch and miss behavior, normal and singleton sixth suits, perfect scores at 30, and the final round. Private card swaps with compatible undrawn cards preserve the acting seat's view, extracted features and chosen teacher move in all four variants.

## Reproduce

The pilot uses Python with NumPy and a single BLAS thread. Run from the repository root.

```sh
pilot=docs/training-20261206-variants/pilot
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python "$pilot/pilot.py" --output reports/variant-pilot
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=".:$pilot" \
  python -m unittest discover -s "$pilot" -p test_variants.py
```
