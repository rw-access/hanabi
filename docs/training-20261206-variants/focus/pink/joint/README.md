# Training one scorer on Classic, Rainbow and Pink

This comparison uses the same 960-parameter move scorer, feature inputs and focus decoder for all three teams. The reference is the frozen Classic and Rainbow model used in the [zero-shot Pink test](../README.md).

## Training recipe

Both new fits use 8,192 decision rows, 28 epochs and the original randomly initialized fit seed. The joint fit keeps a deterministic subset of the original Classic and Rainbow training decisions and replaces about one third with new Pink decisions. The Pink-only fit repeats the same Pink rows to fill the equal optimization budget.

| New fit | Classic rows | Rainbow rows | Pink rows |
| --- | ---: | ---: | ---: |
| Joint | 2,731 | 2,730 | 2,731 |
| Pink-only | 0 | 0 | 8,192 from 2,731 unique decisions |

The focus teacher provides all decisions. The preset freezes each checkpoint before scoring the new matched deals.

## Held-out self-play

| Model in both seats | Classic / 25 | Rainbow / 30 | Pink / 30 |
| --- | ---: | ---: | ---: |
| Frozen Classic and Rainbow | 20.74 | 23.89 | 22.16 |
| Joint Classic, Rainbow and Pink | 20.65 | 23.73 | 22.13 |
| Pink-only | 20.72 | 23.70 | 22.38 |

Each variant uses 128 fresh matched deals. Every team finished with zero fuse-outs. Joint training retained **99.5%** of the frozen score in Classic and **99.3%** in Rainbow. Its Pink change was **−0.03 points**, with a paired 95% interval of **−0.31 to +0.26**. Pink-only gained **0.23 points** over the frozen model in Pink, with an interval of **−0.09 to +0.54**.

Every paired interval included zero. The result covers one fixed fitting recipe and the shared focus convention. The joint and specialist checkpoints occupy **4,238** and **4,235 bytes** respectively. [Matched per-deal scores and intervals](scorecard.json) · [Frozen recipe](freeze.json) · [Joint weights](joint.npz) · [Pink-only weights](pink_only.npz)

## Reproduce

Run from the repository root with NumPy.

```sh
variant=docs/training-20261206-variants
focus="$variant/focus"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=".:$variant/pilot:$focus:$focus/pink" \
  nice -n 12 python "$focus/pink/joint/joint_fit.py" "$focus/focus-shared.npz" \
  reports/variant-pink-joint
```
