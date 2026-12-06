# Pink with a literal teammate

The fixed last-fuse check carried over to Pink (6 Suits). With the same frozen 4,237-byte focus model, it recovered **9.22 points** against the literal teacher and reduced fuse-outs from 158 to zero. Each team played both seat orders on 128 new matched two-player deals. [Pink rules](../README.md)

| Model paired with Literal | Mean / 30 | Fuse-outs |
| --- | ---: | ---: |
| Original shared model | 14.90 | 0 / 256 |
| Focus model | 5.99 | 158 / 256 |
| Focus model with exact last-fuse certainty | **15.21** | **0 / 256** |

The paired 95% interval for the gain was **+8.26 to +10.25**. The guarded model scored **0.31 points** above the original shared model, with an interval of **−0.21 to +0.80**. The guarded focus model still misread 448 of 925 inferred play signals before the last fuse. This test covers one synthetic literal teammate. [Outcomes by deal and seat](scorecard.json.gz)

Run from the repository root with NumPy.

```sh
variant=docs/training-20261206-variants
focus="$variant/focus"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=".:$variant/pilot:$focus:$focus/pink" \
  nice -n 12 python "$focus/pink/compatibility/pink_compatibility.py" "$focus/focus-shared.npz" \
  "$variant/models/shared.npz" reports/variant-pink-compatibility.json
```
