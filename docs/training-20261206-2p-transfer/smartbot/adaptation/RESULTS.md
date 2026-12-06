# Response-triggered clue penalties

The adaptation gained **0.29 points in validation** with SmartBot. On the independent test, it gained **0.18 points** with a paired 95% interval of **−0.11 to +0.49**. The test result was inconclusive. Both policies kept the same public play guard and the same released model throughout. [Frozen protocol](README.md) · [Numerical receipt](results.json) · [Per-deal outcomes](outcomes.json.gz)

| Lineup and split | Fixed score / 25 | Adaptive score / 25 | Paired change, 95% CI | Fixed → adaptive fuse-outs |
|---|---:|---:|---:|---:|
| SmartBot, validation | 15.56 | 15.85 | +0.29 [+0.04, +0.59] | 100 → 94 / 384 |
| SmartBot, test | 15.22 | 15.41 | +0.18 [−0.11, +0.49] | 100 → 97 / 384 |
| Self-play, validation | 23.78 | 23.78 | 0.00 [0.00, 0.00] | 0 → 0 / 192 |
| Self-play, test | 23.88 | 23.88 | 0.00 [0.00, 0.00] | 0 → 0 / 192 |

The fixed penalty was 1.5. The adaptive policy raised it to 3.0 after its partner misplayed a card touched by the immediately preceding clue from that policy. The trigger occurred in 252 of 384 test games with SmartBot. The 132 games without a trigger had identical recorded outcomes under both policies. Self-play scores matched on every deal in both splits.

Both SmartBot seat orders were tested on every deal. The paired intervals resample whole deals. Strict native and Python rule checks covered all 1,536 mixed games. The bridge reproduced both batches of 192 original stock action tapes. Validation and test physical decks were disjoint from each other and from the earlier SmartBot panel. Results apply to two-player games with the pinned stock-release SmartBot and touch-required clues.

Run the validation command in the [protocol](README.md) before reproducing the separately seeded test. The test checks that the supplied validation receipt qualified and used the same frozen inputs.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. nice -n 10 python "$archive/adaptation/evaluate_adaptation.py" \
  --bridge "$out/bridge" --original-stock "$UPSTREAM/run_SmartBot" \
  --checkpoint docs/training-20261205-evening/models/recurrent.npz \
  --phase test --validation-receipt "$out/adaptation-validation.json" \
  --output "$out/adaptation-test.json"
```
