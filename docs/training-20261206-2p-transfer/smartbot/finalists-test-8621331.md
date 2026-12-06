# Frozen finalists with native SmartBot

Balance scored **15.71/25** in Casual with SmartBot, a paired **+0.25 points** over the incumbent. Transfer scored **13.71/25**, a paired **−1.75 points**. Balance with clearer clues scored **16.27/25** against the incumbent’s **16.46/25** under the same guard. [Summary](finalists-test-8621331-summary.json) · [Action tapes](finalists-test-8621331.json.gz)

| Model and guard | Mean / 25 | First to act | Second to act | Fuse-outs | Paired points vs same-guard incumbent, 95% CI |
|---|---:|---:|---:|---:|---:|
| Incumbent in Casual | 15.46 | 15.45 | 15.48 | 63 / 256 | |
| Balance in Casual | 15.71 | 15.10 | 16.33 | 62 / 256 | +0.25 [−1.22, +1.69] |
| Transfer in Casual | 13.71 | 13.91 | 13.51 | 86 / 256 | −1.75 [−3.41, −0.07] |
| Incumbent with clearer clues | 16.46 | 16.08 | 16.84 | 50 / 256 | |
| Balance with clearer clues | 16.27 | 15.67 | 16.87 | 55 / 256 | −0.19 [−1.49, +1.06] |

In Casual, Transfer increased fuse-outs by **8.98 percentage points** (paired 95% interval **+0.78 to +16.80**). SmartBot made every third misplay in the finalist games. Transfer’s own misplays fell from the incumbent’s 72 to 51, while the SmartBot seat’s rose from 374 to 412. This result applies to the pinned stock-release SmartBot with clues that must touch a card.

The frozen policies played both seat orders on 128 physical test decks at root `8621331`. Confidence intervals resample whole deals. All **768 finalist games** and their **48,130 moves** passed native bridge and Python rules checks. Both SmartBots averaged **23.06/25** in the stock controls. Their full tapes matched the original executable on all 128 deals.

## Reproduce

Build the bridge and run the incumbent command in the [native benchmark instructions](README.md). Then use the same bridge and incumbent receipt for the finalists.

```sh
models=docs/training-20261206-2p-transfer/models
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$archive/evaluate.py" \
  --bridge "$out/bridge" --original-stock "$UPSTREAM/run_SmartBot" \
  --checkpoint balance="$models/balance.npz" --checkpoint transfer="$models/transfer.npz" \
  --profiles casual --reference "$out/incumbent.json" \
  --seed 8621331 --deals 128 --output "$out/finalists-casual.json"
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$archive/evaluate.py" \
  --bridge "$out/bridge" --checkpoint balance="$models/balance.npz" \
  --profiles clearer-clues --reference "$out/incumbent.json" \
  --seed 8621331 --deals 128 --output "$out/finalists-clearer.json"
```
