# Native SmartBot benchmark

The test used the stock SmartBot from commit `daef9de823119cf930237dfadc1ac4f98234361f` on 128 fresh two-player decks. Each mixed pairing played both seat orders. The original native executable and the bridge produced the same moves in all 128 stock games. During mixed games the bridge and the Python engine checked legal moves, public counters, and final scores at each step. The Python actor receives only its own seat's view. [Pinned SmartBot source](https://github.com/Quuxplusone/Hanabi/blob/daef9de823119cf930237dfadc1ac4f98234361f/SmartBot.cc)

The paired scores and action tapes for the incumbent are available with the zero-penalty ablation. [Score summary](incumbent-test-8621331-summary.json) · [Guard ablation](ablation-test-8621331-summary.json) · [Main action tapes](incumbent-test-8621331.json.gz) · [Zero-penalty action tapes](impossible-test-8621331.json.gz)

## Reproduce

Use a checkout of the pinned code for `UPSTREAM` and build its original `run_SmartBot` with `make FAST=1`. Build the matching bridge and rerun the strict test from the project root.

```sh
archive=docs/training-20261206-2p-transfer/smartbot
out=reports/smartbot-2p-local
mkdir -p "$out"
test "$(git -C "$UPSTREAM" rev-parse HEAD)" = daef9de823119cf930237dfadc1ac4f98234361f
python "$archive/instrument.py" "$UPSTREAM/HanabiServer.cc" "$out/HanabiServer.cc"
c++ -std=c++14 -O3 -DNDEBUG -I"$UPSTREAM" "$archive/bridge.cc" \
  "$UPSTREAM/SmartBot.cc" "$out/HanabiServer.cc" -o "$out/bridge"
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$archive/evaluate.py" \
  --bridge "$out/bridge" --original-stock "$UPSTREAM/run_SmartBot" \
  --checkpoint incumbent=docs/training-20261205-evening/models/recurrent.npz \
  --seed 8621331 --deals 128 --output "$out/incumbent.json"
```

Use `--checkpoint name=CHECKPOINT --profiles casual clearer-clues --reference "$out/incumbent.json"` for the exact paired comparison with a challenger using the same bridge build.
