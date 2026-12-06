# Adjusting clue penalties from a teammate's response

The experiment freezes the released checkpoint and the public play guard that filters impossible plays. Both arms start with the clearer-clue penalty of 1.5. The adaptive arm raises it to 3.0 for the rest of the deal after an observable mistake. The teammate must play a slot touched by the immediately preceding clue from the measured player and lose a fuse. Each seat tracks its own trigger. Games reset the trigger and recurrent state.

The protocol uses 192 independent validation deals at root `8621351` for self-play and both seat orders against pinned, stock-release SmartBot. The adaptive arm qualifies for a 192-deal test at root `8621352` if its paired 95% score interval against SmartBot sits above zero. Whole-deal resampling keeps both seat orders together. Self-play measures the effect with familiar partners. The protocol fixes the evidence rule and penalties before the validation run.

Build the native binaries using the [parent benchmark instructions](../README.md). Use one CPU and a fresh output path.

```sh
archive=docs/training-20261206-2p-transfer/smartbot
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. nice -n 10 python "$archive/adaptation/evaluate_adaptation.py" \
  --bridge "$out/bridge" --original-stock "$UPSTREAM/run_SmartBot" \
  --checkpoint docs/training-20261205-evening/models/recurrent.npz \
  --phase validation --output "$out/adaptation-validation.json"
```
