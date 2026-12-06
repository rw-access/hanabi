# Recurrent two-player Hanabi training

The native simulator deals the games and the accelerator batches many independent trajectories. Both use touch-required clues, full five-color decks and zero final score on a third failed play. The actor sees one seat's observation and recurrent memory. It has 274,694 parameters at width 128. The native NumPy implementation loads the same parameter archive and can evaluate mixed teams in both seat orders.

The experiment used JAX 0.6.2, Flax 0.10.7, Optax 0.2.5 and the two-player Hanabi environment in JaxMARL at commit `3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f`. Install the runtime appropriate for the accelerator. Keep the repository root and the JaxMARL package on the Python import path. [JaxMARL Hanabi environment](https://github.com/FLAIROx/JaxMARL/tree/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/hanabi)

## Training and verification

- `demonstrations.py` records complete native synthetic games played by a frozen policy. Training and validation have separate seed domains. `replay.py` checks every legal mask, terminal signal and score in JaxMARL and exports the actor's observations. The deck belongs to the simulator and replay checker.
- `clone.py` trains the 128-unit GRU from these demonstrations. `relabel.py` and the optional recovery inputs to `clone.py` train on positions reached by the student.
- `optimize.py` runs clipped recurrent policy optimization from a checkpoint or from random initialization. It writes each run's settings, best weights and regular snapshots. The baseline receives score increments and the official fuse-out penalty. Optional arms test auxiliary hidden-card prediction, a potential based on attainable score and training on difficult decks. `select_decks.py` builds equally sized difficult-deck and uniform control pools from independent training games.
- `rollouts.py` records every move of a frozen policy. `verify_replay.py` replays the same cards natively and checks decisions, legality and outcomes. Use `JAX_DEFAULT_MATMUL_PRECISION=highest` for reproducible greedy inference on close action scores. `decks.py` exports physical decks with the initial hands arranged for each engine.

A small demonstration-initialized run can be reproduced from the repository root. Set `PYTHONPATH` to include the project before running the scripts.

```sh
out=reports/training-example
mkdir -p "$out"
scripts=scripts/accelerated_hanabi
teacher=docs/training-20261205/models/neural.npz
python "$scripts/demonstrations.py" --teacher "$teacher" --output "$out/train.npz" --deals 2048 --seed 61021 --split train
python "$scripts/demonstrations.py" --teacher "$teacher" --output "$out/validation.npz" --deals 384 --seed 61020 --split validation
python "$scripts/replay.py" "$out/train.npz" "$out/training-replay"
python "$scripts/replay.py" "$out/validation.npz" "$out/validation-replay"
python "$scripts/clone.py" "$out/training-replay" "$out/validation-replay" "$out/clone" --epochs 3
python "$scripts/optimize.py" "$out/selfplay" --start "$out/clone/best.npz" --decks "$out/validation.npz" --iterations 100 --interval 10
```
