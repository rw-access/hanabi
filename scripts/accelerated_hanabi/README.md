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

For two-player transfer, `--partner-fraction` assigns one learning seat and one fixed partner in a fraction of games. The fixed roster starts with four synthetic clue styles. Add more width-matched recurrent checkpoints with repeated `--frozen-partner NAME=CHECKPOINT` arguments. Each fixed player receives its own view and its own recurrent memory. Partner identity is used to assign a policy and score validation. The learning policy receives the ordinary two-player observation.

`--self-play-anchor NAME` optionally preserves the named fixed player's move distribution in games with two learning seats or with that anchor. All partners still play their assigned moves. Selection uses both seat orders with the training roster, alongside pure self-play. Use new decks and partners outside the training roster for the final transfer benchmark. The resulting width-128 actor exports through the existing browser weight format.

`--validation-on-cpu` evaluates checkpoints on the CPU while leaving the training backend selected by JAX. The latest weights are saved before each assessment.

## Three- and four-player training

Pass `--players 3` or `--players 4` to `optimize.py`. These table sizes use a GRU with one memory per seat, directly on JaxMARL’s public observation. The optimizer uses all 30 three-player and 38 four-player action slots. `settings.json` records the table size and the network dimensions. Use checkpoints from the same player count and width together.

Use separate seeds for training and separate roots for validation and test deals. The evaluator reuses the same test deals in every matchup. In mixed teams it measures each candidate seat and can replace that seat with a baseline checkpoint for a paired comparison.

```sh
out=reports/multiplayer
scripts=scripts/accelerated_hanabi
python "$scripts/optimize.py" "$out/3p-a" --players 3 --seed 13103 --validation-seed 8612061 --iterations 512 --interval 16 --envs 512
python "$scripts/optimize.py" "$out/3p-b" --players 3 --seed 27703 --validation-seed 8612061 --iterations 512 --interval 16 --envs 512
python "$scripts/evaluate_multiplayer.py" --players 3 --candidate "$out/3p-a/best.npz" --partner independent="$out/3p-b/best.npz" \
  --split test --seed 8612062 --deals 512 --per-deal --output "$out/3p-scores.json"
```

For a demonstration warm start, `clone_multiplayer.py` labels each state with the literal heuristic. After the warmup, it also visits states reached by sampling some student moves. It saves a checkpoint in the same format as `optimize.py`.

`optimize.py --public-prior .35` starts the network at the literal policy and lets it adjust the rankings through self-play. This preset filters plays that public information leaves uncertain. Replay the trained policy with `evaluate_multiplayer.py --public-prior .35` and compare its score with the literal policy in the same report.

### Shared move scoring and mixed partners

`clone_multiplayer.py --teacher priority` uses the priority-clue heuristic. Compare `--architecture flat`, `moves`, and `history` with the same teacher, seeds, and decks. The history variant adds earlier public actions that happened between the seat's turns. `diagnose_multiplayer.py` reports how a legacy flat clone diverges from its heuristic teacher and measures the same clone with a literal play guard.

`optimize.py --architecture history --priority-prior .7 --fuse-guard --partner-fraction .6` starts with priority-clue rankings and scores new moves with a learned residual. The guard requires a certain play on the last fuse. In 60% of games, the learner occupies one seat and the remaining seats use independently assigned synthetic styles. The best checkpoint balances self-play with the weakest validation lineup. The best self-play checkpoint is also saved as `best-self.npz`.

For neural distillation, pass the teacher's frozen run directory to `clone_multiplayer.py --teacher-model DIR`. The student has its own width and event history and trains against the teacher's distribution over legal moves. Add `--partner-fraction .6` to collect teacher decisions in mixed games and use the same validation criterion as the optimizer.

Pass each frozen run directory as `--candidate NAME=DIR` to `evaluate_multiplayer_league.py`. It reads the architecture, width, prior, and fuse guard from `settings.json`. It also reads earlier flat run directories. Use `--split test --partners held-out` to test on unseen deals with the reserved synthetic partners. Each result compares the same seat and clockwise teammates against literal and priority-clue replacements.

`clone_multiplayer_tape.py` verifies recorded actions, exact game lengths, and official scores before fitting. An optional `teacher_playable` array contains an integer probability in percent for every occupied acting-seat slot before each move. Use `-1` for missing slots and padded turns. `--playability-weight` adds a loss on these probabilities. `--include-own-event` adds the previous own move to the public history. `--event-snapshots` adds the acting seat's visible table after each historic event. `audit_multiplayer_playability.py` compares a learned head with literal deductions and counts accurate predictions on cards whose playability the teacher inferred through its convention.

`tune_tempo_teacher.py` selects the weights of a direct-clue heuristic with train and validation deals. It compares the resulting teacher against priority-clue play on fresh self-play and rotated mixed lineups. `search_multiplayer.py --teacher` uses those weights to propose alternatives and simulates all proposals in the same public-information samples. It only writes demonstration tapes from the train split. Add `--action-values` to save the explored moves and their estimated gains relative to the teacher's usual move. Train a network on those comparisons with `clone_multiplayer_tape.py --search-value-weight`.

### Shared modular clues

`broadcast_teacher.py` tunes and evaluates a convention in which the clue recipient and kind together encode several recommendations. Each listener decodes its own recommendation using visible hands and keeps those deductions in its own seat memory. `train_broadcast.py` learns a 129-parameter move scorer with the encoding and decoding rules frozen. This setup assumes all seats have agreed to the convention.

```sh
scripts=scripts/accelerated_hanabi
out=reports/modular-clues
models=docs/training-20261206-overnight/models
python "$scripts/broadcast_teacher.py" "$out/4p-rules.json" --players 4 --seed 61081 --test-seed 61082 \
  --settings "$models/4p-broadcast/weights.json"
python "$scripts/train_broadcast.py" "$models/4p-broadcast/weights.json" "$out/4p-train.json" \
  --players 4 --seed 61083 --test-seed 61084
python "$scripts/broadcast_teacher.py" "$out/4p-test.json" --players 4 --seed 61083 --test-seed 61085 \
  --network "$out/4p-train.json"
```
