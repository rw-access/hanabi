# Cross-play with the HLE example agent

The original Hanabi Learning Environment (HLE) `SimpleAgent` lost all three lives in every game with each frozen local policy. It also lost all three lives in all 512 self-play games. The local policies completed every self-play control on the same decks with lives remaining. These results measure compatibility with one public rule-based agent. They give no ranking among the three local policies as partners for this agent. [Upstream agent source](https://github.com/google-deepmind/hanabi-learning-environment/blob/54e79594f4b6fb40ebb3004289c6db0e34a8b5fb/hanabi_learning_environment/agents/simple_agent.py)

All 512 supplemental decks were newly generated in a separate seed domain. Every pair played each deck in both seat orders, and each self-play control played each deck once. Every game used two players, clues that touch at least one card, and an official terminal score out of 25. Fireworks count successful plays by the time the game ends.

| Team | Games | Official mean | Mean terminal fireworks | Lost all lives | Perfect |
|---|---:|---:|---:|---:|---:|
| Simple self-play | 512 | 0.00 | 3.60 | 512 | 0 |
| Simple + Lantern | 1,024 | 0.00 | 2.49 | 1,024 | 0 |
| Simple + curriculum | 1,024 | 0.00 | 3.39 | 1,024 | 0 |
| Simple + recurrent | 1,024 | 0.00 | 3.35 | 1,024 | 0 |
| Lantern self-play | 512 | 15.87 | 15.87 | 0 | 0 |
| Curriculum self-play | 512 | 22.14 | 22.14 | 0 | 82 |
| Recurrent self-play | 512 | 23.98 | 23.98 | 0 | 226 |

## What produced the zeros

SimpleAgent plays the earliest own card with any directly hinted color or rank. Its play rule does not check whether the card is playable. When giving clues, it chooses the color of a playable card in the partner's hand. Other cards of the same color receive that clue too, and their marks persist after the intended card leaves. When no own card is marked and no clue meets its rule, SimpleAgent discards the oldest card if allowed and blindly plays it at full clue tokens. [Pinned policy](https://github.com/google-deepmind/hanabi-learning-environment/blob/54e79594f4b6fb40ebb3004289c6db0e34a8b5fb/hanabi_learning_environment/agents/simple_agent.py#L38-L65)

In SimpleAgent self-play, 1,271 of 1,536 misplays came from the marked-card rule. The remaining 265 came from its unmarked, full-token play. Of the marked misplays, 683 followed a clue that had just touched multiple cards, and 588 used a mark received before the previous turn. On supplemental deal 0, a green clue touched slots 1, 2, 3, which held ranks 3, 1, 4 respectively. The recipient played the 3 from slot 1 when the stack needed 1.

In 1,024 games per local partner, SimpleAgent made the third misplay 1,024 times with Lantern, 1,024 times with curriculum, 992 times with recurrent.

The HLE C++ score drops to zero when the last life is lost. The Python environment returns the change in that score on every step, so a final misplay cancels the points accumulated earlier. Ordinary upstream self-play had mean final-step reward -3.60 and mean cumulative reward 0.00. [C++ score](https://github.com/google-deepmind/hanabi-learning-environment/blob/54e79594f4b6fb40ebb3004289c6db0e34a8b5fb/hanabi_learning_environment/hanabi_lib/hanabi_state.cc#L359-L364) · [Python step reward](https://github.com/google-deepmind/hanabi-learning-environment/blob/54e79594f4b6fb40ebb3004289c6db0e34a8b5fb/hanabi_learning_environment/rl_env.py#L351-L366)

## Reproduction

The benchmark executes the pinned upstream Python agent on its original C++-backed observation dictionary. A separate game recovers the fixed upstream physical deck for the local engine. Policies receive only their acting seat's observation. The local recurrent policy maintains an independent hidden state per seat and game. Across 156,501 turns, the harness checked acting player, hidden own hand, visible partner hand, public stacks and discards, clue knowledge, resource counters, legal actions, score and termination. A separate reset/step replay reproduced all 512 upstream-agent self-play outcomes, card totals and episode returns. The paired bootstrap resamples whole physical deals. The report includes both seat orders and a checksum of the uncompressed raw records. [Results](results.json) · [Raw games](games.json.gz) · [Independent verification](verification.json)

From the repository root, use a C++17 compiler and a Python environment with NumPy and CFFI. This run used GCC 14.2.0, Python 3.12.14, NumPy 2.3.5 and CFFI 2.1.1. Each raw row includes the hash of the physical deck so toolchain differences in shuffling can be detected. The upstream source is licensed under Apache 2.0. The downloaded source and its compiled library stay in the scratch checkout. [Upstream license](https://github.com/google-deepmind/hanabi-learning-environment/blob/54e79594f4b6fb40ebb3004289c6db0e34a8b5fb/LICENSE)

```sh
git clone https://github.com/google-deepmind/hanabi-learning-environment.git reports/hle-source
git -C reports/hle-source checkout --detach 54e79594f4b6fb40ebb3004289c6db0e34a8b5fb
pkg=reports/hle-source/hanabi_learning_environment
g++ -std=c++17 -O2 -shared -fPIC -I "$pkg" -I "$pkg/hanabi_lib" \
  "$pkg/pyhanabi.cc" "$pkg"/hanabi_lib/*.cc -o "$pkg/libpyhanabi.so"
export PYTHONPATH="reports/hle-source:."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
here=docs/training-20261205-evening/external
python "$here/evaluate.py" --deals 512 --workers 3 --output reports/hle-results
python "$here/verify.py" reports/hle-results/games.json.gz reports/hle-results/verification.json
```
