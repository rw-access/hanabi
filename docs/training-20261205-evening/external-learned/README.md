# Cross-play with released learned agents

The frozen recurrent finalist played well with the released off-belief learning (OBL) policy. It averaged **21.91/25** with OBL, **5.33** with SAD-aux M1, and **6.10** with SAD-aux+Other-Play M1. The curriculum policy averaged **16.89**, **10.02**, and **12.12** with the same three agents. These results measure compatibility with three particular checkpoints in two-player Hanabi.

Each entry gives the mean final score and the number of perfect games and fuse-outs in parentheses, in that order. Each self-play row entry used 256 physical decks. Each mixed entry used the same 256 decks twice, switching which agent took the first turn. Empty clues were illegal, and losing the last life scored zero.

| Published agent | With itself | With curriculum | With fast recurrent | With Lantern |
| --- | ---: | ---: | ---: | ---: |
| OBL | 24.13 (145, 1) | 16.89 (4, 69) | 21.91 (40, 10) | 15.75 (0, 43) |
| SAD-aux M1 | 24.28 (159, 0) | 10.02 (0, 168) | 5.33 (0, 344) | 10.46 (0, 65) |
| SAD-aux+Other-Play M1 | 24.31 (164, 0) | 12.12 (0, 152) | 6.10 (0, 340) | 12.56 (0, 61) |

The local self-play controls averaged **23.98** for fast recurrent, **22.35** for curriculum and **16.01** for Lantern. For a partner change from curriculum to fast recurrent, the paired effect was **+5.02** points with OBL (95% interval **+4.34 to +5.73**), **−4.70** with SAD-aux (**−5.60 to −3.81**), and **−6.03** with SAD-aux+Other-Play (**−6.99 to −5.03**). Two seat orders from the same deck shared a bootstrap unit. Each interval uses 4,096 resamples. The scored policies were frozen before this supplementary deal stream. [Paired comparisons](paired.json)

### Prefix search with OBL

The prefix-search finalist scored **21.76** with OBL (95% interval **21.36 to 22.13**), including 57 perfect games and 18 fuse-outs in 512. It averaged 21.71 when OBL played first and 21.80 when prefix search played first. Its paired difference from fast recurrent with OBL was **−0.16** points (**−0.61 to +0.29**). The paired difference from curriculum with OBL was **+4.87** (**+4.18 to +5.57**).

Prefix search averaged **24.125** in self-play with 133 perfect games and zero fuse-outs on 256 decks. Its paired self-play gain over each external checkpoint was **0.000** against OBL (**−0.227 to +0.277**), **−0.152** against SAD-aux M1 (**−0.331 to +0.023**) and **−0.188** against SAD-aux+Other-Play M1 (**−0.352 to −0.020**). Each comparison represents one released checkpoint on the shared sample of deals. These intervals are unadjusted for multiple comparisons. [Recorded search panel](obl-search-256.json.gz) · [Paired intervals](paired.json)

## Agents and observations

The Facebook Research release supplies the tensors and the original PyTorch actor classes. We use its published OBL checkpoint and M1 from each of the two SAD auxiliary families. The source repository specifies CC BY-NC 4.0. The archives are downloaded separately, and the OBL zip contains no separate license. The scripts here check both upstream Python source files and each weight file against SHA-256 before use. The tensor loader uses CPU placement and PyTorch's weights-only mode. [Release and checkpoint selection](https://github.com/facebookresearch/hanabi_SAD/blob/415804b531447bb4b8adb12100f994d588589cd8/README.md) · [Source license](https://github.com/facebookresearch/hanabi_SAD/blob/415804b531447bb4b8adb12100f994d588589cd8/LICENSE) · [OBL release](https://dl.fbaipublicfiles.com/hanabi_op/obl.zip) · [SAD and Other-Play release](https://dl.fbaipublicfiles.com/hanabi_op/op.zip)

| Published tensor file | SHA-256 |
| --- | --- |
| `obl/obl.pthw` | `5d1b70c7fe653e61513557006c2c5f0736c053c31e81a5ee07e91fbaac455cec` |
| `op/sad-aux/M1.pthw` | `ed105dec9c7f62a0c0013169d8cc08bd2fac5602fc78f6c6955a2882779670ac` |
| `op/sad-aux-op/M1.pthw` | `0ca92a9ca620f1f593b49b090b516262559576e0deb4f5c81b74815727d82d4d` |

The C++ bridge calls the canonical encoder in the authors' HLE fork. The SAD actors receive all 838 inputs including a 55-feature encoding of the most recent observable greedy action. The bridge takes the state for that encoding immediately after the action and before any replacement draw. An external seat receives each real turn, including forced no-op on the other player's turn. OBL receives the private and public slices used by the released actor. We reset hidden state per seat and deal and use greedy actions throughout. The two source adaptations select CPU for the OBL example singleton and remove an unused training logger import in SAD. [SAD actor](https://github.com/facebookresearch/hanabi_SAD/blob/415804b531447bb4b8adb12100f994d588589cd8/pyhanabi/r2d2.py) · [OBL actor](https://github.com/facebookresearch/hanabi_SAD/blob/415804b531447bb4b8adb12100f994d588589cd8/pyhanabi/tools/obl_model.py) · [HLE encoder fork](https://github.com/hengyuan-hu/hanabi-learning-environment/tree/273c5ca7f583f178c63693ab58161ca7887f3a89)

## Recording and verification

DeepMind HLE generated the physical deals using the separately named seed domain `hanabi-external-learned-20261205-v1`. The harness translates the initial hand layout between the engines so each seat gets the same cards in the same order. This supplement uses different physical deals from the main strict test and the SimpleAgent study. [Deck generator](https://github.com/google-deepmind/hanabi-learning-environment/tree/54e79594f4b6fb40ebb3004289c6db0e34a8b5fb) · [Deck generation helper](../external/evaluate.py)

Each compressed panel records the seed and digest for every physical deck, the chronological legal move IDs, ending and score for every team and seat order, and separate seat means. Across the seven panels, 6,912 distinct seat-ordered games contain 460,959 public moves. Teams repeated in multiple panels have identical full transcripts. Each verification receipt records its compressed file hash. The verifier regenerates decks, plays every recorded action through both engines, and recomputes reported statistics. A separate all-deal check repeated every game involving a published checkpoint through the authors’ complete `act` entry point at zero exploration. Across 6,912 panel reruns, all 460,564 moves and every score matched the archive. Some panels repeat the same self-play controls. Counting each external team and physical deck once gives 5,888 games and 391,249 moves. The four remaining teams are the local self-play controls. During inference the harness checks hidden card faces are masked, public and partner features agree, and the two legal action masks match. The largest observed difference across the card-knowledge features was zero. [Dual-engine verifier](verify.py) · [Full actor coverage](full-act/coverage.json) · [Full actor replay](full_act_check.py) · [Cross-panel comparison](compare.py)

## Replay

From the project root, use an isolated Python environment with PyTorch, NumPy and CFFI, a C++17 compiler, and a working directory outside the project. The archive receipts record PyTorch 2.14.1 and NumPy 2.5.4. These optional tools are independent of the project's install. The encoder and deck engine builds use their Apache-2.0 upstreams.

```bash
p=docs/training-20261205-evening/external-learned
work=$(mktemp -d)
git clone https://github.com/hengyuan-hu/hanabi-learning-environment.git "$work/actor-hle"
git -C "$work/actor-hle" checkout --detach 273c5ca7f583f178c63693ab58161ca7887f3a89
lib="$work/actor-hle/hanabi_lib"
c++ -std=c++17 -O2 -shared -fPIC -I"$lib" "$p/bridge.cc" "$lib"/*.cc -o "$work/actor-bridge.so"

git clone https://github.com/google-deepmind/hanabi-learning-environment.git "$work/deck-hle"
git -C "$work/deck-hle" checkout --detach 54e79594f4b6fb40ebb3004289c6db0e34a8b5fb
h="$work/deck-hle/hanabi_learning_environment"
c++ -std=c++17 -O2 -shared -fPIC -I"$h" -I"$h/hanabi_lib" "$h/pyhanabi.cc" "$h"/hanabi_lib/*.cc -o "$h/libpyhanabi.so"

curl -fL https://dl.fbaipublicfiles.com/hanabi_op/op.zip -o "$work/op.zip"
python "$p/prepare.py" --assets "$work/assets" --op-archive "$work/op.zip"
export PYTHONPATH="$work/deck-hle:." OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
common=(--assets "$work/assets" --bridge "$work/actor-bridge.so")
for agent in obl sad sad-op; do
    for panel in core recurrent; do
        prefix="$agent"
        if [ "$panel" = recurrent ]; then prefix="$agent-recurrent"; fi
        python "$p/evaluate.py" "${common[@]}" --agent "$agent" --panel "$panel" \
            --deals 256 --batch 24 --output "$work/$prefix-256.json.gz"
        python "$p/verify.py" "${common[@]}" --report "$work/$prefix-256.json.gz" \
            --output "$work/$prefix-256-verification.json"
    done
done
for start in 0 64 128 192; do
    python "$p/evaluate.py" "${common[@]}" --agent obl --panel search \
        --start "$start" --deals 64 --batch 8 --output "$work/shard-$start.json.gz"
done
python "$p/merge.py" --output "$work/obl-search-256.json.gz" "$work"/shard-*.json.gz
python "$p/verify.py" "${common[@]}" --report "$work/obl-search-256.json.gz" \
    --output "$work/obl-search-256-verification.json"
python "$p/compare.py" --directory "$work" --output "$work/paired.json"
mkdir "$work/full-act"
for report in "$work"/*-256.json.gz; do
    label=$(basename "$report" -256.json.gz)
    python "$p/full_act_check.py" "${common[@]}" --report "$report" \
        --output "$work/full-act/$label-full-act.json"
done
python "$p/summarize_full_act.py" --reports "$work" --receipts "$work/full-act"
```

To verify the archived tapes directly, give `verify.py` one of the archived `.json.gz` files as its report. To regenerate OBL alone, omit the Other-Play zip download and the `--op-archive` argument. A second CPU run used PyTorch 2.9.1, NumPy 2.3.5 and inference batches of 16 on the first 64 decks. All external self-play and Lantern-paired transcripts agreed across runtimes. Seven of 384 curriculum-paired trajectories differed and four final scores changed. In every case, the first differing move came from the curriculum seat. The largest resulting absolute difference in a two-seat mean was 0.055 points. The comparison changes several numerical execution conditions together and does not identify the cause of an individual differing move. [Cross-runtime check](runtime-check.json)
