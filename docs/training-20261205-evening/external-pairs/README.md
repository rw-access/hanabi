# Cooperation between public Hanabi agents

The two SAD checkpoints formed the strongest mixed team at **18.78 out of 25**, with 55 fuse-outs in 512 games. OBL scored **12.51** with SAD-aux + Other-Play M1 and **7.59** with SAD-aux M1. All three checkpoints scored above 24 with a copy of themselves. [Scores, intervals and seat-order means](matrix.json)

| Mean score / 25 and fuse-out rate | OBL | SAD-aux M1 | SAD-aux + Other-Play M1 |
| --- | ---: | ---: | ---: |
| OBL | **24.125** · 0.39% | 7.594 · 57.42% | 12.508 · 39.84% |
| SAD-aux M1 | 7.594 · 57.42% | **24.277** · 0% | 18.779 · 10.74% |
| SAD-aux + Other-Play M1 | 12.508 · 39.84% | 18.779 · 10.74% | **24.313** · 0% |

Each diagonal entry covers 256 self-play games. Each distinct mixed pairing played the same 256 physical decks twice, swapping seats for a total of 512 games per pairing. Clues had to touch a card, and a third misplay scored zero. With OBL as the partner, replacing SAD-aux M1 with the Other-Play checkpoint gained **4.91 points** per game (paired 95% interval **+3.82 to +6.04**). The interval resamples whole decks with both seat orders kept together. The comparison covers these particular published checkpoints. [OBL and SAD tapes](obl-sad.json.gz) · [OBL and Other-Play tapes](obl-sadop.json.gz) · [SAD and Other-Play tapes](sad-sadop.json.gz)

The harness advanced an independent recurrent memory for every seat and deal on every turn. The native engine and the authors’ Hanabi Learning Environment fork agreed on public state, score, termination and legal moves throughout all 1,536 mixed games. Reloading the published actors through their full action-selection entry point reproduced **all 92,519 actions**. The 185,038 seat views matched the shared canonical encoder checks. Separate policy copies also reproduced the first eight archived self-play games of each checkpoint. [OBL/SAD verification](obl-sad-verification.json) · [OBL/Other-Play verification](obl-sadop-verification.json) · [SAD/Other-Play verification](sad-sadop-verification.json)

## Reproducing the comparison

The hash-checked checkpoint loader, canonical feature encoder and deck generator are shared with the supplementary learned-agent benchmark. Prepare its CPU PyTorch environment and compiled HLE bridge, then run the following from the repository root. Set `ASSETS` to the directory containing the prepared upstream sources and weights and `BRIDGE` to the compiled shared library. [Checkpoint preparation](../external-learned/prepare.py) · [Actor adapter](../external-learned/evaluate.py) · [Canonical encoder bridge](../external-learned/bridge.cc) · [Physical deck generator](../external/evaluate.py)

```sh
PANEL=docs/training-20261205-evening/external-pairs
export PYTHONPATH=".${PYTHONPATH:+:$PYTHONPATH}"
python "$PANEL/evaluate.py" --agents obl sad --assets "$ASSETS" --bridge "$BRIDGE" --output obl-sad.json.gz
python "$PANEL/verify.py" --report obl-sad.json.gz --assets "$ASSETS" --bridge "$BRIDGE" --output obl-sad-verification.json
python "$PANEL/matrix.py"
```

Use `--agents obl sad-op` or `--agents sad sad-op` for the other two pairings, with separate output filenames. The last command rebuilds the matrix from the archived tapes and independent verification receipts. [OBL self-play control](../external-learned/obl-256.json.gz) · [SAD-aux self-play control](../external-learned/sad-256.json.gz) · [Other-Play self-play control](../external-learned/sad-op-256.json.gz)
