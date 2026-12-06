# Adapting to a teammate's clues

This experiment keeps the frozen [4,237-byte focus model](../focus-shared.npz) and changes when it accepts a play-now signal. It starts cautious and uses the teammate's observed clues to estimate whether they follow the same convention.

For up to eight incoming clues, the decoder samples four possible own hands consistent with the clue touches, card notes, visible cards, and public counts. With each hand it reconstructs the clue giver's pre-clue view and asks the focus model and the literal teacher which action they would select. The odds in favor of the focus convention start at one to three. Each observation multiplies them by the number of focus predictions that matched the clue plus one half, divided by the equivalent count for the literal teacher. The decoder lowers trust when the literal hand calculation rules out an implied play. With one fuse remaining it always requires exact literal certainty.

The two comparison rules use the same weights. The last-fuse rule accepts the focus signal freely while two or three fuses remain. The strict rule requires literal certainty at all fuse counts. Outgoing clues follow the same rules in all three settings.

## Validation

Two thresholds competed on 32 separate validation decks per variant. The threshold with the best minimum self-play retention across Classic and Rainbow was 1:1 odds, which retained 93.8% of the last-fuse rule's Classic score and 89.6% of its Rainbow score on validation. The latter fell below the planned 90% retention criterion, so the highest-retention fallback selected it before the test decks were opened.

The evidence compares two particular sender hypotheses. The decoder receives card notes and visible cards from its own seat. The other seat's real policy and the receiving seat's card faces stay outside its inputs. Four tests verify the hypothetical view reconstruction, Rainbow clue compatibility, final-round timing, and private-card swap invariance.

## Held-out results

| Receiving rule | Classic with Literal / 25 | Rainbow with Literal / 30 | Classic self-play / 25 | Rainbow self-play / 30 |
| --- | ---: | ---: | ---: | ---: |
| Last-fuse check | 15.64 | 17.59 | 20.49 | 23.98 |
| Strict literal certainty | 15.75 | 17.29 | 17.66 | 18.53 |
| Adaptive | **15.74** | **17.32** | **19.69** | **21.66** |

Each comparison uses 128 fresh physical decks per variant. The mixed teams play both seat orders. Adaptive's paired mixed score differences from the last-fuse check were **+0.10** in Classic with a 95% interval of **−0.29 to +0.51**, and **−0.27** in Rainbow with an interval of **−0.75 to +0.20**. Its differences from strict literal certainty were **−0.004** and **+0.03**, and both paired intervals included zero.

Adaptive cut failed plays based on interpreted literal-partner clues from **374 to 18** in Classic and **491 to 16** in Rainbow. The strict rule had zero. All teams finished with zero fuse-outs.

Adaptive retained **96.1%** of the fixed self-play score in Classic and **90.3%** in Rainbow. It gained **2.02** and **3.13** points over strict self-play, with paired 95% intervals of **+1.51 to +2.55** and **+2.48 to +3.75**. The evaluation covers one synthetic literal partner, which is also one of the decoder's reference policies. [Validation and matched held-out outcomes](scorecard.json.gz)

## Reproduce

Run from the repository root with NumPy.

```sh
variant=docs/training-20261206-variants
focus="$variant/focus"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=".:$variant/pilot:$focus" \
  nice -n 12 python "$focus/adaptive/adaptive_experiment.py" "$focus/focus-shared.npz" \
  reports/variant-focus-adaptive
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=".:$variant/pilot:$focus" \
  python -m unittest discover -s "$focus/adaptive" -p 'test_*.py'
```
