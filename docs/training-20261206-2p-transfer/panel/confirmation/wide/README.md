# Wider two-player model on the confirmation decks

The width-152 mixed model played with the same Casual last-fuse rule and published partners as Balance and the incumbent. Each pairing used both seat orders on the [128 frozen confirmation decks](../README.md), for 256 games. Its checkpoint and rules were frozen before the comparison.

| Partner | Incumbent | Balance | Wide mixed | Fuse-outs, incumbent / balance / wide |
| --- | ---: | ---: | ---: | ---: |
| OBL | 22.13 | 22.04 | 22.20 | 3 / 1 / 1 |
| SAD-aux M1 | 6.48 | 11.51 | 11.77 | 135 / 60 / 63 |
| SAD-aux Other-Play M1 | 7.46 | 13.80 | 14.09 | 147 / 58 / 59 |
| Mean across the three | 12.03 | 15.78 | 16.02 | 285 / 119 / 123 |

The wider model gained **3.99 points** over the incumbent with a paired 95% interval of **+3.30 to +4.69**. Its gain over Balance was **0.23 points**, with an interval from **−0.31 to +0.75**. The per-partner intervals for the difference from Balance also span zero.

The checkpoint is **1,337,788 bytes**. Its **354,893** float32 inference parameters would occupy **1,419,580 bytes** with the existing export header. The browser loader currently accepts width 128. This comparison used native inference.

The original published actors ran at zero exploration. Independent Python and HLE replay verified **51,461 turns** in **768 games**. The scorecard includes both seat means, paired comparisons and the exact checkpoint and baseline hashes. [Scorecard](scorecard.json) · [Move tapes](tapes.json.gz)
