# Transfer confirmation on fresh deals

Balance, the pure self-play continuation and the incumbent all used the same Casual last-fuse rule. Each pairing played both seat orders on 128 fresh physical decks, with 256 games per pairing. Test root 8621308 shared zero physical decks with the [primary transfer panel](../README.md). The published checkpoints and rule settings stayed fixed.

| Published partner | Incumbent | Balance | Pure continuation | Fuse-outs, incumbent / balance / continuation |
| --- | ---: | ---: | ---: | ---: |
| OBL | 22.13 | 22.04 | 21.84 | 3 / 1 / 1 |
| SAD-aux M1 | 6.48 | 11.51 | 6.70 | 135 / 60 / 132 |
| SAD-aux Other-Play M1 | 7.46 | 13.80 | 8.26 | 147 / 58 / 136 |
| Mean across the three | 12.03 | 15.78 | 12.26 | 285 / 119 / 269 |

Balance gained **3.76/25** over the incumbent across the three partners, with a paired 95% interval from **+3.17 to +4.34**. The gains with SAD and Other-Play were **5.03** and **6.34** points. The OBL difference was **−0.10**, with an interval from **−0.42 to +0.27**. The pure continuation's average gain was **0.24**, with an interval from **−0.42 to +0.91**.

Both seat orders share one physical-deck unit in the paired bootstrap. The full published actors ran at zero exploration. A separate pass replayed all **147,951 turns** in **2,304 games** and matched the legal moves, public counters and final scores in Python and HLE. The scorecard gives per-seat means, score intervals and checkpoint hashes. [Scorecard](scorecard.json) · [Move tapes](tapes.json.gz)
