# Two-player transfer on held-out teammates

Each entry covers both seat orders on the same 256 physical deals, with 512 games per pairing. Clues had to touch a card and the third misplay scored zero. The incumbent and both finalists used the same Casual rule for protecting the last fuse. The finalist checkpoints, partners and move filters were fixed before the finalists played these test deals.

| Teammate | Incumbent Casual | Balance Casual | Transfer Casual | Fuse-outs, incumbent / balance / transfer |
| --- | ---: | ---: | ---: | ---: |
| OBL | 22.12 | 21.63 | 21.67 | 3 / 9 / 11 |
| SAD-aux M1 | 6.28 | 10.85 | 14.25 | 272 / 138 / 93 |
| SAD-aux Other-Play M1 | 8.28 | 13.55 | 15.90 | 271 / 119 / 89 |
| Rank Focus | 16.74 | 17.94 | 18.94 | 0 / 0 / 0 |
| Protection First | 15.65 | 16.92 | 18.05 | 0 / 0 / 0 |

Across the three published checkpoints, Balance averaged **15.34** and Transfer averaged **17.27**, up **3.12** and **5.05** points over the incumbent. The paired 95% intervals were **+2.66 to +3.58** and **+4.58 to +5.53**. OBL scores fell by 0.48 for Balance and 0.45 for Transfer. Both intervals for OBL were below zero. The published seats made every third misplay in these Casual pairings.

Across the two reserved synthetic styles, Balance averaged **17.43** and Transfer averaged **18.50**, up **1.24** and **2.30**. The paired intervals were **+1.05 to +1.42** and **+2.10 to +2.50**. All reserved pairings finished without a fuse-out.

The predeclared test of Balance with Clearer Clues averaged **15.62** with the published teammates, up **2.85** over the incumbent with the same rule and **0.27** over Balance with Casual. The paired intervals were **+2.42 to +3.29** and **+0.05 to +0.49**. With the reserved styles, it averaged **17.39**, up **1.10** over the incumbent with Clearer Clues. The difference from Balance with Casual was **−0.04**, with a paired interval from **−0.12 to +0.04**. [Published pairings with Clearer Clues](external-balance-clearer-clues.json.gz) · [Reserved pairings with Clearer Clues](reserved-balance-clearer-clues.json.gz)

## Controls and evidence

With the incumbent weights, the existing Casual guard gained **1.40** points over Competitive across the same three published checkpoints. Filtering impossible plays added **0.25** points over Casual. Adding the outgoing clue penalty gained another **0.29**, with a paired interval of **+0.08 to +0.49**. [Competitive](external-baseline-256.json.gz) · [Casual](external-casual-256.json.gz) · [Impossible-play filter](external-impossible-only-256.json.gz) · [Clearer Clues](external-clearer-clues-256.json.gz)

To compute a paired interval, both seat assignments stay together when resampling physical decks. Published and reserved averages give each partner equal weight. The scorecard's seat means are listed in the order in which the finalist starts first, then second. It also records perfect games, fuse-outs, confidence intervals and hashes. The compressed records include the legal move IDs to replay every game. [Scorecard](scorecard.json) · [Published partner tapes](external-casual-finalists.json.gz) · [Reserved partner tapes](reserved-casual-finalists.json.gz)

The published agents used their full released actors at zero exploration. The benchmark compared **313,321** canonical seat views with HLE and confirmed that the observing seat's cards were masked. A separate tape pass matched legal moves, public counters and final scores across **532,067** turns in **7,680** finalist games. [Released actor and encoder setup](../../training-20261205-evening/external-learned/README.md)

Each finalist exports a **1,098,268-byte** browser weight file with **274,565 inference parameters**. The browser JavaScript matched all **4,368** NumPy moves on a separate 32-deal self-play sample for each finalist in Casual. [Browser export and replay checks](browser-export-checks.json)
