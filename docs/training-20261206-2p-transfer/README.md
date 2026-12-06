# Two-player Hanabi self-play and partner transfer

The Classic experiments use five colors, clues that touch at least one card, and a zero score on the third misplay. Self-play uses two copies of one checkpoint. Mixed games keep the same physical deck and rotate the measured player through both seats. Intervals resample whole deals so that both seat orders stay together.

## Held-out self-play

Each raw actor played with an identical copy on the same 2,048 fresh decks. Benchmarks required clues to touch a card and scored fuse-outs as zero.

| Candidate | Mean / 25 | Perfect games | Fuse-outs | Paired gain vs incumbent |
| --- | ---: | ---: | ---: | ---: |
| Incumbent | 23.908 | 913 | 2 | — |
| Self-play finalist | 23.898 | 919 | 0 | −0.010 [−0.071, +0.052] |
| Balance | **23.992** | **963** | 1 | **+0.083 [+0.013, +0.152]** |
| Transfer | 22.999 | 324 | 0 | −0.909 [−0.989, −0.830] |

Balance gained 171 points across these decks. Compared with the incumbent, it lost 120 fewer points to exhausted card identities, finished with 30 fewer reachable points unplayed and lost 21 fewer scored points on fuse-outs. The validation-selected self-play finalist came from teacher imitation. The paired interval for its score difference included zero. [Matched native results and score decomposition](self-play-final.json)

On a second matched panel of 2,048 decks, Balance scored **23.978** and the incumbent scored **23.952**. The paired difference was **+0.026**, with a 95% interval of **−0.042 to +0.088**. Across both panels, Balance scored **23.985** against **23.930** for the incumbent, a paired gain of **+0.055** with an interval of **+0.007 to +0.104**. Balance had 1,909 perfect games to the incumbent's 1,835. [Replication](balance-replication.json) · [Pooled result](balance-self-play-pooled.json)

With the browser's Casual guard in both seats, scoring on 1,024 further deals was **23.89** for the incumbent, **23.92** for Balance, and **22.87** for Transfer. Balance's paired difference was **+0.030**, with a 95% interval of **−0.058 to +0.114**. All three finished with zero fuse-outs. [Casual self-play action tapes](self-play-casual-1024.json.gz)

The strongest checkpoint from the pure self-play continuation averaged **24.003** over another 2,048 matched test decks, compared with **23.875** for the incumbent. Its paired gain was **+0.128** with a 95% interval of **+0.055 to +0.197**. A later training run kept its starting checkpoint after validation, so the `start` and `late` entries in this receipt contain the same weights. [Continuation weights](models/continued.npz) · [Separate matched results](continued-self-play-test.json)

On 2,048 new decks that directly compared both checkpoints, the continuation scored **24.024**, Balance scored **23.928**, and the incumbent scored **23.904**. The continuation gained **+0.096** over Balance, with a paired 95% interval of **+0.029 to +0.164**. Across its two self-play strength panels the continuation scored **24.014** versus **23.890** for the incumbent. Across Balance's three raw strength panels it scored **23.966** versus **23.921** for the incumbent. [Direct comparison](continued-and-balance.json) · [Pooled raw comparisons](raw-self-play-comparisons.json)

## Held-out partner transfer

Each candidate used the same Casual guard as the incumbent. The three published neural policies and two reserved synthetic styles used the same 256-deal panel, with both seat orders for every pairing. SmartBot used a separate 128-deal panel and also played both seat orders.

| Partner | Incumbent / 25 | Balance / 25 | Transfer / 25 |
| --- | ---: | ---: | ---: |
| Off-Belief Learning | **22.12** | 21.63 | 21.67 |
| Simplified Action Decoder | 6.28 | 10.85 | **14.25** |
| SAD with Other-Play | 8.28 | 13.55 | **15.90** |
| Rank Focus | 16.74 | 17.94 | **18.94** |
| Protection First | 15.65 | 16.92 | **18.05** |
| Native SmartBot | 15.46 | 15.71 | 13.71 |

Across the three published neural partners, Balance gained **+3.12** points with a paired 95% interval of **+2.66 to +3.58**. Transfer gained **+5.05** with an interval of **+4.58 to +5.53**. Balance's scores with SAD and SAD Other-Play rose by 4.57 and 5.28 points, and their fuse-outs fell from 272 to 138 and from 271 to 119. Both challengers lost about half a point with Off-Belief Learning. [Published partners and both seat orders](panel/external-casual-finalists.json.gz)

Among SAD's plays of a slot touched by the preceding clue, the misplay rate fell from **26.2%** with the incumbent to **17.2%** with Balance. The rate for our seat fell from **14.7%** to **9.4%**. With SAD Other-Play those rates fell from **15.8% to 9.3%** for the partner and **16.2% to 11.0%** for our seat. [Move diagnostics](panel/external-casual-finalists.json.gz)

Across the two reserved styles, Balance gained **+1.24** points with a paired 95% interval of **+1.05 to +1.42**. Transfer gained **+2.30**, with an interval of **+2.10 to +2.50**. All three actors had zero fuse-outs with these partners. With SmartBot, Balance's paired gain was **+0.25** with a 95% interval of **−1.22 to +1.69**. Transfer's paired change was **−1.75**, with an interval of **−3.41 to −0.07**. It had 86 fuse-outs, all on the SmartBot seat. [Reserved styles](panel/reserved-casual-finalists.json.gz) · [Native SmartBot](smartbot/finalists-test-8621331.md)

On a separate 128-deal panel for the same three published partners, Balance averaged **15.78** to the incumbent's **12.03**, a paired gain of **+3.76** with a 95% interval of **+3.17 to +4.34**. The pure self-play continuation averaged **12.26**, a gain of **+0.24** with an interval of **−0.42 to +0.91**. On this panel, Balance's change with OBL was **−0.10** with an interval of **−0.42 to +0.27**. [Independent confirmation](panel/confirmation/README.md)

Pooling the two published panels gives **15.49** for Balance versus **12.16** for the incumbent, using 384 physical decks per partner and both seat orders. The gain was **+3.33**, with a paired 95% interval of **+2.97 to +3.70**. By partner, the gains were **−0.35** with OBL, **+4.72** with SAD, and **+5.63** with SAD Other-Play. [Pooled results and seat order scores](panel/balance-published-pooled.json)

Across those 2,304 games per actor, fuse-outs fell from **36.1% to 16.7%** with Balance. The paired change was **−19.4 percentage points**, with a 95% interval of **−21.5 to −17.2**. Combining just the two SAD partners, fuse-outs fell from **53.7% to 24.4%** and the number of games scoring at least 20 rose from **113 to 237**. [Pooled fuse-outs and score thresholds](panel/balance-published-pooled.json)

## Compatibility with the released model

On 512 separate test decks, each finalist took both seats with the released weights. Both seats used the browser's Casual guard. The reference played two copies of the released actor.

| Pairing | Mean / 25 | Paired difference from reference | Fuse-outs |
| --- | ---: | ---: | ---: |
| Incumbent self-play | 23.97 | — | 0 / 512 |
| Self-play finalist and incumbent | 23.92 | −0.047 [−0.127, +0.034] | 0 / 1,024 |
| Balanced finalist and incumbent | 23.92 | −0.046 [−0.139, +0.046] | 0 / 1,024 |
| Transfer finalist and incumbent | 23.01 | −0.954 [−1.088, −0.824] | 0 / 1,024 |

The paired intervals for the self-play and balanced checkpoints included zero. The transfer checkpoint gave up about a point with the incumbent. [Both seat orders and matched scores](incumbent-cross-512.json)

## Candidate selection

The three roles were frozen after scoring the candidates on 384 physical validation deals. The self-play role had the highest mean with an identical teammate. Balance had the highest mean across the training partners among candidates within 0.25 self-play points and one fuse-out of the incumbent. Transfer had the highest mean with the training partners. Each inference asset keeps the same architecture and byte budget. [Selection results and checkpoint hashes](selection.json) · [Deck split audit](deck-splits.json)

All three browser exports were **1,098,268 bytes** and **274,565 inference parameters**. The JavaScript actor and engine matched the native policy's full action tapes and scores in **192 games and 13,028 moves**. The self-play finalist used Competitive, and Balance and Transfer used Casual. [Self-play weights](models/self.npz) · [Balance weights](models/balance.npz) · [Transfer weights](models/transfer.npz) · [Browser receipts](browser)

The separately tested continuation has the same inference size. Its Competitive browser replay matched every recorded action and score across another 64 games. [Continuation browser receipt](browser/browser-continued.json)

## Training

The published browser actor has a 128-unit GRU and 274,565 inference parameters. Its float32 browser weight file occupies **1,098,268 bytes**, below the 1,500,000-byte budget. A self-play continuation reduces the learning rate and improves move rankings without widening that model.

The training runs logged **355,840,000 sampled moves** through completed checkpoint assessments. The count includes fixed partners' turns and the assessed portions of runs interrupted by GPU validation crashes. Moving checkpoint validation to CPU stabilized those mixed runs. Teacher search and demonstration moves are counted separately. [Training ledger](training-summary.json)

A precision pilot encoded two intermediate actor snapshots in a **1,027,709-byte** compressed bundle containing 16-bit weights. After decoding to float32, the self-play means shifted by **+0.004** and **−0.008 points** from the original weights on 512 matched validation deals. Scores changed on two and four deals, respectively, and all four runs had zero fuse-outs. The main browser export and release-candidate benchmarks use the established float32 format. [Packing receipt](precision-packing.json) · [Paired pilot results](precision-validation.json)

A second prototype packed the final pure continuation and Balance together in **1,098,268 bytes** as two binary16 weight banks. On 1,024 separate matched decks, decoding changed the mean by **+0.002** for the continuation and **−0.004** for Balance. Three continuation scores and six Balance scores changed, with zero fuse-outs. A temporary JavaScript decoder reproduced all **8,636** native moves across 128 games using the packed bytes. [Final pair packing and browser proof](precision-final-pair.json) · [Matched precision test](precision-final-test.json)

Combining the logits of the frozen self-play and balanced finalists would occupy **1,098,270 bytes** as two binary16 weight banks with a small header. The two banks contain 549,130 parameters. On 512 separate validation deals, the best mixture gained 0.012 points over the float32 self-play finalist, below the planned 0.05-point gain needed to open the ensemble test. The paired 95% interval was **−0.076 to +0.096**. [Ensemble validation results](precision-ensemble-validation.json)

The mixed runs keep a learning player in one seat alongside a fixed teammate for some games. The roster includes literal, priority, token-saving, and color-focus players and separately trained recurrent checkpoints. Some runs also preserve the stronger self-play player's action distribution in compatible games. The broadest run trained an auxiliary belief head, which is removed for inference. Each seat sees its own public observation and keeps its own recurrent memory. The fixed-teammate assignment is used by the training routine. Published partners and reserved synthetic conventions stay outside training and selection.

A final mixed run added three fixed recurrent policies to the standard heuristic roster and continued from Balance. Its selected checkpoint gained **0.16** points across that training roster while scoring **24.03** in validation self-play. The experiment required a **0.30** mixed gain to open a partner test. [Wider-roster validation](late-population-validation.json)

Widening the recurrent state from 128 to 152 units increased the inference count to **354,893** and the binary to **1,419,580 bytes**. It retained the original actor's move choices at initialization on the checked decks. After fitting, it scored **24.068** against **24.059** for the compact continuation on 2,048 new matched decks. The paired difference was **+0.009** with a 95% interval of **−0.051 to +0.069**. The tested JavaScript runtime configured for width 152 reproduced all **4,335** sampled moves and 64 game scores. [Width validation](wide-recurrent-validation.json) · [Held-out comparison](wide-recurrent-test.json) · [Browser receipt](browser/wide-recurrent.json)

The wider mixed fit started from Balance. Its selected checkpoint gained **+0.366** across its validation roster and cleared the mixed and self-play gates. On 2,048 fresh raw self-play deals, it scored **23.886** against **23.901** for compact Balance, a paired difference of **−0.015** with a 95% interval of **−0.073 to +0.042**. The wider Casual actor also replayed 64 browser games and 4,335 moves exactly in the width-configured runtime. [Mixed selection](wide-mixed-selection.json) · [Matched self-play](wide-mixed-self-play.json) · [Browser receipt](browser/wide-mixed-browser.json)

Against the three published partners on the independent confirmation panel, the wider mixed actor averaged **16.02**, compared with **15.78** for compact Balance. Its paired gain of **+0.23** had a 95% interval of **−0.31 to +0.75**. It had 123 fuse-outs compared with 119 for Balance. [Wider partner test](panel/confirmation/wide/README.md)

## Search teacher

The last-copy search teacher paired with the released recurrent weights averaged **24.11** over 192 validation deals. The raw actor averaged **23.81** on the same deals. The paired gain was **+0.30** with a 95% interval of **+0.09 to +0.60**. Search had zero fuse-outs and 102 perfect games. The raw actor had one fuse-out. Search changed 227 moves and simulated 1,955,452 continuation actions.

On a separate training stream, the teacher recorded 155,713 moves on 2,304 decks, including 2,681 changes to the actor's first choice. The width-128 student uses the original action distribution as a reference at unchanged decisions. Its best validation mean after imitation was **23.93**, compared with **23.91** for the initialization. The teacher's measured gain did not carry through to this student.

An expanded search for last-copy fives with the continued actor averaged **24.17/25** on 512 separate confirmation deals, with 273 perfect games and zero fuse-outs. Standard search with the same weights averaged **24.13**, and the actor alone averaged **24.02**. The paired gain from expanding the search was **+0.03**, with a 95% interval of **−0.01 to +0.07**, and used 28% more simulated moves. [Teacher comparisons and replay verification](teacher/README.md)

The same frozen expanded search with Balance reached **24.266/25** on a different 512-deal test. Standard search averaged **24.217** and the raw Balance actor averaged **24.061**. Expanding search gave **+0.049** over standard, with a paired 95% interval of **+0.006 to +0.094**. All three had zero fuse-outs. Expanded search simulated 5.98 million moves, compared with 4.63 million for standard search. [Balance teacher test](teacher/balance-frozen-test.summary.json) · [Replay checks](teacher/balance-frozen-test.replay.json)

Compared with raw Balance, expanded search gained 105 points on these deals. It avoided **97 points** of losses from exhausted card identities and left eight fewer reachable points unplayed. Deals where the two policies first chose different moves with more than ten cards still in the deck accounted for **102 net points**. [Teacher score decomposition](teacher/balance-loss-decomposition.json)

The expanded Balance teacher then supplied 1,319 intervention labels across 69,221 moves on 1,024 new training deals. Two students trained from those same deals, one by imitating the teacher's move and one by moving it above the raw actor's choice in the rankings. On the separate 512-deal validation set, both fits kept the **23.994** initialization as their best checkpoint. [Imitation validation](teacher/balance-student-validation.json) · [Ranking validation](teacher/balance-rank-student-validation.json)

## Public-information controls

Casual mode requires certainty for a play on the last fuse when an alternative exists. The clearer-clue control also vetoes plays whose success is ruled out by public information and penalizes clues that could make a visibly nonplayable card look like a play signal. Its penalty was selected using 128 validation deals with local partners. The control uses the incumbent weights.

| Published partner | Incumbent raw | Incumbent Casual | Veto impossible plays | Clearer clues |
| --- | ---: | ---: | ---: | ---: |
| Off-Belief Learning | 21.88 | 22.12 | 22.17 | 22.22 |
| Simplified Action Decoder | 4.06 | 6.28 | 6.44 | 6.97 |
| SAD with Other-Play | 6.52 | 8.28 | 8.81 | 9.10 |

Each published pairing used 256 held-out decks and 512 games. Clearer clues gained **+0.54** over Casual across the three partners, with a paired 95% interval of **+0.31 to +0.76**. It had fewer fuse-outs in all three. With two copies of the policy on a separate 256-deal self-play panel, clearer clues scored **23.84** and Casual scored **23.84**. Each finished with zero fuse-outs.

The impossible-play veto accounted for **+0.25** of the gain over Casual (paired 95% interval **+0.12 to +0.38**). The outgoing clue adjustment accounted for the remaining **+0.29** (**+0.08 to +0.49**). [Partner panels and reproduction](panel/README.md)

Against native SmartBot on a separate 128-deal panel, the raw incumbent scored **15.89** and Casual scored **15.46**. Clearer clues scored **16.46**, a paired gain of **+1.00** over Casual with a 95% interval of **+0.33 to +1.67**. Fuse-outs fell from 63 to 50 in 256 games. Two copies of the stock SmartBot scored 23.06 on those deals. Independent replay matched the original SmartBot's action tape in all 128 stock games.

The control that vetoes impossible plays without adjusting outgoing clues scored **15.71** with SmartBot. Adding the clue ranking increased that score by **+0.75** (paired 95% interval **+0.14 to +1.40**). SmartBot played 2,553 immediately touched cards in each condition. Misplays on those slots fell from 263 to 237. [Native SmartBot results and reproduction](smartbot/README.md)

With the Balance weights, clearer clues added **+0.27** across the three published neural partners, with a paired 95% interval of **+0.05 to +0.49** over Balance using Casual. The combination averaged **15.62**, up **2.85** from the incumbent using the same clearer-clue ranking. Across the reserved styles the added adjustment changed the Balance mean by **−0.04** [−0.12 to +0.04]. With SmartBot the combination scored **16.27**, compared with **16.46** for the incumbent plus clearer clues. [Published pairings](panel/external-balance-clearer-clues.json.gz) · [Reserved pairings](panel/reserved-balance-clearer-clues.json.gz) · [SmartBot pairings](smartbot/finalists-test-8621331.md)

A separate adaptation experiment used the incumbent weights. It increased the clue penalty after a teammate misplayed a card immediately after that card was touched. On 192 fresh decks, each played in both seat orders with SmartBot, it gained **+0.18 points** over the fixed penalty. The paired 95% interval was **−0.11 to +0.49**, and fuse-outs went from 100 to 97 in 384 games. The two policies had identical self-play scores on all 192 test decks. [Adaptive clue penalty test](smartbot/adaptation/RESULTS.md)

## Variants

The variant pilot uses one **4,237-byte checkpoint** across Classic, Rainbow, and two ordinary sixth-suit rule packs. It trained on Classic and Rainbow. In matched self-play on 128 test decks per rule it averaged **20.74/25 in Classic**, **24.09/30 in Rainbow**, **24.78/30 in Six Suits**, and **21.92/30 in Short Sixth**. All teams completed without fuse-outs. The experiment passes each rule's clue masks and copy counts into the same move scorer. Browser and room support would need the same variant rules and a variant identifier in saved deals and replays. [Variant rules, model, and results](../training-20261206-variants/focus/README.md)

The shared student assumes a play-now convention. In a separate Rainbow panel, playing beside a literal teammate yielded **4.64/30** with 190 fuse-outs in 256 games. Requiring literal certainty on the last fuse raised that pairing to **17.05/30** and cleared the fuse-outs. All 128 pure self-play scores matched with and without the guard. [Mixed variant results and diagnostics](../training-20261206-variants/focus/README.md)

An adaptive receiving rule estimated how consistently the teammate used play-now clues. With a literal partner it cut failed plays from **374 to 18** in Classic and **491 to 16** in Rainbow over 256 games per variant. The paired mixed score gains were inconclusive. Two adaptive copies retained **96.1%** of the fixed check's Classic score and **90.3%** of its Rainbow score. The comparison used one synthetic partner and the same compact weights throughout. [Adaptive receiving test](../training-20261206-variants/focus/adaptive/README.md)

The unchanged shared checkpoint also scored **22.41/30** with itself on 128 deals of Hanab Live's Pink (6 Suits), with zero fuse-outs. Pink supplies wildcard rank masks in the same policy interface. The two seats followed the prototype's public play-now convention. [Pink rules and matched results](../training-20261206-variants/focus/pink/README.md)

With a literal partner in Pink, the same fixed last-fuse check raised the focus model from **5.99 to 15.21/30** and reduced fuse-outs from **158 to zero** in 256 games. The original shared model with Literal scored **14.90** on those decks. The focus model still misread clues before the final fuse. [Pink partner compatibility](../training-20261206-variants/focus/pink/compatibility/README.md)

On another matched panel, a joint Classic, Rainbow and Pink fit retained **99.5%** of the frozen model's Classic score and **99.3%** of its Rainbow score. On Pink itself, the frozen, joint and Pink-only fits scored **22.16**, **22.13**, and **22.38**. All paired intervals included zero. The joint and Pink-only fits used the same Pink examples and kept the **960-parameter** layout. [Joint and specialized variant fits](../training-20261206-variants/focus/pink/joint/README.md)

## Verification

The base Python run completed 244 tests with six optional skips. Five focused tests passed with the JaxMARL runtime, and eight JavaScript engine and policy tests passed. The current checkout also completed a two-iteration CPU smoke run with mixed partners and the self-play anchor. At the end of that run, the optimizer had saved the latest, best mixed, and best self-play checkpoints. The offline variant test suites passed all 25 targeted checks.
