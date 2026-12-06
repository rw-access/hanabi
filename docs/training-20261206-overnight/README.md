# Three- and four-player Hanabi overnight experiments

The four-player target is **23.5/25** on unseen deals. Each comparison uses touch-required clues and a zero score on the third misplay. Mixed play rotates the measured player through each seat while preserving the same deck and clockwise partner order.

## Final self-play results

| Policy in every seat | Three players | Four players |
| --- | ---: | ---: |
| Shared clue code with a learned move scorer | **24.11** on 1,536 deals | **24.46** on 2,048 deals |
| Compact color and rank clue policies | **22.15** on 512 deals | **22.13** on 512 deals |
| Compact direct-clue policies trained with a mixture of partners | **20.23** on 512 deals | **19.30** on 512 deals |

All six evaluations finished with zero fuse-outs. The shared clue code requires every seat to decode the same convention. The 129-parameter scorer and that decoder reached the four-player target, with 784 perfect games at three players and 1,386 at four. [Three-player shared-code weights](models/3p-broadcast/ranked-inference-network.json) · [Four-player shared-code weights](models/4p-broadcast/trained-inference-network.json)

The compact clue policies gained **1.06** points at three players and **0.65** at four against their own starting checkpoints on the same deals. The paired 95% intervals were **+0.88 to +1.23** and **+0.46 to +0.83**. They finished 14 and 8 perfect games, respectively. [Three-player compact checkpoint](models/3p-morning-focus/) · [Four-player compact checkpoint](models/4p-morning-rank/)

The compact direct-clue policies gained **0.59** and **0.85** points in self-play on their respective matched decks. Replacing one seat with the new policy improved the mean across all four held-out synthetic lineups at each table size, by **0.09 to 0.15** points at three players and **0.07 to 0.15** at four. Three of four paired intervals at each table size excluded zero, and none of the mixed games ended in a fuse-out. A separate four-player transfer run dropped from **19.39** to **19.15** in self-play on the same decks, with mixed changes from **−0.01 to +0.08** compared with the direct reference. [Three-player direct checkpoint](models/3p-morning-direct/) · [Four-player direct checkpoint](models/4p-morning-direct/) · [Final transfer checkpoint](models/4p-morning-direct-transfer/)

The five continuation runs sampled **196,050,944 training moves**. The evaluation decks were separate from training.

## Planning with a direct-clue team

The tuned direct-clue teacher scored **18.89/25** against the priority player's **18.69** on 256 fresh deals. Its mixed results gained **0.06 to 0.07 points** when it replaced the priority player in four synthetic lineups. It prioritizes clues that will be actionable when the recipient takes a turn and protects last useful copies before a likely discard.

An endgame search pilot scored **19.60 vs. 18.92** on 48 new deals. It improved four mixed lineups by **0.18 to 0.24 points**, with no fuse-outs in either condition. This pilot used eight possible worlds, five proposals, and a 24-turn rollout. The sampler uses the acting seat's visible cards, public clues and counts. It retains the observed action history and samples that seat's hidden cards and future draws. Each proposal receives the same sampled worlds.

The subsequent training tape contains 1,024 searched four-player games. Search changed 5,127 moves and scored **19.67 vs. 18.99** for the direct teacher on those decks. The student can give those changed moves added weight during imitation.

A separate 128-deal validation block put search at **19.75** for four players and **20.68** for three players. The four-player compact model initialized with the tuned teacher scored **19.08** on a fresh 512-deal self-play block, up **0.50 points** over the previous compact checkpoint on the same decks. Both completed all 512 games without a fuse-out. The first student directly imitating search scored **18.90 vs. 18.88** for the direct teacher on its test block, with a paired interval of **−0.09 to +0.14**. [Compact four-player checkpoint](models/4p-tempo/)

A larger search over the full game scored **20.44 vs. 19.02** on a separate 512-deal test block. The paired gain was **1.42 points**, with a 95% interval of **+1.26 to +1.57**. When search replaced the direct policy at one seat, it gained **0.55 to 0.61 points** in the four held-out lineups. Search and its control completed the self-play and mixed tests without fuse-outs.

An additional search tape evaluated alternative moves on **53,052 turns** across 1,024 training games. Search averaged **20.31 vs. 18.94** with the direct teacher. On 512 different test decks, the best student trained on relative action scores averaged **18.96** with copies of itself. An action-only student averaged **18.86** and the existing compact direct model averaged **19.11**. The students also scored lower than the direct model in the reserved mixed lineups. All completed the test without fuse-outs.

When planning with unfamiliar partners, a variant samples several possible teammate styles from its training roster. Every candidate move sees the same sampled cards and teammates. On 96 fresh physical decks with all seat rotations, this added **0.08 points** over planning with one assumed style, averaged across the four held-out lineups. The paired 95% interval was **+0.03 to +0.13**. It gained **0.26 to 0.40 points** over the direct teacher in those lineups. All tested teams completed without fuse-outs.

Tuning the direct teacher's weights with mixed training partners returned gains of **0.00 to 0.03 points** per reserved lineup. All four paired intervals included zero. Self-play was **18.88 vs. 18.96** on the same 512 fresh decks. Both teachers finished their tests with zero fuse-outs.

The three-player compact model initialized with its tuned teacher scored **19.96** on the same-size fresh test block for three seats. The earlier model scored **19.67** on those decks. The paired gain was **0.29 points** with a 95% interval from **+0.15 to +0.44**. Both completed all 512 games without a fuse-out. [Compact three-player checkpoint](models/3p-tempo/)

## Playing with a shared convention

A separate teacher uses color clues to request a play on the newest touched card and rank clues to save cards or convey literal knowledge. The tuned version averaged **20.56** across 256 fresh four-player games, up from **18.69** for priority play on the same deals. It lost **0.81 to 0.92 points** when it replaced Priority in the four reserved mixed lineups. All the homogeneous teams completed their games without a fuse-out. This convention gives the search policy a stronger starting point when every seat follows the same rules.

The compact model initialized with that convention averaged **20.57** on a new 512-deal self-play block, **1.48 points** above the direct-clue checkpoint on the same decks. Both had zero fuse-outs. In the held-out synthetic lineups, the convention model averaged **0.94 to 1.12 points lower** than putting the direct-clue model in the same seat. [Compact shared-convention checkpoint](models/4p-focus/)

Across those 512 games, the convention model lost 1,255 points when it exhausted all copies of an unplayed rank. Another 1,011 points were still reachable when play ended. Discarded fives accounted for 624 of the blocked points. Adding a bigger bonus for protecting fives changed the mean by **−0.006** on 512 separate deals, with a paired 95% interval of **−0.06 to +0.04**.

Letting the newest card touched by a 1 or 2 clue signal a play gave the rule-based teacher another way to communicate. It scored **20.79 vs. 20.47** with copies of itself on 512 new deals after choosing the variant on a separate validation block. The gain was **0.32 points**, with a paired 95% interval of **+0.14 to +0.49**. Both policies had zero fuse-outs.

After 786,432 training moves with that convention, the compact model scored **21.60 vs. 20.60** for its predecessor over 512 fresh deals. The gain was **1.01 points**, with a paired 95% interval of **+0.81 to +1.19**. Both policies had zero fuse-outs. The new checkpoint has 286,674 parameters and occupies 1,069,179 bytes as a compressed training checkpoint. When it replaced the direct model in four reserved lineups, it lost **0.48 to 0.74 points** across 256 fresh decks with full seat rotations. Every lineup completed without a fuse-out. [Compact four-player rank-clue checkpoint](models/4p-focus-rank/)

Further training reached **21.86 vs. 21.60** on another 512-deal comparison, with a paired gain of **0.27 points** and a 95% interval from **+0.11 to +0.43**. Both checkpoints completed without fuse-outs. [Refined four-player rank-clue checkpoint](models/4p-focus-rank-refined/)

The three-player version of the rule-based color convention scored **20.80 vs. 19.54** for Priority across 512 fresh deals. It lost **1.16 to 1.49 points** when it replaced Priority in the four reserved synthetic lineups. The compact three-player model using that convention scored **20.95 vs. 19.96** for the direct model on a separate 512-deal block. The paired gain was **0.99 points**, with a 95% interval of **+0.81 to +1.18**. Both had zero fuse-outs. [Compact three-player shared-convention checkpoint](models/3p-focus/)

Later checkpoints scored **21.90** at three players and **21.95** at four, each over 512 fresh deals with zero fuse-outs. They gained **0.90** and **0.29 points**, respectively, compared with earlier checkpoints on the same deals. The paired 95% intervals were **+0.72 to +1.08** and **+0.14 to +0.45**. [Later three-player checkpoint](models/3p-focus-refined/) · [Later four-player checkpoint](models/4p-focus-rank-second/)

Using 1 and 2 clues as play requests improved the three-player rule-based teacher by **0.27 points** over 512 fresh deals. The compact model trained with that variant scored **21.95 vs. 22.06** with the color convention on another 512 deals. Both compact models finished without fuse-outs. The paired interval for the compact change ran from **−0.29 to +0.08**.

Conservative search with the original four-player color convention scored **21.14 vs. 20.61** for its own teacher over 256 unseen deals. It gained **0.53 points**, with a paired 95% interval of **+0.36 to +0.71**. Both completed without fuse-outs.

Replacing the compact four-player model's shared-convention prior with a direct-clue prior brought its mixed scores within **0.08 to 0.24 points** of the direct model, with a self-play mean of **18.56 vs. 19.14**. After an additional million training moves with synthetic teammates, it scored **19.36 vs. 19.20** on 512 new self-play deals and gained **0.03 to 0.09 points** in the same four held-out lineup types. One lineup's paired interval excluded zero. All self-play and mixed evaluations completed without a fuse-out. [Direct-clue transfer checkpoint](models/4p-direct-transfer/)

## Coding several recommendations into one clue

At four players, the three possible recipients and the two clue kinds give six symbols. A seat assigns each teammate a number for a play, a safe discard, or no recommendation. The sum modulo six determines which kind of clue to give and to whom. Each listener can recover its own recommendation by subtracting the recommendations for visible hands. Every clue still has to touch a card. The listener retains its own decoded possibilities and checks them against the current fireworks before acting.

An initial four-player run averaged **23.30/25** on 512 fresh deals, with **116 perfect games** and zero fuse-outs. The exact decoding requires all seats to follow the agreed convention. This is a rule-based teacher for homogeneous tables, separate from the compact neural checkpoints.

Tuning twelve decision weights brought the four-player mean to **24.22/25** on 1,024 fresh deals. It scored 25 in **588 games**, with zero fuse-outs. With the weights frozen, it scored **24.21** on another 2,048 deals, including **1,171 perfect games** and zero fuse-outs. The code works with three players by naming three public-information slots from each hand. That version averaged **22.42/25** on 512 new deals, with **74 perfect games** and zero fuse-outs.

Native InfoBot scored **24.87** and completed **909 perfect games** on the same 1,024 four-player deals. It had zero fuse-outs. The tuned convention trailed by **0.65 points**, with a paired 95% interval of **−0.72 to −0.58**. Independent replay in the evaluation engine matched all 52,783 native moves, public counters, and terminal scores. [Pinned InfoBot source](https://github.com/Quuxplusone/Hanabi/blob/daef9de823119cf930237dfadc1ac4f98234361f/InfoBot.cc)

The weights can be evaluated on a fresh deck set with `broadcast_teacher.py --settings`. [Four-player weights](models/4p-broadcast/weights.json) · [Three-player weights](models/3p-broadcast/weights.json)

A 129-parameter neural scorer adjusts permitted moves while retaining the decoder. At three players it averaged **22.74 vs. 22.41** for the frozen rule weights on 1,024 new deals. On a separate 1,024-deal test block it scored **22.82 vs. 22.46**, with **197 perfect games** and zero fuse-outs. The latter paired improvement was **0.36 points**, with a 95% interval of **+0.26 to +0.46**. The network can be evaluated with `broadcast_teacher.py --network`. [Three-player neural weights](models/3p-broadcast/network.json)

At four players the same architecture scored **24.31 vs. 24.20** for its frozen rules on 1,536 new deals. It completed **956 perfect games** and zero fuse-outs. The paired gain was **0.11 points**, with a 95% interval of **+0.07 to +0.17**. On the separate decks matched with native InfoBot its mean was **24.23**, with **601 perfect games** and zero fuse-outs. That was **0.64 points** below InfoBot and **0.01 points** above its frozen rules. [Four-player neural weights](models/4p-broadcast/network.json)

An expanded three-player convention adds a symbol when public clues prove a legal clue can miss the oldest card in the recipient's hand. With the earlier rule weights unchanged, it scored **23.31 vs. 22.53** over 1,024 fresh deals. It gained **0.79 points**, with a paired 95% interval of **+0.65 to +0.92**, and completed **252 perfect games** with zero fuse-outs. The four-player validation gain was **0.04 points**, with a paired interval from **−0.08 to +0.16**.

Tuning the expanded three-player convention reached **23.62 vs. 22.51** for the original tuned code across another 1,536 fresh deals. It finished **532 perfect games** with zero fuse-outs. Its paired gain was **1.11 points**, with a 95% interval of **+1.01 to +1.22**. An independent replay reproduced both test blocks. In a further 128-game audit, all seats agreed on the 708 expanded clues that were actually sent using their own public views. [Expanded three-player weights](models/3p-broadcast/expanded-weights.json)

Training the small move scorer with that expanded code reached **23.78 vs. 23.60** on a different 1,536-deal test. It finished **606 perfect games** and had zero fuse-outs. The paired gain over its frozen expanded rules was **0.17 points**, with a 95% interval of **+0.11 to +0.24**. [Expanded three-player neural weights](models/3p-broadcast/expanded-network.json)

The agreed sender recommends a play whenever an encodable slot is playable. A listener can therefore rule out identities that would have been playable when it received a nonplay message. Adding that deduction scored **23.96 vs. 23.68** with the expanded three-player rules and **24.38 vs. 24.27** with the four-player neural scorer. Each comparison used 1,536 fresh deals and completed without fuse-outs. The paired gains were **0.28** and **0.11 points**, respectively. [Three-player weights with those deductions](models/3p-broadcast/expanded-inference-weights.json) · [Four-player neural weights with those deductions](models/4p-broadcast/inference-network.json)

When a message names a playable slot, the listener can also eliminate any identity that would have made the sender choose a different slot. With this deduction the three-player neural policy scored **24.11 vs. 24.03** on a fresh 1,536-deal test. It had **784 perfect games** and zero fuse-outs. The paired gain was **0.07 points**, with a 95% interval of **+0.04 to +0.11**. [Three-player network with both deductions](models/3p-broadcast/ranked-inference-network.json)

On the exact matched native decks, the three-player neural policy with both deductions scored **24.04** versus InfoBot's **24.23**. The four-player neural policy with nonplay deductions scored **24.39** versus InfoBot's **24.87**. The paired gaps were **0.19** and **0.48 points**, respectively. All four combinations completed without fuse-outs. [Pinned InfoBot source](https://github.com/Quuxplusone/Hanabi/blob/daef9de823119cf930237dfadc1ac4f98234361f/InfoBot.cc)

Training the four-player scorer again with the stronger deductions reached **24.46 vs. 24.42** over 2,048 fresh deals. It finished **1,386 perfect games** with zero fuse-outs. The paired gain over its previous weights was **0.043 points**, with a 95% interval of **+0.015 to +0.073**. On the matched InfoBot block it averaged **24.43**, bringing the gap to **0.44 points**. [Retrained four-player weights](models/4p-broadcast/trained-inference-network.json)

Replaying the archived network on a second CPU reproduced the cited three-player scores exactly. On the matched four-player block, **20 of 2,048** final scores differed, and the mean changed by **0.0015 points**. Both four-player replays had zero fuse-outs.

The matched four-player games show where those points went. The trained policy left **383 reachable points** unplayed and lost **199 points** when it used up every copy of a needed card. InfoBot left **60 reachable points** and lost **73** to exhausted copies on the same 1,024 decks. Fuse scoring cost neither team points. The biggest gap was completing the stacks that were still reachable.

An experiment allocated extra clue symbols to cards one rank ahead of their stacks. It let listeners mark those cards early and wait for the stack to advance. Validation selected the existing code after three variants scored between **24.41 and 24.48** against its **24.49** on 512 games with zero fuse-outs.

A final-turn experiment allowed the highest-probability play when there was a spare fuse and no teammate had a turn remaining. It added **0.002 points** at four players and **0.007 points** at three players on separate blocks of 1,536 deals per table size. The last-fuse rule still required a certain play. All four evaluated groups had zero fuse-outs.

## Teaching which cards are playable

The InfoBot corpus contains 16,384 synthetic four-player deals, 845,981 moves, and 3,383,924 pre-move probabilities for own slots. The teacher averaged **24.86**. The instrumentation reproduced the stock moves on matched deals. Swapping an actor's unseen card with a future draw preserved its first move and confidence on all 16 privacy probes.

Copying the teacher's decisions continued to have trouble converting convention clues into safe moves. Using the learned slot predictions to supplement a tuned direct-clue policy averaged **19.06** across 512 fresh games. The matched gain over the direct policy was **0.004 points**, with a paired 95% interval from **−0.11 to +0.11**. The model could occasionally use its own confidence without consuming the last fuse. That configuration yielded little improvement over the direct policy.

At an 80% threshold on the independent InfoBot tape, the learned head identified 2,540 playable slots and flagged 209 unplayable slots. Literal public deductions identified 2,154 playable slots and flagged 69 unplayable slots at the same threshold. The learned head recovered additional opportunities with lower precision.

## Different conventions at a native table

The stock-release SmartBot bridge used the pinned C++ bot and independently checked legal actions, public state, final score, and termination in JaxMARL. A measured policy occupied one seat on 16 common physical deals with all four rotations. Native SmartBot seats made all 53 third misplays in the mixed games. The previous learned player made one misplay across its 64 games. This measures how the full table responds to a different clue style.

| Measured seat with three SmartBots | Mean | Fuse-outs |
| --- | ---: | ---: |
| Literal | 13.44 | 19 / 64 |
| Priority | 15.41 | 13 / 64 |
| Previous history model | 13.05 | 21 / 64 |

Homogeneous SmartBots scored 20.88 on those 16 decks. Assertion-enabled native SmartBot encountered incompatible convention deductions in 42 of 64 Literal games and 39 of 64 Priority games. The scores in the table use the stock release mode. [Pinned SmartBot source](https://github.com/Quuxplusone/Hanabi/blob/daef9de823119cf930237dfadc1ac4f98234361f/SmartBot.cc)

A direct-clue guard penalizes clues whose visible nonplayable matches remain plausible plays after the recipient applies literal deductions. It also penalizes misleading last-copy warnings to the next player. On the original 16-deal development block, the guard improved the priority player to **17.61** with three SmartBots, a paired gain of **2.20 points**. Fuse-outs fell from 13 to 6.

| Measured seat with three SmartBots on 64 fresh deals | Mean | Fuse-outs |
| --- | ---: | ---: |
| Priority | 13.76 | 74 / 256 |
| Priority with the guard | 15.58 | 50 / 256 |
| Previous history model | 12.88 | 86 / 256 |
| Previous history model with the guard | 15.20 | 54 / 256 |

On the fresh deals, the guard gained **1.82 points** for Priority and **2.31** for the history model. In a homogeneous table of Priority players, it lowered the mean from **18.81 to 17.84** and reduced misplays from 14 to 5. Both homogeneous teams completed all 64 deals without a fuse-out.

A new 64-deal block with all four seat rotations compared the compact direct-clue models. The earlier direct model averaged **16.15** with 46 fuse-outs. The transferred model averaged **15.73** with 54 fuse-outs, and adding the existing guard raised it to **15.96** with 48 fuse-outs. The paired intervals for both changes included zero. Native SmartBot made all 148 third misplays across the three groups. Independent replay checked all 768 mixed games.

[Machine-readable results](scorecard.json)
