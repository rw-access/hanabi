# Two-player teacher experiments

The control is the frozen two-player search checkpoint that scored 23.966/25 on 1,024 held-out deals. It uses strict clue rules and a zero score on the third misplay. Its compressed checkpoint is 1,280,832 bytes. The experimental search policies reuse its recurrent actor and card probability models. [Published baseline](../../training-20261205-evening/README.md)

## Available points after the last draw

I replayed the control's 1,024 held-out games in the native simulator. Last-copy losses blocked 695 points and 364 reachable points were left unplayed. An offline calculation with both complete hands exposed found only six additional points that could have been recovered after the last draw. Each was one point on a different deal. The calculation uses actual cards only to establish a ceiling for that fixed game prefix. [Archived replay audit](archived-terminal-ceiling.json)

I tested whether exact search over the last two turns could find more of those points. The challenger enumerates the acting seat's feasible hidden hands and predicts the partner's exact final-turn policy from the partner's simulated observation. Both policies made identical moves on the 32 fresh matched deals completed before this experiment was stopped. Each averaged 24.1875/25 with 14 perfect games and zero fuse-outs. A second simulator matched legality, score, and termination on all 2,172 turns. [Paired pilot](terminal-pilot.summary.json) · [Experimental policy](exact_terminal.py)

The same archived games lost 357 fives while their stacks were still reachable at the time of the loss. Of those fives, 94 lay outside the first three unmarked slots when the other seat took its preceding turn. In 69 of those cases the deck had more than six cards, a clue token was available, and the preceding move did not already clue the five. A legal clue gives the partner a chance to intervene, with the outcome depending on how the other player interprets it. [Last-copy audit](archived-fives-detailed.json)

The hindsight ceiling stays close to the released team's actual score several turns earlier. Across the same 1,024 deals, full information could have added 8 points from the first turn with one undealt card, 15 from two undealt cards, and 26 from three. Each calculation holds the preceding moves fixed. [Short-deck oracle audit](archived-before-draw.json)

## Searching earlier for reachable points

The tempo challenger considered full-game continuations when seven to twelve cards remained and one to five points were still reachable above the current score. It kept every early protection move chosen by the control. [Experimental policy](tempo_lookahead.py)

All 128 fresh paired final scores matched. Both search teams averaged 23.96875/25 with 61 perfect games and zero fuse-outs. The bare recurrent actor averaged 23.71875 on the same decks. The extra search checked 240 eligible decisions, changed 11 moves, and ran 209,696 additional simulated actions at those decisions. One move can affect the rest of the game's work, so the total increase was 210,169 simulated actions. A second simulator matched legality, score, and termination on all 8,635 challenger turns. [Paired validation](tempo-validation.summary.json) · [Replay verification](tempo-validation.replay.json)

## Protecting fives outside the usual rescue slots

The challenger offers clues that could save a visible last-copy five when the slot has already been marked or sits beyond the first three unmarked cards. It keeps the existing test of projected risk and terminal score. The release checkpoint supplies all of the weights. [Experimental policy](last_five_coverage.py)

On 256 fresh paired deals, the challenger averaged **24.0078/25** and the control averaged **23.9414**. The paired gain was **0.0664** with a 95% interval from **+0.0039 to +0.1289**. The challenger won 13 comparisons, lost six, and tied 237. It finished 114 perfect games versus 111 for the control. Neither exhausted its fuses. The challenger used 3.42 million simulated actions compared with 2.58 million for the control. [Paired validation](coverage-validation.summary.json)

I independently replayed all 19 validation deals with different final scores. The expanded search cut blocked points from 32 to 15, with six reachable points unplayed on either side. That accounts for all 17 additional points on those deals. JaxMARL separately checked legality, score, and termination on all 17,388 challenger turns. [Score decomposition](coverage-validation-decomposition.json) · [Replay verification](coverage-validation.replay.json)

At a turn where coverage changed the move, exchanging a concealed card with an undrawn card kept the observation, selected move, and recurrent state identical in all 16 tested exchanges. A separate collector smoke run produced 539 verified actions on eight training-domain deals, including eight search interventions. [Hidden-card check](coverage-privacy.json) · [Training data receipt](coverage-corpus-smoke.summary.json)

On one validation deal the first different move came on turn 10. The visible Red 5 and Blue 5 were already marked as fives. Coverage repeated the rank clue and later completed the blue stack. The control discarded a card on that turn and later discarded Blue 5, ending the blue stack at one. The final scores were 23 and 19. Each policy continued to choose its own moves after the divergence. [Paired deal replay analysis](coverage-validation-decomposition.json)

The frozen coverage recipe averaged **24.0566/25** against **24.0264** for the control on 1,024 separate deals. The paired gain was **0.0303** with a 95% interval from **−0.0020 to +0.0625**. Coverage won 42 comparisons, lost 30, and tied 952. It completed 506 perfect games versus 496 for the control, with zero fuse-outs on either side. The full-game search ran 13.29 million simulated actions versus 10.02 million. A single policy checkpoint supplies the weights for both recipes. JaxMARL matched legality, score, and termination on all 69,133 challenger turns. [Frozen confirmation](coverage-confirmation.summary.json) · [Replay verification](coverage-confirmation.replay.json)

On a continued recurrent actor, the same frozen coverage rule averaged **24.1660/25** against **24.1348** for standard search over another 512 deals. The paired gain was **0.0313** with a 95% interval from **−0.0098 to +0.0684**. Coverage won 18 comparisons, lost 11, and tied 483. It finished 273 perfect games versus 271 for the control. Both completed every game without a fuse-out. The bare continued actor averaged 24.0156 and fused out once. Coverage used 6.31 million simulated actions versus 4.94 million. Both search recipes share the same 1,280,800-byte checkpoint. JaxMARL independently replayed all 34,634 challenger turns. [Continued-actor comparison](coverage-rebased.summary.json) · [Replay verification](coverage-rebased.replay.json)

Run from the repository root with NumPy installed to reproduce the confirmation.

```sh
study=docs/training-20261206-2p-transfer/teacher
checkpoint=docs/training-20261205-evening/clues/prefix-search.npz
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python "$study/last_five_coverage.py" \
  "$checkpoint" "reports/repeat-teacher-confirmation.json" --deals 1024 --seed 8615197 --workers 3
PYTHONPATH=. python "$study/summarize_coverage.py" "reports/repeat-teacher-confirmation.json"
```
