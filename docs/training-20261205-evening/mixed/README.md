# Mixed-partner Hanabi

The curriculum student scored **17.98 out of 25 with its weakest fixed partner** on the common 512-deal validation block. The previous teacher scored 17.54 and an intermediate student scored 17.73. On a separate 512-deal block, the curriculum student scored **18.16**, up 0.27 from the intermediate student, with a paired 95% confidence interval of **+0.12 to +0.42**. Both blocks required clues to touch a card and scored a third misplay as zero. [Frozen candidate](curriculum.npz) · [Selection and source hashes](freeze.json) · [Independent scores by deal and seat](curriculum-independent-strict.json.gz)

| Partner on the common 512 deals | Previous teacher | Intermediate student | Curriculum student |
| --- | ---: | ---: | ---: |
| Self | 21.86 | 22.08 | 22.16 |
| Group | 21.06 | 21.23 | 21.23 |
| Lantern | 17.54 | 17.73 | 17.98 |
| Spark | 17.56 | 17.79 | 18.11 |

Each fixed partner played both seat orders on every deal. Lantern was the lowest-scoring pairing for all three policies. The curriculum student’s weakest-pairing gain over the intermediate student was +0.25 on the common block, with a paired interval of +0.09 to +0.40. The intervals resample whole deals jointly across seats and partners. Under browser rules allowing empty clues, the same comparison on 256 fresh decks gave 18.01 versus 17.67, a gain of +0.34 with an interval of +0.11 to +0.57. [Common scores](curriculum-common-strict.json.gz) · [Previous teacher and intermediate student](strict-qualification.json) · [Browser scores](curriculum-independent-browser.json.gz)

## What the policies learned

The intermediate student has two move proposers. One scores moves under the Group convention. The other learns the previous teacher’s literal-style actions and its estimates for alternatives. The student learns when to follow each proposer from the public history, clue tokens, stacks and hand deductions. The proposal fit used 2,304 training games, 77,705 action labels and 999,891 alternative-action values. The controller fit then compared 16,317 decisions on 4,080 further deals by taking each proposal and following frozen policies to the end of that deal. [Intermediate checkpoint](router.npz) · [Training budgets and follow-up fits](study.json)

The curriculum student starts from that controller and learns when a different clue, discard or play raises the terminal score. Its 7,200 synthetic deals paired it with Lantern and Spark 40% of the time each, and with Group and the controller itself 10% each. A separate opposite-seat reference game identified 2,435 difficult Lantern or Spark deals scoring at most 17. Those deals supplied five sampled decisions each, compared with two for regular deals. Training used 57,567 paired action values and 2,951,490 simulator turns. Two thirds of the training deals required a touch. These results measure performance with the listed simulated partners. [Curriculum, controls and measurements](curriculum.json)

A 128-deal selection block set the minimum predicted improvement needed to change a move. The initial 0.9-point threshold made no interventions on the held-out training decisions. A 0.1-point threshold won the revised selection block and was frozen before the independent confirmation. In a privacy check, the frozen policy chose the same action on all 206 pairs of distinct hidden hands and draw orders that produced the same acting-seat observation. It changed its parent’s action on 56 of those pairs. [Selection and privacy measurements](curriculum.json)

A separate nonlinear controller trained on 15,360 deals lowered prediction error on 5,584 held-out decisions yet reduced its weakest strict partnership by 0.27 on the 128-deal selection block. Another candidate learned when to play immediately after receiving a clue. It raised the four-pairing average by 0.02 on the common block and lowered its weakest pairing by 0.04. Complete-game scores determined selection. [Alternative policies and scores](study.json)

## Loading and replaying

Load the candidate from the repository root with NumPy installed.

```python
from hanabi.team_curriculum import CurriculumPolicy

policy = CurriculumPolicy.load("docs/training-20261205-evening/mixed/curriculum.npz")
action = policy.choose(game.view(game.current))
```

JaxMARL matched the curriculum student’s native legal move set, official score and termination at every one of **107,071 decisions** in 512 self-play games and 1,024 Lantern games. [Curriculum verification](curriculum-verification.json) · [Self-play tape](curriculum-self.trace.npz) · [Lantern tape](curriculum-lantern.trace.npz)

The earlier controller’s native self-play and Lantern tapes contain 106,430 decisions over 1,536 games. JaxMARL independently matched the native legal move set, official score and termination after every decision. Tapes record initial decks in JaxMARL hand order, actions, legal masks, scores and game lengths. [Controller verification](verification.json) · [Self-play tape](self.trace.npz) · [Lantern tape](lantern.trace.npz)

The training entry points are `python -m hanabi.team_distill` for the intermediate student and `python -m hanabi.team_curriculum` for the curriculum student. The earlier models are available in the [previous training archive](../../training-20261205/README.md). The frozen curriculum checkpoint SHA-256 is `2ed2bbc36c1b091f0853b80295c255ef58595eacecacc499bebc8030feb8be01`.
