# Protecting last copies in recurrent self-play

The player using last-copy search scored **24.0957 out of 25**, with **257 perfect games out of 512** and zero fuse-outs. The bare actor scored 23.9102 with 221 perfect games. The paired gain was **+0.1855** with a 95% bootstrap interval of **+0.1191 to +0.2520**. On the same deals the difference from the six-world protection model was +0.0664, with an interval of −0.0157 to +0.1465. [Frozen search model](prefix-search.npz) · [Paired scores](prefix-search-common.json.gz)

The model uses 12 possible hidden worlds to estimate scores at game end. Early in the game, it first simulates four turns to screen for actions that could prevent a lost stack rank. When it finds a candidate, it estimates the immediate change in reachable height across 36 worlds. The 12 full-game continuations estimate the remaining difference in terminal score. The hand predictor was refitted on 40,960 public positions on 4,096 synthetic deals. The model used 4.85 million simulated actions for this qualification. On its 96-deal selection block it scored 24.1667 against 23.8646 for the actor and 24.0000 for the earlier protection policy. On a separate 128-deal confirmation it scored 23.9453 against 23.7500 and 23.8672 respectively. JaxMARL matched all 34,498 native actions on the common block. [Independent confirmation](prefix-search-independent.json.gz) · [Action tape](prefix-search.trace.npz) · [Replay result](prefix-search-replay.json)

The 95 points gained across the paired common games included 79 additional points kept reachable and 16 more reachable points completed. Discard losses fell from 373 points to 297 and losses from failed plays fell from 30 to 27. In a single-process CPU measurement on eight strict training decks the median game took 5.52 seconds. [Score decomposition](prefix-search-ceilings.json.gz) · [Inference timing](prefix-search-latency.json)

## Learning an early protective move

The recurrent team scored **24.0293 out of 25** over 512 common validation deals. Both seats used the same policy. The frozen actor alone scored 23.9102 on the same decks. The protective player completed 249 perfect games versus 221 for the actor. Neither team exhausted its fuses. The paired mean gain was **+0.1191**, with a 95% bootstrap interval of **+0.0410 to +0.2031**. Every clue had to touch a card, and the third misplay scored zero. [Scores by deal](common.json.gz) · [Frozen policy](protection.npz)

| Independent selection, 160 deals | Mean | Perfect | Paired difference from actor |
| --- | ---: | ---: | ---: |
| Frozen actor | 23.6938 | 59 | — |
| Early protection | 23.8250 | 63 | +0.1313 |
| Endgame search | 23.7750 | 63 | +0.0813 |
| Early protection and endgame search | 23.8875 | 70 | +0.1938 |
| Early and late full-game rollouts | 23.8125 | 63 | +0.1188 |

The independent block selected the combined model before it played the common block. These validation results cover self-play with synthetic partners. [Selection results](selection.json.gz)

The model samples hands consistent with its own clues, the other player's visible cards, public discards and completed stacks. For each sampled hand it replays the public game history to reconstruct the partner's recurrent state. A learned card distribution guides sampling. It was trained on 30,720 positions, with 2,560 separate positions for selecting its weights. An offline check supplied the true hand in 318 positions on unused training decks. The reconstructed partner memory matched the simulator exactly, as did all 318 next actions. [Card distribution fit](posterior-fit.json) · [Memory check](memory-check.json)

Early in the game, the model compares a proposed discard or clue with plausible alternatives. It follows each alternative for two turns in six sampled worlds, then predicts the resulting difference in terminal team score. Training supplied 12,721 matched terminal-score comparisons from 2,048 simulated deals. In the final six undealt cards, the model compares actions using simulated scores at game end. Its early and late components were trained and selected with an older recurrent actor and frozen before transfer to the stronger actor evaluated here. [Terminal value fit](protection-fit.json) · [Model fingerprints](artifacts.json)

Preserving reachable stack height accounts for 55 of the 61 points gained across the common deals. Discards destroyed 66 fewer points of reachable stack height, and failed plays destroyed 11 more. The team completed six more of the points still attainable. JaxMARL independently replayed 34,531 native actions and matched legal masks, scores and termination throughout all 512 games. [Score decomposition](ceilings.json.gz) · [Action tape](common.trace.npz) · [Independent replay](replay.json)

The released NumPy implementation also re-created the physical decks for all 512 common games and chose identical moves on eight systematically spaced games (533 moves). [Native policy check](prefix-search-native-check.json)

## Running the policy

The checkpoint contains the recurrent actor, public card predictors, protection weights and search configuration. NumPy is sufficient for inference. Each seat keeps its own recurrent state throughout one game.

```python
from hanabi.game import Game
from hanabi.recurrent_search import load_policy

policy = load_policy("docs/training-20261205-evening/clues/prefix-search.npz")
game = Game(42, empty_clues=False)
states = [policy.initial_state(), policy.initial_state()]
while not game.over:
    seat = game.current
    action, states[seat] = policy.step(game.view(seat), states[seat])
    game.apply(action)
print(game.score)
```

The common panel can be rerun from the repository root. The evaluator pairs each result with the original actor on the same deck and writes an action tape for independent replay.

```sh
python -m hanabi.recurrent_search compare --candidate search=docs/training-20261205-evening/clues/prefix-search.npz --trace search --deals 512 --seed 8612052 --workers 3 --output qualification.json
```

## Further validation and rollout-free students

After selection, the frozen policy scored 24.1188 against 23.8125 for the actor on 160 more deals. On two 96-deal blocks it scored 23.9167 against 24.0313, and 24.0000 against 23.8646. Individual blocks varied enough to reverse the ranking. Refitting the hand predictor improved its held-out negative log likelihood from 1.2248 to 1.2178. The newly fitted protection scored 24.0375 with six late worlds and 24.0625 with twelve late worlds on the 160-deal block. [Scores for each experiment](followup-panels.json.gz)

A separate network learned to predict the partner's move from the speaker's public view and proposed action. It trained on 238,695 replies and predicted the exact move in 59.1% of 14,948 held-out examples. A frequency model conditioned on the proposed move and game phase reached 28.3%. A subsequent fit used 25,488 pairs of terminal outcomes to decide when a new move was worthwhile. On the common deals it scored 23.8594 without rollouts and 23.9063 with endgame rollouts, compared with 23.9102 for the bare actor. Another rollout-free policy learned from simulated protection decisions and actual terminal scores. It scored 23.8125 with three fuse-outs on the common block. [Training fits](followup-fits.json.gz) · [Paired game scores](followup-panels.json.gz)
