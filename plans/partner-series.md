# Learning a partner over a three-game series

The question is whether a Hanabi player gets better with the same unfamiliar partner after observing one or two games. The December scorecard measures cooperation in individual games. The two evaluations answer different questions.

## First establish which partners cooperate

Use original published agents alongside the frozen local players. Include a learned partnership that shares its conventions, independently trained neural policies, and agents that rely on written rules. Verify the observation encoder, seat timing, legal actions, and same-family self-play against the upstream implementation before interpreting a cross-family score. Match every deck and both seat orders. Track the official score, perfect games, fuse-outs, and the first play or discard after a clue. A surprising pair warrants replaying specific clues before assigning a reason to its score.

Three downloaded research checkpoints and an upstream rule-agent checkout are staged in ignored scratch. The SHA-256 values identify the acquired bytes. The original archives and project licenses govern those files.

| Download | SHA-256 or pinned source revision |
|---|---|
| Facebook Research OBL archive | `25f20cc8912bcd8eee86a59badd2e063ffb557412b88626314631223851eea79` |
| SAD+AUX M1 weights | `ed105dec9c7f62a0c0013169d8cc08bd2fac5602fc78f6c6955a2882779670ac` |
| SAD+AUX+Other-Play M1 weights | `0ca92a9ca620f1f593b49b090b516262559576e0deb4f5c81b74815727d82d4d` |
| Arthur O'Dwyer's Hanabi players, including SmartBot and HolmesBot | `daef9de823119cf930237dfadc1ac4f98234361f` |

[OBL upstream](https://github.com/facebookresearch/off-belief-learning) · [SAD and Other-Play upstream](https://github.com/facebookresearch/hanabi_SAD) · [Rule-agent source](https://github.com/Quuxplusone/Hanabi/tree/daef9de823119cf930237dfadc1ac4f98234361f)

## Then test the multi-game prior

1. Freeze the action policies. Start each new three-game series with the same prior over partner conventions. Keep the partner identity fixed within the series and draw three different decks.
2. Give both conditions the same partner, decks and seat order. One agent resets its partner model every game. The other carries only its posterior over conventions between games. Estimate that posterior from publicly observed clues, responses and plays. Reset the deck, hidden-hand beliefs and recurrent card memory at the start of every game.
3. Measure the paired point difference on games two and three against the resetting agent, with uncertainty resampled over entire series. Report game one as a check that the two conditions start identically. Compare fuse-outs, misunderstood clues, and the gain for each held-out partner family.
4. Add a partner-change condition to see whether a mistaken prior persists after the partner changes. A larger game-three score by itself cannot establish adaptation because the third deck can be easier. The resetting control receives the same third deck.

An initial run with simulated partners can establish whether memory between games has a measurable effect. Measuring whether people enjoy the experience needs a separate human comparison. [Research context](../docs/training-20261205/literature.md)
