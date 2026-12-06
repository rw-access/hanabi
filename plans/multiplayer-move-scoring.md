# Move scoring and partner diversity in multiplayer Hanabi

Use strict touch-required clues and the zero score on the third misplay for these experiments. A seat observes its own clue deductions, visible teammate hands, and public events. Record the actions since its preceding turn in order, with actor and clue recipient relative to the observer. Reset the event buffer and recurrent memory on each new deal.

Aim for at least **23.5/25 in four-player self-play** on fresh test deals. Keep a separate goal for mixed tables. Replacing one seat should raise the score with unfamiliar partners without increasing fuse-outs. The priority-clue teacher is the first training milestone.

Replay the previous literal imitation checkpoints as they were trained, alongside the same checkpoints with uncertain plays masked. Check the first divergence from the literal teacher, wrong clue recipients, misplays, and discards that reduce the maximum attainable score.

Train three 128-unit students of the priority-clue teacher at each table size. Keep the rollouts, imitation objective, seeds, and validation decks matched. Compare a flat output head, a scorer that shares weights across candidate moves, and the same shared scorer with intervening public events. The shared scorer sees the recipient, potential new plays, and whether a clue protects an important card. Use the official full-game score and fuse-outs to select checkpoints. The first target is to approach the priority-clue teacher.

For reinforcement learning, start with the priority-clue ranking and train a residual on terminal scores. Compare width 128 and 256 using the same style mixture and transition budget, with the same play guard in both runs. The mixed curriculum replaces all but one learned seat with frozen partners in a subset of games. Sample styles independently by seat. Keep some games as pure self-play. Use the lowest score across training partner lineups and the self-play score for checkpoint selection. Compare each teacher's student at width 128 if both teachers generate competitive trajectories.

Use InfoBot as a stronger four-player demonstration source. The pinned implementation scored 24.89 on the previous shared test decks. Preserve the original policy, verify its actions and terminal scores in the training simulator, and train a pilot with complete public event histories. Measure the pilot's official self-play score and how often it misplays after reading a convention clue. Run mixed-lineup evaluation before using any of its learned clue conventions for human teammates. [Previous four-player comparison](../docs/training-20261206-multiplayer/README.md)

Freeze candidate checkpoints before using fresh test decks and reserved partner styles. Rotate each candidate through every seat while keeping the same clockwise lineup and physical deck. Include literal and priority-clue replacements in those same lineups. Report score, perfect games, fuse-outs, and paired uncertainty over different decks. Reserve explicit cross-game partner memory for a separate three-game test with the same deals and frozen policies in the reset condition.

## Overnight experiments

Record the teacher's pre-move probabilities per own slot and verify that instrumentation preserves stock action tapes. Compare a plain clone with a clone that predicts slot playability from public observations. Test whether carrying the seat's previous move and snapshots of the visible table retain clue-time context. Measure both official game outcomes and the number of accurately identified plays that literal clues leave uncertain. Evaluate confidence thresholds on a separate validation block.

Tune a direct-clue teacher that reasons about what will be playable when the recipient next acts, protects valuable copies before likely discards, and spends clues with the final turn order in mind. Measure a version that simulates alternative endgame moves on samples consistent with the acting seat's public information. Use the same possible hands and draws for every proposed move. If search improves results on fresh validation deals, distill its chosen moves and check transfer to reserved lineups.

Run tournament training in bounded updates with saved checkpoints. Select by complete game scores and fuse-outs. Restart recoverable failures from a verified checkpoint and shift compute to other approaches when the same failure recurs or validation stalls. Use an unopened test block for the final comparison.

Train a small move-ranking network on top of the shared modular clue convention. Freeze which message a clue encodes and which clues can send it. Let the network adjust the scores of permitted plays, discards, and equivalent clues from the acting seat's decoded deductions and visible board. Encoding and decoding use the same frozen rule weights. Preserve the rule-based policy when the network outputs zero, and keep uncertain plays masked at the final fuse.

Compare the trained network with the frozen rules on the same unseen decks. Check official scores, fuse-outs, and agreement between the sender's recommendations and each listener's independent decoding. Measure the direct-clue model with unfamiliar partners separately. The modular convention assumes agreement before the game.
