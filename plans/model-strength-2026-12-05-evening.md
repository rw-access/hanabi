# Hanabi paper comparison, December 5 evening

The previous frozen models are the controls. Train for approximately three hours on synthetic deals and evaluate frozen candidates on separate decks.

## Targets and evaluation

The primary score is the strict two-seat game: a legal clue touches at least one card, and the third misplay scores zero. Measure two copies of the same frozen player, report mean, fuse-outs and perfect games, and evaluate the same physical deals in the Python and accelerated engines before crediting an improvement. Keep the empty-clue browser benchmark and mixed-partner evaluations separate. The prior neural player's 22.52 on 256 strict deals gives a concrete starting point. As a historical comparison, the paper reports 24.48 in self-play after ten billion training timesteps. [High-entropy experiments](https://arxiv.org/abs/2511.22581)

Use only training and validation deals for model changes. Agents can screen cheaply on their own validation blocks. Qualify challengers on common validation root 8612052 (512 deals) and freeze the best strict self-play and best mixed candidate before opening test root 8612053 (1,024 deals). The mixed criterion is the weakest pairing across Group, Lantern and Spark; reserve Literal from fitting and selection. Keep trained alternatives when they help explain a result. For tests in two engines construct identical deals explicitly, accounting for initial hand order. Time and evaluation budgets may differ from the papers.

## Experiments

- Refit the slot policy on positions where losing a visible last copy would block a color. Train on the touch-required rules and compare on matched deals.
- Use learned card beliefs to predict how a teammate responds to each clue. Compare the same candidate clues and counterfactual labels using literal and learned beliefs.
- Distill the mixed-partner policy into a network using several simulated partner types. Evaluate self-play separately from the weakest fixed partner.
- Batch complete games and recurrent policy training on GPU using the public JaxMARL Hanabi environment. Compare fresh optimization with transfer from demonstrations of our own 22-point player. Use published training hyperparameters as a reference and record the actual compute budget and model differences.

## Outcome

On the frozen 1,024-deal test, search scored 23.966, the demonstration-initialized recurrent finalist scored 23.853, and the original neural player scored 22.369. The curriculum player scored 18.107 with its weakest selection partner, Lantern, and 15.153 with the held-out Literal partner. [Results, checkpoints, training ledger and replay evidence](../docs/training-20261205-evening/README.md)
