# Overnight Hanabi experiments, December 5–6

The two goals are scoring higher in two-seat self-play and playing well with someone using different conventions. Use the browser rules, including empty clues. Keep the live game out of the experiment. Train on simulated games and give every inference method only the acting player's information.

## Controls and selection

- Freeze the Group, Adaptive and Lantern implementations at the checkout based on `56f25c1`. Group is the self-play reference, and Adaptive is the mixed-partner reference.
- Start three ordinary recurrent students at seeds 11, 23 and 37, each with 196,608 Group-labeled actions. Compare reinforcement learning from their weights with an equal 196,608-action budget from scratch per seed. Reset the optimizer for the warm starts. Report demonstration steps separately.
- Compare a second student with shared per-move weights and explicit public features for chop, play focus, and card usefulness. Train three 65,536-action runs on GPU. Use greedy decisions for imitation evaluation. Evaluate trained RL and its control with the same inference rule.
- Fit a score-difference model from Group continuations after one alternative move. Track actual simulated actions as well as sampled positions. Test several thresholds on validation. Also train a model to infer the partner's style from public responses. Spark is an unseen partner during fitting.
- Use validation decks rooted at 20261205, with fresh blocks when iterating on a selected improvement. For the final scorecard, use the separate test seed domain with root 20261206 and 1,024 new decks. Freeze candidate hashes and inference settings before opening the final test.
- Choose the self-play candidate by validation mean official score. For the teammate candidate, prioritize worst-partner mean across Group, Lantern and Spark. Use fuse-outs as the first tiebreaker. Report each pairing independently with both seat orders and whole-deal paired intervals. A bot benchmark alone cannot establish human compatibility.
- Preserve unsuccessful results and redirect compute when a larger budget fails to improve validation. If model-generated counterfactuals help, test the full policy repeatedly acting in its own games. If imitation saturates, optimize game score directly.

## Compute and artifacts

Each experiment records a model or a training manifest. The scorecard includes the selected checkpoints and compact evaluation results.

## Interim decisions

On 128 matched validation decks rooted at 20261205, 196,608-action raw recurrent apprentices scored 0.00–0.34/25 with greedy inference. Sampled scratch RL scored 0.00–0.68. Equal-budget warm-start RL scored 0.57–2.20. Focus shifted to public per-move features and counterfactual terminal labels. On that suite Group scored 19.71, Adaptive 20.42, the strongest Group action student 19.85, and the 16,384-position ranker 22.27. The latter's zero margin was selected on validation.

A second root (20261207, 192 decks) gave the ranker 22.06, a larger Group-continuation fit 22.06 and a new fit using the incumbent's own continuations 22.16. Further Group-only rollouts were deprioritized. On root 20261208, the new ranker's distilled GPU student scored 22.48 to its teacher's 22.51 and Group's 19.96 (256 deals). Mixed-team scores remained the bottleneck: on root 20261207 the pure iterated ranker with Lantern scored 13.15, and the first adaptive mixture scored 16.14 against Lantern but gave up strength with Group. Direct literal-partner value training is in flight.

Runs `rl83` and `rl84` are warm-started GPU policy improvements; `qdata` and `qnet-*` are nonlinear terminal-score advantage regression; `spec4` and `spec32` train against Lantern. Check checkpoint hashes and logs, since the same short validation alias can correspond to different checkpoints across scorecards. All test-domain scoring remains reserved until the final freeze.

The final comparison will retain a standalone neural checkpoint, a self-play finalist, and a teammate chosen on the weakest validation pairing. The named Literal heuristic will be an additional partner on the locked test only. Include raw recurrent controls in a separate self-play table using the same held-out decks and sampled inference before and after RL. Record perfect games and fuse-outs as well as mean scores. A slot-signaling code is a separate shared convention tied to empty clues and is explicitly identified as such.

A 32,768-deal nonlinear regression dataset provided 262,122 counterfactual labels over 8,841,952 simulator actions. The best of three GPU fits scored 22.55 on the 256-deal validation root 20261208, versus 22.51 for the iterated linear ranker. Two independent GPU policy improvements from the distilled student scored 22.38 and 22.35 on root 20261209 versus 22.35 for their frozen parent. Those small differences do not justify multiplying the same training budget. The outstanding scale-up targets are the stronger literal-partner specialist, alternate discard and play candidates, and score-based optimization of the shared code.

### Finalist qualification

Use common validation root 83197, 512 deals, for final ranking. Separate jobs may reuse the same tape for different families. Keep greedy distilled students distinct from networks that rank deviations from a rule policy. If an expensive lookahead or additional tuning round fails to move the score on its own validation block, retain the faster incumbent for qualification. The final test is still sealed. For comparable one-player improvements against fixed partners, compare the candidate and Adaptive with the same partner in both seat orders.

On root 20261209 (192 validation deals), the 32,768-position mixed specialist at margin 0.30 scored 20.34 with Group, 17.44 with Lantern, and 17.53 with Spark. Adaptive scored 20.51, 16.24 and 16.20. That gain over the 4,096-position fit justified a fresh 131,072-position fit and a separate 32,768-position on-policy refit. The standalone ranker experiments and a neural-only player remained near 22.25 on the common 512-deal qualification sample. The 8,192-deal protocol-value fit raised the fixed code's self-play score by 0.37 on root 20261210, which justified larger and iterative fits. Higher-cost six-card, 32-world lookahead scored 22.50 to its fast parent’s 22.55 on 192 deals and was dropped.

Remote subdirectories `phase-code/`, `phase-style/`, `phase-flex/`, and `code2/` contain fixed source copies and all refer to the same `runs/`. `qualify-code.json` will contain the enlarged shared-code models on root 83197. `v-spec131.json` and `v-specrefit.json` screen thresholds for the unfamiliar-partner finalist. Wait for all qualified candidates before sealing the official test. A separate pragmatic own-hand experiment is looking at the 22-point plateau using strong synthetic trajectories.

The flexible candidate that allowed more risky plays and discards scored 21.41 on 256 validation deals versus 22.36 for its parent and was dropped. The last-draw-only search earned 22.41 on the common qualification block and remains eligible. The pragmatic belief model uses disjoint training, prediction validation, prediction test and gameplay comparison ranges. Select the best of three CUDA seeds by validation log loss. Only qualify its discard intervention for the policy final if it beats both the literal-discard intervention and the unchanged ranker on the 256-deal auxiliary gameplay comparison.

For a subsequent descriptive audit, replay each frozen finalist and baseline in self-play. Split the difference from 25 into points blocked by a discarded last prerequisite, points still possible on the terminal board, and board points forfeited to a fuse. These quantities can guide the next experiment without changing the frozen policies.

The 32,768-deal shared-code fit scored 22.541, ahead of the 8,192-deal fit at 22.389. The paired difference was +0.152 [0.047, 0.266] on the common validation block. Run one last, directly comparable 131,072-deal fit from the same code with seed 956, four sampled turns per deal, up to eight alternatives, ridge 16 and margin 0.15. Select on the same registered 512-deal validation block, then close selection. The style ablation on separate validation root 702553 crosses old/refit value weights with old/refit style recognition, fixing margin at 0.15. It is descriptive and adds no candidates.

## Completion

The fourfold shared-code re-fit used 60,671,362 simulator actions and scored 22.533 on qualification, compared with 22.541 for the smaller 32,768-deal fit. The trained partner selected by its weakest pairing was the 32,768-position on-policy refit at margin 0.15. The standalone neural candidate was the seed-83 refined student. Checkpoint selection preceded the official tournament. Copies of its artifacts replayed 195 validation games exactly before the test opened.

On the sealed 1,024-deal set the three finalists scored 22.74, 22.02 and 22.48 in self-play, respectively. Group scored 19.84, Adaptive 20.48, and Lantern 15.67. The mixed partner beat Adaptive by 0.63 points even with Literal, which had been excluded from selection. [Full results and playable models](../docs/training-20261205/README.md) · [Hanabi research review](../docs/training-20261205/literature.md) · [Future partner-series experiment](partner-series.md)
