# Two-player Hanabi under strict clue rules

**The search player averaged 23.966/25 and finished 441 of 1,024 unseen deals with a perfect score.** It gained 1.597 points over the previous neural player on the same deals. **Of the evening finalists, Lantern scored highest with the curriculum player at 18.107**, up 2.453 points over two Lanterns (paired 95% interval 2.290 to 2.619). All scores below use five colors, clues that touch at least one card, and a zero score on the third misplay. [Held-out scorecard](scorecard.json)

## Two copies of the same player

| Player | Mean / 25 | Perfect games | Fuse-outs |
|---|---:|---:|---:|
| Search with last-copy protection | 23.966 | 441 | 0 |
| Recurrent model initialized from demonstrations | 23.853 | 429 | 0 |
| Recurrent model trained from scratch | 23.485 | 294 | 0 |
| Previous neural player | 22.369 | 168 | 0 |
| Group | 19.676 | 20 | 0 |

The search player gained **0.113** points over the independently selected fast recurrent finalist (paired 95% interval 0.026 to 0.199). Across the 1,024 deals it won that comparison 313 times, tied 437 times and lost 274 times. Its gain over the previous neural player had a paired interval of 1.471 to 1.724. [Per-deal outcomes](selfplay.json.gz)

On the 512 common validation deals, search scored 24.096 and its own underlying recurrent model scored 23.910. Search gained 95 total points, of which 79 came from keeping more stack ranks reachable and 16 from completing more reachable ranks. A later recurrent snapshot scored 23.957 on validation and qualified as the fast finalist. Search kept the earlier weights with which it had qualified. [Validation results](qualification.json) · [Search experiments and timing](clues/README.md)

On the held-out decks, 695 of the search team’s 1,059 missing points (65.6%) were blocked by the loss of the last copy of a still-needed rank. Losing a five accounted for 350 points. The other 364 points were below the remaining stack ceilings when play ended. Some of those ranks would still have required more turns than remained. [Terminal board counts](terminal-losses.json) · [Replay calculation](diagnose_endings.py)

A supplemental comparison isolated the effect of search by extracting its exact recurrent checkpoint. That checkpoint scored 23.745 alone and 23.966 with search enabled, a paired improvement of 0.221 [0.171, 0.278]. It played 370 perfect games on its own and 441 with search. The models were already frozen when this comparison was added. [Per-deal control](search-actor.json.gz) · [Paired contrasts](search-control.json) · [Verification](verify_search_control.py)

The two-player IPPO result in *Entropy is all you need for Inter-Seed Cross-Play in Hanabi* was 24.48 in self-play and 24.45 between independently trained seeds. The numerical gap from 24.48 narrowed from 2.11 points for our previous neural player to 0.63 for the fast recurrent model and 0.51 for search. The paper averages four training seeds. Our scores cover selected checkpoints on one held-out deck set, with different training budgets and extra inference-time simulations for search. [Paper, Table 1](https://arxiv.org/html/2511.22581v1#S4.T1)

## Which teammates cooperate?

Each off-diagonal cell averages both seat assignments on every held-out deal, for 2,048 games per pairing. Diagonal cells cover 1,024 games. The two recurrent finalists each averaged over 23 with themselves, but together they averaged **9.371** and exhausted their fuses **1,040 times in 2,048 games**. They had different initialization and training histories. Neither player's self-play score predicted how well the two would communicate. [Compatibility panel](compatibility.json.gz)

| Mean / 25 | Recurrent | From scratch | Curriculum | Lantern |
|---|---:|---:|---:|---:|
| Recurrent | 23.853 | 9.371 | 15.568 | 13.726 |
| From scratch | 9.371 | 23.485 | 15.445 | 13.447 |
| Curriculum | 15.568 | 15.445 | 22.101 | 18.107 |
| Lantern | 13.726 | 13.447 | 18.107 | 15.654 |

In a supplemental pairing requested after the primary freeze, Lantern scored **14.308 with search**, 1.346 points below two Lanterns (paired 95% interval −1.624 to −1.062). Search raised its own underlying actor’s score with Lantern by 0.722 points and reduced fuse-outs from 341 to 252. [Supplemental pairing manifest](search-lantern-freeze.json) · [Scores by deal and seat](search-lantern.json.gz)

The fast recurrent model made all 332 third misplays in its Lantern pairing. Of 12,451 plays in a slot Lantern had just touched with a clue, the recurrent model misplayed 2,479 (19.9%). With its own twin, it misplayed 137 of 19,364 such plays (0.7%). This identifies a specific communication problem when the recurrent model receives Lantern’s clues. [Action counts from 8,192 replays](crossplay-actions.json) · [Replay calculation](diagnose_crossplay.py)

Lantern and the curriculum player completed all 2,048 games without fusing out. Lantern and the fast recurrent player fused out 332 times. The curriculum exposed the player to Lantern, Spark and Group during training and selected it by the lowest score across those three partners. Lantern was its weakest of the three at 18.107. With Literal, a partner held out throughout fitting and selection, it scored 15.153. The improvement over the previous mixed player transferred to all four pairings. [Mixed teams by deal and seat](mixed-teams.json.gz) · [Curriculum and controls](mixed/README.md)

| Partner | Previous mixed player | Curriculum | Paired gain [95% interval] |
|---|---:|---:|---:|
| Group | 21.103 | 21.281 | +0.178 [0.111, 0.249] |
| Lantern | 17.586 | 18.107 | +0.521 [0.395, 0.646] |
| Spark | 17.673 | 18.178 | +0.504 [0.385, 0.626] |
| Literal | 14.634 | 15.153 | +0.520 [0.380, 0.667] |

## Model sizes and training

- **Fast recurrent model, 1.03 MB compressed.** Its checkpoint contains 274,694 float32 parameters, including a 129-parameter value head used in training. An acting seat's 658 observation features describe the visible partner, clues, discards, stacks and public history. Derived slot and clue features bring the input to 1,033 values. A 128-unit projection feeds a 128-unit gated recurrent unit (GRU). Each seat keeps its own memory across turns. A shared 48-unit scoring head combines the context with features of each possible move. Greedy play takes the highest-scoring legal move among five discards, five plays, five color clues and five rank clues. [Checkpoint](models/recurrent.npz) · [Network definition](../../scripts/accelerated_hanabi/network.py)
- **Search player, 1.28 MB compressed.** The bundle contains the recurrent actor, a learned hidden-hand predictor and a correction model. It samples hands consistent with the acting seat’s information, checks for preventable loss of the last useful copy early in the game, and compares plausible moves by simulating continuations. A four-turn screen finds candidates for protection. A second pass measures near-term losses across 36 sampled worlds, and full continuations use 12. The median self-play game took 5.52 seconds in an eight-deal single-process timing sample. [Checkpoint, loading example and measurements](clues/README.md)
- **Curriculum player, 72.4 kB compressed.** A controller proposes moves informed by Group and literal-style play. A 64-unit correction network uses 105 public move and context features to estimate whether an alternative would improve the final team score. It trained on 57,567 paired action values from 7,200 deals. [Checkpoint and loading example](mixed/README.md)

The PPO experiments logged **409,272,320 training actions across 18 runs and run segments**, including matched controls. This total counts completed logging intervals and excludes imitation, search simulations and evaluation games. The demonstration-initialized lane started by imitating the earlier neural player. The from-scratch lane used random initial weights. Extra hidden-card prediction, score-ceiling reward shaping, difficult-deal replay and weight averaging all trailed the best qualifying recurrent checkpoint. [Training ledger](training.json) · [Qualification scores](qualification.json) · [Training and replay instructions](../../scripts/accelerated_hanabi/README.md)

## Evaluation and reproduction

The freeze at commit `157ccd1` records every participant, checkpoint hash, native policy and simulator source hash, panel, and deck root before the held-out scores were opened. The common validation root was 8612052. The test root was 8612053. Paired intervals use 2,000 bootstrap samples of whole deals, keeping both seats together. The three panels contain 65,536 game records, including intentional repeats across panels. The verifier checks that repeated seat assignments produce identical outcomes. [Freeze manifest](freeze.json) · [Independent verifier](verify.py)

Check the three official panels from the repository root with Python 3.

```sh
archive=docs/training-20261205-evening
fingerprint=08cca530b193b29f8a05f96f0451e66f8b6f564d0a368c4eb72449650b218aca
python3 "$archive/verify.py" --source-dir hanabi --freeze-sha256 "$fingerprint"
```

To play the same deals from scratch, run the following in a fresh checkout of the freeze commit with NumPy installed. Use `mixed` or `compatibility` for the other panels. Each command writes a new result file and can resume verified batches after an interruption.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 scripts/evaluate_frozen.py \
  "$archive/freeze.json" selfplay --freeze-sha256 "$fingerprint" \
  --resume-dir reports/strict-selfplay --workers 4
```

An independent native replay reproduced all 1,024 official search scores and endings. JaxMARL replayed the same decks and matched the legal action sets, post-move scores and termination flags on all 69,279 turns. [Search replay receipt](verification/prefix-search-test.json) · [Full action tape](verification/prefix-search-test.trace.npz)

Accelerated and native evaluation agreed on every one of the fast recurrent finalist’s 69,212 decisions and all 1,024 final scores. In the from-scratch run they agreed on legality, scoring and termination when replaying identical actions, and chose the same move on 69,727 of 69,728 recorded turns. On deal 20, the two leading clues were separated by 0.0000019 in native model output. The native team scored 25 and the accelerated team scored 22, changing the mean by 0.003. The tables use the frozen native evaluator. [Independent replay results](verification/accelerated-test.json) · [Single discrepant decision](verification/scratch-disagreement.json)
