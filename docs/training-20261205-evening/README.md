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

## Playing with published agents

The same fast recurrent model averaged **21.91 with an Off-Belief Learning (OBL) agent**, **5.33 with a Simplified Action Decoder (SAD) agent**, and **6.10 with the SAD agent trained using Other-Play**. All three public checkpoints scored above 24 with themselves. The following experiments use a separate set of 256 physical decks. Each mixed team played both seats on each deck. Two engines replayed all 6,912 distinct games in this local-versus-published panel. The authors’ original inference code reproduced every move in all 5,888 distinct games involving a published agent. [Checkpoints, encoder, action tapes and reproduction](external-learned/README.md)

| Published checkpoint | With itself | With our recurrent model | With curriculum | With Lantern |
|---|---:|---:|---:|---:|
| OBL | 24.125 | 21.914 | 16.893 | 15.750 |
| SAD-aux M1 | 24.277 | 5.326 | 10.021 | 10.459 |
| SAD-aux with Other-Play M1 | 24.313 | 6.096 | 12.121 | 12.559 |

The fast recurrent team fused out 10 times in 512 games with OBL, 344 times with SAD and 340 times with SAD trained using Other-Play. The curriculum player improved on the recurrent model with both SAD partners, although Lantern did slightly better with both. These results measure individual checkpoints. Human compatibility and generalization to other seeds of these algorithms remain open. A second CPU software stack changed four final scores in 384 repeated curriculum games. Each observed first move difference came from the curriculum policy. The largest change in a paired team mean was 0.055. [Numerical repeat](external-learned/runtime-check.json)

On these decks **our search player and the released OBL player both averaged 24.125 in self-play**. Search had 133 perfect games and zero fuse-outs. OBL had 145 perfect games and one fuse-out. Their matched mean difference was 0.000 with a paired 95% interval of −0.227 to +0.277. The search player was 0.152 points behind SAD-aux M1 (−0.331 to +0.023) and 0.188 behind the Other-Play checkpoint (−0.352 to −0.020). Playing together, search and OBL scored 21.758, close to the 21.914 for the fast recurrent model and OBL. These are direct comparisons of these individual releases on identical deals. [Matched contrasts](external-learned/paired.json) · [Search and OBL per-game results](external-learned/obl-search-256.json.gz)

The public checkpoints also had trouble reading each other. OBL scored **7.59 with SAD** and **12.51 with SAD trained using Other-Play**. The two SAD agents scored **18.78 together**. The complete published actors reproduced all 92,519 actions when replayed on their original physical decks. [External cross-play matrix and replay evidence](external-pairs/README.md)

On another 512 decks, the original public HLE example SimpleAgent scored zero in all 3,584 games involving it. Its first rule plays the earliest marked card after any direct hint. In one game a green clue touched a 3, a 1 and a 4, and it tried to play the 3 onto an empty stack. Every tested pairing lost all three lives, so this agent could not distinguish the strength of the local partners. [SimpleAgent results, upstream source and independent replay](external/README.md)

## Model sizes and training

- **Fast recurrent model, 1.03 MB compressed.** Its checkpoint contains 274,694 float32 parameters, including a 129-parameter value head used in training. An acting seat's 658 observation features describe the visible partner, clues, discards, stacks and public history. Derived slot and clue features bring the input to 1,033 values. A 128-unit projection feeds a 128-unit gated recurrent unit (GRU). Each seat keeps its own memory across turns. A shared 48-unit scoring head combines the context with features of each possible move. Greedy play takes the highest-scoring legal move among five discards, five plays, five color clues and five rank clues. [Checkpoint](models/recurrent.npz) · [Network definition](../../scripts/accelerated_hanabi/network.py)
- **Search player, 1.28 MB compressed.** The bundle contains 341,699 learned parameters across the recurrent checkpoint and two networks that estimate the acting player’s hidden hand. The first estimates card probabilities from public clues and counts. The second refines those probabilities using the recurrent state and move scores. It samples hands consistent with the acting seat’s information, checks for preventable loss of the last useful copy early in the game, and compares plausible moves by simulating continuations. A four-turn screen finds candidates for protection. A second pass measures near-term losses across 36 sampled worlds, and full continuations use 12. The median self-play game took 5.52 seconds in an eight-deal single-process timing sample. [Checkpoint, loading example and measurements](clues/README.md)
- **Curriculum player, 72.4 kB compressed.** A controller proposes moves informed by Group and literal-style play. A 64-unit correction network with 6,954 learned weights and biases uses 105 public move and context features to estimate whether an alternative would improve the final team score. It trained on 57,567 paired action values from 7,200 deals. [Checkpoint and loading example](mixed/README.md)

The PPO experiments logged **409,272,320 training actions across 18 runs and run segments**, including matched controls. This total counts completed logging intervals and excludes imitation, search simulations and evaluation games. The demonstration-initialized lane started by imitating the earlier neural player. The from-scratch lane used random initial weights. Extra hidden-card prediction, score-ceiling reward shaping, difficult-deal replay and weight averaging all trailed the best qualifying recurrent checkpoint. [Training ledger](training.json) · [Qualification scores](qualification.json) · [Training and replay instructions](../../scripts/accelerated_hanabi/README.md)

## Next training experiment

Two errors have measurable targets. To improve self-play, train alternatives at decisions that could lose a five and measure the final paired score gain and remaining blocked points on new decks. To improve unfamiliar-team play, use the same recurrent architecture with a training mix of convention families. Hold an entire family out of both training and checkpoint selection. Track how often the learner misplays a just-clued card with that partner, alongside score and fuse-outs in both seat orders. Comparing this run with ordinary self-play at the same action budget would show what the change costs in self-play and what transfers to an unseen convention.

## Evaluation and reproduction

The freeze at commit `157ccd1` records every participant, checkpoint hash, native policy and simulator source hash, panel, and deck root before the held-out scores were opened. The common validation root was 8612052. The test root was 8612053. Paired intervals use 2,000 bootstrap samples of whole deals, keeping both seats together. The three panels contain 65,536 game records, including intentional repeats across panels. The verifier checks that repeated seat assignments produce identical outcomes. [Freeze manifest](freeze.json) · [Independent verifier](verify.py)

A clean export of the freeze commit replayed all 65,536 game records. Every outcome, summary and metadata value matched. The self-play and compatibility files reproduced byte for byte. The mixed-team file serialized the participants in a different key order. Restoring their original order reproduced the uncompressed file exactly. [Clean-run fingerprints](verification/clean-reproduction.json)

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
