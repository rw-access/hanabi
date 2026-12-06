# Two learned conventions on the same deals

A recurrent policy initialized from demonstrations scored 23.80/25 on 256 strict two-player decks. Another trained from scratch scored 23.32. **Playing together, they scored 8.86** and exhausted all three lives in 52.3% of their games. Both seat orders used the same deck. The mixed-partner router cooperated more successfully with each recurrent policy.

| Pairing | Mean score / 25 |
| --- | ---: |
| Demonstration-initialized with itself | 23.80 |
| From scratch with itself | 23.32 |
| Router with itself | 22.01 |
| Demonstration-initialized with from-scratch | 8.86 |
| Demonstration-initialized with router | 17.44 |
| From-scratch with router | 16.40 |
| Demonstration-initialized with Lantern | 13.50 |
| From-scratch with Lantern | 13.84 |
| Router with Lantern | 17.64 |
| Lantern with itself | 15.48 |

The policies saw only their own observations and started each game with fresh memory. Self-play used 256 games per policy. Mixed teams played 512 games per pairing. These mid-training checkpoints measure the conventions at this point in training. The shared decks are the first 256 of validation root 8612052. [Per-deal game outcomes and policy digests](crossplay.json.gz)

Reproduce with NumPy on the Python simulator, starting at the repository root.

```sh
archive=docs/training-20261205-evening
python -m hanabi.overnight_eval --candidate accelerated:warm="$archive/validation/models/initialized.npz" \
  --candidate accelerated:scratch="$archive/validation/models/scratch.npz" \
  --candidate student:router="$archive/mixed/router.npz" --baselines lantern \
  --partners self warm scratch router lantern --deals 256 --workers 2 \
  --seed 8612052 --split validation --no-empty-clues --output crossplay.json
```

## Lantern with the later self-play and mixed-partner models

On the full 512 validation decks, Lantern scored 15.71 with a second Lantern, 13.57 with the 23.91-point self-play model, and 17.98 with the curriculum student. Both mixed teams played both seat orders. The self-play model and Lantern exhausted all three lives in 166 of their 1,024 games. The other two pairings had zero fuse-outs. Relative to two Lanterns, the paired whole-deal lifts were −2.14 [−2.59, −1.71] for the self-play player and +2.26 [+2.01, +2.52] for the curriculum student. [Self-play model and Lantern by deal](lantern-pairing.json.gz) · [Curriculum student by deal](../mixed/curriculum-common-strict.json.gz)

## An explicit clue convention

A separate player learned which slots its shared clue code should protect, when to hold a card, and which alternative signals improve the final score. At up to two undealt cards it searches possible hands and future draws consistent with its observation. It reached 23.14/25 on the common 512 strict games, with 149 perfect games and zero fuse-outs. The original code scored 21.59. An additional search over 71,552 training games selected the previous controller again. [Conventional checkpoint](models/convention.json) · [Common validation](convention-qualification.json.gz)
