"""Compare one shared Pink training subset under joint and specialist fits."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from focus_experiment import TRAIN_SEEDS, collect_focus, summarize
from focus_policy import FocusTeacher, play_focus
from hanabi.evaluate import deal_seeds, paired_lift
from pilot import Policy, combine, fit
from pink_panel import PINK
from variant_game import CLASSIC, RAINBOW


TEST_SEED = 8616629
PINK_TRAIN_SEED = 13_650_000_000_000_000_000
TRAIN_DEALS = 320
PRIOR_ROWS = 4096
NEW_ROWS = (2731, 2730, 2731)
FIT_SEED = 3283
EPOCHS = 28


def training_data():
    teacher = FocusTeacher(8)
    prior = tuple(collect_focus(rules, seed, TRAIN_DEALS, teacher)
                  for rules, seed in zip((CLASSIC, RAINBOW), TRAIN_SEEDS, strict=True))
    previous = combine(prior, PRIOR_ROWS, np.random.default_rng(3284))
    pink = collect_focus(PINK, PINK_TRAIN_SEED, TRAIN_DEALS, teacher)
    pink = combine((pink,), NEW_ROWS[2], np.random.default_rng(3384))
    joint = tuple(np.concatenate((
        old[:NEW_ROWS[0]], old[PRIOR_ROWS:PRIOR_ROWS + NEW_ROWS[1]], fresh,
    )) for old, fresh in zip(previous, pink, strict=True))
    repeat = np.arange(sum(NEW_ROWS)) % NEW_ROWS[2]
    specialist = tuple(fresh[repeat] for fresh in pink)
    pink_hash = sha256()
    for fresh in pink:
        pink_hash.update(fresh.tobytes())
    return {"joint": joint, "pink_only": specialist}, pink_hash.hexdigest()


def compare(teams):
    results = {}
    for a, b in (("joint", "classic_rainbow"), ("pink_only", "classic_rainbow"), ("joint", "pink_only")):
        differences = [x - y for x, y in zip(teams[a]["scores"], teams[b]["scores"], strict=True)]
        results[f"{a}_minus_{b}"] = paired_lift(differences, TEST_SEED)
    return results


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--deals", type=int, default=128)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    original = Policy.load(args.model)
    policies = {"classic_rainbow": original}
    data, pink_hash = training_data()
    result = {
        "recipe": {
            "epochs": EPOCHS,
            "fit_seed": FIT_SEED,
            "teacher_save_weight": 8,
            "teacher_deals_each_variant": TRAIN_DEALS,
            "classic_rainbow_training_seed_starts": list(TRAIN_SEEDS),
            "pink_training_seed_start": PINK_TRAIN_SEED,
            "classic_rainbow_sample_seed": 3284,
            "pink_sample_seed": 3384,
            "training_rows_both_fits": sum(NEW_ROWS),
            "joint_rows_by_variant": dict(zip(("classic", "rainbow", "pink"), NEW_ROWS, strict=True)),
            "pink_only_same_unique_examples": NEW_ROWS[2],
            "pink_unique_rows_sha256": pink_hash,
        },
        "classic_rainbow_sha256": sha256(args.model.read_bytes()).hexdigest(),
        "test_seed": TEST_SEED,
        "test_deals": args.deals,
        "checkpoints": {},
    }
    for name, rows in data.items():
        path = args.output / f"{name}.npz"
        fit(rows, seed=FIT_SEED, epochs=EPOCHS).save(path)
        policy = Policy.load(path)
        if any(a.shape != b.shape for a, b in zip(original.layers, policy.layers, strict=True)):
            raise ValueError("Each scorer must use the frozen model's parameter shapes")
        result["checkpoints"][name] = {
            "parameters": policy.parameters,
            "float32_bytes": sum(layer.nbytes for layer in policy.layers),
            "checkpoint_bytes": path.stat().st_size,
            "sha256": sha256(path.read_bytes()).hexdigest(),
        }
        policies[name] = policy
    save(args.output / "freeze.json", result)
    decks = [deal_seeds("test", TEST_SEED, i)[0] for i in range(args.deals)]
    result["test"] = {}
    for rules in (CLASSIC, RAINBOW, PINK):
        teams = {}
        for name, policy in policies.items():
            teams[name] = summarize(rules, [play_focus(rules, deck, policy) for deck in decks])
            print(rules.name, name, {k: v for k, v in teams[name].items() if k != "scores"}, flush=True)
        result["test"][rules.name] = {
            "max_score": rules.max_score, "teams": teams, "paired": compare(teams),
        }
    save(args.output / "scorecard.json", result)


if __name__ == "__main__":
    main()
