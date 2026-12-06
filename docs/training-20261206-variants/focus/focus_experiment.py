"""Train a shared focus student and compare it with frozen literal policies."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from focus_policy import FocusTeacher, play_focus
from hanabi.evaluate import deal_seeds, paired_lift
from pilot import Policy, collect, combine, fit, play_game, teacher
from variant_game import CLASSIC, RAINBOW, RULES


VALIDATION_ROOT = 8614935
TEST_ROOT = 8614939
TRAIN_SEEDS = (13_630_000_000_000_000_000, 13_640_000_000_000_000_000)


def summarize(rules, games):
    scores = [int(game[0]) for game in games]
    return {
        "mean": sum(scores) / len(scores),
        "perfect": scores.count(rules.max_score),
        "fuse_outs": sum(game[1] == "fuse" for game in games),
        "signaled_plays": sum(game[2] for game in games if len(game) == 3),
        "scores": scores,
    }


def check_panel(variants, split, count, policies, panel=None):
    seed = VALIDATION_ROOT if split == "validation" else TEST_ROOT
    decks = [deal_seeds(split, seed, i)[0] for i in range(count)]
    if panel is None:
        panel = {}
    for rules in variants:
        variant = panel.setdefault(rules.name, {})
        for name, (policy, play) in policies.items():
            if name in variant:
                continue
            variant[name] = summarize(rules, [play(rules, deck, policy) for deck in decks])
            print(
                split, rules.name, name,
                {key: value for key, value in variant[name].items() if key != "scores"},
                flush=True,
            )
    return panel


def comparison(panel, first, second, seed):
    a, b = panel[first]["scores"], panel[second]["scores"]
    return paired_lift([x - y for x, y in zip(a, b, strict=True)], seed)


def collect_focus(rules, seed, deals, teacher_policy):
    examples = []
    for i in range(deals):
        play_focus(rules, seed + i, teacher_policy, examples)
    return tuple(np.stack(column) for column in zip(*examples))


def play_literal(rules, seed, policy):
    return play_game(rules, seed, (policy, policy))


def validation_mean(panel, label):
    return sum(panel[rules.name][label]["mean"] / rules.max_score for rules in (CLASSIC, RAINBOW)) / 2


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--validation-deals", type=int, default=96)
    parser.add_argument("--test-deals", type=int, default=128)
    parser.add_argument("--train-deals", type=int, default=320)
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--qualification-only", action="store_true")
    args = parser.parse_args()
    if args.rows < 2 or args.rows % 2:
        raise ValueError("Decision budget must be even")
    args.output.mkdir(parents=True, exist_ok=False)
    old = Policy.load(args.previous)
    baselines = {"literal": (teacher, play_literal), "old_shared": (old, play_literal)}
    teachers = {
        "focus_8": (FocusTeacher(8), play_focus),
        "focus_13": (FocusTeacher(13), play_focus),
    }
    validation = check_panel((CLASSIC, RAINBOW), "validation", args.validation_deals,
                             {**baselines, **teachers})
    selected = max(teachers, key=lambda name: validation_mean(validation, name))
    chosen = teachers[selected][0]
    settings = {
        "selection": {"criterion": "mean score fraction in Classic and Rainbow", "teacher": selected},
        "validation": {"seed": VALIDATION_ROOT, "deals": args.validation_deals, "variants": validation},
    }
    save_json(args.output / "qualification.json", settings)
    if args.qualification_only:
        return

    tapes = tuple(collect_focus(rules, seed, args.train_deals, chosen)
                  for rules, seed in zip((CLASSIC, RAINBOW), TRAIN_SEEDS, strict=True))
    data = combine(tapes, args.rows // 2, np.random.default_rng(3284))
    path = args.output / "focus-shared.npz"
    fit(data, seed=3283, epochs=args.epochs).save(path)
    student = Policy.load(path)
    if student.parameters != old.parameters:
        raise RuntimeError("The focus student does not match the previous model's size")
    check_panel((CLASSIC, RAINBOW), "validation", args.validation_deals, {
        "focus_student": (student, play_focus),
    }, panel=validation)
    settings["training"] = {
        "variants": [CLASSIC.name, RAINBOW.name],
        "seed_starts": list(TRAIN_SEEDS),
        "deals_per_variant": args.train_deals,
        "teacher_rows": [len(tape[0]) for tape in tapes],
        "decision_rows": args.rows,
        "sampling_seed": 3284,
        "initialization_seed": 3283,
        "epochs": args.epochs,
    }
    settings["freeze"] = {
        "focus_model": {
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "parameters": student.parameters,
            "float32_bytes": sum(layer.nbytes for layer in student.layers),
            "checkpoint_bytes": path.stat().st_size,
        },
        "old_model_sha256": sha256(args.previous.read_bytes()).hexdigest(),
        "test_seed": TEST_ROOT,
        "test_deals": args.test_deals,
    }
    save_json(args.output / "freeze.json", settings)

    test = check_panel(RULES.values(), "test", args.test_deals, {
        **baselines, "focus_teacher": (chosen, play_focus), "focus_student": (student, play_focus),
    })
    settings["test"] = {
        "seed": TEST_ROOT,
        "deals": args.test_deals,
        "variants": test,
        "paired": {name: {
            f"{first}_minus_{second}": comparison(scores, first, second, TEST_ROOT)
            for first, second in (
                ("focus_teacher", "literal"), ("focus_student", "old_shared"),
                ("focus_student", "focus_teacher"),
            )
        } for name, scores in test.items()},
    }
    save_json(args.output / "scorecard.json", settings)


if __name__ == "__main__":
    main()
