"""Evaluate the frozen variant policy on Hanab Live Pink (6 Suits)."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from focus_experiment import play_literal, summarize
from focus_policy import FocusTeacher, play_focus
from hanabi.evaluate import deal_seeds, paired_lift
from hanabi.game import RANKS
from pilot import Policy, to_mask, teacher
from variant_game import make_rules


TEST_SEED = 8616503
HANAB_LIVE_VARIANT = 106
SUITS = ("red", "yellow", "green", "blue", "purple", "pink")

ordinary_sixth = make_rules("pink-six-suits", "pink")
pink_cards = to_mask(range((len(SUITS) - 1) * len(RANKS), len(SUITS) * len(RANKS)))
PINK = replace(
    ordinary_sixth,
    suits=SUITS,
    clue_colors=SUITS,
    clue_masks=tuple(
        mask | pink_cards if i < len(RANKS) else mask for i, mask in enumerate(ordinary_sixth.clue_masks)
    ),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("focus", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--deals", type=int, default=128)
    args = parser.parse_args()
    focus = Policy.load(args.focus)
    old = Policy.load(args.original)
    decks = [deal_seeds("test", TEST_SEED, i)[0] for i in range(args.deals)]
    teams = {}
    for label, policy, play in (
        ("literal_teacher", teacher, play_literal),
        ("original_shared", old, play_literal),
        ("focus_teacher", FocusTeacher(8), play_focus),
        ("focus_student", focus, play_focus),
    ):
        teams[label] = summarize(PINK, [play(PINK, deck, policy) for deck in decks])
        print(label, {k: v for k, v in teams[label].items() if k != "scores"}, flush=True)
    scores = teams["focus_student"]["scores"]
    comparisons = {}
    for label in ("literal_teacher", "original_shared", "focus_teacher"):
        differences = [a - b for a, b in zip(scores, teams[label]["scores"], strict=True)]
        comparisons[f"focus_student_minus_{label}"] = paired_lift(differences, TEST_SEED)
    result = {
        "variant": {
            "name": "Pink (6 Suits)", "hanab_live_id": HANAB_LIVE_VARIANT, "recipe": "r-y-g-b-p-pi",
            "suits": list(PINK.suits), "copies": list(PINK.copies), "color_clues": list(PINK.clue_colors),
            "clue_masks": list(PINK.clue_masks), "max_score": PINK.max_score,
        },
        "players": 2,
        "test_seed": TEST_SEED,
        "deals": args.deals,
        "focus_sha256": sha256(args.focus.read_bytes()).hexdigest(),
        "original_sha256": sha256(args.original.read_bytes()).hexdigest(),
        "focus_checkpoint_bytes": args.focus.stat().st_size,
        "focus_parameters": focus.parameters,
        "focus_teacher_save_weight": 8,
        "teams": teams,
        "paired": comparisons,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
