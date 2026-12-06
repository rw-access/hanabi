"""Test the fixed last-fuse receiving check with Literal on six-suit Pink."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from focus_crossplay import aggregate, play_partner
from focus_policy import focus_features
from hanabi.evaluate import deal_seeds, paired_lift
from pilot import Policy
from pink_panel import HANAB_LIVE_VARIANT, PINK
from receive_guard import last_fuse_decoder


TEST_SEED = 8616743


def compare(teams, a, b):
    scores = []
    for x, y in zip(teams[a]["per_deal"], teams[b]["per_deal"], strict=True):
        scores.append((sum(game["score"] for game in x) - sum(game["score"] for game in y)) / 2)
    return paired_lift(scores, TEST_SEED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("focus", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--deals", type=int, default=128)
    args = parser.parse_args()
    focus = Policy.load(args.focus)
    original = Policy.load(args.original)
    decks = [deal_seeds("test", TEST_SEED, i)[0] for i in range(args.deals)]
    teams = {}
    for name, policy, use_focus, decoder in (
        ("original_with_literal", original, False, focus_features),
        ("focus_with_literal", focus, True, focus_features),
        ("guarded_with_literal", focus, True, last_fuse_decoder),
    ):
        outcomes = [
            [play_partner(PINK, deck, seat, policy, use_focus=use_focus, decoder=decoder) for seat in (0, 1)]
            for deck in decks
        ]
        teams[name] = aggregate(outcomes)
        print(name, {k: v for k, v in teams[name].items() if k != "per_deal"}, flush=True)
    pairs = {
        f"guarded_with_literal_minus_{name}": compare(teams, "guarded_with_literal", name)
        for name in ("focus_with_literal", "original_with_literal")
    }
    result = {
        "variant": PINK.name, "hanab_live_id": HANAB_LIVE_VARIANT, "max_score": PINK.max_score,
        "test_seed": TEST_SEED, "physical_deals": len(decks), "seat_rotations": 2,
        "focus_checkpoint_sha256": sha256(args.focus.read_bytes()).hexdigest(),
        "original_checkpoint_sha256": sha256(args.original.read_bytes()).hexdigest(),
        "teams": teams, "paired": pairs,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
