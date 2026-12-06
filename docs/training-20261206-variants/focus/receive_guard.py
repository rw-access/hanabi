"""Evaluate a final-fuse receiving rule without refitting either checkpoint."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from focus_crossplay import aggregate, play_partner
from focus_policy import focus_features
from hanabi.evaluate import deal_seeds, paired_lift
from pilot import Policy, counts_and_status, own_weights, weighted
from variant_game import CLASSIC, RAINBOW


TEST_ROOT = 8614977


def last_fuse_decoder(view):
    decoded = focus_features(view)
    slot = decoded[2]
    if slot is None or view.table.fuses != 1:
        return decoded
    counts, playable, _, _ = counts_and_status(view.table)
    weights = own_weights(view.table, counts)[slot]
    if weighted(playable, weights) == sum(weights):
        return decoded
    # Set aside the interpretation of this clue. Its literal effect and all
    # earlier public marks remain in the table, as do the rules for outgoing clues.
    return focus_features(replace(view, incoming=None))


def evaluate(rules, decks, focus, original):
    teams = {}
    for name, policy, use_focus, decoder, pure in (
        ("original_with_literal", original, False, focus_features, False),
        ("focus_with_literal", focus, True, focus_features, False),
        ("guarded_with_literal", focus, True, last_fuse_decoder, False),
        ("focus_self_play", focus, True, focus_features, True),
        ("guarded_self_play", focus, True, last_fuse_decoder, True),
    ):
        seats = (0,) if pure else (0, 1)
        peers = {"peer": focus, "peer_decoder": decoder} if pure else {}
        outcomes = [
            [play_partner(rules, deck, seat, policy, use_focus=use_focus, decoder=decoder, **peers)
             for seat in seats] for deck in decks
        ]
        teams[name] = aggregate(outcomes)
        print(rules.name, name, {k: v for k, v in teams[name].items() if k != "per_deal"}, flush=True)
    pairs = {}
    for a, b in (
        ("guarded_with_literal", "focus_with_literal"),
        ("guarded_with_literal", "original_with_literal"),
        ("guarded_self_play", "focus_self_play"),
    ):
        differences = []
        for x, y in zip(teams[a]["per_deal"], teams[b]["per_deal"], strict=True):
            differences.append(sum(r["score"] for r in x) / len(x) - sum(r["score"] for r in y) / len(y))
        pairs[f"{a}_minus_{b}"] = paired_lift(differences, TEST_ROOT)
    return {"teams": teams, "pairs": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("focus", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--deals", type=int, default=128)
    args = parser.parse_args()
    focus = Policy.load(args.focus)
    original = Policy.load(args.original)
    decks = [deal_seeds("test", TEST_ROOT, i)[0] for i in range(args.deals)]
    result = {
        "test_seed": TEST_ROOT, "physical_deals_per_variant": args.deals,
        "focus_sha256": sha256(args.focus.read_bytes()).hexdigest(),
        "original_sha256": sha256(args.original.read_bytes()).hexdigest(),
        "variants": {},
    }
    for rules in (CLASSIC, RAINBOW):
        result["variants"][rules.name] = evaluate(rules, decks, focus, original)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
