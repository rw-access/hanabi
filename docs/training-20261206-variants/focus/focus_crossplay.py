"""Compare a frozen focus player with a partner using literal clues only."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from focus_policy import FocusGame, focus_features
from hanabi.arena import MAX_TURNS
from hanabi.evaluate import deal_seeds, paired_lift
from pilot import Policy, action_features, teacher
from variant_game import CLASSIC, RAINBOW


TEST_ROOT = 8614961


def play_partner(rules, seed, measured_seat, measured_policy, *, use_focus,
                 decoder=focus_features, peer=teacher, peer_decoder=None):
    table = FocusGame(rules, seed)
    observed = table.fuses
    misses = [0, 0]
    decoded_moves = 0
    decoded_misses = 0
    fuse_seat = None
    while not table.end:
        seat = table.current
        announced = None
        active_decoder = (decoder if use_focus else None) if seat == measured_seat else peer_decoder
        if active_decoder is not None:
            rows, allowed, announced, _ = active_decoder(table.focus_view(seat))
        else:
            rows, allowed = action_features(table.view(seat))
        policy = measured_policy if seat == measured_seat else peer
        action = policy(rows, allowed)
        table.apply(action)
        if announced is not None:
            if action != announced:
                raise RuntimeError("The frozen focus policy did not follow its play signal")
            decoded_moves += 1
        if table.fuses < observed:
            misses[seat] += 1
            decoded_misses += announced is not None
            observed = table.fuses
            if observed == 0:
                fuse_seat = seat
        if table.turn >= MAX_TURNS:
            raise RuntimeError("Game exceeded arena turn limit")
    return {
        "score": table.score,
        "perfect": table.end == "perfect",
        "fuse_out": table.end == "fuse",
        "misplays": {"measured": misses[measured_seat], "literal": misses[1 - measured_seat]},
        "third_misplay": None if fuse_seat is None else "measured" if fuse_seat == measured_seat else "literal",
        "decoded_moves": decoded_moves,
        "decoded_misplays": decoded_misses,
    }


def aggregate(deals):
    games = [game for deck in deals for game in deck]
    two_seats = len(deals[0]) == 2
    return {
        "games": len(games),
        "mean": sum(game["score"] for game in games) / len(games),
        "perfect": sum(game["perfect"] for game in games),
        "fuse_outs": sum(game["fuse_out"] for game in games),
        "misplays": {seat: sum(game["misplays"][seat] for game in games) for seat in ("measured", "literal")},
        "third_misplays": {
            seat: sum(game["third_misplay"] == seat for game in games) for seat in ("measured", "literal")
        },
        "decoded_moves": sum(game["decoded_moves"] for game in games),
        "decoded_misplays": sum(game["decoded_misplays"] for game in games),
        "seat_mean": [sum(deck[seat]["score"] for deck in deals) / len(deals) for seat in range(2)]
        if two_seats else None,
        "per_deal": deals,
    }


def evaluate(rules, decks, focus, original):
    teams = {}
    for label, policy, use_focus, seats in (
        ("literal_self_play", teacher, False, (0,)),
        ("original_with_literal", original, False, (0, 1)),
        ("focus_with_literal", focus, True, (0, 1)),
    ):
        teams[label] = aggregate([
            [play_partner(rules, deck, seat, policy, use_focus=use_focus) for seat in seats] for deck in decks
        ])
        print(rules.name, label, {k: v for k, v in teams[label].items() if k != "per_deal"}, flush=True)
    pairs = {}
    for reference in ("literal_self_play", "original_with_literal"):
        differences = []
        for a, b in zip(teams["focus_with_literal"]["per_deal"], teams[reference]["per_deal"], strict=True):
            differences.append(sum(e["score"] for e in a) / len(a) - sum(e["score"] for e in b) / len(b))
        pairs[f"focus_minus_{reference}"] = paired_lift(differences, TEST_ROOT)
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
