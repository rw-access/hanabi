"""Matched validation and held-out tests for a public adaptive decoder."""

import argparse
from hashlib import sha256
import json
from math import log
from pathlib import Path

from adaptive_receive import AdaptiveDecoder, strict_decoder
from focus_crossplay import aggregate, play_partner
from hanabi.evaluate import deal_seeds, paired_lift
from pilot import Policy
from receive_guard import last_fuse_decoder
from variant_game import CLASSIC, RAINBOW


VALIDATION_SEED = 8615441
TEST_SEED = 8615467
THRESHOLDS = {"adaptive_50": 0., "adaptive_75": log(3)}
VARIANTS = (CLASSIC, RAINBOW)


def run(model, rules, deck, seeds, seat, mode, pure):
    def make(active):
        if mode == "strict":
            return strict_decoder
        if mode == "last_fuse":
            return last_fuse_decoder
        return AdaptiveDecoder(model, seeds[active], THRESHOLDS[mode])

    decoder = make(seat)
    peers = {"peer": model, "peer_decoder": make(1 - seat)} if pure else {}
    result = play_partner(rules, deck, seat, model, use_focus=True, decoder=decoder, **peers)
    if mode in THRESHOLDS:
        for decoder_stat in (decoder, peers.get("peer_decoder")):
            if decoder_stat is not None:
                for name in ("probes", "trusted", "vetoed"):
                    result[name] = result.get(name, 0) + getattr(decoder_stat, name)
    return result


def qualify(model, split, seed, deals, modes):
    panel = {}
    deck_specs = [deal_seeds(split, seed, i) for i in range(deals)]
    for rules in VARIANTS:
        by_team = {}
        for mode in modes:
            for pure in (False, True):
                seats = (0,) if pure else (0, 1)
                games = [
                    [run(model, rules, deck, states, seat, mode, pure) for seat in seats]
                    for deck, states in deck_specs
                ]
                label = mode + ("_self" if pure else "_literal")
                summary = aggregate(games)
                if mode in THRESHOLDS:
                    for name in ("probes", "trusted", "vetoed"):
                        summary[name] = sum(game[name] for deck in games for game in deck)
                by_team[label] = summary
                print(split, rules.name, label, {k: v for k, v in summary.items() if k != "per_deal"}, flush=True)
        panel[rules.name] = by_team
    return panel


def select(validation):
    def retention(mode):
        return min(teams[mode + "_self"]["mean"] / teams["last_fuse_self"]["mean"]
                   for teams in validation.values())

    def mixed_fraction(mode):
        return sum(validation[rules.name][mode + "_literal"]["mean"] / rules.max_score
                   for rules in VARIANTS) / len(VARIANTS)

    eligible = [mode for mode in THRESHOLDS if retention(mode) >= .90]
    if eligible:
        return max(eligible, key=mixed_fraction)
    return max(THRESHOLDS, key=retention)


def compare(panel, mode):
    result = {}
    for variant, teams in panel.items():
        result[variant] = {}
        for other in ("strict", "last_fuse"):
            for kind in ("self", "literal"):
                a, b = mode + "_" + kind, other + "_" + kind
                differences = []
                for x, y in zip(teams[a]["per_deal"], teams[b]["per_deal"], strict=True):
                    differences.append(sum(r["score"] for r in x) / len(x) - sum(r["score"] for r in y) / len(y))
                result[variant][f"{a}_minus_{b}"] = paired_lift(differences, TEST_SEED)
    return result


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--validation-deals", type=int, default=32)
    parser.add_argument("--test-deals", type=int, default=128)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    model = Policy.load(args.model)
    # Validation chooses a single threshold before any test decks are opened.
    validation = qualify(model, "validation", VALIDATION_SEED, args.validation_deals, (
        "last_fuse", "strict", *THRESHOLDS,
    ))
    chosen = select(validation)
    result = {
        "focus_sha256": sha256(args.model.read_bytes()).hexdigest(),
        "proposed_thresholds_log_odds": THRESHOLDS,
        "selected": chosen,
        "evidence": {"prior_odds": 1 / 3, "sample_hands_per_clue": 4, "clue_limit": 8},
        "validation_seed": VALIDATION_SEED,
        "validation_deals": args.validation_deals,
        "validation": validation,
        "test_seed": TEST_SEED,
        "test_deals": args.test_deals,
    }
    write(args.output / "qualification.json", result)
    test = qualify(model, "test", TEST_SEED, args.test_deals, ("last_fuse", "strict", chosen))
    result["test"] = test
    result["paired"] = compare(test, chosen)
    write(args.output / "scorecard.json", result)


if __name__ == "__main__":
    main()
