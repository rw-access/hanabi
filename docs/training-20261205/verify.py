"""Independently verify the frozen Hanabi scorecard using Python's standard library.

    python docs/training-20261205/verify.py

Use --selection for another archive. Optional positional arguments supply the
panel files explicitly. The audit checks reported score statistics, not whether
a policy would reproduce each recorded move; that requires replaying the arena.
"""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from math import isclose
from pathlib import Path
from random import Random
import re


def check(condition, message):
    if not condition:
        raise ValueError(message)


def match(actual, expected, label):
    check(actual == expected, f"{label}: got {actual!r}, expected {expected!r}")


def close(actual, expected, label):
    check(
        type(actual) in (int, float) and isclose(actual, expected, rel_tol=0, abs_tol=1e-10),
        f"{label}: got {actual!r}, expected {expected!r}",
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def seeds(split, root, i):
    def lane(name):
        message = f"hanabi-selfplay-eval-v1/{split}/{root}/{name}/{i}"
        return int.from_bytes(hashlib.sha256(message.encode("ascii")).digest()[:8], "big")

    base = (1 << 62) if split == "test" else 0
    return base + lane("deck") % (1 << 62), [lane("seat0"), lane("seat1")]


def interval(deltas, split, root, partner, samples):
    """Reproduce the percentile bootstrap after averaging seat orders per deck."""
    n = len(deltas)
    rng = Random(f"overnight/{split}/{root}/{partner}")
    means = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(samples))

    def percentile(frac):
        pos = (len(means) - 1) * frac
        k = int(pos)
        return means[k] + (pos - k) * (means[k + 1] - means[k])

    return percentile(0.025), percentile(0.975)


def ordered_teams(name, partner):
    if partner in ("self", name):
        return [(name, name)]
    return [(name, partner), (partner, name)]


def validate_game(game, label):
    score = game["score"]
    check(type(score) is int and 0 <= score <= 25, f"{label}: invalid official score {score}")
    check(game["end"] in ("perfect", "deck", "fuse"), f"{label}: unknown terminal condition")
    match(score == 25, game["end"] == "perfect", f"{label} perfect game")
    if game["end"] == "fuse":
        match(score, 0, f"{label} fuse-out score")
    counts = game["actions"]
    match(len(counts), 2, f"{label} action-count seats")
    for seat in counts:
        check(
            isinstance(seat, dict) and set(seat) <= {"play", "hint", "discard"},
            f"{label}: invalid action types",
        )
        check(all(type(n) is int and n >= 0 for n in seat.values()), f"{label}: invalid action count")
    first, second = (sum(c.values()) for c in counts)
    check(first > 0 and 0 <= first - second <= 1, f"{label}: inconsistent seat turn totals")


def verified_files(selection, root):
    participants = selection["participants"]
    for name, spec in participants.items():
        path = (root / spec["path"]).resolve()
        check(path.is_relative_to(root.resolve()), f"{name}: checkpoint path outside the archive")
        match(digest(path.read_bytes()), spec["sha256"], f"{name} archived checkpoint SHA-256")
    return participants


def panel_name(path):
    for suffix in (".json.gz", ".json"):
        if path.name.endswith(suffix):
            return path.name[: -len(suffix)]
    raise ValueError(f"Unknown report extension: {path}")


def audit_report(report, name, selection, seen_outcomes):
    test = selection["test"]
    for key in ("seed", "split", "empty_clues"):
        match(report[key], test[key], f"{name} {key}")
    match(report["format"], "hanabi-matched-teams-v1", f"{name} format")
    match(report["deals_per_order"], test["deals"], f"{name} deals per order")
    match(len(report["deals"]), test["deals"], f"{name} deck rows")
    check(test["split"] in ("test", "validation"), "Unsupported evaluation partition")
    check(test["deals"] > 0, "No evaluation deals")

    baselines = report["baselines"]
    partners = report["partners"]
    counts = report["participants"]
    subjects = list(report["summary"])
    candidates = set(subjects) - set(baselines)
    panel = selection.get("panels", {}).get(name)
    if panel is not None:
        for key, actual in (("baselines", baselines), ("partners", partners), ("candidates", candidates)):
            match(set(actual), set(panel[key]), f"{name} {key}")
            match(len(actual), len(panel[key]), f"{name} distinct {key}")
    check(set(baselines) <= set(subjects), f"{name}: missing scored baseline")
    expected = set(subjects) | (set(partners) - {"self"})
    match(set(counts), expected, f"{name} named participants")
    frozen = selection["participants"]
    used = set()
    for who, spec in counts.items():
        if who in frozen:
            frozen_spec = frozen[who]
            for key in ("kind", "sha256"):
                match(spec[key], frozen_spec[key], f"{name}/{who} {key}")
            overrides = {k: v for k, v in spec.items() if k not in ("kind", "sha256")}
            expected_overrides = frozen_spec.get(
                "overrides", {k: frozen_spec[k] for k in overrides if k in frozen_spec}
            )
            match(overrides, expected_overrides, f"{name}/{who} evaluator overrides")
            used.add(who)
        else:
            match(spec, {"kind": "heuristic"}, f"{name}/{who} unlisted checkpoint")
    check(candidates <= used, f"{name}: missing frozen candidate")

    orders = [tuple(pair) for pair in report["orders"]]
    expected_orders = {order for s in subjects for p in partners for order in ordered_teams(s, p)}
    match(set(orders), expected_orders, f"{name} seat orders")
    match(len(orders), len(expected_orders), f"{name} unique seat orders")
    lookup = {order: i for i, order in enumerate(orders)}
    tape = []
    for i, row in enumerate(report["deals"]):
        match(row["index"], i, f"{name} contiguous row index")
        deck, streams = seeds(test["split"], test["seed"], i)
        match(
            (row["deck_seed"], row["seat_seeds"]),
            (deck, streams),
            f"{name}/deal {i} independently derived tape",
        )
        tape.append((deck, *streams))
        match(len(row["games"]), len(orders), f"{name}/deal {i} game count")
        for order, game in zip(orders, row["games"]):
            validate_game(game, f"{name} deal {i} {order}")
            key = (deck, *order)
            if key in seen_outcomes:
                match(game, seen_outcomes[key], f"{name}/deal {i}/{order} repeated outcome")
            seen_outcomes[key] = game
    match(len({t[0] for t in tape}), len(tape), f"{name} unique decks")

    per_deal = {}
    stats = {}
    for who in subjects:
        match(set(report["summary"][who]), set(partners), f"{name}/{who} partners")
        for p in partners:
            selected = [(o, lookup[o]) for o in ordered_teams(who, p)]
            points = []
            ends = Counter()
            actions = Counter()
            for row in report["deals"]:
                score_sum = 0
                for order, i in selected:
                    g = row["games"][i]
                    ends[g["end"]] += 1
                    score_sum += g["score"]
                    for seat, actor in enumerate(order):
                        if actor == who:
                            actions.update(g["actions"][seat])
                points.append(score_sum / len(selected))
            per_deal[who, p] = points
            n = sum(ends.values())
            score = sum(points) / len(points)
            summary = report["summary"][who][p]
            tag = f"{name}/{who}/{p}"
            match(summary["games"], n, f"{tag} games")
            close(summary["mean_score"], score, f"{tag} mean score")
            close(summary["perfect_rate"], ends["perfect"] / n, f"{tag} perfect rate")
            close(summary["fuse_out_rate"], ends["fuse"] / n, f"{tag} fuse-out rate")
            match(summary["candidate_action_counts"], dict(actions), f"{tag} candidate action counts")
            stats[who, p] = (score, ends["perfect"], ends["fuse"], n)

    match(report["bootstrap"]["samples"], 2000, f"{name} expected bootstrap sample count")
    match(report["bootstrap"]["method"], "paired-whole-deal-percentile", f"{name} interval method")
    for (who, p), points in per_deal.items():
        contrasts = report["summary"][who][p]["paired_lift"]
        match(set(contrasts), set(baselines) - {who}, f"{name}/{who}/{p} comparisons")
        for ref, reported in contrasts.items():
            delta = [a - b for a, b in zip(points, per_deal[ref, p])]
            tag = f"{name}/{who}/{p} vs {ref}"
            close(reported["mean"], sum(delta) / len(delta), f"{tag} paired gain")
            low, high = interval(delta, test["split"], test["seed"], p, report["bootstrap"]["samples"])
            match(len(reported["ci95"]), 2, f"{tag} interval")
            close(reported["ci95"][0], low, f"{tag} lower interval")
            close(reported["ci95"][1], high, f"{tag} upper interval")
    return tape, used, stats


def audit(selection_file, paths, scorecard=None):
    selection = json.loads(selection_file.read_bytes())
    root = selection_file.parent
    frozen = verified_files(selection, root)
    panels = selection.get("panels")
    if not paths:
        paths = [root / f"{key}.json.gz" for key in panels or ("final-teams", "final-controls")]
    names = [panel_name(path) for path in paths]
    check(len(set(names)) == len(names), "Duplicate panel name")
    if panels is not None:
        match(set(names), set(panels), "Frozen panel set")
    if scorecard is None and (root / "scorecard.json").exists():
        scorecard = root / "scorecard.json"
    compact = json.loads(scorecard.read_bytes()) if scorecard else None
    if compact is not None:
        match(set(compact), set(names), "Compact scorecard panels")
    reference = None
    seen_outcomes = {}
    used = set()
    output = {}
    hashes = selection.get("source_sha256")
    for name, path in zip(names, paths):
        data = path.read_bytes()
        if path.suffix == ".gz":
            data = gzip.decompress(data)
        report = json.loads(data)
        if compact is not None:
            expected = {k: v for k, v in report.items() if k != "deals"}
            expected["raw_sha256"] = digest(data)
            match(compact[name] == expected, True, f"{name} compact scorecard and uncompressed report hash")
        actual_hashes = report["source_sha256"]
        check(
            actual_hashes and all(re.fullmatch(r"[0-9a-f]{64}", h) for h in actual_hashes.values()),
            f"{name}: invalid source hashes",
        )
        if hashes is None:
            hashes = actual_hashes
        match(actual_hashes, hashes, f"{name} source snapshot")
        tape, panel_used, stats = audit_report(report, name, selection, seen_outcomes)
        if reference is not None:
            match(tape == reference, True, f"{name} same tape across panels")
        reference = tape
        used.update(panel_used)
        output[name] = stats
    match(used, set(frozen), "All frozen candidates evaluated")
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection", type=Path, default=Path(__file__).with_name("selection.json"))
    p.add_argument(
        "--scorecard", type=Path, help="Defaults to the scorecard beside selection.json if present"
    )
    p.add_argument("reports", type=Path, nargs="*", help="Panel JSON or JSON.GZ files, in any order")
    a = p.parse_args()
    try:
        verified = audit(a.selection, a.reports, a.scorecard)
    except (OSError, EOFError, ValueError, IndexError, KeyError, TypeError) as exc:
        p.exit(1, f"Audit failed: {exc}\n")
    for panel, comparisons in verified.items():
        print(f"Verified {panel} ({len(comparisons)} policy/partner summaries)")
        for (name, partner), (mean, perfect, fuse, n) in comparisons.items():
            print(f"  {name:18} {partner:10} {mean:7.3f}/25   {perfect}/{n} perfect   {fuse}/{n} fuse-outs")


if __name__ == "__main__":
    main()
