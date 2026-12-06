"""Audit native Hanabi result panels from an archive-relative freeze manifest.

Run `python verify.py` beside freeze.json, or pass `--freeze PATH`. Repeat
`--panel TAG` to verify a subset while other panels are pending. Optionally
supply `--source-dir PATH` to hash the frozen native Python files independently
or `--freeze-sha256 DIGEST` to compare against a separately recorded freeze.
This standard-library audit reconstructs the evaluation tape and recomputes
statistics from recorded outcomes. Reproducing individual moves requires replay.
"""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path, PurePosixPath
from random import Random
import re


SAMPLES = 2000
HEURISTICS = frozenset(("group", "adaptive", "lantern", "spark", "literal", "random"))
ACTIONS = {"play", "hint", "discard"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def match(actual, expected, label):
    require(actual == expected, f"{label} disagrees with the frozen or recomputed value")


def number(actual, expected, label):
    require(type(actual) in (int, float) and isfinite(actual), f"{label} must be a finite number")
    require(isclose(actual, expected, rel_tol=0, abs_tol=1e-10), f"{label}: {actual} versus {expected}")


def load_json(path):
    def no_duplicates(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"Duplicate JSON key {key!r}")
            result[key] = value
        return result

    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        return json.load(source, object_pairs_hook=no_duplicates)


def archive_file(root, name):
    require(isinstance(name, str) and name and "\\" not in name, "Invalid archive-relative filename")
    relative = PurePosixPath(name)
    require(not relative.is_absolute() and ".." not in relative.parts, "File escapes the archive")
    require(str(relative) == name and relative.parts, "File must be a normalized archive-relative path")
    result = (root / relative).resolve()
    require(result.is_relative_to(root), "File resolves outside the archive")
    return result


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes(hashes):
    require(isinstance(hashes, dict) and hashes, "Missing frozen source fingerprints")
    for filename, fingerprint in hashes.items():
        require(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*\.py", filename), "Source key must be a Python basename")
        require(
            isinstance(fingerprint, str) and re.fullmatch(r"[0-9a-f]{64}", fingerprint), "Invalid SHA-256"
        )


def deal_streams(split, seed, index):
    def lane(stream):
        encoded = f"hanabi-selfplay-eval-v1/{split}/{seed}/{stream}/{index}".encode("ascii")
        return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")

    width = 1 << 62
    deck = lane("deck") % width + (width if split == "test" else 0)
    return deck, [lane("seat0"), lane("seat1")]


def orders_for(subject, partner):
    if partner == "self" or partner == subject:
        return [(subject, subject)]
    return [(subject, partner), (partner, subject)]


def contrast(points, control, config, partner):
    delta = [a - b for a, b in zip(points, control)]
    n = len(delta)
    mean = sum(delta) / n
    if min(delta) == max(delta):
        interval = [mean, mean]
    else:
        rng = Random(f"overnight/{config['split']}/{config['seed']}/{partner}")
        means = sorted(sum(rng.choices(delta, k=n)) / n for _ in range(SAMPLES))

        def quantile(q):
            pos = (SAMPLES - 1) * q
            i = int(pos)
            return means[i] + (pos - i) * (means[i + 1] - means[i])

        interval = [quantile(0.025), quantile(0.975)]
    return {
        "mean": mean,
        "ci95": interval,
        "better": sum(d > 0 for d in delta),
        "tied": delta.count(0),
        "worse": sum(d < 0 for d in delta),
    }


def check_contrast(reported, actual, label):
    number(reported["mean"], actual["mean"], f"{label} paired gain")
    require(isinstance(reported["ci95"], list) and len(reported["ci95"]) == 2, f"{label} malformed interval")
    for i, endpoint in enumerate(reported["ci95"]):
        number(endpoint, actual["ci95"][i], f"{label} interval endpoint {i}")


def validate_game(game, label):
    match(set(game), {"score", "end", "actions"}, f"{label} game fields")
    score, end, counts = game["score"], game["end"], game["actions"]
    require(type(score) is int and 0 <= score <= 25, f"{label} invalid official score")
    require(end in ("deck", "fuse", "perfect"), f"{label} invalid ending")
    require((score == 25) == (end == "perfect") and (end != "fuse" or score == 0), f"{label} score/ending")
    require(isinstance(counts, list) and len(counts) == 2, f"{label} invalid action-count seats")
    for seat in counts:
        require(isinstance(seat, dict) and set(seat) <= ACTIONS, f"{label} unexpected action type")
        require(all(type(x) is int and x >= 0 for x in seat.values()), f"{label} invalid action count")
    first, second = (sum(seat.values()) for seat in counts)
    require(first > 0 and first - second in (0, 1), f"{label} inconsistent alternating turns")
    plays = sum(s.get("play", 0) for s in counts)
    if end == "fuse":
        require(3 <= plays <= 27, f"{label} inconsistent fuse count")
    else:
        require(0 <= plays - score <= 2, f"{label} inconsistent successful play count")
    if end == "deck":
        removals = plays + sum(s.get("discard", 0) for s in counts)
        require(40 <= removals <= 42, f"{label} inconsistent draw count at deck exhaustion")


def distinct(names, label):
    require(isinstance(names, list) and all(isinstance(n, str) and n for n in names), f"Invalid {label}")
    require(len(set(names)) == len(names), f"Duplicated {label}")


def participant_specs(freeze, panel):
    candidates, baselines, partners = (panel[k] for k in ("candidates", "baselines", "partners"))
    for key in ("candidates", "baselines", "partners"):
        distinct(panel[key], key)
    require(baselines and set(baselines) <= HEURISTICS, "Missing or unknown heuristic baseline")
    require(partners and set(partners) <= HEURISTICS | set(candidates) | {"self"}, "Unknown partner")
    require(not set(candidates) & (HEURISTICS | {"self"}), "Learned alias collides with a reserved name")
    require(set(candidates) <= freeze["participants"].keys(), "Panel contains an unfrozen candidate")
    result = {who: {"kind": "heuristic"} for who in set(baselines) | (set(partners) & HEURISTICS)}
    for name in candidates:
        spec = freeze["participants"][name]
        require(
            isinstance(spec["kind"], str) and spec["kind"] and spec["kind"] != "heuristic",
            f"{name} invalid model kind",
        )
        overrides = spec.get("overrides", {})
        require(
            isinstance(overrides, dict) and set(overrides) <= {"margin", "threshold"}, "Invalid overrides"
        )
        for value in overrides.values():
            require(type(value) in (int, float) and isfinite(value), f"{name} invalid override value")
        result[name] = {"kind": spec["kind"], "sha256": spec["sha256"], **overrides}
    return result


def verify_panel(report, tag, panel, freeze, specs, tape, repeated):
    # Native panel metadata has a fixed schema. Unexpected runner notes or
    # environment details should not silently enter a published result panel.
    expected_fields = {
        "format",
        "split",
        "seed",
        "deals_per_order",
        "empty_clues",
        "baselines",
        "partners",
        "participants",
        "orders",
        "deals",
        "summary",
        "bootstrap",
        "python",
        "source_sha256",
    }
    match(set(report), expected_fields, f"{tag} native panel metadata")
    require(
        isinstance(report["python"], str)
        and re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+[A-Za-z0-9.+-]*", report["python"]),
        f"{tag} invalid Python version",
    )
    for key in ("split", "seed", "deals_per_order", "empty_clues"):
        match(type(report[key]), type(freeze[key]), f"{tag} {key} type")
        match(report[key], freeze[key], f"{tag} {key}")
    match(report["format"], "hanabi-matched-teams-v1", f"{tag} format")
    match(report["source_sha256"], freeze["source_sha256"], f"{tag} source snapshot")
    match(
        report["bootstrap"],
        {"samples": SAMPLES, "method": "paired-whole-deal-percentile"},
        f"{tag} bootstrap",
    )
    match(report["participants"], specs, f"{tag} participants, hashes and inference settings")
    for key in ("baselines", "partners"):
        match(report[key], panel[key], f"{tag} {key}")
    subjects = panel["baselines"] + panel["candidates"]
    partners = panel["partners"]
    orders = list(dict.fromkeys(o for name in subjects for p in partners for o in orders_for(name, p)))
    match(report["orders"], [list(o) for o in orders], f"{tag} exact ordered teams")
    match(set(report["summary"]), set(subjects), f"{tag} scored subjects")
    match(len(report["deals"]), len(tape), f"{tag} number of shared deals")

    # Equal model kind, checkpoint hash and inference settings identify the same
    # learned policy even if a separate panel uses a different display alias.
    ids = {
        who: ("heuristic", who) if spec["kind"] == "heuristic" else tuple(sorted(spec.items()))
        for who, spec in specs.items()
    }
    for i, (row, (deck, streams)) in enumerate(zip(report["deals"], tape)):
        label = f"{tag} deal {i}"
        match(set(row), {"index", "deck_seed", "seat_seeds", "games"}, f"{label} raw row fields")
        require(type(row["index"]) is int and row["index"] == i, f"{label} missing or reordered index")
        match(
            (row["deck_seed"], row["seat_seeds"]), (deck, streams), f"{label} independent deal/seat streams"
        )
        match(len(row["games"]), len(orders), f"{label} games per deal")
        for order, game in zip(orders, row["games"]):
            validate_game(game, f"{label}/{order}")
            key = (i, ids[order[0]], ids[order[1]])
            if key in repeated:
                match(game, repeated[key], f"{label}/{order} repeated team outcome")
            else:
                repeated[key] = game

    lookup = {order: i for i, order in enumerate(orders)}
    all_points, stats = {}, {}
    for name in subjects:
        match(set(report["summary"][name]), set(partners), f"{tag}/{name} scored partners")
        for partner in partners:
            selected = [(order, lookup[order]) for order in orders_for(name, partner)]
            points, actions, ends = [], Counter(), Counter()
            for row in report["deals"]:
                total = 0
                for order, j in selected:
                    game = row["games"][j]
                    total += game["score"]
                    ends[game["end"]] += 1
                    for seat, player in enumerate(order):
                        if player == name:
                            actions.update(game["actions"][seat])
                points.append(total / len(selected))
            all_points[name, partner] = points
            n = sum(ends.values())
            avg = sum(points) / len(points)
            summary = report["summary"][name][partner]
            label = f"{tag}/{name}/{partner}"
            match(
                set(summary),
                {
                    "games",
                    "mean_score",
                    "perfect_rate",
                    "fuse_out_rate",
                    "candidate_action_counts",
                    "paired_lift",
                },
                f"{label} summary fields",
            )
            require(type(summary["games"]) is int, f"{label} invalid game count")
            match(summary["games"], n, f"{label} games")
            number(summary["mean_score"], avg, f"{label} mean score")
            number(summary["perfect_rate"], ends["perfect"] / n, f"{label} perfect rate")
            number(summary["fuse_out_rate"], ends["fuse"] / n, f"{label} fuse rate")
            match(summary["candidate_action_counts"], dict(actions), f"{label} option counts")
            stats[name, partner] = {
                "mean_score": avg,
                "games": n,
                "perfect": ends["perfect"],
                "fuse": ends["fuse"],
            }

    for (name, partner), points in all_points.items():
        contrasts = report["summary"][name][partner]["paired_lift"]
        match(
            set(contrasts), set(panel["baselines"]) - {name}, f"{tag}/{name}/{partner} baseline comparisons"
        )
        for reference, reported in contrasts.items():
            match(set(reported), {"mean", "ci95"}, f"{tag}/{name}/{partner} paired effect fields")
            actual = contrast(points, all_points[reference, partner], freeze, partner)
            check_contrast(reported, actual, f"{tag}/{name}/{partner} vs {reference}")
    return stats, all_points


def audit(freeze_path, selected=(), source_dir=None, expected_freeze_sha256=None):
    if expected_freeze_sha256 is not None:
        match(sha256(freeze_path), expected_freeze_sha256, "Separately recorded freeze manifest fingerprint")
    freeze = load_json(freeze_path)
    root = freeze_path.parent.resolve()
    match(freeze["format"], "hanabi-strict-freeze-v1", "Freeze format")
    require(freeze["split"] in ("test", "validation"), "Unknown deck partition")
    require(type(freeze["seed"]) is int, "Invalid root seed")
    require(type(freeze["deals_per_order"]) is int and freeze["deals_per_order"] > 0, "Invalid deal count")
    require(freeze["empty_clues"] is False, "Strict panels require touch-positive clues")
    source_hashes(freeze["source_sha256"])
    if source_dir is not None:
        actual = {p.name: sha256(p) for p in source_dir.glob("*.py") if p.is_file()}
        match(actual, freeze["source_sha256"], "Hashes of supplied native source files")

    panels = freeze["panels"]
    require(isinstance(panels, dict) and panels, "Missing frozen panels")
    require(isinstance(freeze["participants"], dict), "Missing frozen model participants")
    tags = list(selected) or list(panels)
    distinct(tags, "panel selection")
    require(set(tags) <= panels.keys(), "Unknown selected panel")
    specs = {tag: participant_specs(freeze, panel) for tag, panel in panels.items()}
    all_candidates = {n for panel in panels.values() for n in panel["candidates"]}
    match(set(freeze["participants"]), all_candidates, "Coverage of frozen participant aliases")
    panel_paths = {tag: archive_file(root, panel["file"]) for tag, panel in panels.items()}
    require(len(set(panel_paths.values())) == len(panel_paths), "Two panels name the same file")
    for path in panel_paths.values():
        require(
            path.name.endswith((".json", ".json.gz")), "Panel must be a JSON or gzip-compressed JSON file"
        )
    models = {name for tag in tags for name in panels[tag]["candidates"]}
    for name in models:
        spec = freeze["participants"][name]
        match(sha256(archive_file(root, spec["file"])), spec["sha256"], f"{name} archived checkpoint hash")
    tape = [deal_streams(freeze["split"], freeze["seed"], i) for i in range(freeze["deals_per_order"])]
    require(len({deck for deck, streams in tape}) == len(tape), "Duplicate derived deck seed")

    repeated, stats, results, contrasts = {}, {}, {}, []
    for tag in tags:
        report = load_json(panel_paths[tag])
        stats[tag], results[tag] = verify_panel(report, tag, panels[tag], freeze, specs[tag], tape, repeated)
    for entry in freeze.get("comparisons", []):
        tag, who, ref, partner = (entry[k] for k in ("panel", "candidate", "reference", "partner"))
        require(tag in panels, "Unknown comparison panel")
        subjects = panels[tag]["baselines"] + panels[tag]["candidates"]
        require(who in subjects and ref in subjects and who != ref, "Invalid planned comparison subjects")
        require(partner in panels[tag]["partners"], "Invalid planned comparison partner")
        if tag not in results:
            continue
        observed = contrast(results[tag][who, partner], results[tag][ref, partner], freeze, partner)
        if "mean" in entry or "ci95" in entry:
            check_contrast(entry, observed, f"{tag}/{who}/{partner} vs {ref} planned comparison")
        contrasts.append((tag, who, ref, partner, observed))
    return stats, contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, default=Path(__file__).with_name("freeze.json"))
    parser.add_argument("--freeze-sha256", help="Verify the separately recorded pre-evaluation manifest hash")
    parser.add_argument(
        "--panel", action="append", default=[], metavar="TAG", help="Check only this frozen panel"
    )
    parser.add_argument(
        "--source-dir", type=Path, help="Independently hash the supplied native Python sources"
    )
    args = parser.parse_args()
    try:
        fingerprint = sha256(args.freeze)
        if args.freeze_sha256 is not None:
            match(fingerprint, args.freeze_sha256, "Separately recorded freeze manifest fingerprint")
        stats, comparisons = audit(args.freeze, args.panel, args.source_dir)
        match(sha256(args.freeze), fingerprint, "Freeze manifest before/after verification")
    except (OSError, EOFError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")
    print(f"Verified freeze manifest SHA-256 {fingerprint}")
    for tag, summaries in stats.items():
        print(f"Verified {tag}")
        for (who, partner), summary in summaries.items():
            print(
                f"  {who}/{partner}  {summary['mean_score']:.5f}  "
                f"perfect {summary['perfect']}/{summary['games']}  fuse {summary['fuse']}/{summary['games']}"
            )
    for tag, who, ref, partner, effect in comparisons:
        lo, hi = effect["ci95"]
        print(
            f"  {tag}/{who}/{partner} vs {ref}: {effect['mean']:+.5f} [{lo:+.5f}, {hi:+.5f}]  "
            f"better/tied/worse {effect['better']}/{effect['tied']}/{effect['worse']}"
        )


if __name__ == "__main__":
    main()
