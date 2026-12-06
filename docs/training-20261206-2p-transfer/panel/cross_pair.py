"""Measure Casual-mode compatibility with the released two-player policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from evaluate import load_policy, local_game
from hanabi.evaluate import deal_seeds
from hanabi.game import Game


def initialize(paths):
    global policies
    policies = {name: load_policy(f"{name}-casual", path) for name, path in paths.items()}


def measure(seed):
    deck = Game(seed).initial_draw_order()
    digest = sha256(json.dumps(deck, sort_keys=True).encode()).hexdigest()
    opponent = policies["incumbent"]
    results = {}
    for name, policy in policies.items():
        orders = ((policy, opponent),) if name == "incumbent" else ((policy, opponent), (opponent, policy))
        games = [local_game(deck, order) for order in orders]
        results[name] = [[game["score"], int(game["end"] == "fuse")] for game in games]
    return digest, results


def compare(paths, root, deals, workers):
    checksums = {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    seeds = [deal_seeds("test", root, i)[0] for i in range(deals)]
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(paths,)) as pool:
        hashes, games = zip(*pool.map(measure, seeds, chunksize=4), strict=True)
    if len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate physical deck")
    if checksums != {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}:
        raise ValueError("A checkpoint changed during evaluation")

    bootstrap_deals = np.random.default_rng(root).integers(deals, size=(4096, deals))
    reference = np.array([row["incumbent"][0][0] for row in games])
    results = {}
    for name in paths:
        rows = np.array([row[name] for row in games], dtype=np.int8)
        scores = rows[:, :, 0]
        paired_gain = scores.mean(axis=1) - reference
        results[name] = {
            "games": scores.size,
            "mean": float(scores.mean()),
            "by_candidate_seat": scores.mean(axis=0).tolist(),
            "perfect": int((scores == 25).sum()),
            "fuse_outs": int(rows[:, :, 1].sum()),
            "paired_vs_incumbent_self": {
                "mean": float(paired_gain.mean()),
                "ci95": np.quantile(paired_gain[bootstrap_deals].mean(axis=1), (0.025, 0.975)).tolist(),
            },
            "rows_score_fuse": rows.tolist(),
        }
    return {
        "root": root,
        "deals": deals,
        "policy": "browser Casual last-fuse certainty with touch-required clues",
        "checkpoints": checksums,
        "decks_sha256": sha256("".join(hashes).encode()).hexdigest(),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidate", action="append", required=True, metavar="NAME=CHECKPOINT")
    parser.add_argument("--root", type=int, default=8614564)
    parser.add_argument("--deals", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    paths = {name: Path(path) for name, path in (arg.split("=", 1) for arg in args.candidate)}
    if len(paths) != len(args.candidate) or "incumbent" not in paths:
        parser.error("Candidate names must be unique and include incumbent")
    if args.output.exists() or args.deals < 1 or args.workers < 1:
        parser.error("Use a new output and positive deal and worker counts")
    report = compare(paths, args.root, args.deals, args.workers)
    with args.output.open("x") as stream:
        json.dump(report, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    print(json.dumps({name: {key: value for key, value in row.items() if key != "rows_score_fuse"}
                      for name, row in report["results"].items()}))


if __name__ == "__main__":
    main()
