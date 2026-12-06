"""Attribute public play outcomes on the frozen native compatibility panel."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

from hanabi.game import Game
from hanabi.overnight_eval import _load, _seat_player


HERE = Path(__file__).resolve().parent
PAIRS = (
    ("recurrent", "lantern"),
    ("partner-trained", "lantern"),
    ("from-scratch", "recurrent"),
    ("lantern", "lantern"),
    ("recurrent", "recurrent"),
)


def initialize():
    global policies
    freeze = json.loads((HERE / "freeze.json").read_bytes())
    specs = []
    for name in ("recurrent", "from-scratch", "partner-trained"):
        model = freeze["participants"][name]
        path = HERE / model["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != model["sha256"]:
            raise ValueError(f"Checkpoint differs for {name}")
        specs.append((name, model["kind"], path, None))
    policies = _load(specs)


def diagnose(job):
    order, pair, row, expected = job
    game = Game(row["deck_seed"], empty_clues=False)
    seats = [_seat_player(name, policies, seed) for name, seed in zip(order, row["seat_seeds"])]
    actions = [Counter(), Counter()]
    by_actor = defaultdict(Counter)
    while not game.over:
        seat = game.current
        view = game.view(seat)
        move = seats[seat](view)
        lives = game.lives
        game.apply(move)
        actions[seat][move["type"]] += 1
        if move["type"] != "play":
            continue
        counts = by_actor[order[seat]]
        counts["plays"] += 1
        last = view["history"][-1] if view["history"] else {}
        clued = last.get("type") == "hint"
        touched = clued and move["index"] in last["matched"]
        for label, condition in (("after_clue", clued), ("just_touched_slot", touched)):
            counts[label + "_plays"] += int(condition)
            counts[label + "_misplays"] += int(condition and lives > game.lives)
        counts["misplays"] += int(lives > game.lives)
        counts["third_misplays"] += int(game.end == "fuse")
    if {"score": game.score, "end": game.end, "actions": actions} != expected:
        raise ValueError(f"Replay mismatch on deal {row['index']} and order {order}")
    return pair, by_actor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    source = HERE / "compatibility.json.gz"
    report = json.loads(gzip.decompress(source.read_bytes()))
    indices = {tuple(order): i for i, order in enumerate(report["orders"])}
    jobs = []
    for pair in PAIRS:
        for order in dict.fromkeys((pair, pair[::-1])):
            i = indices[order]
            jobs.extend((order, "/".join(pair), {k: row[k] for k in ("deck_seed", "seat_seeds", "index")},
                         row["games"][i]) for row in report["deals"])
    totals = defaultdict(lambda: defaultdict(Counter))
    with ProcessPoolExecutor(args.workers, initializer=initialize) as pool:
        for pair, by_actor in pool.map(diagnose, jobs, chunksize=16):
            for name, counts in by_actor.items():
                totals[pair][name].update(counts)
    print(json.dumps({"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                      "games_replayed": len(jobs), "counts": totals}, indent=2))


if __name__ == "__main__":
    main()
