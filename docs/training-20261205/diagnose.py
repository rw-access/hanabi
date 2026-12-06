"""Replay frozen self-play games and attribute missing points from their public terminal boards.

Run from the repository root with PYTHONPATH=. and NumPy installed.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

from hanabi.arena import MAX_TURNS
from hanabi.game import COLORS, COPIES, RANKS, Game
from hanabi.overnight_eval import _load, _seat_player

HERE = Path(__file__).resolve().parent


def initialize(names):
    global policies
    spec = json.loads((HERE / "selection.json").read_bytes())["participants"]
    trained = []
    for name in names:
        if name not in spec:
            continue
        path = HERE / spec[name]["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec[name]["sha256"]:
            raise ValueError(f"Checkpoint changed: {name}")
        trained.append((name, spec[name]["kind"], path, None))
    policies = _load(trained)


def replay(job):
    name, deck, streams, expected = job
    g = Game(deck, empty_clues=True)
    seats = [_seat_player(name, policies, seed) for seed in streams]
    while not g.over and g.turn < MAX_TURNS:
        g.apply(seats[g.current](g.view(g.current)))
    if (g.score, g.end) != (expected["score"], expected["end"]):
        raise ValueError(f"Replay mismatch for {name} on deck {deck}")
    discarded = Counter((c.color, c.rank) for c in g.discard)
    loss = Counter()
    for color in COLORS:
        height = g.fireworks[color]
        missing = next((r for r in RANKS if r > height and discarded[color, r] == COPIES[r]), None)
        ceiling = 5 if missing is None else missing - 1
        loss["blocked_by_missing_copy"] += 5 - ceiling
        loss["still_possible_at_game_end"] += ceiling - height
        if missing is not None:
            loss[f"blocked_by_rank_{missing}"] += 5 - ceiling
    loss["board_forfeited_on_fuse"] = sum(g.fireworks.values()) - g.score
    loss["shortfall"] = 25 - g.score
    assert loss["shortfall"] == sum(loss[k] for k in ("blocked_by_missing_copy", "still_possible_at_game_end", "board_forfeited_on_fuse"))
    return name, loss


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, default=HERE / "final-teams.json.gz")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=Path, default=HERE / "terminal-boards.json")
    a = p.parse_args()
    panel = json.loads(gzip.decompress(a.report.read_bytes()))
    names = list(panel["summary"])
    orders = {name:panel["orders"].index([name, name]) for name in names}
    jobs = [(n, row["deck_seed"], row["seat_seeds"], row["games"][orders[n]]) for n in names for row in panel["deals"]]
    totals = {n: Counter() for n in names}
    with ProcessPoolExecutor(max_workers=a.workers, initializer=initialize, initargs=(names,)) as pool:
        for n, counts in pool.map(replay, jobs, chunksize=16):
            totals[n].update(counts)
    result = {"deals_per_policy":len(panel["deals"]), "points":totals,
              "report_sha256":hashlib.sha256(a.report.read_bytes()).hexdigest()}
    a.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
