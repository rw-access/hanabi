"""Play frozen two-seat candidates on matched decks and decompose each score."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from hanabi.accelerated import AcceleratedPolicy
from hanabi.evaluate import deal_seeds
from hanabi.game import COLORS, COPIES, Game


def initialize(paths, search_names):
    global players
    players = {name: AcceleratedPolicy.load(path) for name, path in paths.items() if name not in search_names}
    if search_names:
        from hanabi.recurrent_search import load_policy

        players.update((name, load_policy(paths[name])) for name in search_names)


def measure(seed):
    outcomes = {}
    starting_deck = json.dumps(Game(seed).initial_draw_order(), sort_keys=True).encode()
    for name, policy in players.items():
        game = Game(seed)
        memory = [policy.initial_state(), policy.initial_state()]
        while not game.over and game.turn < 100:
            seat = game.current
            move, memory[seat] = policy.step(game.view(seat), memory[seat])
            game.apply(move)
        if not game.over:
            raise ValueError("Game exceeded the turn bound")
        discarded = Counter((card.color, card.rank) for card in game.discard)
        ceiling = sum(
            min((rank - 1 for rank in range(game.fireworks[color] + 1, 6)
                 if discarded[color, rank] == COPIES[rank]), default=5)
            for color in COLORS
        )
        height = sum(game.fireworks.values())
        outcomes[name] = [game.score, int(game.end == "fuse"), 25 - ceiling, ceiling - height, height - game.score]
    return sha256(starting_deck).hexdigest(), outcomes


def run(paths, search_names, seed, split, deals, workers):
    roots = [deal_seeds(split, seed, i)[0] for i in range(deals)]
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(paths, search_names)) as pool:
        played = list(pool.map(measure, roots, chunksize=4))
    hashes, all_results = zip(*played, strict=True)
    if len(set(hashes)) != len(hashes):
        raise ValueError("Matched panel contains duplicate decks")
    generator = np.random.default_rng(seed)
    paired = generator.integers(deals, size=(4096, deals), dtype=np.int32)
    outcomes = {}
    controls = {}
    names = ("blocked", "reachable_unplayed", "lost_to_fuse_score")
    for name in paths:
        rows = np.array([result[name] for result in all_results], np.int8)
        scores, fuses, losses = rows[:, 0], rows[:, 1], rows[:, 2:]
        if np.any(scores.astype(int) + losses.sum(axis=1) != 25):
            raise ValueError(f"Score decomposition does not balance for {name}")
        controls[name] = scores
        outcomes[name] = {
            "mean": float(scores.mean()), "perfect": int((scores == 25).sum()), "fuse_outs": int(fuses.sum()),
            "total_loss": dict(zip(names, losses.sum(axis=0).tolist(), strict=True)),
            "scores": scores.tolist(),
        }
    baseline = controls["incumbent"]
    for name, scores in controls.items():
        offset = scores - baseline
        outcomes[name]["paired_vs_incumbent"] = {
            "mean": float(offset.mean()),
            "ci95": np.quantile(offset[paired].mean(axis=1), (.025, .975)).tolist(),
        }
    return {
        "split": split, "seed": seed, "deals": deals,
        "locked_decks_sha256": sha256("".join(hashes).encode()).hexdigest(),
        "checkpoints": {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
        "results": outcomes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidate", action="append", required=True, metavar="NAME=CHECKPOINT")
    parser.add_argument("--search", action="append", default=[], help="Name of a candidate search checkpoint")
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--deals", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    paths = {name: Path(path) for name, path in (entry.split("=", 1) for entry in args.candidate)}
    if len(paths) != len(args.candidate) or "incumbent" not in paths or set(args.search) - paths.keys():
        parser.error("Candidate names must be unique and include the incumbent")
    output = run(paths, args.search, args.seed, args.split, args.deals, args.workers)
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    print(json.dumps({name: {key: value for key, value in row.items() if key != "scores"}
                      for name, row in output["results"].items()}))


if __name__ == "__main__":
    main()
