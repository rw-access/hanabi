"""Try two independently recurrent actors using compact binary16 weights."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from hanabi.accelerated import AcceleratedPolicy, move_id, observation
from hanabi.evaluate import deal_seeds
from hanabi.game import Game


def actors(path):
    with np.load(path, allow_pickle=False) as checkpoint:
        inference = {name: value for name, value in checkpoint.items()
                     if not name.startswith(("Dense_6/", "auxiliary_belief/"))}
    packed = {name: value.astype("<f2") for name, value in inference.items()}
    if any(not np.isfinite(value).all() for value in packed.values()):
        raise ValueError("The weights cannot be represented as finite binary16 values")
    return AcceleratedPolicy(inference), AcceleratedPolicy({k: v.astype(np.float32) for k, v in packed.items()}), packed


class Ensemble:
    def __init__(self, first, second, weight):
        self.first = first
        self.second = second
        self.weight = weight

    def initial_state(self):
        return self.first.initial_state(), self.second.initial_state()

    def step(self, view, previous):
        features = observation(view)
        first, left = self.first.predict(features, previous[0])
        second, right = self.second.predict(features, previous[1])
        logits = first + self.weight * (second - first)
        return max(sorted(view["legal"], key=move_id), key=lambda move: logits[move_id(move)]), (left, right)


def initialize(first_path, second_path, weights):
    global policies
    real, first, _ = actors(first_path)
    _, second, _ = actors(second_path)
    policies = {"self-float32": real, "self-float16": first}
    policies.update({f"ensemble-{weight:g}": Ensemble(first, second, weight) for weight in weights})


def measure(seed):
    deck = Game(seed).initial_draw_order()
    digest = sha256(json.dumps(deck, sort_keys=True).encode()).hexdigest()
    outcomes = []
    for policy in policies.values():
        game = Game.from_draw_order(deck)
        state = [policy.initial_state(), policy.initial_state()]
        while not game.over and game.turn < 100:
            seat = game.current
            move, state[seat] = policy.step(game.view(seat), state[seat])
            game.apply(move)
        if not game.over:
            raise ValueError("Game exceeded its turn bound")
        outcomes.append((game.score, int(game.end == "fuse")))
    return digest, outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("validation", "test"), required=True)
    parser.add_argument("--weight", type=float, action="append", required=True)
    parser.add_argument("--deals", type=int, default=512)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if len(set(args.weight)) != len(args.weight) or any(not 0 < weight < 1 for weight in args.weight):
        parser.error("Ensemble weights must be distinct and strictly between zero and one")
    if args.deals < 1 or args.workers < 1 or args.output.exists():
        parser.error("Use positive budgets and a new output file")
    root = 8614565 if args.mode == "validation" else 8614566
    first, second = (actors(path)[2] for path in (args.first, args.second))
    params = sum(value.size for checkpoint in (first, second) for value in checkpoint.values())
    # Reserve ten bytes for the fixed binary header and mixture setting.
    wire = 10 + sum(value.nbytes for checkpoint in (first, second) for value in checkpoint.values())
    names = ("self-float32", "self-float16", *(f"ensemble-{weight:g}" for weight in args.weight))
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(args.first, args.second, args.weight)) as pool:
        seeds = [deal_seeds(args.mode, root, i)[0] for i in range(args.deals)]
        hashes, outcomes = zip(*pool.map(measure, seeds, chunksize=4), strict=True)
    if len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate physical deck")
    samples = np.random.default_rng(root).integers(args.deals, size=(4096, args.deals))
    scores = np.asarray(outcomes, dtype=np.int8)
    reference = scores[:, 0, 0]
    results = {}
    for index, name in enumerate(names):
        points, fuses = scores[:, index, :].T
        delta = points - reference
        results[name] = {"mean": float(points.mean()), "fuse_outs": int(fuses.sum()),
                         "perfect": int((points == 25).sum()), "gain_over_float32": float(delta.mean()),
                         "gain_ci95": np.quantile(delta[samples].mean(axis=1), (.025, .975)).tolist()}
    report = {"root": root, "mode": args.mode, "deals": args.deals, "params_in_bundle": params,
              "proposed_binary16_bytes": wire, "results": results, "scores_and_fuses": scores.tolist(),
              "deck_sha256": sha256("".join(hashes).encode()).hexdigest(),
              "checkpoint_sha256": [sha256(path.read_bytes()).hexdigest() for path in (args.first, args.second)]}
    with args.output.open("x") as stream:
        json.dump(report, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    print(json.dumps({"proposed_binary16_bytes": wire, "results": results}), flush=True)


if __name__ == "__main__":
    main()
