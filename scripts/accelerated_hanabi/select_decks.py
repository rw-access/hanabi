"""Build equal-sized difficult-deal and uniform control pools from scored training trajectories."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectories", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--maximum-score", type=int, default=22)
    parser.add_argument("--seed", type=int, default=81975)
    args = parser.parse_args()
    with np.load(args.trajectories, allow_pickle=False) as data:
        decks = data["decks"]
        outcomes = data["scores"][np.arange(len(decks)), data["lengths"] - 1]
    hard = np.flatnonzero(outcomes <= args.maximum_score)
    if not len(hard):
        raise ValueError("The scored sample contains no qualifying deals")
    uniform = np.random.default_rng(args.seed).choice(len(decks), size=len(hard), replace=False)
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for name, indices in (("hard", hard), ("uniform", uniform)):
        with (args.output / f"{name}.npz").open("xb") as target:
            np.savez_compressed(target, decks=decks[indices])
        summaries[name] = {"count": len(indices), "parent_score": float(outcomes[indices].mean())}
    print(json.dumps(summaries))


if __name__ == "__main__":
    main()
