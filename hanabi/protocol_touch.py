"""Optimize shared clue decoding on matched touch-required self-play deals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, replace
from functools import partial
import hashlib
from itertools import product
import json
from pathlib import Path
from random import Random

from .arena import MAX_TURNS
from .evaluate import write_report
from .game import Game
from .protocol import TOUCH_DIMENSIONS, Protocol
from .protocol_value import ProtocolValue


FORMAT = "hanabi-slot-touch-search-v1"


def _decks(seed, stage, count):
    rng = Random(f"{FORMAT}/{seed}/{stage}")
    return [rng.getrandbits(63) | (1 << 63) for _ in range(count)]


def _game(task, *, parent):
    code, seed = task
    model = ProtocolValue(
        Protocol(replace(parent.base.code, touch_code=code)), parent.weights, parent.limit, parent.margin
    )
    model.save_override = parent.save_override
    model.retention = parent.retention
    game = Game(seed, empty_clues=False)
    while not game.over and game.turn < MAX_TURNS:
        game.apply(model.choose(game.view(game.current)))
    if not game.over:
        raise RuntimeError("Touch-code game exceeded turn limit")
    return game.score, game.turn


def train(initial, deals, finalists, confirm_deals, seed, workers):
    if min(deals, confirm_deals, workers, finalists) < 1:
        raise ValueError("Use positive budgets")
    parent = ProtocolValue.load(initial)
    if parent.base.code.touch_code:
        raise ValueError("Use original slot decoder as the control")
    parent_bytes = Path(initial).read_bytes()
    codes = [(), *product(*TOUCH_DIMENSIONS)]
    run = partial(_game, parent=parent)
    with ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:

        def measure(candidates, count, stage):
            decks = _decks(seed, stage, count)
            # Interleave candidate tasks for efficient balancing on each deck.
            items = ((c, d) for d in decks for c in candidates)
            scores = [0] * len(candidates)
            steps = 0
            for i, (score, turns) in enumerate(
                pool.map(run, items, chunksize=8) if pool else map(run, items)
            ):
                scores[i % len(candidates)] += score
                steps += turns
            return [s / count for s in scores], steps

        screen, screen_actions = measure(codes, deals, "screen")
        ranked = sorted(range(1, len(codes)), key=lambda i: -screen[i])
        indices = [0, *ranked[:finalists]]
        confirm, confirm_actions = measure([codes[i] for i in indices], confirm_deals, "confirmation")
    winner = indices[max(range(len(confirm)), key=confirm.__getitem__)]
    data = json.loads(parent_bytes)
    data["code"] = asdict(replace(parent.base.code, touch_code=codes[winner]))
    data["touch_training"] = {
        "format": FORMAT,
        "seed": seed,
        "deals": deals,
        "confirm_deals": confirm_deals,
        "parent_sha256": hashlib.sha256(parent_bytes).hexdigest(),
        "training_rules": "touch-required",
        "codes": codes,
        "screen_scores": screen,
        "finalist_indices": indices,
        "confirmation_scores": confirm,
        "winner": winner,
        "games": len(codes) * deals + len(indices) * confirm_deals,
        "environment_actions": screen_actions + confirm_actions,
    }
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--deals", type=int, default=48)
    p.add_argument("--confirm-deals", type=int, default=160)
    p.add_argument("--finalists", type=int, default=5)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, required=True)
    args = vars(p.parse_args())
    out = args.pop("output")
    if out.exists():
        p.error("Choose a new output file")
    result = train(**args)
    write_report(result, out)
    print(json.dumps({"code": result["code"], "training": result["touch_training"]}), flush=True)


if __name__ == "__main__":
    main()
