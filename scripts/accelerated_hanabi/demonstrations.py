"""Collect complete touch-required teacher games for deterministic replay in JaxMARL."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from hanabi.accelerated import COLORS, move_id
from hanabi.arena import MAX_TURNS
from hanabi.distill_ranker import DistilledPolicy
from hanabi.game import Game

IDLE = 20


def initialize(path):
    global teacher
    teacher = DistilledPolicy.load(path)


def record(job):
    split, root, i = job
    h = hashlib.sha256(f"hanabi-accelerated-v1/{split}/{root}/{i}".encode()).digest()
    seed = int.from_bytes(h[:8], "big") | (1 << 63)
    game = Game(seed, empty_clues=False)
    draw = game.initial_draw_order()
    # JaxMARL deals the first five to seat 0 and the next five to seat 1.
    ordered = draw[:10:2] + draw[1:10:2] + draw[10:]
    deck = [(COLORS.index(c["color"]), c["rank"] - 1) for c in ordered]
    moves = []
    scores = []
    masks = []
    while not game.over and game.turn < MAX_TURNS:
        view = game.view(game.current)
        moves.append(move_id(m := teacher.choose(view)))
        masks.append(sum(1 << move_id(a) for a in view["legal"]))
        game.apply(m)
        scores.append(game.score)
    if not game.over:
        raise RuntimeError("Teacher exceeded turn limit")
    return deck, moves, scores, masks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--deals", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--split", choices=["train","validation"], default="train")
    a = p.parse_args()
    jobs = [(a.split, a.seed, i) for i in range(a.deals)]
    with ProcessPoolExecutor(a.workers, initializer=initialize, initargs=(a.teacher,)) as pool:
        rows = list(pool.map(record, jobs, chunksize=8))
    lengths = np.array([len(r[1]) for r in rows], np.int32)
    shape = (len(rows), lengths.max())
    moves = np.full(shape, IDLE, np.uint8)
    scores = np.zeros(shape, np.int8)
    masks = np.zeros(shape, np.uint32)
    for i, (_, m, s, legal) in enumerate(rows):
        moves[i,:len(m)], scores[i,:len(s)], masks[i,:len(legal)] = m, s, legal
    with a.output.open("xb") as f:
        np.savez_compressed(f, decks=np.array([r[0] for r in rows],np.int8), moves=moves,
                            scores=scores, masks=masks, lengths=lengths)
    print(json.dumps({"deals":a.deals,"actions":int(lengths.sum()),"split":a.split,"seed":a.seed,
                      "teacher_sha256":hashlib.sha256(a.teacher.read_bytes()).hexdigest(),
                      "mean_score":float(np.mean([r[2][-1] for r in rows]))}))


if __name__ == "__main__":
    main()
