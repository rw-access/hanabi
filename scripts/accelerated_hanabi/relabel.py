"""Label student-visited positions with the native teacher; audit every recorded transition."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from demonstrations import COLORS, move_id
from hanabi.distill_ranker import DistilledPolicy
from hanabi.game import Game


def initialize(path):
    global teacher
    teacher = DistilledPolicy.load(path)


def label(row):
    deck, moves, masks, scores, length = row
    first = np.stack([deck[:5], deck[5:10]], axis=1).reshape(10, 2)
    order = np.concatenate((first, deck[10:]))
    draw = [{"color": COLORS[c], "rank": int(r) + 1} for c, r in order]
    game = Game.from_draw_order(draw, empty_clues=False)
    targets = np.full_like(moves, 20)
    for turn in range(length):
        view = game.view(game.current)
        actions = {move_id(a): a for a in view["legal"]}
        if sum(1 << i for i in actions) != masks[turn]:
            raise ValueError(f"Legal moves differ at turn {turn}")
        targets[turn] = move_id(teacher.choose(view))
        game.apply(actions[moves[turn]])
        if game.score != scores[turn] or game.over != (turn + 1 == length):
            raise ValueError(f"Outcome differs at turn {turn}")
    return targets


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("teacher", type=Path)
    p.add_argument("recording", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    with np.load(a.recording, allow_pickle=False) as f:
        d = dict(f)
    rows = zip(*(d[k] for k in ("decks", "moves", "masks", "scores", "lengths")), strict=True)
    with ProcessPoolExecutor(a.workers, initializer=initialize, initargs=(a.teacher,)) as pool:
        labels = np.stack(list(pool.map(label, rows, chunksize=8)))
    with a.output.open("xb") as output:
        np.save(output, labels, allow_pickle=False)
    print(json.dumps({"verified_actions":int(d["lengths"].sum()),"disagreements":int((labels != d["moves"]).sum())}))


if __name__ == "__main__":
    main()
