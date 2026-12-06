"""Replay the two leading teams' native-equivalent tapes and account for missing points."""

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from hanabi.accelerated import COLORS, move_id
from hanabi.game import COPIES, Game


HERE = Path(__file__).resolve().parent
TAPES = {"search": "prefix-search-test.trace.npz", "recurrent": "recurrent.trace.npz"}


def replay(decks, moves):
    # JaxMARL stores one full hand after the other. The native deal alternates seats.
    initial = [i for pair in zip(range(5), range(5, 10)) for i in pair]
    cards = [decks[i] for i in initial] + list(decks[10:])
    game = Game.from_draw_order([{"color": COLORS[c], "rank": int(r) + 1} for c, r in cards])
    for move in moves:
        legal = {move_id(a): a for a in game.view(game.current)["legal"]}
        game.apply(legal[int(move)])
    return game


def missing_points(game):
    discarded = Counter((card.color, card.rank) for card in game.discard)
    totals = Counter()
    for color, height in game.fireworks.items():
        for rank in range(height + 1, 6):
            if discarded[color, rank] == COPIES[rank]:
                totals["blocked_by_missing_copy"] += 6 - rank
                totals[f"blocked_by_rank_{rank}"] += 6 - rank
                totals["unbuilt_below_ceiling"] += rank - 1 - height
                break
        else:
            totals["unbuilt_below_ceiling"] += 5 - height
    totals["board_forfeited_on_fuse"] += sum(game.fireworks.values()) - game.score
    totals["points_short"] += 25 - game.score
    accounted = sum(totals[k] for k in ("blocked_by_missing_copy", "unbuilt_below_ceiling", "board_forfeited_on_fuse"))
    if accounted != totals["points_short"]:
        raise ValueError("Terminal point attribution did not sum to the recorded shortfall")
    return totals


def main():
    report = json.loads(gzip.decompress((HERE / "selfplay.json.gz").read_bytes()))
    results = {}
    for name, filename in TAPES.items():
        path = HERE / "verification" / filename
        order = report["orders"].index([name, name])
        total = Counter()
        with np.load(path, allow_pickle=False) as archive:
            decks, moves, lengths = (archive[k] for k in ("decks", "moves", "lengths"))
        for row, deck, actions, length in zip(report["deals"], decks, moves, lengths, strict=True):
            game = replay(deck, actions[:length])
            expected = row["games"][order]
            if not game.over or (game.score, game.end) != (expected["score"], expected["end"]):
                raise ValueError(f"Native score or ending differed on {name} deal {row['index']}")
            total.update(missing_points(game))
        results[name] = {"deals": len(decks), "tape_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "points": dict(total)}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
