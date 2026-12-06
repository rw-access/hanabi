"""Certify two-turn improvements for a two-player policy using literal public information.

A final decision may change only if its official payoff weakly improves in every
possible own hand. On the penultimate turn we also cover every final action that
the partner might choose after applying the same final rule. This permits a
self-play team to improve without assuming a conditional distribution for clues.
"""

import argparse
from pathlib import Path

import numpy as np

from .accelerated import AcceleratedPolicy
from .endgame import _world, possible_hands


FORMAT_KEY = "terminal_dominance_format"
FORMAT = "hanabi-public-terminal-dominance-v1"


def _score(view, card):
    if view["fireworks"][card.color] + 1 == card.rank:
        return view["score"] + 1
    return view["score"] if view["lives"] > 1 else 0


def _payoffs(view):
    worlds = possible_hands(view)
    neutral = (view["score"],) * len(worlds)
    rows = []
    for action in view["legal"]:
        vector = neutral
        if action["type"] == "play":
            vector = tuple(_score(view, hand[action["index"]]) for hand in worlds)
        rows.append((action, vector))
    return rows


def _weakly_better(candidate, reference):
    return all(a >= b for a, b in zip(candidate, reference))


def final_move(view, natural):
    rows = _payoffs(view)
    baseline = next(vector for move, vector in rows if move == natural)
    chosen, best = natural, sum(baseline)
    for move, vector in rows:
        value = sum(vector)
        if value > best and _weakly_better(vector, baseline):
            chosen, best = move, value
    return chosen


def _bounds(view, hand, move):
    """Exact best/worst final payoff over the partner's undominated decisions."""
    game = _world(view, hand)
    game.apply(move)
    if game.over:
        return game.score, game.score
    partner = game.view(game.current)
    outcomes = {}
    for action, vector in _payoffs(partner):
        if vector in outcomes:
            continue
        if action["type"] == "play":
            i = action["index"]
            face = view["partner"][i]
            board = partner["fireworks"]
            outcomes[vector] = (
                partner["score"] + 1
                if face["rank"] == board[face["color"]] + 1
                else partner["score"]
                if partner["lives"] > 1
                else 0
            )
        else:
            outcomes[vector] = partner["score"]
    scores = [
        score
        for vector, score in outcomes.items()
        if not any(other != vector and _weakly_better(other, vector) for other in outcomes)
    ]
    return min(scores), max(scores)


def choose(view, natural):
    if view["remaining"] or view["final_turns"] not in (1, 2):
        return natural
    if view["final_turns"] == 1:
        return final_move(view, natural)
    worlds = possible_hands(view)

    def bounds_per_world(move):
        # Only the root's revealed identity and remaining visible multiset
        # can change the final partner's physical support and official score.
        by_reveal = {}
        rows = []
        for hand in worlds:
            reveal = None if move["type"] == "hint" else hand[move["index"]]
            if reveal not in by_reveal:
                by_reveal[reveal] = _bounds(view, hand, move)
            rows.append(by_reveal[reveal])
        return rows

    baseline = bounds_per_world(natural)
    chosen, best = natural, 0
    for move in view["legal"]:
        if move == natural:
            continue
        rows = bounds_per_world(move)
        if all(lo >= ref_hi for (lo, _), (_, ref_hi) in zip(rows, baseline)):
            gain = sum(lo - ref_lo for (lo, _), (ref_lo, _) in zip(rows, baseline))
            if gain > best:
                chosen, best = move, gain
    return chosen


class DominancePolicy:
    """Native recurrent adapter for the embedded actor and shared terminal rule."""

    def __init__(self, actor):
        self.actor = actor

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as archive:
            if FORMAT_KEY not in archive or archive[FORMAT_KEY].item() != FORMAT:
                raise ValueError("Unknown terminal dominance checkpoint")
            weights = {key: archive[key] for key in archive.files if key != FORMAT_KEY}
        return cls(AcceleratedPolicy(weights))

    def initial_state(self):
        return self.actor.initial_state()

    def step(self, view, previous):
        natural, hidden = self.actor.step(view, previous)
        return choose(view, natural), hidden


def build(source, output):
    with np.load(Path(source), allow_pickle=False) as archive:
        if FORMAT_KEY in archive:
            raise ValueError("Expected a plain recurrent actor checkpoint")
        weights = dict(archive)
    AcceleratedPolicy(weights)
    weights[FORMAT_KEY] = np.array(FORMAT)
    with Path(output).open("xb") as handle:
        np.savez_compressed(handle, **weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.initial, args.output)


if __name__ == "__main__":
    main()
