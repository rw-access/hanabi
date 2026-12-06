"""Search the two final turns from the acting player's literal information set."""

import argparse
from collections import Counter
from functools import partial
from itertools import permutations
import json
from math import isfinite
from pathlib import Path
from random import Random

from .beliefs import hand_beliefs
from .bots import choose
from .clue_ranker import ClueRanker, DIM, FORMAT as RANKER_FORMAT
from .evaluate import write_report
from .game import COLORS, COPIES, RANKS, Card, Game, Slot


FORMAT = "hanabi-endgame-v1"


def _play_probabilities(view):
    beliefs = view.get("beliefs")
    if beliefs is None:
        beliefs = hand_beliefs(view)
    playable = {i * len(RANKS) + height for i, c in enumerate(COLORS)
                if (height := view["fireworks"][c]) < 5}
    return [sum(p for card, p in zip(b["possible"], b["probabilities"]) if card in playable)
            for b in beliefs]


def _immediate_value(view, action, probabilities):
    """Official expected score immediately after this action."""
    score = view["score"]
    if action["type"] != "play":
        return score
    p = probabilities[action["index"]]
    return p * (score + 1) + (1 - p) * (score if view["lives"] > 1 else 0)


def final_action(view):
    probabilities = _play_probabilities(view)
    # A neutral action wins an exact tie with a play. This also conserves fuses.
    return max(view["legal"], key=lambda a: (_immediate_value(view, a, probabilities),
                                             a["type"] != "play"))


def possible_hands(view):
    """Enumerate own slots, followed by the final undealt card if present.

    Each unique full ordering has the same physical multiplicity, including
    when an identity appears twice.
    """
    if view["remaining"] not in (0, 1):
        raise ValueError("Endgame enumeration requires at most one undealt card")
    unseen = Counter({Card(c, r): COPIES[r] for c in COLORS for r in RANKS})
    for color, height in view["fireworks"].items():
        unseen.subtract(Card(color, r) for r in range(1, height + 1))
    for visible in (view["discard"], view["partner"]):
        unseen.subtract(Card(c["color"], c["rank"]) for c in visible)
    cards = tuple(unseen.elements())
    hand = view["hand"]
    if len(cards) != len(hand) + view["remaining"] or any(n < 0 for n in unseen.values()):
        raise ValueError("Public card counts do not match hand size")
    allowed = [{c for c in cards if c.color in slot["colors"] and c.rank in slot["ranks"]} for slot in hand]
    # Preserve a reproducible ordering across processes and Python hash seeds.
    hands = [order for order in dict.fromkeys(permutations(cards))
             if all(c in possible for c, possible in zip(order, allowed))]
    if not hands:
        raise ValueError("No hidden hands satisfy public cards and clues")
    return hands


def _world(view, own):
    """Reconstruct a fresh endgame from one public observation and a hypothetical hand.

    No initialized game's private state enters this constructor. Public events
    are shared read-only; the engine appends new events only to this new list.
    """
    def slot(card, knowledge):
        return Slot(card, set(knowledge["colors"]), set(knowledge["ranks"]))
    game = Game.__new__(Game)
    game.empty_clues = view.get("empty_clues", False)
    game._deck = list(own[len(view["hand"]):])
    ours = [slot(c, k) for c, k in zip(own, view["hand"])]
    theirs = [slot(Card(c["color"], c["rank"]), c["knowledge"]) for c in view["partner"]]
    game._hands = [ours, theirs] if view["seat"] == 0 else [theirs, ours]
    game.fireworks = view["fireworks"].copy()
    game.discard = [Card(**c) for c in view["discard"]]
    game.clues, game.lives = view["clues"], view["lives"]
    game.current, game.turn = view["current"], view["turn"]
    game.final_turns, game.end = view["final_turns"], view["end"]
    game._history = list(view["history"])
    return game


class Endgame:
    def __init__(self, base, worlds=8, partner_mode="last-turn", last_draw=False):
        if type(worlds) is not int or not 0 <= worlds <= 120 or partner_mode not in ("base", "last-turn"):
            raise ValueError("Use 0..120 sampled worlds and base or last-turn partner mode")
        if type(last_draw) is not bool or (last_draw and not worlds):
            raise ValueError("Last-draw search requires a positive world budget")
        self.base, self.worlds, self.partner_mode, self.last_draw = base, worlds, partner_mode, last_draw

    @classmethod
    def load(cls, path):
        with open(path) as source:
            return cls.from_config(json.load(source))

    @classmethod
    def from_config(cls, config):
        if config.get("format") != FORMAT:
            raise ValueError("Unknown endgame model format")
        if config["base"] == "group":
            base = partial(choose, policy="group")
        elif config["base"] == "ranker":
            ranker = config["ranker"]
            weights = tuple(ranker["weights"])
            margin = ranker["margin"]
            if (ranker.get("format") != RANKER_FORMAT or len(weights) != DIM or
                    not all(map(isfinite, weights)) or not isfinite(margin) or margin < 0):
                raise ValueError("Invalid endgame ranker base")
            base = ClueRanker(weights, margin, ranker.get("flexible", False)).choose
        elif config["base"] == "discard":
            from .discard_policy import DiscardPolicy
            base = DiscardPolicy.from_config(config["discard"]).choose
        else:
            raise ValueError("Unknown endgame base")
        return cls(base, config["worlds"], config["partner_mode"], config.get("last_draw", False))

    def choose(self, view):
        if view["final_turns"] == 1:
            return final_action(view)
        baseline = self.base(view)
        search_last_draw = self.last_draw and view["remaining"] == 1
        if (view["final_turns"] != 2 and not search_last_draw) or self.worlds == 0:
            return baseline
        hands = possible_hands(view)
        if len(hands) > self.worlds:
            # A fixed reproducible sample from the public ordering only; opponents
            # never receive this RNG, the searcher's private predictions or the world.
            hands = Random(1171).sample(hands, self.worlds)
        probabilities = _play_probabilities(view)
        partner = self.base if self.partner_mode == "base" else final_action
        best_value, best = -float("inf"), baseline
        for action in (baseline, *(a for a in view["legal"] if a != baseline)):
            value = _immediate_value(view, action, probabilities)
            change = 0
            for hand in hands:
                game = _world(view, hand)
                game.apply(action)
                if not game.over:
                    before = game.score
                    while not game.over:
                        # With one undealt card, hints can delay the final draw.
                        # A continuation uses fixed policies and each mover's view.
                        continuation = partner if game.final_turns == 1 else self.base
                        game.apply(continuation(game.view(game.current)))
                    change += game.score - before
            # The first action's fuse risk is exact even with a small sample.
            value += change / len(hands)
            if value > best_value + 1e-10:
                best_value, best = value, action
        return best


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    bases = p.add_mutually_exclusive_group()
    bases.add_argument("--ranker", type=Path, help="Use an embedded frozen clue ranker as the base")
    bases.add_argument("--discard", type=Path, help="Use an embedded discard policy as the base")
    p.add_argument("--margin", type=float, help="Override the supplied ranker's margin")
    p.add_argument("--worlds", type=int, default=8, help="0 optimizes the last turn only; 120 covers every exhausted-deck world")
    p.add_argument("--last-draw", action="store_true", help="Also search decisions with one undealt card")
    p.add_argument("--partner-mode", choices=("last-turn", "base"), default="last-turn")
    args = p.parse_args()
    if not 0 <= args.worlds <= 120 or (args.last_draw and not args.worlds) or (args.margin is not None and args.ranker is None):
        p.error("Use 0..120 worlds and supply --ranker for a margin override")
    config = {"format": FORMAT, "base": "group", "worlds": args.worlds,
              "partner_mode": args.partner_mode, "last_draw": args.last_draw}
    if args.ranker:
        model = ClueRanker.load(args.ranker, margin=args.margin)
        config.update(base="ranker", ranker={"format": RANKER_FORMAT, "weights": model.weights,
                                             "margin": model.margin, "flexible": model.flexible})
    if args.discard:
        from .discard_policy import DiscardPolicy
        with args.discard.open() as source:
            discard = json.load(source)
        DiscardPolicy.from_config(discard)
        config.update(base="discard", discard=discard)
    write_report(config, args.output)


if __name__ == "__main__":
    main()
