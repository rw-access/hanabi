"""Bounded paired terminal rollouts with up to eight undealt cards.

Every candidate sees the same sampled complete worlds. Their conditional law
uses literal clues, visible cards and deck multiplicities. The real private game
never enters inference. One branch changes the first action, then follows a fixed
policy from each subsequent actor's legal observation.
"""
import argparse
from collections import Counter
from functools import lru_cache
import json
from math import factorial, isfinite, sqrt
from pathlib import Path
from random import Random
from statistics import mean, stdev

from .bots import choose
from .endgame import Endgame, _immediate_value, _play_probabilities, _world, final_action
from .evaluate import write_report
from .game import COLORS, COPIES, RANKS, Card
from .group_policy import _replay_marks


FORMAT = "hanabi-late-search-v1"
PARTNERS = ("self", "group", "lantern", "spark", "adaptive", "literal")
MAX_REMAINING = 8


class WorldSampler:
    """Unrank uniform permutations of distinct physical copies consistent with clues."""

    def __init__(self, view, trust_focus=False):
        rem = view["remaining"]
        if type(rem) is not int or not 0 <= rem <= MAX_REMAINING:
            raise ValueError(f"World sampler requires at most {MAX_REMAINING} undealt cards")
        counts = Counter({Card(c, r): COPIES[r] for c in COLORS for r in RANKS})
        for color, height in view["fireworks"].items():
            counts.subtract(Card(color, rank) for rank in range(1, height + 1))
        for visible in (view["discard"], view["partner"]):
            counts.subtract(Card(card["color"], card["rank"]) for card in visible)
        self.cards = list(counts.elements())
        hand = view["hand"]
        if len(self.cards) != len(hand) + rem or any(n < 0 for n in counts.values()):
            raise ValueError("Visible counts do not describe a valid hidden hand and deck")
        allowed = [sum(1 << i for i, card in enumerate(self.cards)
                       if card.color in slot["colors"] and card.rank in slot["ranks"]) for slot in hand]
        literal = allowed.copy()
        if trust_focus:
            marks = _replay_marks(view["history"])[view["seat"]]
            for i, mark in enumerate(marks):
                if mark.play:
                    matches = sum(1 << j for j, c in enumerate(self.cards) if (c.color, c.rank) in mark.play)
                    allowed[i] = (allowed[i] & matches) or allowed[i]
        count = len(self.cards)
        self.full = (1 << count) - 1
        self.allowed = allowed

        @lru_cache(maxsize=None)
        def ways(mask):
            slot = count - mask.bit_count()
            if slot >= len(allowed):
                return factorial(mask.bit_count())
            available = mask & allowed[slot]
            total = 0
            while available:
                bit = available & -available
                total += ways(mask ^ bit)
                available ^= bit
            return total
        self.ways = ways
        self.total = ways(self.full)
        if not self.total and allowed != literal:
            # The sender may use another convention. Preserve the literal posterior
            # if its positive focus assumptions are jointly impossible.
            allowed[:] = literal
            ways.cache_clear()
            self.total = ways(self.full)
        if not self.total:
            raise ValueError("No joint worlds satisfy the visible cards and clues")

    def play_probabilities(self, heights):
        """Exact slot marginals under the same conditioned law used for rollouts."""
        playable = sum(1 << i for i, c in enumerate(self.cards) if heights[c.color] + 1 == c.rank)
        prefix = {self.full: 1}
        probabilities = []
        for eligible in self.allowed:
            next_prefix = Counter()
            successful = 0
            for mask, count in prefix.items():
                available = mask & eligible
                while available:
                    bit = available & -available
                    after = mask ^ bit
                    n = self.ways(after)
                    if n:
                        next_prefix[after] += count
                        if bit & playable:
                            successful += count * n
                    available ^= bit
            probabilities.append(successful / self.total)
            prefix = next_prefix
        return probabilities

    def unrank(self, rank):
        if not 0 <= rank < self.total:
            raise ValueError("World rank outside posterior support")
        result, mask = [], self.full
        while mask:
            available = mask if len(result) >= len(self.allowed) else mask & self.allowed[len(result)]
            while available:
                bit = available & -available
                n = self.ways(mask ^ bit)
                if rank < n:
                    result.append(self.cards[bit.bit_length() - 1])
                    mask ^= bit
                    break
                rank -= n
                available ^= bit
        # The suffix is the simulated engine's deck storage order (last draws first).
        return tuple(result)

    def sample(self, budget, rng):
        ranks = rng.sample(range(self.total), min(budget, self.total))
        return [self.unrank(rank) for rank in ranks]


def _candidates(view, natural, probs, limit):
    # A small budget covers the baseline, a literal gamble, and familiar heuristic
    # alternatives. A full budget considers every legal root move in engine order.
    legal = view["legal"]
    if len(legal) <= limit:
        return [natural] + [a for a in legal if a != natural]
    best_play = max((a for a in legal if a["type"] == "play"), key=lambda a: probs[a["index"]])
    candidates = [natural]

    def add(move):
        if len(candidates) < limit and move not in candidates:
            candidates.append(move)

    if probs[best_play["index"]] > 0:
        add(best_play)
    for policy in ("adaptive", "lantern", "group"):
        if len(candidates) >= limit:
            break
        add(choose(view, policy))
    # Include a fresh discard, then productive, possibly multi-card clues. Clues
    # that name a playable card or reduce many slot domains are considered first.
    for move in legal:
        if move["type"] == "discard":
            add(move)
            break

    def clue_value(move):
        key = "colors" if move["kind"] == "color" else "ranks"
        fresh_play = new_information = 0
        for card in view["partner"]:
            old = card["knowledge"][key]
            match = card[move["kind"]] == move["value"]
            removed = len(old) - 1 if match else int(move["value"] in old)
            new_information += removed
            fresh_play += bool(match and removed and card["rank"] == view["fireworks"][card["color"]] + 1)
        return fresh_play, new_information

    if len(candidates) < limit:
        hints = (a for a in legal if a["type"] == "hint")
        for move in sorted(hints, key=clue_value, reverse=True):
            add(move)
    return candidates


def _continuation(game, root_seat, base, partner):
    if game.current != root_seat and partner != "self":
        return choose(game.view(game.current), partner)
    view = game.view(game.current)
    return final_action(view) if game.final_turns == 1 else base(view)


def branch_value(view, world, action, exact_immediate, base, partner):
    game = _world(view, world)
    game.apply(action)
    realized = game.score
    # At most rem draws, rem additional clues from draws, eight banked clues
    # and the two countdown turns. This holds even if both players keep hinting.
    turn_limit = view["turn"] + 2 * view["remaining"] + 10
    while not game.over:
        if game.turn >= turn_limit:
            raise RuntimeError("Late rollout exceeded its terminal bound")
        game.apply(_continuation(game, view["seat"], base, partner))
    # Terminal return with a control variate: take exact conditional expectation
    # of the first action, paired Monte Carlo for its subsequent score change.
    return exact_immediate + game.score - realized


class LateSearch:
    def __init__(self, base, cards=2, worlds=4, actions=4, margin=.20, stderr=.5, partner="self", trust_focus=False):
        if (type(cards) is not int or not 2 <= cards <= MAX_REMAINING or type(worlds) is not int or not 1 <= worlds <= 32
                or type(actions) is not int or not 2 <= actions <= 20):
            raise ValueError(f"Use 2..{MAX_REMAINING} cards, 1..32 worlds and 2..20 candidate actions")
        if type(trust_focus) is not bool:
            raise ValueError("trust_focus must be a boolean")
        self.trust_focus = trust_focus
        if not all(type(x) in (int, float) and isfinite(x) and x >= 0 for x in (margin, stderr)):
            raise ValueError("Use finite nonnegative margin and stderr multiplier")
        if partner not in PARTNERS:
            raise ValueError("Choose self or a fixed supported partner")
        self.base, self.cards, self.worlds, self.actions = base, cards, worlds, actions
        self.margin, self.stderr, self.partner = margin, stderr, partner

    @classmethod
    def load(cls, path):
        with open(path) as source:
            cfg = json.load(source)
        if cfg["format"] != FORMAT:
            raise ValueError("Unknown late search format")
        return cls(Endgame.from_config(cfg["base"]), **cfg["search"])

    def choose(self, view):
        natural = self.base.choose(view)
        if not 2 <= view["remaining"] <= self.cards:
            return natural
        sampler = WorldSampler(view, self.trust_focus)
        worlds = sampler.sample(self.worlds, Random(178319 + view["turn"]))
        probs = sampler.play_probabilities(view["fireworks"]) if self.trust_focus else _play_probabilities(view)
        moves = _candidates(view, natural, probs, self.actions)
        best = natural
        best_gain = self.margin
        baseline = None
        for move in moves:
            immediate = _immediate_value(view, move, probs)
            values = [branch_value(view, world, move, immediate, self.base.base, self.partner) for world in worlds]
            if baseline is None:
                baseline = values
                continue
            deltas = [a - b for a, b in zip(values, baseline)]
            gain = mean(deltas)
            if self.stderr and len(worlds) < sampler.total:
                if len(deltas) < 2:
                    continue
                # Finite population correction for distinct sampled physical orderings.
                scale = sqrt((sampler.total - len(deltas)) / sampler.total / len(deltas))
                gain -= self.stderr * stdev(deltas) * scale
            if gain > best_gain + 1e-10:
                best, best_gain = move, gain
        return best


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True, help="Frozen Endgame config with any supported base")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cards", type=int, default=2)
    p.add_argument("--worlds", type=int, default=4)
    p.add_argument("--actions", type=int, default=4)
    p.add_argument("--margin", type=float, default=.2)
    p.add_argument("--stderr", type=float, default=.5, help="Penalty in paired Monte Carlo standard errors")
    p.add_argument("--partner", choices=PARTNERS, default="self")
    p.add_argument("--trust-focus", action="store_true", help="condition hidden worlds on plausible Group play signals")
    a = p.parse_args()
    try:
        with a.base.open() as source:
            base = json.load(source)
        config = dict(cards=a.cards, worlds=a.worlds, actions=a.actions, margin=a.margin,
                      stderr=a.stderr, partner=a.partner, trust_focus=a.trust_focus)
        LateSearch(Endgame.from_config(base), **config)
        write_report({"format": FORMAT, "base": base, "search": config}, a.output)
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
