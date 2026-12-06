"""Search truthful endgame actions under a frozen slot-code receiver.

With zero undealt cards the multiset in our hand is public. Enumerate its
possible ordered assignments. A final slot-code actor's choice depends on
the remaining *multiset* of the visible hand and on the revealed root event.
Consequently one simulation per root move and revealed identity suffices.

With a few undealt cards, use the same physically feasible hidden hand
and draw-order samples for all candidate moves. Compare full terminal scores
after fixed-policy continuations. The literal law is exact; optional receiver
likelihoods are a learned approximation to the additional clue information.
"""

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
from itertools import permutations
import json
from math import isfinite, sqrt
from pathlib import Path
from random import Random

from .beliefs import hand_beliefs
from .endgame import _world
from .evaluate import write_report
from .game import Card
from .group_policy import _identity, _public_copies
from .protocol import _ceilings, _decode, _discard_target, _history, _honest_queue
from .protocol_retention import CARDS, INDEX, _certified


FORMAT = "hanabi-slot-terminal-planner-v1"
PHYSICAL_CARDS = tuple(Card(*k) for k in CARDS)


def _factors(view, policy, law):
    counts = _public_copies(view)
    for c in view["partner"]:
        counts[_identity(c)] -= 1
    hidden = [INDEX[k] for k in CARDS for _ in range(counts[k])]
    if len(hidden) != len(view["hand"]) + view["remaining"] or min(counts.values()) < 0:
        raise ValueError("Invalid terminal hand multiplicities")
    literal = view.get("beliefs") or hand_beliefs(view)
    prior = literal if law == "literal" else _certified(view, policy.base.code)
    probs = prior
    if law == "receiver" and policy.retention is not None:
        probs = policy.retention.condition(view, policy.base.code)[0]["beliefs"]
        if not policy.retention.use_certified:
            prior = literal
    weight = []
    for b, updated in zip(prior, probs):
        denom = dict(zip(b["possible"], b["probabilities"]))
        weight.append(
            {n: p / denom[n] for n, p in zip(updated["possible"], updated["probabilities"]) if n in denom}
        )
    return hidden, weight


def _assignments(view, policy, law):
    if view["remaining"] not in (0, 1, 2) or (view["remaining"] == 0 and view["final_turns"] != 2):
        raise ValueError("Enumerate at most two undealt cards or the empty-deck penultimate turn")
    hidden, weight = _factors(view, policy, law)
    outcomes = []
    for assignment in dict.fromkeys(permutations(hidden)):
        mass = 1.0
        for support, n in zip(weight, assignment):
            mass *= support.get(n, 0.0)
        if mass > 0:
            outcomes.append((tuple(PHYSICAL_CARDS[n] for n in assignment), mass))
    if not outcomes:
        raise ValueError("No terminal hand fits the observed cards and clues")
    total = sum(p for _, p in outcomes)
    return [(hand, p / total) for hand, p in outcomes]


def _actions(view, model, natural, worlds):
    code = model.base.code
    heights = view["fireworks"]
    partner = view["partner"]
    cap = _ceilings(view, _public_copies(view))
    marks = _history(view, code)[view["seat"]] if code.discard_signal else None
    actions = [natural]
    for m in view["legal"]:
        if m == natural:
            continue
        kind = m["type"]
        if kind == "play":
            if not any(hand[m["index"]].rank == heights[hand[m["index"]].color] + 1 for hand, _ in worlds):
                continue
        elif kind == "hint":
            touched = tuple(i for i, c in enumerate(partner) if c[m["kind"]] == m["value"])
            means, slots = _decode(code, m, touched, len(partner), view["turn"], heights)
            if means == "play" and not _honest_queue(partner, slots, heights):
                continue
            if means == "discard" and any(
                heights[partner[i]["color"]] < partner[i]["rank"] <= cap[partner[i]["color"]] for i in slots
            ):
                continue
        elif marks is not None:
            target = _discard_target(code, m["index"], marks, len(partner), view["turn"])
            if target is not None and not _honest_queue(partner, (target,), heights):
                continue
        actions.append(m)
    return actions


def _score(view, hand, move, frozen):
    game = _world(view, hand)
    game.apply(move)
    if not game.over:
        game.apply(frozen.choose(game.view(game.current)))
    if not game.over:
        raise RuntimeError("Terminal planner exceeded two turns")
    return game.score


def _limited_actions(view, model, natural, worlds, limit):
    actions = _actions(view, model, natural, worlds)
    if len(actions) <= limit:
        return actions
    heights = view["fireworks"]
    cap = _ceilings(view, _public_copies(view))
    partner = view["partner"]

    def priority(move):
        kind = move["type"]
        if kind == "hint":
            hits = tuple(i for i, c in enumerate(partner) if c[move["kind"]] == move["value"])
            meaning, slots = _decode(model.base.code, move, hits, len(partner), view["turn"], heights)
            fresh = sum(
                len(partner[i]["knowledge"]["ranks" if move["kind"] == "rank" else "colors"]) > 1
                for i in hits
            )
            return 1.1 * (meaning == "play") + 0.10 * len(slots) + 0.08 * fresh
        i = move["index"]
        if kind == "play":
            return sum(p for hand, p in worlds if hand[i].rank == heights[hand[i].color] + 1)
        return sum(p for hand, p in worlds if not heights[hand[i].color] < hand[i].rank <= cap[hand[i].color])

    ranked = sorted(actions[1:], key=priority, reverse=True)
    # All three action types can matter when drawing the last card changes
    # the end time. Include their best options before more of one type.
    head = []
    tail = []
    types = set()
    for move in ranked:
        (tail if move["type"] in types else head).append(move)
        types.add(move["type"])
    return [natural, *(head + tail)[: limit - 1]]


def _public_rng(view):
    key = json.dumps(
        (view["seat"], view["turn"], view["history"], view["hand"], view["partner"]),
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))


def _sample(view, worlds, budget):
    if len(worlds) <= budget:
        return worlds, True
    rng = _public_rng(view)
    picked = Counter(rng.choices([h for h, p in worlds], weights=[p for h, p in worlds], k=budget))
    return [(hand, n / budget) for hand, n in picked.items()], False


def _draw_worlds(hidden, slot_weights, budget, rng):
    """Independent joint samples, weighted by physical copies and the slot likelihood factors."""
    copies = Counter(hidden)
    cards = tuple(sorted(copies))
    initial = tuple(copies[k] for k in cards)
    size = len(slot_weights)

    @lru_cache(maxsize=None)
    def choices(i, counts):
        children = []
        masses = []
        for j, k in enumerate(cards):
            factor = slot_weights[i].get(k, 0.0)
            if not counts[j] or not factor:
                continue
            tail = counts[:j] + (counts[j] - 1,) + counts[j + 1 :]
            rest = sum(choices(i + 1, tail)[1]) if i + 1 < size else 1.0
            mass = counts[j] * factor * rest
            if mass:
                children.append((k, tail))
                masses.append(mass)
        return children, masses

    sampled = Counter()
    if not choices(0, initial)[0]:
        raise ValueError("No joint hand satisfies the observed cards and clues")
    for _ in range(budget):
        hand = []
        counts = initial
        for i in range(size):
            children, masses = choices(i, counts)
            k, counts = rng.choices(children, weights=masses, k=1)[0]
            hand.append(PHYSICAL_CARDS[k])
        deck = [PHYSICAL_CARDS[k] for k, n in zip(cards, counts) for _ in range(n)]
        rng.shuffle(deck)
        sampled[tuple(hand + deck)] += 1
    return [(h, n / budget) for h, n in sampled.items()]


def _finish(view, hand, move, frozen):
    game = _world(view, hand)
    game.apply(move)
    # At most eight starting clues and one replenished clue per draw,
    # plus the remaining draws and two final turns. The root has acted.
    for _ in range(2 * view["remaining"] + 9):
        if game.over:
            return game.score
        game.apply(frozen.choose(game.view(game.current)))
    if not game.over:
        raise RuntimeError("Rollout exceeded the remaining token, draw and countdown budget")
    return game.score


class TerminalPlanner:
    def __init__(self, frozen, data):
        if data["format"] != FORMAT or data["law"] not in ("literal", "certified", "receiver"):
            raise ValueError("Unknown terminal planner")
        margin = data["margin"]
        if not isfinite(margin) or margin < 0:
            raise ValueError("Invalid terminal improvement margin")
        self.law, self.margin, self.frozen = data["law"], margin, frozen
        self.max_remaining = data.get("max_remaining", 0)
        self.worlds = data.get("worlds", 12)
        self.limit = data.get("actions", 6)
        self.z = data.get("z", 0.75)
        self.early_margin = data.get("early_margin", 0.10)
        if (
            type(self.max_remaining) is not int
            or self.max_remaining not in (0, 1, 2, 3, 4)
            or type(self.worlds) is not int
            or not 1 <= self.worlds <= 64
            or type(self.limit) is not int
            or not 2 <= self.limit <= 12
            or not isfinite(self.z)
            or self.z < 0
            or not isfinite(self.early_margin)
            or self.early_margin < 0
        ):
            raise ValueError("Invalid rollout planning budget")

    def values(self, view, natural):
        worlds = _assignments(view, self.frozen, self.law)
        actions = _actions(view, self.frozen, natural, worlds)
        values = []
        for action in actions:
            # Ordering of the other hand cannot affect the frozen receiver's
            # last action: its play certificates, corrected own marginals, and
            # immediate score all depend on the multiset and the public event.
            by_reveal = {}
            masses = Counter()
            for hand, p in worlds:
                reveal = None if action["type"] == "hint" else hand[action["index"]]
                masses[reveal] += p
                by_reveal.setdefault(reveal, hand)
            value = sum(p * _score(view, by_reveal[k], action, self.frozen) for k, p in masses.items())
            values.append((action, value))
        return values

    def sampled(self, view, natural):
        if view["remaining"] <= 2:
            worlds = _assignments(view, self.frozen, self.law)
            sample, exact = _sample(view, worlds, self.worlds)
        else:
            hidden, factors = _factors(view, self.frozen, self.law)
            sample = _draw_worlds(hidden, factors, self.worlds, _public_rng(view))
            worlds, exact = sample, False
        actions = _limited_actions(view, self.frozen, natural, worlds, self.limit)
        reference = [_finish(view, h, natural, self.frozen) for h, _ in sample]
        best, value = natural, self.early_margin
        for move in actions[1:]:
            differences = [
                (_finish(view, h, move, self.frozen) - score, p) for (h, p), score in zip(sample, reference)
            ]
            gain = sum(d * p for d, p in differences)
            if not exact and self.worlds > 1:
                # A conservative heuristic for choosing among multiple noisy estimates.
                variance = sum(p * (d - gain) ** 2 for d, p in differences)
                gain -= self.z * sqrt(variance / (self.worlds - 1))
            if gain > value + 1e-10:
                best, value = move, gain
        return best

    def choose(self, view, natural):
        if 0 < view["remaining"] <= self.max_remaining:
            return self.sampled(view, natural)
        if view["final_turns"] != 2 or view["remaining"]:
            return natural
        rows = self.values(view, natural)
        best, value = max(rows, key=lambda row: row[1])
        return best if value > rows[0][1] + self.margin + 1e-10 else natural


def configure(initial, law, margin, max_remaining=0, worlds=12, actions=6, z=0.75, early_margin=0.10):
    from .protocol_value import ProtocolValue

    raw = Path(initial).read_bytes()
    data = json.loads(raw)
    if "terminal_planner" in data:
        raise ValueError("Use a checkpoint without a terminal planner")
    cfg = {
        "format": FORMAT,
        "law": law,
        "margin": margin,
        "max_remaining": max_remaining,
        "parent_sha256": hashlib.sha256(raw).hexdigest(),
    }
    if max_remaining:
        cfg.update(worlds=worlds, actions=actions, z=z, early_margin=early_margin)
    TerminalPlanner(ProtocolValue.load(initial), cfg)
    data["terminal_planner"] = cfg
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--law", choices=("literal", "certified", "receiver"), default="receiver")
    p.add_argument("--margin", type=float, default=0.025)
    p.add_argument("--max-remaining", type=int, choices=(0, 1, 2, 3, 4), default=0)
    p.add_argument("--worlds", type=int, default=12)
    p.add_argument("--actions", type=int, default=6)
    p.add_argument("--z", type=float, default=0.75)
    p.add_argument("--early-margin", type=float, default=0.10)
    a = p.parse_args()
    if a.output.exists():
        p.error("Choose a new output file")
    args = vars(a)
    output = args.pop("output")
    write_report(configure(**args), output)


if __name__ == "__main__":
    main()
