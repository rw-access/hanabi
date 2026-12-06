"""Choose lower-risk discards while retaining the base policy's play and clue decisions.

The conventional chop is the oldest unpainted card. A provably dead card can
replace any proposed discard, even if the dead card was painted. The risk rule
only switches between unpainted slots, preserving intentional protection of
cards that may still contribute. It compares the expected irreversible loss in
the maximum reachable stack height, estimated from literal own-hand marginals.
"""
import argparse
from functools import partial
import json
from math import fsum, isfinite
from pathlib import Path

from .beliefs import hand_beliefs, identity_weights
from .bots import choose
from .clue_ranker import ClueRanker, DIM, FORMAT as RANKER_FORMAT
from .evaluate import write_report
from .group_policy import _public_copies, _replay_marks


FORMAT = "hanabi-discard-policy-v1"


def discard_costs(view):
    """Return (certainly dead, expected lost attainable points) per own slot."""
    copies = _public_copies(view)
    heights = view["fireworks"]
    ceiling = {c: next((r - 1 for r in range(h + 1, 6) if copies[c, r] == 0), 5)
               for c, h in heights.items()}
    costs = []
    for slot in view.get("beliefs") or hand_beliefs(view):
        weights = identity_weights(slot)
        live = [(identity, p) for identity, p in weights.items()
                if heights[identity[0]] < identity[1] <= ceiling[identity[0]]]
        risk = fsum(p * (ceiling[c] - r + 1) for (c, r), p in live if copies[c, r] == 1)
        costs.append((not live, risk))
    return costs


class DiscardPolicy:
    def __init__(self, base, dead_first=True, risk_improvement=0.25):
        if type(dead_first) is not bool:
            raise ValueError("dead_first must be boolean")
        if risk_improvement is not None and (type(risk_improvement) not in (int, float)
                                             or not isfinite(risk_improvement) or risk_improvement < 0):
            raise ValueError("risk_improvement must be null or a nonnegative finite point threshold")
        self.base = base
        self.dead_first = dead_first
        self.risk_improvement = risk_improvement

    @classmethod
    def from_config(cls, config):
        if config.get("format") != FORMAT:
            raise ValueError("Unknown discard model format")
        if config["base"] == "group":
            base = partial(choose, policy="group")
        elif config["base"] == "ranker":
            ranker = config["ranker"]
            weights, margin = tuple(ranker["weights"]), ranker["margin"]
            if (ranker.get("format") != RANKER_FORMAT or len(weights) != DIM or
                    not all(map(isfinite, weights)) or not isfinite(margin) or margin < 0):
                raise ValueError("Invalid embedded clue ranker")
            base = ClueRanker(weights, margin, ranker.get("flexible", False)).choose
        else:
            raise ValueError("Unknown discard base")
        return cls(base, config["dead_first"], config["risk_improvement"])

    @classmethod
    def load(cls, path):
        with open(path) as source:
            return cls.from_config(json.load(source))

    def choose(self, view):
        move = self.base(view)
        if move["type"] != "discard":
            return move
        chosen = move["index"]
        costs = discard_costs(view)
        if costs[chosen][0]:
            return move
        if self.dead_first:
            for slot, (dead, _) in enumerate(costs):
                if dead:
                    return {"type": "discard", "index": slot}
        if self.risk_improvement is not None:
            marks = _replay_marks(view["history"])[view["seat"]]
            if not marks[chosen].painted:
                best = min((i for i, mark in enumerate(marks) if not mark.painted),
                           key=lambda i: costs[i][1])
                if costs[best][1] + self.risk_improvement < costs[chosen][1]:
                    return {"type": "discard", "index": best}
        return move


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ranker", type=Path, help="Embed a frozen clue ranker as the base policy")
    p.add_argument("--margin", type=float, help="Override the embedded ranker's margin")
    p.add_argument("--dead-first", action=argparse.BooleanOptionalAction, default=True)
    risk = p.add_mutually_exclusive_group()
    risk.add_argument("--risk-improvement", type=float, default=.25,
                      help="Minimum expected reduction in irrecoverable points to switch unpainted slots")
    risk.add_argument("--dead-only", action="store_true", help="Disable switching based on probabilistic risk")
    args = p.parse_args()
    if args.margin is not None and args.ranker is None:
        p.error("Supply --ranker when overriding its margin")
    if args.dead_only and not args.dead_first:
        p.error("--dead-only requires --dead-first")
    config = {"format": FORMAT, "base": "group", "dead_first": args.dead_first,
              "risk_improvement": None if args.dead_only else args.risk_improvement}
    try:
        if args.ranker:
            ranker = ClueRanker.load(args.ranker, margin=args.margin)
            config.update(base="ranker", ranker={"format": RANKER_FORMAT, "margin": ranker.margin,
                                                 "weights": ranker.weights, "flexible": ranker.flexible})
        DiscardPolicy.from_config(config)
        write_report(config, args.output)
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
