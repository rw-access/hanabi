"""Infer a saved slot's identity from the agreed meaning of the sender's action.

An honest play signal restricts the true card to the set that was playable
when the command took effect. A save is weaker evidence: learn how much its
recipient's odds of holding a last useful copy increase in that context.
Only offline calibration reads the private target hand.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
import hashlib
import json
from math import exp, isfinite, log
from pathlib import Path
from random import Random

from .arena import MAX_TURNS
from .beliefs import _marginal_weights, hand_beliefs
from .evaluate import write_report
from .game import COLORS, COPIES, MAX_CLUES, RANKS, Game
from .group_policy import _identity, _public_copies
from .protocol import _ceilings, _decode, _history
from .protocol_value import ProtocolValue


FORMAT = "hanabi-slot-retention-v1"
CARDS = tuple((c, r) for c in COLORS for r in RANKS)
INDEX = {k: i for i, k in enumerate(CARDS)}
GROUPS = 16
BINS = 100


def _signalled(view, code):
    """Associate a current slot with a publicly decoded earlier hold."""
    seat = view["seat"]
    evidence = [None] * 5
    heights = dict.fromkeys(COLORS, 0)
    copies = {k: COPIES[k[1]] for k in CARDS}
    clues, draws = MAX_CLUES, 40
    for turn, event in enumerate(view["history"]):
        actor = event["player"]
        kind = event["type"]
        if kind == "hint":
            if actor != seat:
                touched = event["matched"]
                message, slots = _decode(code, event, touched, len(evidence), turn, heights)
                if message == "save":
                    caps = _ceilings({"fireworks": heights}, copies)
                    possible = frozenset(
                        INDEX[c, r] for c, r in CARDS if heights[c] < r <= caps[c] and copies[c, r] == 1
                    )
                    for i in slots:
                        # A sender at the token cap may be forced to spend a
                        # clue even when none of the indicated cards is useful.
                        group = (
                            8 * (clues < MAX_CLUES) + 4 * (len(slots) == 1) + 2 * (i in touched) + (i == 0)
                        )
                        # Prefer a discretionary, single-card hold over a later
                        # compulsory/filler message touching several slots.
                        if evidence[i] is None or group // 4 >= evidence[i][0] // 4:
                            evidence[i] = group, possible
            clues -= 1
            continue
        card = _identity(event["card"])
        copies[card] -= 1
        if actor == seat:
            evidence.pop(event["index"])
            if draws:
                evidence.append(None)
        if draws:
            draws -= 1
        if kind == "discard":
            clues += 1
        elif event["success"]:
            heights[card[0]] = card[1]
            if card[1] == 5:
                clues = min(MAX_CLUES, clues + 1)
    return evidence


def _certified(view, code):
    """Exact physical-copy marginals with each still-held truthful play constraint."""
    literal = view.get("beliefs") or hand_beliefs(view)
    marks = _history(view, code)[view["seat"]]
    if not any(mark.play for mark in marks):
        return literal
    allowed = [0] * len(CARDS)
    narrowed = False
    for i, (b, mark) in enumerate(zip(literal, marks)):
        compatible = [n for n in b["possible"] if CARDS[n] in mark.play]
        support = compatible or b["possible"]
        narrowed |= len(support) < len(b["possible"])
        for n in support:
            allowed[n] |= 1 << i
    if not narrowed:
        return literal
    copies = _public_copies(view)
    for card in view["partner"]:
        copies[_identity(card)] -= 1
    try:
        rows = _marginal_weights(tuple(copies[k] for k in CARDS), tuple(allowed), len(literal))
    except ValueError:
        # An unfamiliar teammate can give a clue inconsistent with this code.
        return literal
    out = []
    for row in rows:
        total = sum(row)
        support = [n for n, w in enumerate(row) if w]
        out.append({"possible": support, "probabilities": [row[n] / total for n in support]})
    return out


def _probability(belief, subset):
    return sum(p for n, p in zip(belief["possible"], belief["probabilities"]) if n in subset)


class Retention:
    def __init__(self, multipliers, play_threshold, exponent=1.0, use_certified=True):
        if (
            len(multipliers) != GROUPS
            or not all(isfinite(x) and x > 0 for x in multipliers)
            or not 0.5 <= play_threshold <= 1
            or type(use_certified) is not bool
            or not isfinite(exponent)
            or not 0 <= exponent <= 4
        ):
            raise ValueError("Invalid receiver calibration")
        self.multipliers = tuple(x**exponent for x in multipliers)
        self.play_threshold, self.use_certified = play_threshold, use_certified
        self.omission = None

    @classmethod
    def from_dict(cls, d):
        if d["format"] != FORMAT:
            raise ValueError("Unknown receiver calibration format")
        model = cls(
            d["multipliers"], d["play_threshold"], d.get("exponent", 1.0), d.get("use_certified", True)
        )
        if "omission" in d:
            from .protocol_omission import Omission

            model.omission = Omission(d["omission"])
        return model

    def condition(self, view, code):
        evidence = _signalled(view, code)
        beliefs = _certified(view, code) if self.use_certified else view.get("beliefs") or hand_beliefs(view)
        out = []
        for b, item in zip(beliefs, evidence):
            if item is None:
                out.append(b)
                continue
            group, subset = item
            weights = [
                p * (self.multipliers[group] if n in subset else 1)
                for n, p in zip(b["possible"], b["probabilities"])
            ]
            total = sum(weights)
            out.append({"possible": b["possible"], "probabilities": [p / total for p in weights]})
        conditioned = {**view, "beliefs": out}
        if self.omission is not None:
            conditioned = self.omission.condition(conditioned, code)
        return conditioned, evidence

    def play(self, view, evidence, chosen):
        if chosen["type"] == "play" or view["lives"] < 2 or self.play_threshold >= 1:
            return chosen
        playable = {INDEX[c, h + 1] for c, h in view["fireworks"].items() if h < 5}
        best, value = chosen, self.play_threshold
        for i, (b, item) in enumerate(zip(view["beliefs"], evidence)):
            if item is None and not (
                self.omission and self.omission.play_all and chosen["type"] == "discard"
            ):
                continue
            prob = _probability(b, playable)
            if prob > value:
                best, value = {"type": "play", "index": i}, prob
        return best


def _record(index, *, policy, seed, empty_clues):
    import numpy as np

    rng = Random(f"{FORMAT}/{seed}/{index}")
    game = Game(rng.getrandbits(63) | (1 << 63), empty_clues=empty_clues)
    hist = np.zeros((GROUPS, BINS, 2), dtype=np.int32)
    while not game.over and game.turn < MAX_TURNS:
        v = game.view(game.current)
        action = policy.choose(v)
        # A random pre-decision subsample of complete trajectories suffices.
        if rng.randrange(3) == 0:
            evidence = _signalled(v, policy.base.code)
            if any(evidence):
                own = game.training_hand(game.current)
                beliefs = _certified(v, policy.base.code)
                for i, (b, item) in enumerate(zip(beliefs, evidence)):
                    if item is None:
                        continue
                    group, subset = item
                    prior = _probability(b, subset)
                    if 1e-9 < prior < 1 - 1e-9:
                        label = int(INDEX[_identity(own[i])] in subset)
                        hist[group, min(int(prior * BINS), BINS - 1), label] += 1
        game.apply(action)
    if not game.over:
        raise RuntimeError("Receiver calibration exceeded turn limit")
    return index, game.turn, hist


def train(initial, deals, seed, workers, empty_clues, play_threshold=None, exponent=None, refit=False):
    import numpy as np

    if deals < 10 or workers < 1:
        raise ValueError("Use at least ten deals and a positive worker count")
    raw = Path(initial).read_bytes()
    data = json.loads(raw)
    original = data.get("retention", {})
    if bool(original) != refit:
        raise ValueError("Use --refit exactly when recalibrating an existing receiver")
    if play_threshold is None:
        play_threshold = original.get("play_threshold", 0.9)
    if exponent is None:
        exponent = original.get("exponent", 1.0)

    run = partial(_record, policy=ProtocolValue.load(initial), seed=seed, empty_clues=empty_clues)
    hist = np.zeros((2, GROUPS, BINS, 2))
    turns = 0
    with ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        for index, n, h in pool.map(run, range(deals), chunksize=8) if pool else map(run, range(deals)):
            turns += n
            hist[int(index % 10 == 9)] += h
    prior = (np.arange(BINS) + 0.5) / BINS

    def posterior(log_odds):
        odds = exp(log_odds)
        return odds * prior / (1 - prior + odds * prior)

    def logloss(h, p):
        return -float((h[:, 1] @ np.log(p)) + (h[:, 0] @ np.log1p(-p)))

    weights = []
    before = after = 0.0
    for g, (h, val) in enumerate(zip(hist[0], hist[1])):
        total = h.sum(axis=1)
        lo, hi = -log(64), log(64)
        for _ in range(36):
            m = (lo + hi) / 2
            # Shrink the fitted log odds toward zero for sparse groups.
            if total @ posterior(m) + 10 * m > h[:, 1].sum():
                hi = m
            else:
                lo = m
        weights.append(exp((lo + hi) / 2))
        previous_log_odds = log(original["multipliers"][g]) * original.get("exponent", 1.0) if refit else 0.0
        before += logloss(val, posterior(previous_log_odds))
        after += logloss(val, posterior((lo + hi) / 2 * exponent))

    validation = hist[1].sum()
    if not validation:
        raise ValueError("No held-out uncertain saved slots")
    data["retention"] = {
        "format": FORMAT,
        "multipliers": weights,
        "play_threshold": play_threshold,
        "exponent": exponent,
        "use_certified": original.get("use_certified", True),
        "training": {
            "deals": deals,
            "seed": seed,
            "empty_clues": empty_clues,
            "fit_rows": int(hist[0].sum()),
            "holdout_rows": int(validation),
            "literal_logloss": before / validation,
            "conditioned_logloss": after / validation,
            "environment_actions": turns,
            "parent_sha256": hashlib.sha256(raw).hexdigest(),
        },
    }
    if refit:
        stats = data["retention"]["training"]
        stats["previous_receiver_logloss"] = stats.pop("literal_logloss")
        stats["refit"] = True
        if "omission" in original:
            data["retention"]["omission"] = original["omission"]
    Retention.from_dict(data["retention"])

    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--deals", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--empty-clues", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--refit", action="store_true")
    p.add_argument("--play-threshold", type=float)
    p.add_argument("--exponent", type=float)
    args = vars(p.parse_args())
    out = args.pop("output")
    if out.exists():
        p.error("Choose a new output file")
    data = train(**args)
    write_report(data, out)
    print(json.dumps(data["retention"]), flush=True)


if __name__ == "__main__":
    main()
