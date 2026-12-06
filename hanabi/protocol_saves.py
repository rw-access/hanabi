"""Learn overrides when the partner may discard an unprotected last useful copy.

A slot code receiver's discard preference is uncertain: it sees different
cards from the giver. Approximate its choice with its public literal domains,
copy counts, and the common protocol marks. Train point gains from actual
paired terminal continuations, including positions outside imminent threats.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
import hashlib
import json
from math import exp, isfinite
from pathlib import Path
from random import Random

from .arena import MAX_TURNS
from .evaluate import write_report
from .game import Game
from .group_policy import _identity, _narrow, _possibilities, _public_copies
from .protocol import _ceilings, _decode, _discard_values, _history, _play_options
from .protocol_value import ProtocolValue, _option_rows, _continuation

FORMAT = "hanabi-protocol-save-override-v1"
COLUMNS = (
    "play",
    "discard",
    "send_play",
    "send_save",
    "send_discard",
    "save_ceiling",
    "reduce_ceiling",
    "reduce_five_risk",
    "saves_five",
    "new_plays",
    "possible_play",
    "own_dead",
    "own_ceiling_loss",
    "adds_safe_play",
    "literal_information",
    "protect_other",
    "target_urgency",
    "replaces_known_play",
)
CONTEXT = ("always", "scarce", "late", "near_play", "high_threat")
DIM = 1 + len(COLUMNS) * len(CONTEXT)


def _prob_discard(values):
    peak = max(values)
    weights = [exp(3 * (x - peak)) for x in values]
    total = sum(weights)
    return [x / total for x in weights]


def _state(view, base):
    if view["clues"] == 0 or view["final_turns"] is not None:
        return None
    heights = view["fireworks"]
    copies = _public_copies(view)
    partner = view["partner"]
    cap = _ceilings(view, copies)
    costs = [
        cap[c] - r + 1 if heights[c] < r <= cap[c] and copies[c, r] == 1 else 0
        for c, r in map(_identity, partner)
    ]
    if not any(costs):
        return None
    marks = _history(view, base.code)[1 - view["seat"]]
    their = [{k: copies[k] for k in _possibilities(card["knowledge"], copies)} for card in partner]
    playable = {(c, h + 1) for c, h in heights.items() if h < 5}
    ready = _play_options(their, marks, playable)
    # Permit some labelled controls even if partner already has a play.
    pressure = 0.10 if ready else 1.0
    scores = _discard_values(their, marks, view, base.code, copies, cap)
    probs = _prob_discard(scores)
    risk = [p * c * pressure for p, c in zip(probs, costs)]
    five_risk = sum(v for i, v in enumerate(risk) if partner[i]["rank"] == 5)
    near = any(c and partner[i]["rank"] <= heights[partner[i]["color"]] + 2 for i, c in enumerate(costs))
    return marks, their, playable, copies, cap, ready, risk, five_risk, near, costs


def _features(view, base, move, old, s):
    marks, their, playable, copies, cap, ready, risk, five_risk, _, costs = s
    partner = view["partner"]
    x = [*old[:5], 0.0, 0.0, 0.0, 0.0, old[14], old[6], old[7], old[8], old[17], old[18], 0.0, 0.0, 0.0]
    x[17] = bool(old[0])
    if move["type"] != "hint":
        return x
    hits = [i for i, c in enumerate(partner) if c[move["kind"]] == move["value"]]
    kind, slots = _decode(base.code, move, hits, len(partner), view["turn"], view["fireworks"])
    narrowed = [{k: copies[k] for k in _narrow(set(w), move, i in hits)} for i, w in enumerate(their)]
    after = _discard_values(narrowed, marks, view, base.code, copies, cap)
    for i in slots:
        if kind in ("save", "play") and not marks[i].keep:
            after[i] -= base.code.hold
            x[5] += costs[i]
            x[8] += bool(costs[i] and partner[i]["rank"] == 5)
            x[15] += bool(not costs[i])
            x[16] += risk[i]
        elif kind == "discard":
            after[i] += 2
    urgency = 0.1 if (ready or kind == "play" or old[17]) else 1.0
    probs = _prob_discard(after)
    new_risk = [urgency * p * c for p, c in zip(probs, costs)]
    x[6] = sum(risk) - sum(new_risk)
    x[7] = five_risk - sum(v for i, v in enumerate(new_risk) if partner[i]["rank"] == 5)
    return x


def _choices(view, base, natural, incumbent, s, limit):
    *_, risk, five_risk, near, costs = s
    threatened = tuple(i for i, r in enumerate(risk) if r >= 0.10)
    rows = _option_rows(view, base, natural, threatened_slots=threatened)
    ref = next((x for m, x, _ in rows if m == incumbent), None)
    if ref is None:
        return []
    ref = _features(view, base, incumbent, ref, s)
    options = []
    for m, old, order in rows:
        if m == incumbent:
            continue
        x = _features(view, base, m, old, s)
        # Existing protected cards may already be saved. A new save must
        # reach a live last copy, and a repeated play clue must convey a play.
        if m["type"] == "hint" and ((old[3] and not x[5]) or (old[2] and not old[14] and not old[17])):
            continue
        # Only explore neutral discards to correct excessive warnings.
        if m["type"] == "discard" and (incumbent["type"] != "hint" or x[12] > 0.20):
            continue
        priority = x[6] + 0.5 * x[16] + 0.20 * x[8] + 0.05 * order
        diff = [a - b for a, b in zip(x, ref)]
        flags = (1, view["clues"] <= 2, view["remaining"] <= 10, near, max(risk) >= 0.5)
        options.append((priority, m, [1.0] + [v * f for f in flags for v in diff]))
    options.sort(key=lambda r: -r[0])
    return [(m, x) for _, m, x in options[:limit]]


class SaveOverride:
    def __init__(self, weights, margin, limit, min_risk):
        if (
            len(weights) != DIM
            or not all(map(isfinite, weights))
            or not isfinite(margin)
            or margin < 0
            or not 1 <= limit <= 16
            or not isfinite(min_risk)
            or min_risk < 0
        ):
            raise ValueError("Invalid save override")
        self.weights, self.margin, self.limit, self.min_risk = weights, margin, limit, min_risk

    @classmethod
    def from_dict(cls, d):
        if d["format"] != FORMAT or tuple(d["columns"]) != COLUMNS or tuple(d["context"]) != CONTEXT:
            raise ValueError("Unknown save override")
        return cls(d["weights"], d["margin"], d["alternatives"], d["min_risk"])

    def choose(self, view, base, natural, incumbent):
        state = _state(view, base)
        if state is None or max(state[6]) < self.min_risk:
            return incumbent
        best, score = incumbent, self.margin
        for move, x in _choices(view, base, natural, incumbent, state, self.limit):
            gain = sum(w * v for w, v in zip(self.weights, x))
            if gain > score:
                best, score = move, gain
        return best


def _examples(index, *, policy, seed, limit, targeted, ordinary, empty_clues):
    rng = Random(f"{FORMAT}/{seed}/{index}")
    game = Game(rng.getrandbits(63) | (1 << 63), empty_clues=empty_clues)
    roots = [[], []]
    counts = [0, 0]
    while not game.over and game.turn < MAX_TURNS:
        view = game.view(game.current)
        action = policy.choose(view)
        s = _state(view, policy.base)
        if s is not None:
            group = int(max(s[6]) >= 0.16)
            size = targeted if group else ordinary
            counts[group] += 1
            idx = len(roots[group]) if len(roots[group]) < size else rng.randrange(counts[group])
            if idx < size:
                options = _choices(view, policy.base, policy.base.choose(view), action, s, limit)
                item = (deepcopy(game) if options else None, options)
                if idx == len(roots[group]):
                    roots[group].append(item)
                else:
                    roots[group][idx] = item
        game.apply(action)
    if not game.over:
        raise RuntimeError("Save training exceeded turn limit")
    rows = []
    steps = game.turn
    for group, items in enumerate(roots):
        for root, options in items:
            for move, x in options:
                score, cost = _continuation(root, move, policy)
                rows.append((x, score - game.score, group))
                steps += cost
    return index, steps, rows


def train(
    initial, deals, seed, workers, alternatives, targeted, ordinary, empty_clues, ridge, margin, min_risk
):
    import numpy as np

    if (
        deals < 10
        or min(workers, targeted, ordinary) < 1
        or not 1 <= alternatives <= 16
        or not isfinite(ridge)
        or ridge <= 0
    ):
        raise ValueError("Invalid training budgets")
    parent = json.loads(Path(initial).read_bytes())
    if "save_override" in parent:
        raise ValueError("Use a frozen unmodified ProtocolValue incumbent for matched labels")
    policy = ProtocolValue.load(initial)
    run = partial(
        _examples,
        policy=policy,
        seed=seed,
        limit=alternatives,
        targeted=targeted,
        ordinary=ordinary,
        empty_clues=empty_clues,
    )
    xx = np.zeros((2, DIM, DIM))
    xy = np.zeros((2, DIM))
    yy = np.zeros(2)
    counts = np.zeros((2, 2), dtype=int)
    steps = 0
    with ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        for idx, n, rows in pool.map(run, range(deals), chunksize=2) if pool else map(run, range(deals)):
            steps += n
            if rows:
                split = int(idx % 10 == 9)
                x, y, group = zip(*rows)
                x, y = np.asarray(x, float), np.asarray(y, float)
                xx[split] += x.T @ x
                xy[split] += x.T @ y
                yy[split] += y @ y
                counts[split] += np.bincount(group, minlength=2)
    if any(counts.sum(axis=1) == 0):
        raise ValueError("Insufficient holdout data")
    w = np.linalg.solve(xx[0] + np.eye(DIM) * ridge, xy[0])
    stats = {
        "seed": seed,
        "deals": deals,
        "empty_clues": empty_clues,
        "targeted_roots_per_deal": targeted,
        "ordinary_roots_per_deal": ordinary,
        "ridge": ridge,
        "environment_actions": steps,
        "fit_rows_ordinary_targeted": counts[0].tolist(),
        "holdout_rows_ordinary_targeted": counts[1].tolist(),
        "holdout_zero_mse": float(yy[1] / counts[1].sum()),
        "holdout_mse": float((yy[1] - 2 * w @ xy[1] + w @ xx[1] @ w) / counts[1].sum()),
        "parent_sha256": hashlib.sha256(Path(initial).read_bytes()).hexdigest(),
    }
    parent["save_override"] = {
        "format": FORMAT,
        "columns": COLUMNS,
        "context": CONTEXT,
        "weights": w.tolist(),
        "margin": margin,
        "alternatives": alternatives,
        "min_risk": min_risk,
        "training": stats,
    }
    SaveOverride.from_dict(parent["save_override"])
    return parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--deals", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--alternatives", type=int, default=4)
    p.add_argument("--targeted", type=int, default=2)
    p.add_argument("--ordinary", type=int, default=1)
    p.add_argument("--ridge", type=float, default=100)
    p.add_argument("--margin", type=float, default=0.15)
    p.add_argument("--min-risk", type=float, default=0.16)
    p.add_argument("--empty-clues", action=argparse.BooleanOptionalAction, default=False)
    args = vars(p.parse_args())
    output = args.pop("output")
    if output.exists():
        p.error("Choose a new output file")
    model = train(**args)
    write_report(model, output)
    print(json.dumps(model["save_override"]["training"]), flush=True)


if __name__ == "__main__":
    main()
