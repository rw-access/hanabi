"""Fit point advantages for honest deviations from a frozen two-seat slot code.

Root labels compare one alternative with the natural terminal score on the
same simulated deal. All subsequent actors use the frozen slot protocol.
Inference features use the acting seat's information and decoded public code.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import copy, deepcopy
from dataclasses import asdict
from functools import partial
import hashlib
import json
from math import isfinite
from pathlib import Path
from random import Random

from .arena import MAX_TURNS
from .beliefs import hand_beliefs, identity_weights
from .evaluate import write_report
from .game import Game
from .group_policy import _identity, _narrow, _possibilities, _public_copies
from .protocol import (
    Code,
    Protocol,
    _ceilings,
    _decode,
    _discard_target,
    _discard_values,
    _history,
    _honest_queue,
    _play_options,
)

FORMAT = "hanabi-slot-value-v1"
FEATURES = (
    "play",
    "discard",
    "hint_play",
    "hint_save",
    "hint_discard",
    "slot_age",
    "literal_play",
    "dead_probability",
    "ceiling_loss",
    "five",
    "opens_next_rank",
    "duplicate_visible",
    "protected",
    "queue_size",
    "adds_plays",
    "protects_chop",
    "target_dead",
    "gains_safe_slot",
    "information",
    "interferes_with_queue",
    "protected_last_points",
    "partner_already_ready",
)
CONTEXT = ("always", "low_clues", "late", "countdown")
DIM = 1 + len(FEATURES) * len(CONTEXT)


def _option_rows(view, protocol, natural, *, threatened_slots=()):
    """Per-action features and structural guards under the code used for training."""
    if view["final_turns"] == 1:
        return []
    code = protocol.code
    marks = _history(view, code)
    own_marks, their_marks = marks[view["seat"]], marks[1 - view["seat"]]
    heights = view["fireworks"]
    playable = {(c, h + 1) for c, h in heights.items() if h < 5}
    copies = _public_copies(view)
    ceiling = _ceilings(view, copies)
    loss = {
        (c, rank): ceiling[c] - rank + 1
        for c, h in heights.items()
        for rank in range(h + 1, ceiling[c] + 1)
        if copies[c, rank] == 1
    }
    dead = {k for k in copies if not heights[k[0]] < k[1] <= ceiling[k[0]]}
    own = [identity_weights(b) for b in view.get("beliefs") or hand_beliefs(view)]
    own_ready = _play_options(own, own_marks, playable)
    partner = view["partner"]
    visible = {_identity(card) for card in partner}
    their = [{k: copies[k] for k in _possibilities(card["knowledge"], copies)} for card in partner]
    their_ready = _play_options(their, their_marks, playable)
    discard_scores = _discard_values(their, their_marks, view, code, copies, ceiling)
    chop = max(range(len(partner)), key=discard_scores.__getitem__)
    exposed_cost = loss.get(_identity(partner[chop]), 0) if not their_ready else 0

    candidates = []
    for move in view["legal"]:
        x = [0.0] * len(FEATURES)
        x[21] = bool(their_ready)
        is_base = move == natural
        if move["type"] != "hint":
            i = move["index"]
            w = own[i]
            x[5] = i / 4
            x[6] = sum(p for k, p in w.items() if k in playable)
            x[7] = sum(p for k, p in w.items() if k in dead)
            x[8] = sum(p * loss.get(k, 0) for k, p in w.items())
            x[9] = sum(p for (_, r), p in w.items() if r == 5)
            x[11] = sum(p for k, p in w.items() if k in visible)
            x[12] = own_marks[i].keep
            if move["type"] == "play":
                x[0] = 1
                # No new blind play: a certified convention play may have
                # low literal probability, but must be jointly compatible.
                if i not in own_ready and not is_base:
                    continue
                possible = set(w) & own_marks[i].play or set(w)
                mass = sum(w[k] for k in possible)
                if mass:
                    x[10] = sum(w[c, r] for c, r in possible if (c, r + 1) in visible) / mass
                priority = 5 + x[10] + 0.2 * x[9]
            else:
                x[1] = 1
                target = _discard_target(code, i, own_marks, len(partner), view["turn"])
                if target is not None:
                    if not is_base and (
                        own_marks[i].keep or x[8] > 0.25 or _identity(partner[target]) not in playable
                    ):
                        continue
                    x[14] = target not in their_ready
                if not is_base and (own_ready or x[8] > 1 or (own_marks[i].keep and x[7] < 0.999999)):
                    continue
                priority = 1 + x[7] - x[8] - 0.15 * x[5]
        else:
            hits = tuple(i for i, card in enumerate(partner) if card[move["kind"]] == move["value"])
            meaning, slots = _decode(code, move, hits, len(partner), view["turn"], heights)
            if meaning == "play" and not _honest_queue(partner, slots, heights):
                continue
            narrowed = [_narrow(set(w), move, i in hits) for i, w in enumerate(their)]
            x[17] = sum(bool(s) and s <= playable and not set(w) <= playable for w, s in zip(their, narrowed))
            x[18] = sum(1 - len(s) / len(w) for w, s in zip(their, narrowed) if w)
            x[9] = sum(partner[i]["rank"] == 5 for i in slots)
            x[15] = exposed_cost if chop in slots else 0
            x[19] = sum(bool(their_marks[i].play) for i in slots)
            if meaning == "play":
                x[2] = 1
                x[13] = len(slots)
                x[14] = sum(i not in their_ready for i in slots)
                x[10] = sum((partner[i]["color"], partner[i]["rank"] + 1) in visible for i in slots)
                # A repeated instruction with no new play or information only
                # spends a token. Delay our ready card only for two new plays.
                if not is_base and ((not x[14] and not x[17]) or (own_ready and x[14] < 2)):
                    continue
                priority = 1.1 + 0.8 * x[14] + 0.15 * x[10] + 0.1 * x[17]
            elif meaning == "save":
                x[3] = 1
                x[20] = sum(loss.get(_identity(partner[i]), 0) for i in slots if not their_marks[i].keep)
                threatened = any(i in threatened_slots for i in slots)
                if not is_base and (not x[20] or (own_ready and not x[15] and not threatened)):
                    continue
                priority = 1 + 0.45 * x[15] + 0.1 * x[20]
            else:
                x[4] = 1
                i = slots[0]
                card = _identity(partner[i])
                x[16] = card in dead
                if not is_base and (card in loss or own_ready or (not x[16] and not exposed_cost)):
                    continue
                priority = 0.6 + 0.3 * x[16] + 0.35 * exposed_cost * (i != chop)
        candidates.append((move, x, priority))
    return candidates


def alternatives(view, protocol, natural, limit):
    rows = _option_rows(view, protocol, natural)
    if not rows:
        return []
    reference = next(x for move, x, _ in rows if move == natural)
    options = [(move, x, priority) for move, x, priority in rows if move != natural]
    # Keep the strongest candidate of each kind before spending remaining
    # branch budget on multiple variants of the same instruction.
    options.sort(key=lambda row: -row[2])
    chosen, extra, seen = [], [], set()
    for move, x, _ in options:
        kind = next(i for i in range(5) if x[i])
        (extra if kind in seen else chosen).append((move, x))
        seen.add(kind)
    context = (1, view["clues"] <= 2, view["remaining"] <= 8, view["final_turns"] is not None)
    result = []
    for move, x in (chosen + extra)[:limit]:
        diff = [a - b for a, b in zip(x, reference)]
        result.append((move, [1.0] + [v * c for c in context for v in diff]))
    return result


class ProtocolValue:
    def __init__(self, base, weights, limit, margin):
        if (
            len(weights) != DIM
            or not all(map(isfinite, weights))
            or not 1 <= limit <= 20
            or not isfinite(margin)
            or margin < 0
        ):
            raise ValueError("Invalid protocol advantage configuration")
        self.base, self.weights, self.limit, self.margin = base, tuple(weights), limit, margin
        self.save_override = None
        self.retention = None
        self.terminal_planner = None

    @classmethod
    def load(cls, path, *, margin=None):
        with open(path) as handle:
            return cls.from_config(json.load(handle), margin=margin)

    @classmethod
    def from_config(cls, data, *, margin=None):
        if (
            data["format"] != FORMAT
            or tuple(data["features"]) != FEATURES
            or tuple(data["context"]) != CONTEXT
        ):
            raise ValueError("Unknown protocol advantage format")
        model = cls(
            Protocol(Code(**data["code"])),
            data["weights"],
            data["alternatives"],
            data["margin"] if margin is None else margin,
        )
        if "save_override" in data:
            from .protocol_saves import SaveOverride

            model.save_override = SaveOverride.from_dict(data["save_override"])
        if "retention" in data:
            from .protocol_retention import Retention

            model.retention = Retention.from_dict(data["retention"])
        if "terminal_planner" in data:
            from .protocol_terminal import TerminalPlanner

            model.terminal_planner = TerminalPlanner(copy(model), data["terminal_planner"])
        return model

    def choose(self, view):
        original = view
        if self.retention is not None:
            view, evidence = self.retention.condition(view, self.base.code)
        natural = self.base.choose(view)
        best, score = natural, self.margin
        for move, x in alternatives(view, self.base, natural, self.limit):
            value = sum(w * v for w, v in zip(self.weights, x))
            if value > score:
                best, score = move, value
        if self.save_override is not None:
            best = self.save_override.choose(view, self.base, natural, best)
        if self.retention is not None:
            best = self.retention.play(view, evidence, best)
        if self.terminal_planner is not None:
            return self.terminal_planner.choose(original, best)
        return best


def _continuation(root, move, policy):
    branch = deepcopy(root)
    branch.apply(move)
    while not branch.over and branch.turn < MAX_TURNS:
        branch.apply(policy.choose(branch.view(branch.current)))
    if not branch.over:
        raise RuntimeError("Protocol continuation exceeded turn limit")
    return branch.score, branch.turn - root.turn


def _examples(index, *, base, seed, roots_per_deal, limit, incumbent=None, empty_clues=True):
    rng = Random(f"{FORMAT}/{seed}/{index}")
    game = Game(rng.getrandbits(63) | (1 << 63), empty_clues=empty_clues)
    roots = []
    eligible = 0
    while not game.over and game.turn < MAX_TURNS:
        v = game.view(game.current)
        natural = base.choose(v)
        chosen = incumbent.choose(v) if incumbent is not None else natural
        # Uniformly sample decisions first. Feature extraction then runs only
        # at positions which might enter the reservoir, including no-op roots.
        eligible += 1
        pos = len(roots) if len(roots) < roots_per_deal else rng.randrange(eligible)
        if pos < roots_per_deal:
            options = alternatives(v, base, natural, limit)
            entry = (deepcopy(game) if options else None, options, natural, chosen)
            if pos == len(roots):
                roots.append(entry)
            else:
                roots[pos] = entry
        game.apply(chosen)
    if not game.over:
        raise RuntimeError("Protocol trajectory exceeded turn limit")
    actions = game.turn
    rows = []
    policy = incumbent or base
    for root, options, natural, chosen in roots:
        baseline = game.score
        if options and natural != chosen:
            baseline, cost = _continuation(root, natural, policy)
            actions += cost
        for move, x in options:
            score = game.score
            if move != chosen:
                score, cost = _continuation(root, move, policy)
                actions += cost
            rows.append((x, score - baseline))
    return index, actions, sum(bool(opts) for _, opts, _, _ in roots), rows


def train(initial, deals, roots_per_deal, alternatives, workers, ridge, margin, seed, empty_clues=True):
    import numpy as np

    if deals < 10 or min(roots_per_deal, workers) < 1 or not 1 <= alternatives <= 20:
        raise ValueError("Use at least ten deals, positive worker/root budgets and 1..20 alternatives")
    if not isfinite(ridge) or ridge <= 0 or not isfinite(margin) or margin < 0:
        raise ValueError("Use positive ridge and nonnegative margin")
    with Path(initial).open() as source:
        parent_format = json.load(source)["format"]
    incumbent = ProtocolValue.load(initial) if parent_format == FORMAT else None
    base = incumbent.base if incumbent else Protocol.load(initial)
    run = partial(
        _examples, base=base, seed=seed, roots_per_deal=roots_per_deal, limit=alternatives,
        incumbent=incumbent, empty_clues=empty_clues,
    )
    matrices = [np.zeros((DIM, DIM)) for _ in range(2)]
    rhs = [np.zeros(DIM) for _ in range(2)]
    yy = [0.0, 0.0]
    counts = [0, 0]
    steps = roots = 0
    manager = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    with manager as pool:
        for idx, cost, n, rows in (
            map(run, range(deals)) if pool is None else pool.map(run, range(deals), chunksize=2)
        ):
            steps += cost
            roots += n
            if rows:
                split = int(idx % 10 == 9)
                x, y = zip(*rows)
                x, y = np.asarray(x), np.asarray(y, dtype=float)
                matrices[split] += x.T @ x
                rhs[split] += x.T @ y
                yy[split] += y @ y
                counts[split] += len(rows)
    if min(counts) < 1:
        raise ValueError("Insufficient labelled roots on fitting or held-out deals")
    prior = np.asarray(incumbent.weights) if incumbent else np.zeros(DIM)
    weights = np.linalg.solve(matrices[0] + np.eye(DIM) * ridge, rhs[0] + ridge * prior)

    def mse(i):
        return (yy[i] - 2 * weights @ rhs[i] + weights @ matrices[i] @ weights) / counts[i]

    return {
        "format": FORMAT,
        "features": FEATURES,
        "context": CONTEXT,
        "weights": weights.tolist(),
        "margin": margin,
        "alternatives": alternatives,
        "code": asdict(base.code),
        "seed": seed,
        "deals": deals,
        "roots_per_deal": roots_per_deal,
        "empty_clues": empty_clues,
        "ridge": ridge,
        "informative_roots": roots,
        "environment_actions": steps,
        "training_deals": deals - deals // 10,
        "holdout_deals": deals // 10,
        "training_rows": counts[0],
        "holdout_rows": counts[1],
        "training_mse": mse(0),
        "holdout_mse": mse(1),
        "holdout_zero_mse": yy[1] / counts[1],
        "parent_sha256": hashlib.sha256(Path(initial).read_bytes()).hexdigest(),
        "continuation": "previous-value-policy" if incumbent else "fixed-code",
        "source_sha256": {
            f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in (
                "protocol_value.py",
                "protocol.py",
                "group_policy.py",
                "game.py",
                "beliefs.py",
                "endgame.py",
            )
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--deals", type=int, required=True)
    p.add_argument("--roots-per-deal", type=int, default=3)
    p.add_argument("--alternatives", type=int, default=6)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--ridge", type=float, default=16.0)
    p.add_argument("--margin", type=float, default=0.15)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--empty-clues", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--output", type=Path, required=True)
    a = vars(p.parse_args())
    output = a.pop("output")
    if output.exists():
        p.error("Choose a fresh output path")
    try:
        report = train(**a)
        write_report(report, output)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "deals",
                    "training_rows",
                    "holdout_rows",
                    "holdout_mse",
                    "holdout_zero_mse",
                    "environment_actions",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
