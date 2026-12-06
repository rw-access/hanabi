"""Optimize an existing strict slot team's timing and belief strengths by paired self-play score."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
from math import exp
from pathlib import Path
from random import Random

import numpy as np

from .arena import MAX_TURNS
from .evaluate import write_report
from .game import Game
from .protocol_value import CONTEXT, FEATURES, ProtocolValue


FORMAT = "hanabi-slot-score-tuning-v1"
PARAMS = (
    "urgency",
    "hold",
    "slot_age",
    "value_margin",
    "save_margin",
    "threat_gate",
    "save_evidence",
    "omission_evidence",
    "risk_threshold",
    "discard",
    "hint_play",
    "ceiling_loss",
    "adds_plays",
    "gains_safe_slot",
    "low_clue_discard",
    "late_hint_play",
)


EXTRA = (
    ("always", "opens_next_rank", 0.22),
    ("always", "dead_probability", 0.22),
    ("always", "slot_age", 0.22),
    ("always", "five", 0.15),
    ("always", "protected", 0.20),
    ("always", "information", 0.12),
    ("low_clues", "hint_play", 0.20),
    ("late", "discard", 0.20),
)


def _clip(x, lo, hi):
    return min(hi, max(lo, x))


def checkpoint(parent, vector):
    m = deepcopy(parent)
    v = [float(x) for x in vector]
    if len(v) not in (len(PARAMS), len(PARAMS) + len(EXTRA)) or not np.isfinite(v).all():
        raise ValueError("Invalid tuning parameter vector")
    code = m["code"]
    save = m["save_override"]
    recv = m["retention"]
    miss = recv["omission"]
    code["urgent"] = _clip(code["urgent"] * exp(0.5 * v[0]), 0.1, 6.0)
    code["hold"] = _clip(code["hold"] * exp(0.5 * v[1]), 0.1, 6.0)
    code["discard_bias"] = _clip(code["discard_bias"] * exp(0.6 * v[2]), 0.005, 2.0)
    m["margin"] = _clip(m["margin"] + 0.15 * v[3], 0, 1.0)
    save["margin"] = _clip(save["margin"] + 0.17 * v[4], 0, 1.0)
    save["min_risk"] = _clip(save["min_risk"] + 0.10 * v[5], 0, 1.0)
    recv["exponent"] = _clip(recv.get("exponent", 1.0) + 0.35 * v[6], 0, 3.0)
    miss["exponent"] = _clip(miss["exponent"] + 0.30 * v[7], 0, 3.0)
    recv["play_threshold"] = _clip(recv["play_threshold"] + 0.09 * v[8], 0.5, 1.0)
    for k, (context, feat, scale) in enumerate(
        (
            ("always", "discard", 0.28),
            ("always", "hint_play", 0.25),
            ("always", "ceiling_loss", 0.25),
            ("always", "adds_plays", 0.25),
            ("always", "gains_safe_slot", 0.20),
            ("low_clues", "discard", 0.20),
            ("late", "hint_play", 0.20),
        ),
        9,
    ):
        i = 1 + len(FEATURES) * CONTEXT.index(context) + FEATURES.index(feat)
        m["weights"][i] += scale * v[k]
    for delta, (context, feat, scale) in zip(v[len(PARAMS) :], EXTRA):
        i = 1 + len(FEATURES) * CONTEXT.index(context) + FEATURES.index(feat)
        m["weights"][i] += scale * delta
    return m


def _initialize(configs):
    global MODELS
    MODELS = [ProtocolValue.from_config(c) for c in configs]


def _game(job):
    model, seed = job
    g = Game(seed, empty_clues=False)
    while not g.over and g.turn < MAX_TURNS:
        g.apply(MODELS[model].choose(g.view(g.current)))
    if not g.over:
        raise RuntimeError("Score tuning exceeded turn limit")
    return model, g.score, g.turn


def _measure(parent, vectors, count, seed, stage, workers):
    rng = Random(f"{FORMAT}/{seed}/{stage}")
    decks = [(1 << 63) | rng.getrandbits(63) for _ in range(count)]
    cfg = [checkpoint(parent, v) for v in vectors]
    jobs = ((i, deck) for deck in decks for i in range(len(cfg)))
    total = np.zeros(len(cfg))
    steps = 0
    with ProcessPoolExecutor(workers, initializer=_initialize, initargs=(cfg,)) as pool:
        for i, score, n in pool.map(_game, jobs, chunksize=4):
            total[i] += score
            steps += n
    return (total / count).tolist(), steps


def train(
    initial,
    seed,
    generations,
    population,
    deals,
    confirm_deals,
    finalists,
    workers,
    spread=1.0,
    expanded=False,
):
    if (
        min(generations, deals, confirm_deals, workers) < 1
        or population < 4
        or finalists < 2
        or finalists >= population
        or not 0.1 <= spread <= 2
    ):
        raise ValueError("Use positive budgets and 2..population-1 finalists")
    raw = Path(initial).read_bytes()
    parent = json.loads(raw)
    if (
        not parent.get("save_override")
        or "omission" not in parent.get("retention", {})
        or "terminal_planner" in parent
    ):
        raise ValueError("Use a calibrated slot receiver with a save head and without a planner")
    rng = np.random.default_rng(seed)
    names = PARAMS + tuple(f"{c}_{f}" for c, f, _ in EXTRA) if expanded else PARAMS
    zero = np.zeros(len(names))
    center = zero.copy()
    scale = np.full(len(names), spread)
    suggestion = center.copy()
    log = []
    steps = games = 0
    for gen in range(generations):
        candidates = [center]
        if not np.array_equal(zero, center):
            candidates.append(zero)
        if not any(np.array_equal(suggestion, c) for c in candidates):
            candidates.append(suggestion)
        while len(candidates) < population:
            delta = rng.normal(size=len(names)) * scale
            candidates.extend(np.clip(center + sign * delta, -3.0, 3.0) for sign in (1.0, -1.0))
        candidates = candidates[:population]
        screen, cost = _measure(parent, candidates, deals, seed, f"{gen}/screen", workers)
        steps += cost
        ranking = sorted(range(population), key=lambda i: -screen[i])
        indices = [0, *[i for i in ranking if i != 0][: finalists - 1]]
        if not any(np.array_equal(candidates[i], zero) for i in indices):
            indices.append(next(i for i, c in enumerate(candidates) if np.array_equal(c, zero)))
        finalists_v = [candidates[i] for i in indices]
        confirm, cost = _measure(parent, finalists_v, confirm_deals, seed, f"{gen}/confirm", workers)
        steps += cost
        order = sorted(range(len(confirm)), key=lambda i: -confirm[i])
        center = finalists_v[order[0]].copy()
        elite = np.asarray([finalists_v[i] for i in order[:3]])
        suggestion = elite.mean(axis=0)
        scale = np.clip(0.60 * scale + 0.40 * np.std(elite, axis=0), 0.20, 1.0)
        games += deals * population + confirm_deals * len(indices)
        log.append(
            {
                "candidates": [v.tolist() for v in candidates],
                "screen": screen,
                "finalists": indices,
                "confirmation": confirm,
                "selected": indices[order[0]],
            }
        )
        print(
            json.dumps({"generation": gen, "confirmation": confirm, "selected": indices[order[0]]}),
            flush=True,
        )
    data = checkpoint(parent, center)
    data["score_tuning"] = {
        "format": FORMAT,
        "seed": seed,
        "parameters": names,
        "spread": spread,
        "selected": center.tolist(),
        "generations": log,
        "screen_deals": deals,
        "confirm_deals": confirm_deals,
        "games": games,
        "environment_actions": steps,
        "empty_clues": False,
        "parent_sha256": hashlib.sha256(raw).hexdigest(),
    }
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--generations", type=int, default=3)
    p.add_argument("--population", type=int, default=32)
    p.add_argument("--deals", type=int, default=48)
    p.add_argument("--confirm-deals", type=int, default=192)
    p.add_argument("--finalists", type=int, default=5)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--spread", type=float, default=1.0)
    p.add_argument("--expanded", action="store_true")
    args = vars(p.parse_args())
    out = args.pop("output")
    if out.exists():
        p.error("Choose a new output file")
    data = train(**args)
    write_report(data, out)
    print(
        json.dumps({k: data["score_tuning"][k] for k in ("games", "environment_actions", "selected")}),
        flush=True,
    )


if __name__ == "__main__":
    main()
