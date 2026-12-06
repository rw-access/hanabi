"""Learn what a shared-code partner's missed opportunities reveal about a hidden slot."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from contextlib import nullcontext
from functools import partial
import hashlib
import json
from pathlib import Path
from random import Random

import numpy as np

from .arena import MAX_TURNS
from .beliefs import hand_beliefs
from .evaluate import write_report
from .game import COLORS, COPIES, MAX_CLUES, Game
from .group_policy import _identity, _public_copies
from .protocol import _ceilings, _decode
from .protocol_retention import CARDS, INDEX, FORMAT as RETENTION_FORMAT, GROUPS, Retention
from .protocol_value import ProtocolValue


FORMAT = "hanabi-slot-omission-v1"
EVENTS = ("affordable_discard", "other_play_signal", "other_hold_signal")
EVENT_FEATURES = (
    "was_playable",
    "was_last_copy",
    "playable_when_scarce",
    "oldest_last_copy",
    "was_playable_and_still_live",
    "oldest_playable",
    "newest_playable",
)
BASE = (
    "playable",
    "critical",
    "five",
    "dead",
    "oldest_playable",
    "newest_playable",
    "oldest_critical",
    "newest_critical",
    "late_playable",
    "late_critical",
)
FEATURES = BASE + tuple(f"{e}_{f}" for e in EVENTS for f in EVENT_FEATURES)


def _opportunities(view, code):
    """Track each surviving slot through the latest relevant decision of each type."""
    seat = view["seat"]
    seen = [[None] * len(EVENTS) for _ in range(5)]
    heights = dict.fromkeys(COLORS, 0)
    copies = {k: COPIES[k[1]] for k in CARDS}
    clues, draws = MAX_CLUES, 40
    for turn, event in enumerate(view["history"]):
        actor, kind = event["player"], event["type"]
        excluded, missed = (), None
        if actor != seat:
            if kind == "discard" and clues:
                missed = 0
            elif kind == "hint":
                message, excluded = _decode(code, event, event["matched"], len(seen), turn, heights)
                missed = 1 if message == "play" else 2
        if missed is not None:
            live = frozenset(INDEX[c, h + 1] for c, h in heights.items() if h < 5)
            cap = _ceilings({"fireworks": heights}, copies)
            last = frozenset(INDEX[c, r] for c, r in CARDS if heights[c] < r <= cap[c] and copies[c, r] == 1)
            for i, opportunities in enumerate(seen):
                if i not in excluded:
                    opportunities[missed] = live, last, clues <= 2, i == 0, i == len(seen) - 1
        if kind == "hint":
            clues -= 1
        else:
            if actor == seat:
                seen.pop(event["index"])
                if draws:
                    seen.append([None] * len(EVENTS))
            draws = max(0, draws - 1)
            card = _identity(event["card"])
            copies[card] -= 1
            if kind == "discard":
                clues += 1
            elif event["success"]:
                heights[card[0]] = card[1]
                if card[1] == 5:
                    clues = min(MAX_CLUES, clues + 1)
    return seen


def encode(view, code):
    beliefs = view.get("beliefs") or hand_beliefs(view)
    x = np.zeros((len(beliefs), 25, len(FEATURES)), dtype=np.uint8)
    prior = np.zeros((len(beliefs), 25), dtype=np.float32)
    h = view["fireworks"]
    copies = _public_copies(view)
    cap = _ceilings(view, copies)
    opportunities = _opportunities(view, code)
    for i, (b, seen) in enumerate(zip(beliefs, opportunities)):
        prior[i, b["possible"]] = b["probabilities"]
        for n in b["possible"]:
            c, r = CARDS[n]
            playable = r == h[c] + 1
            live = h[c] < r <= cap[c]
            critical = live and copies[c, r] == 1
            oldest, newest, late = i == 0, i == len(beliefs) - 1, view["remaining"] <= 10
            x[i, n, : len(BASE)] = (
                playable,
                critical,
                r == 5,
                not live,
                oldest and playable,
                newest and playable,
                oldest and critical,
                newest and critical,
                late and playable,
                late and critical,
            )
            for j, item in enumerate(seen):
                if item is None:
                    continue
                was_play, was_last, scarce, was_old, was_new = item
                wp, wl = n in was_play, n in was_last
                at = len(BASE) + j * len(EVENT_FEATURES)
                x[i, n, at : at + len(EVENT_FEATURES)] = (
                    wp,
                    wl,
                    wp and scarce,
                    wl and was_old,
                    wp and live,
                    wp and was_old,
                    wp and was_new,
                )
    return x, prior


def _predict(x, prior, weights):
    logit = np.clip(x @ weights, -7, 7)
    probs = np.exp(logit) * prior
    return probs / probs.sum(axis=-1, keepdims=True)


class Omission:
    def __init__(self, d):
        if d["format"] != FORMAT or tuple(d["features"]) != FEATURES:
            raise ValueError("Unknown omission model")
        if not np.isfinite(d["exponent"]) or not 0 <= d["exponent"] <= 4:
            raise ValueError("Invalid omission exponent")
        self.weights = np.asarray(d["weights"], dtype=np.float32) * d["exponent"]
        self.play_all = d["play_all"]
        self.address_weights = None
        if "address" in d:
            from . import protocol_address

            extra = d["address"]
            if (
                extra["format"] != protocol_address.FORMAT
                or tuple(extra["features"]) != protocol_address.FEATURES
            ):
                raise ValueError("Unknown addressability correction")
            if not np.isfinite(extra["exponent"]) or not 0 <= extra["exponent"] <= 4:
                raise ValueError("Invalid addressability exponent")
            self.address_weights = np.asarray(extra["weights"], dtype=np.float32) * extra["exponent"]
            if (
                self.address_weights.shape != (len(protocol_address.FEATURES),)
                or not np.isfinite(self.address_weights).all()
            ):
                raise ValueError("Invalid addressability correction weights")
        if (
            self.weights.shape != (len(FEATURES),)
            or not np.isfinite(self.weights).all()
            or type(self.play_all) is not bool
        ):
            raise ValueError("Invalid omission parameters")

    def condition(self, view, code):
        x, prior = encode(view, code)
        probs = _predict(x, prior, self.weights)
        result = _belief_view(view, probs)
        if self.address_weights is not None:
            from . import protocol_address

            features, prior = protocol_address.encode(result, code)
            result = _belief_view(result, _predict(features, prior, self.address_weights))
        return result


def _belief_view(view, probs):
    return {
        **view,
        "beliefs": [
            {"possible": b["possible"], "probabilities": p[b["possible"]].tolist()}
            for b, p in zip(view["beliefs"], probs)
        ],
    }


def _sample(index, *, policy, seed, roots, empty_clues, encoder=encode, conditioner=None):
    rng = Random(f"{FORMAT}/{seed}/{index}")
    game = Game(rng.getrandbits(63) | (1 << 63), empty_clues=empty_clues)
    examples = []
    while not game.over and game.turn < MAX_TURNS:
        view = game.view(game.current)
        action = policy.choose(view)
        # Reservoir selection precedes all access to the training target.
        pos = game.turn if game.turn < roots else rng.randrange(game.turn + 1)
        if pos < roots:
            y = [INDEX[_identity(card)] for card in game.training_hand(game.current)]
            row = view, np.asarray(y, dtype=np.uint8)
            if len(examples) < roots:
                examples.append(row)
            else:
                examples[pos] = row
        game.apply(action)
    if not game.over:
        raise RuntimeError("Omission calibration exceeded turn limit")
    encoded = []
    for view, labels in examples:
        if conditioner is not None:
            view, _ = conditioner.condition(view, policy.base.code)
        x, prior = encoder(view, policy.base.code)
        encoded.append((x, prior, labels))
    return index, game.turn, tuple(np.concatenate(a) for a in zip(*encoded))


def _metrics(x, p, y, w):
    loss = brier = 0.0
    for start in range(0, len(y), 512):
        obs, pr, actual = x[start : start + 512], p[start : start + 512], y[start : start + 512]
        prob = _predict(obs, pr, w)
        row = np.arange(len(actual))
        loss -= float(np.log(np.maximum(1e-15, prob[row, actual])).sum())
        is_playable = obs[:, :, 0]
        brier += float(np.square((prob * is_playable).sum(axis=1) - is_playable[row, actual]).sum())
    return {"logloss": loss / len(y), "playable_brier": brier / len(y)}


def train(initial, deals, roots, seed, workers, epochs, rate, empty_clues, address=False, refit=False):
    if min(deals // 10, roots, workers, epochs) < 1 or not 0 < rate <= 1:
        raise ValueError("Invalid training budgets")
    raw = Path(initial).read_bytes()
    data = json.loads(raw)
    original = data.get("retention", {}).get("omission")
    if address and refit:
        raise ValueError("Choose one calibration target")
    if address:
        from . import protocol_address

        if not original or "address" in original:
            raise ValueError("Use a frozen omission model without a prior addressability correction")
        encoder, columns, version = (
            protocol_address.encode,
            protocol_address.FEATURES,
            protocol_address.FORMAT,
        )
    else:
        if bool(original) != refit:
            raise ValueError("Use --refit exactly when replacing existing omission weights")
        encoder, columns, version = encode, FEATURES, FORMAT
    parent = ProtocolValue.load(initial)
    if parent.retention is None:
        empty = {
            "format": RETENTION_FORMAT,
            "multipliers": [1.0] * GROUPS,
            "play_threshold": 1.0,
            "use_certified": True,
        }
        parent.retention = Retention.from_dict(empty)
        data["retention"] = empty
    conditioner = copy(parent.retention)
    if refit:
        conditioner.omission = None
    run = partial(
        _sample,
        policy=parent,
        seed=seed,
        roots=roots,
        empty_clues=empty_clues,
        encoder=encoder,
        conditioner=conditioner,
    )
    rows = [[], []]
    actions = 0
    with ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        for index, n, example in pool.map(run, range(deals), chunksize=4) if pool else map(run, range(deals)):
            rows[int(index % 10 == 9)].append(example)
            actions += n
    fit, val = (tuple(np.concatenate(v) for v in zip(*split)) for split in rows)
    x, p, y = fit
    w = np.zeros(len(columns), np.float32)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    step = 0
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), 512):
            idx = order[start : start + 512]
            obs = x[idx].astype(np.float32)
            delta = _predict(obs, p[idx], w)
            delta[np.arange(len(idx)), y[idx]] -= 1
            grad = np.einsum("ij,ijk->k", delta, obs) / len(idx) + 0.002 * w
            step += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            w -= rate * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    d = {
        "format": version,
        "features": columns,
        "weights": w.tolist(),
        "exponent": 1.0,
        "play_all": False,
        "training": {
            "seed": seed,
            "deals": deals,
            "epochs": epochs,
            "rate": rate,
            "roots": roots,
            "empty_clues": empty_clues,
            "environment_actions": actions,
            "fit_slots": len(y),
            "holdout_slots": len(val[2]),
            "parent_sha256": hashlib.sha256(raw).hexdigest(),
            "previous": _metrics(*val, np.zeros_like(w)),
            "fitted": _metrics(*val, w),
        },
    }
    if refit:
        d["exponent"] = original["exponent"]
        d["play_all"] = original["play_all"]
        d["training"].update(
            refit=True,
            without_omission=d["training"]["previous"],
            previous=_metrics(*val, np.asarray(original["weights"], dtype=np.float32) * d["exponent"]),
            fitted=_metrics(*val, w * d["exponent"]),
        )
    if address:
        original["address"] = d
    else:
        data["retention"]["omission"] = d
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--address", action="store_true")
    p.add_argument("--refit", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--deals", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--roots", type=int, default=3)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--rate", type=float, default=0.012)
    p.add_argument("--empty-clues", action=argparse.BooleanOptionalAction, default=False)
    args = vars(p.parse_args())
    out = args.pop("output")
    if out.exists():
        p.error("Choose a new output file")
    data = train(**args)
    write_report(data, out)
    head = data["retention"]["omission"]
    print(json.dumps(head.get("address", head)["training"]), flush=True)


if __name__ == "__main__":
    main()
