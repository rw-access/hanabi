"""Fit last-copy discard and clue overrides to a recurrent teammate's terminal scores."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
from random import Random

import numpy as np

from .accelerated import AcceleratedPolicy, move_id, observation
from .arena import MAX_TURNS
from .evaluate import deal_seeds, paired_lift, write_report
from .game import Game
from .pragmatic_belief import CARDS, PragmaticBelief, encode
from .response_clues import _hash, _training_deck
from .response_saves import _ceilings

FORMAT = "hanabi-recurrent-protection-v1"
OWN = ("playable", "dead", "loss", "critical", "visible_duplicate", "marked", "slot")
CLUE = ("count", "new", "playable", "unplayable", "dead", "loss", "at_risk_loss", "protected_slot", "rank")
STATIC = (
    "bias",
    "tokens",
    "deck",
    "score",
    "lives",
    "original_play",
    "original_discard",
    "original_clue",
    "gap",
    "close",
    "token_scarce",
    "late",
    "following_clue",
    "at_risk",
    "unmarked_risk",
)
BLOCK = STATIC + tuple(f"{side}_{k}" for side in ("original", "change") for k in OWN + CLUE)
DIM = len(BLOCK)
KINDS = ("discard", "hint")
MODES = ("literal", "belief")


def _base_decision(actor, view, state):
    obs = observation(view)
    logits, state = actor.predict(obs, state)
    natural = max(sorted(view["legal"], key=move_id), key=lambda m: logits[move_id(m)])
    return natural, state, obs, logits


def _chop_risks(view, obs):
    marks = obs[-350:].reshape(2, 5, 35)[1, :, 25:].any(axis=1)
    copies, caps = _ceilings(view)
    exposed = [i for i in range(len(view["partner"])) if not marks[i]][:2]
    loss = []
    for card in view["partner"]:
        c, r = card["color"], card["rank"]
        loss.append(caps[c] - r + 1 if view["fireworks"][c] < r <= caps[c] and copies[c, r] == 1 else 0)
    return marks, np.asarray(loss), exposed


def _options(view, natural, obs):
    if view["final_turns"] is not None:
        return []
    moves = [m for m in view["legal"] if natural["type"] == m["type"] == "discard" and m != natural]
    if view["clues"] and view["remaining"] > 1:
        _, loss, exposed = _chop_risks(view, obs)
        endangered = [view["partner"][i] for i in exposed if loss[i]]
        for m in view["legal"]:
            if m != natural and m["type"] == "hint" and any(c[m["kind"]] == m["value"] for c in endangered):
                moves.append(m)
    return moves


def _features(view, natural, options, obs, logits, belief, modes=MODES):
    x, p = encode(view)
    visible = {(c["color"], c["rank"]) for c in view["partner"]}
    duplicate = np.array([identity in visible for identity in CARDS])
    _, losses, exposed = _chop_risks(view, obs)
    own_marks = obs[-350:].reshape(2, 5, 35)[0, :, 25:].any(axis=1)[: len(view["hand"])]
    cards = view["partner"]
    _, ceilings = _ceilings(view)
    playable = np.asarray([c["rank"] == view["fireworks"][c["color"]] + 1 for c in cards])
    dead = np.asarray([not view["fireworks"][c["color"]] < c["rank"] <= ceilings[c["color"]] for c in cards])

    def clue(m):
        if m["type"] != "hint":
            return np.zeros(len(CLUE))
        hit = np.asarray([c[m["kind"]] == m["value"] for c in cards])
        new = np.asarray([c["knowledge"][m["kind"] + "s"] != [m["value"]] for c in cards])
        urgent = [i for i in exposed if hit[i] and losses[i]]
        return np.asarray(
            [
                hit.sum() / 5,
                (hit & new).sum() / 5,
                (hit & playable).sum() / 5,
                (hit & ~playable).sum() / 5,
                (hit & dead).sum() / 5,
                losses[hit].sum() / 5,
                sum(losses[i] for i in urgent) / 5,
                bool(urgent and urgent[0] == exposed[0]),
                m["kind"] == "rank",
            ]
        )

    hints = [clue(m) for m in (natural, *options)]
    state = [
        1.0,
        view["clues"] / 8,
        view["remaining"] / 40,
        view["score"] / 25,
        view["lives"] / 3,
        natural["type"] == "play",
        natural["type"] == "discard",
        natural["type"] == "hint",
    ]
    rows = {}
    for mode in modes:
        q = p if mode == "literal" else belief.predict(x, p)
        own = np.column_stack(
            [
                (q * x[:, :, 2]).sum(1),
                (q * x[:, :, 3]).sum(1),
                (q * x[:, :, 4]).sum(1) / 5,
                (q * (x[:, :, 4] > 0)).sum(1),
                q @ duplicate,
                own_marks,
                np.arange(len(q)) / 4,
            ]
        )

        def attrs(m, h):
            a = np.zeros(len(OWN)) if m["type"] == "hint" else own[m["index"]]
            return np.r_[a, h]

        base = attrs(natural, hints[0])
        out = []
        for j, m in enumerate(options):
            gap = max(0.0, float(logits[move_id(natural)] - logits[move_id(m)]))
            context = [
                *state,
                np.log1p(gap) / 4,
                1 / (1 + gap),
                view["clues"] <= 2,
                view["remaining"] <= 12,
                bool(view["history"] and view["history"][-1]["type"] == "hint"),
                max(losses, default=0) / 5,
                max((losses[i] for i in exposed), default=0) / 5,
            ]
            out.append(np.r_[context, base, attrs(m, hints[j + 1]) - base])
        rows[mode] = np.asarray(out, dtype=np.float32)
    return rows


class RecurrentProtection:
    """Per-seat memory is exactly the original recurrent actor's private observation history."""

    def __init__(self, actor, belief, coeff, cfg, mode="belief"):
        self.actor, self.belief, self.coeff, self.cfg, self.mode = actor, belief, coeff, cfg, mode
        if mode not in MODES or any(w.shape[1:] != (DIM,) for w in coeff.values()):
            raise ValueError("Invalid recurrent protection parameters")

    @classmethod
    def load(cls, path, *, mode="belief", margin=None):
        with np.load(path, allow_pickle=False) as z:
            if z["format"].item() != FORMAT or tuple(z["features"]) != BLOCK:
                raise ValueError("Unexpected recurrent protection format")
            with np.load(io.BytesIO(z["actor"].tobytes()), allow_pickle=False) as a:
                actor = AcceleratedPolicy(dict(a))
            belief = PragmaticBelief.load(io.BytesIO(z["prior"].tobytes()))
            cfg = json.loads(z["config"].item())
            if margin is not None:
                cfg["margin"] = margin
            return cls(actor, belief, {k: z[mode + "_" + k] for k in KINDS}, cfg, mode)

    def initial_state(self):
        return self.actor.initial_state()

    def step(self, view, previous):
        natural, state, obs, logits = _base_decision(self.actor, view, previous)
        return self.override(view, natural, obs, logits), state

    def override(self, view, natural, obs, logits):
        options = _options(view, natural, obs)
        if not options:
            return natural
        rows = _features(view, natural, options, obs, logits, self.belief, (self.mode,))[self.mode]
        best, value = natural, self.cfg["margin"]
        for m, x in zip(options, rows):
            ensemble = self.coeff[m["type"]] @ x
            estimate = float(ensemble.mean() - self.cfg["uncertainty"] * ensemble.std())
            if estimate > value:
                best, value = m, estimate
        return best


def _fork_score(game, act, states, actor):
    copied = deepcopy(game)
    states = list(states)
    copied.apply(act)
    while not copied.over:
        seat = copied.current
        action, states[seat] = actor.step(copied.view(seat), states[seat])
        copied.apply(action)
    return copied.score, copied.turn - game.turn


_WORK = None


def _init(actor, prior, model, margin):
    global _WORK
    if model:
        _WORK = {mode: RecurrentProtection.load(model, mode=mode, margin=margin) for mode in MODES}
    else:
        _WORK = AcceleratedPolicy.load(actor), PragmaticBelief.load(prior)


def _collect(job):
    i, seed, roots, alternatives = job
    actor, belief = _WORK
    g = Game(_training_deck(seed, i))
    states = [actor.initial_state(), actor.initial_state()]
    rng = Random(f"{FORMAT}:selection:{seed}:{i}")
    seen, keep = 0, []
    while not g.over:
        if g.turn >= MAX_TURNS:
            raise RuntimeError("Recurrent roll-in exceeded turn bound")
        s = g.current
        view = g.view(s)
        ref, states[s], obs, logits = _base_decision(actor, view, states[s])
        opts = _options(view, ref, obs)
        if opts:
            seen += 1
            n = len(keep) if len(keep) < roots else rng.randrange(seen)
            if n < roots:
                by_type = [[m for m in opts if m["type"] == k] for k in KINDS]
                # When possible probe both a slot change and a rescuing clue. Alternate policy-best
                # and random actions so poor recurrent logits do not exclude a valuable suggestion.
                choices = []
                rng.shuffle(by_type)
                for group in by_type:
                    if group:
                        choices.append(
                            rng.choice(group)
                            if rng.random() < 0.5
                            else max(group, key=lambda m: logits[move_id(m)])
                        )
                rest = [m for m in opts if m not in choices]
                rng.shuffle(rest)
                choices = (choices + rest)[:alternatives]
                item = deepcopy(g), tuple(states), ref, choices, obs, logits
                if n < len(keep):
                    keep[n] = item
                else:
                    keep.append(item)
        g.apply(ref)
    out = []
    steps = g.turn
    for original, hidden, ref, opts, obs, logits in keep:
        view = original.view(original.current)
        rows = _features(view, ref, opts, obs, logits, belief)
        for j, action in enumerate(opts):
            score, cost = _fork_score(original, action, hidden, actor)
            steps += cost
            out.append((KINDS.index(action["type"]), *(rows[m][j] for m in MODES), score - g.score))
    return i, out, len(keep), steps


def _fit(rows, output, actor, prior, seed, ridge, margin, uncertainty):
    if not rows:
        raise ValueError("No recurrent training examples")
    rng = np.random.default_rng(seed)
    deal = np.asarray([r[0] for r in rows])
    kind = np.asarray([r[1] for r in rows])
    y = np.asarray([r[-1] for r in rows])
    factors = rng.poisson(1.0, size=(12, deal.max() + 1))
    coeff = {}
    for k, name in enumerate(KINDS):
        use = kind == k
        for j, mode in enumerate(MODES):
            X = np.stack([r[2 + j] for r in rows])[use].astype(np.float64)
            t = y[use]
            ensembles = []
            for factor in factors:
                counts = factor[deal[use]]
                xp = X.T * counts
                ensembles.append(np.linalg.solve(xp @ X + ridge * np.eye(DIM), xp @ t))
            coeff[mode + "_" + name] = np.asarray(ensembles, dtype=np.float32)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        ridge=ridge,
        seed=seed,
        margin=margin,
        uncertainty=uncertainty,
        actor_sha256=_hash(actor),
        prior_sha256=_hash(prior),
    )
    np.savez_compressed(
        output,
        format=FORMAT,
        features=BLOCK,
        config=json.dumps(cfg),
        actor=np.frombuffer(Path(actor).read_bytes(), np.uint8),
        prior=np.frombuffer(Path(prior).read_bytes(), np.uint8),
        **coeff,
    )
    return cfg


def train(args):
    output = Path(args.output)
    folder = output.with_suffix(".shards")
    folder.mkdir(parents=True, exist_ok=True)
    args_init = (args.actor, args.prior, None, None)
    _init(*args_init)
    allrows = []
    cost = 0
    roots = 0
    fingerprint = hashlib.sha256(
        json.dumps(
            [_hash(__file__), _hash(args.actor), _hash(args.prior), args.seed, args.roots, args.alternatives]
        ).encode()
    ).hexdigest()
    with (
        ProcessPoolExecutor(args.workers, initializer=_init, initargs=args_init)
        if args.workers > 1
        else nullcontext() as pool
    ):
        for start in range(0, args.deals, 16):
            count = min(16, args.deals - start)
            target = folder / f"{start:06d}-{count}.npz"
            if target.exists():
                with np.load(target, allow_pickle=False) as z:
                    if z["fingerprint"].item() != fingerprint:
                        raise ValueError("Training shard provenance has changed")
                    allrows.extend(zip(z["deal"], z["kind"], z["literal"], z["belief"], z["delta"]))
                    cost += int(z["cost"])
                    roots += int(z["roots"])
                continue
            jobs = [(i, args.seed, args.roots, args.alternatives) for i in range(start, start + count)]
            batch = []
            steps = 0
            samples = 0
            for i, data, n, c in (pool.map if pool else map)(_collect, jobs):
                batch.extend((i, *r) for r in data)
                steps += c
                samples += n
            tmp = target.with_suffix(".partial.npz")
            columns = list(zip(*batch)) if batch else [[], [], np.empty((0, DIM)), np.empty((0, DIM)), []]
            np.savez_compressed(
                tmp,
                fingerprint=fingerprint,
                deal=columns[0],
                kind=columns[1],
                literal=columns[2],
                belief=columns[3],
                delta=columns[4],
                cost=steps,
                roots=samples,
            )
            tmp.replace(target)
            allrows.extend(batch)
            cost += steps
            roots += samples
            if (start + count) % 128 == 0:
                print("Training deals", start + count, flush=True)
    cfg = _fit(allrows, output, args.actor, args.prior, args.seed, args.ridge, args.margin, args.uncertainty)
    receipt = dict(
        config=cfg,
        deals=args.deals,
        roots=roots,
        environment_actions=cost,
        contrasts=len(allrows),
        checkpoint_sha256=_hash(output),
    )
    write_report(receipt, output.with_suffix(".json"))
    print(json.dumps(receipt), flush=True)


def _game(job):
    i, seed, modes = job
    deck, _ = deal_seeds("validation", seed, i)
    row = dict(index=i, deck=deck)
    actor = _WORK["belief"].actor
    for name in ("original", *modes):
        g = Game(deck)
        states = [actor.initial_state(), actor.initial_state()]
        changed = Counter()
        while not g.over:
            if g.turn >= MAX_TURNS:
                raise RuntimeError("Validation exceeded turn limit")
            s = g.current
            v = g.view(s)
            ref, states[s], obs, logits = _base_decision(actor, v, states[s])
            m = ref if name == "original" else _WORK[name].override(v, ref, obs, logits)
            if m != ref:
                changed[m["type"]] += 1
            g.apply(m)
        row[name] = dict(score=g.score, end=g.end, changes=dict(changed), turns=g.turn)
    return row


def compare(args):
    modes = MODES if args.literal else ("belief",)
    init = (None, None, args.model, args.margin)
    _init(*init)
    jobs = [(i, args.seed, modes) for i in range(args.deals)]
    rows = []
    with (
        ProcessPoolExecutor(args.workers, initializer=_init, initargs=init)
        if args.workers > 1
        else nullcontext() as pool
    ):
        for row in (pool.map if pool else map)(_game, jobs):
            rows.append(row)
            if len(rows) % 64 == 0:
                print("Validation deals", len(rows), flush=True)
    summary = {}
    for name in ("original", *modes):
        scores = [r[name]["score"] for r in rows]
        changes = Counter()
        for r in rows:
            changes.update(r[name]["changes"])
        summary[name] = dict(
            score=float(np.mean(scores)),
            perfect=scores.count(25),
            fuse=sum(r[name]["end"] == "fuse" for r in rows),
            changes=dict(changes),
            vs_original=paired_lift(
                [r[name]["score"] - r["original"]["score"] for r in rows], f"recurrent-response:{name}"
            ),
        )
    if args.literal:
        summary["belief"]["vs_literal"] = paired_lift(
            [r["belief"]["score"] - r["literal"]["score"] for r in rows], "recurrent-response:ablation"
        )
    write_report(
        dict(
            seed=args.seed,
            split="validation",
            strict_clues=True,
            deals=args.deals,
            checkpoint_sha256=_hash(args.model),
            source_sha256=_hash(__file__),
            margin=args.margin,
            summary=summary,
            rows=rows,
        ),
        Path(args.output),
    )
    print(json.dumps(summary), flush=True)


def transfer(source, actor, output):
    """Apply the exact fitted corrections to another recurrent actor with the same action interface."""
    with np.load(source, allow_pickle=False) as archive:
        arrays = dict(archive)
    if arrays["format"].item() != FORMAT:
        raise ValueError("Expected a recurrent protection model")
    cfg = json.loads(arrays["config"].item())
    cfg["fit_actor_sha256"] = cfg.get("fit_actor_sha256", cfg["actor_sha256"])
    cfg["fit_model_sha256"] = _hash(source)
    cfg["actor_sha256"] = _hash(actor)
    AcceleratedPolicy.load(actor)
    arrays.update(config=json.dumps(cfg), actor=np.frombuffer(Path(actor).read_bytes(), np.uint8))
    with Path(output).open("xb") as handle:
        np.savez_compressed(handle, **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="cmd", required=True)
    xf = cmds.add_parser("transfer")
    for name in ("source", "actor", "output"):
        xf.add_argument("--" + name, required=True)
    tr = cmds.add_parser("train")
    for name in ("actor", "prior"):
        tr.add_argument("--" + name, required=True)
    for name, default in (("roots", 4), ("alternatives", 2)):
        tr.add_argument("--" + name, type=int, default=default)
    for name, default in (("ridge", 24.0), ("margin", 0.25), ("uncertainty", 1.0)):
        tr.add_argument("--" + name, type=float, default=default)
    ev = cmds.add_parser("compare")
    ev.add_argument("--model", required=True)
    ev.add_argument("--literal", action="store_true")
    ev.add_argument("--margin", type=float)
    for p in (tr, ev):
        p.add_argument("--deals", type=int, required=True)
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--workers", type=int, default=1)
        p.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.cmd == "transfer":
        return transfer(args.source, args.actor, args.output)
    if args.deals < 1 or args.workers < 1:
        parser.error("Deal and worker counts must be positive")
    (train if args.cmd == "train" else compare)(args)


if __name__ == "__main__":
    main()
