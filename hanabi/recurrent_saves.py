"""Learn which protective actions improve a recurrent team's final score on matched physical deals."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import io
import json
from pathlib import Path
from random import Random

import numpy as np

from .accelerated import move_id, observation
from .arena import MAX_TURNS
from .endgame import _world
from .evaluate import deal_seeds, paired_lift, write_report
from .game import Game
from .pragmatic_belief import encode
from .recurrent_search import RecurrentSearch, _batch_predict, _early_candidates, reconstruct
from .response_clues import _hash, _joint_worlds, _training_deck
from .response_recurrent import _base_decision, _chop_risks
from .response_saves import _ceilings

FORMAT = "hanabi-recurrent-save-responses-v1"
MODES = ("recurrent", "literal")
STATS = (
    "root_loss",
    "partner_loss",
    "fuse",
    "score",
    "tokens",
    "partner_play",
    "partner_discard",
    "partner_hint",
    "critic",
)
STATIC = (
    "bias",
    "clue",
    "rank",
    "original_discard",
    "original_play",
    "original_hint",
    "tokens",
    "deck",
    "lives",
    "gap",
    "close",
    "ess",
    "old_own_risk",
    "new_own_risk",
    "old_own_dead",
    "new_own_dead",
    "targeted_height",
    "touches",
)
BLOCK = STATIC + tuple(f"{context}_{name}" for context in ("baseline", "change") for name in STATS)
CONTEXT = ("always", "clue", "few_tokens", "early")
DIM = len(BLOCK) * len(CONTEXT)


def _eligible(view, natural, obs, horizon=2):
    if view["remaining"] < 4:
        return False
    if natural["type"] == "discard":
        return True
    if not view["clues"]:
        return False
    marked, risk, exposed = _chop_risks(view, obs)
    if horizon > 2:
        exposed = [i for i, seen in enumerate(marked[: len(view["partner"])]) if not seen][:3]
    return any(risk[i] for i in exposed)


def _schema(horizon):
    if horizon == 2:
        return BLOCK
    return tuple(name.replace("partner_loss", "continuation_loss") for name in BLOCK)


def _probe(view, moves, worlds, weights, actor, state, partner, horizon=2):
    n, a = len(worlds), len(moves)
    ceiling = sum(_ceilings(view)[1].values())
    games, memories = [], []
    rows = np.zeros((n * a, len(STATS)))
    for i, draw in enumerate(worlds):
        for move in moves:
            game = _world(view, draw)
            game.apply(move)
            index = len(games)
            games.append(game)
            memories.append([state, partner[i]] if view["seat"] == 0 else [partner[i], state])
            rows[index, 0] = ceiling - sum(_ceilings(game.view(game.current))[1].values())
    for step in range(1, horizon):
        active = [i for i, g in enumerate(games) if not g.over]
        if not active:
            break
        views = [games[i].view(games[i].current) for i in active]
        states = np.stack([memories[i][games[i].current] for i in active])
        logits, updated = _batch_predict(actor, np.stack([observation(v) for v in views]), states)
        for k, (idx, v) in enumerate(zip(active, views)):
            g = games[idx]
            m = max(sorted(v["legal"], key=move_id), key=lambda m: logits[k, move_id(m)])
            if step == 1:
                rows[idx, 5:8] = (m["type"] == "play", m["type"] == "discard", m["type"] == "hint")
            memories[idx][g.current] = updated[k]
            g.apply(m)
    leaves, obs, leaf_states = [], [], []
    for i, g in enumerate(games):
        v = g.view(g.current)
        rows[i, 1] = ceiling - sum(_ceilings(v)[1].values()) - rows[i, 0]
        rows[i, 2:5] = (g.end == "fuse", g.score - view["score"], g.clues / 8)
        if not g.over:
            leaves.append(i)
            obs.append(observation(v))
            leaf_states.append(memories[i][g.current])
    if leaves:
        _, _, value = _batch_predict(actor, np.stack(obs), np.stack(leaf_states), value=True)
        rows[leaves, -1] = value
    return np.tensordot(weights, rows.reshape(n, a, -1), axes=1)


def _vectors(model, view, natural, obs, logits, state, mode, moves=None):
    x, p = encode(view)
    q = p
    if mode == "recurrent":
        frozen = model.belief.predict(x, p)
        q = model.posterior.predict(x, p, frozen, obs, state, logits)
    if moves is None:
        moves = _early_candidates(view, natural, logits, x, q, expanded=model.cfg.get("save_horizon", 2) > 2)
    if not moves:
        return [], np.empty((0, DIM))
    moves = [m for m in moves if m != natural]
    if not moves:
        return [], np.empty((0, DIM))
    worlds = _joint_worlds(view, p, q, model.cfg["worlds"])
    partner, w = reconstruct(
        view, worlds, model.actor, model.cfg["temperature"], model.cfg["history_strength"]
    )
    summary = _probe(
        view, [natural, *moves], worlds, w, model.actor, state, partner, model.cfg.get("save_horizon", 2)
    )
    public = public_statistics(view, natural, moves, obs, logits, x, q, 1 / (len(w) * np.sum(w * w)))
    rows = []
    for m, public_row, stats in zip(moves, public, summary[1:]):
        z = np.r_[public_row, summary[0], stats - summary[0]]
        ctx = (1.0, m["type"] == "hint", view["clues"] <= 2, view["remaining"] >= 22)
        rows.append(np.concatenate([active * z for active in ctx]))
    return moves, np.asarray(rows, dtype=np.float32)


def public_statistics(view, natural, moves, obs, logits, x, q, effective_fraction):
    """Compute the public, pre-simulation columns of a protective action contrast."""
    _, losses, exposed = _chop_risks(view, obs)
    dead = (q * x[:, :, 3]).sum(1)
    loss = (q * x[:, :, 4]).sum(1)

    def own(m, vec):
        return vec[m["index"]] if m["type"] == "discard" else 0.0

    rows = []
    for m in moves:
        clue = m["type"] == "hint"
        hit = [i for i, c in enumerate(view["partner"]) if clue and c[m["kind"]] == m["value"]]
        gap = max(0.0, float(logits[move_id(natural)] - logits[move_id(m)]))
        public = [
            1.0,
            clue,
            m.get("kind") == "rank",
            natural["type"] == "discard",
            natural["type"] == "play",
            natural["type"] == "hint",
            view["clues"] / 8,
            view["remaining"] / 40,
            view["lives"] / 3,
            np.log1p(gap) / 4,
            1 / (1 + gap),
            effective_fraction,
            own(natural, loss),
            own(m, loss),
            own(natural, dead),
            own(m, dead),
            sum(losses[i] for i in hit if i in exposed),
            len(hit) / 5,
        ]
        rows.append(public)
    return np.asarray(rows, dtype=np.float32)


class RecurrentSaves:
    def __init__(self, base, weights, cfg, mode):
        self.base, self.actor, self.weights, self.cfg, self.mode = base, base.actor, weights, cfg, mode
        self.cost = Counter()
        if weights.ndim != 2 or weights.shape[1] != DIM or mode not in MODES:
            raise ValueError("Invalid recurrent save model")

    @classmethod
    def load(cls, path, *, mode=None, margin=None):
        with np.load(path, allow_pickle=False) as z:
            cfg = json.loads(z["config"].item())
            if z["format"].item() != FORMAT or tuple(z["features"]) != _schema(cfg.get("horizon", 2)):
                raise ValueError("Wrong recurrent save model")
            mode = mode or cfg.get("default_mode", "recurrent")
            if margin is not None:
                cfg["margin"] = margin
            buf = io.BytesIO(z["base"].tobytes())
            frozen_late = RecurrentSearch.load(buf)
            probe = RecurrentSearch(
                frozen_late.actor,
                frozen_late.belief,
                {
                    **frozen_late.cfg,
                    "worlds": cfg["worlds"],
                    "history_strength": cfg["history_strength"],
                    "save_horizon": cfg.get("horizon", 2),
                },
                frozen_late.posterior,
            )
            key = mode + "_anchored" if cfg.get("anchored") else mode
            result = cls(probe, z[key], cfg, mode)
            result.late = frozen_late if cfg.get("use_frozen_late") else probe
            return result

    def initial_state(self):
        return self.actor.initial_state()

    def step(self, view, previous):
        ref, state, obs, logits = _base_decision(self.actor, view, previous)
        return self.override(view, ref, obs, logits, state), state

    def override(self, view, ref, obs, logits, state):
        if self.cfg.get("late", False) and view["remaining"] <= self.late.cfg["remaining"]:
            return self.late.search(view, ref, logits, state)
        if not _eligible(view, ref, obs, self.cfg.get("horizon", 2)):
            return ref
        moves, rows = _vectors(self.base, view, ref, obs, logits, state, self.mode)
        if not moves:
            return ref
        self.cost.update(save_roots=1, save_probes=(len(moves) + 1) * self.cfg["worlds"])
        estimates = rows @ self.weights.T
        values = estimates.mean(1) - self.cfg["uncertainty"] * estimates.std(1)
        prevented = -(rows[:, BLOCK.index("change_root_loss")] + rows[:, BLOCK.index("change_partner_loss")])
        values = np.where(prevented >= self.cfg["minimum_prevented"], values, -np.inf)
        i = int(np.argmax(values))
        return moves[i] if values[i] > self.cfg["margin"] else ref

    def search(self, view, natural, logits, state):
        return self.override(view, natural, observation(view), logits, state)


def configure(
    source,
    output,
    margin=None,
    minimum_prevented=None,
    late=False,
    mode="recurrent",
    anchored=False,
    late_policy="frozen",
):
    with np.load(source, allow_pickle=False) as z:
        arrays = dict(z)
    if arrays["format"].item() != FORMAT:
        raise ValueError("Expected a recurrent save checkpoint")
    cfg = json.loads(arrays["config"].item())
    cfg.update(
        late=late,
        use_frozen_late=bool(late and late_policy == "frozen"),
        default_mode=mode,
        anchored=anchored,
        fit_sha256=_hash(source),
    )
    if margin is not None:
        cfg["margin"] = margin
    if minimum_prevented is not None:
        cfg["minimum_prevented"] = minimum_prevented
    arrays["config"] = json.dumps(cfg)
    with Path(output).open("xb") as handle:
        np.savez_compressed(handle, **arrays)


_MODELS = None


def _init(base, model, worlds, strength, margin, horizon=2):
    global _MODELS
    if base:
        _MODELS = RecurrentSearch.load(base, worlds=worlds, history_strength=strength, save_horizon=horizon)
    else:
        _MODELS = {m: RecurrentSaves.load(model, mode=m, margin=margin) for m in MODES}


def _fork_labels(root, move, hidden, actor, horizon=2):
    g = deepcopy(root)
    hidden = list(hidden)
    g.apply(move)
    while not g.over and g.turn - root.turn < horizon:
        seat = g.current
        reply, hidden[seat] = actor.step(g.view(seat), hidden[seat])
        g.apply(reply)
    reachable = 0 if g.end == "fuse" else sum(_ceilings(g.view(g.current))[1].values())
    while not g.over:
        seat = g.current
        action, hidden[seat] = actor.step(g.view(seat), hidden[seat])
        g.apply(action)
    return g.score, reachable, g.turn - root.turn


def _collect(job):
    i, seed, roots, alternatives = job
    model = _MODELS
    actor = model.actor
    rng = Random(f"{FORMAT}/{seed}/{i}")
    g = Game(_training_deck(seed, i))
    states = [actor.initial_state(), actor.initial_state()]
    entries = []
    lost = set()
    horizon = model.cfg.get("save_horizon", 2)
    cap = 25
    trajectory_caps = [cap]
    while not g.over:
        if g.turn >= MAX_TURNS:
            raise RuntimeError("Save roll-in exceeded turn bound")
        s = g.current
        v = g.view(s)
        ref, states[s], obs, logits = _base_decision(actor, v, states[s])
        if _eligible(v, ref, obs, horizon):
            entries.append((deepcopy(g), tuple(states), ref, obs, logits))
        turn = g.turn
        g.apply(ref)
        next_cap = sum(_ceilings(g.view(g.current))[1].values())
        if next_cap < cap:
            lost.add(turn)
        cap = next_cap
        trajectory_caps.append(0 if g.end == "fuse" else cap)
    positive = []
    negative = []
    for entry in entries:
        t = entry[0].turn
        (positive if any(t + j in lost for j in range(horizon)) else negative).append(entry)
    chosen = rng.sample(negative, min(roots, len(negative)))
    # Inverse sampling weights preserve the original distribution despite retaining every
    # decision at which the unmodified trajectory lost an attainable stack rank.
    records = [(e, 1.0, 1) for e in positive] + [(e, len(negative) / len(chosen), 0) for e in chosen]
    rows = []
    steps = g.turn
    for (root, h, ref, obs, logits), prob_weight, was_loss in records:
        v = root.view(root.current)
        x, p = encode(v)
        q = model.posterior.predict(x, p, model.belief.predict(x, p), obs, h[root.current], logits)
        opts = _early_candidates(v, ref, logits, x, q, expanded=horizon > 2)
        for m in _early_candidates(v, ref, logits, x, p, expanded=horizon > 2):
            if m not in opts:
                opts.append(m)
        opts = [m for m in opts if m != ref]
        if not opts:
            continue
        if len(opts) > alternatives:
            best = max(opts, key=lambda m: logits[move_id(m)])
            other = [m for m in opts if m != best]
            if alternatives == 1:
                opts = [rng.choice(opts)]
            else:
                opts = [best, *rng.sample(other, alternatives - 1)]
        both = [_vectors(model, v, ref, obs, logits, h[root.current], mode, opts)[1] for mode in MODES]
        for j, m in enumerate(opts):
            score, reachable, cost = _fork_labels(root, m, h, actor, horizon)
            steps += cost
            rows.append(
                (
                    i,
                    prob_weight,
                    was_loss,
                    both[0][j],
                    both[1][j],
                    score - g.score,
                    reachable - trajectory_caps[min(root.turn + horizon, g.turn)],
                )
            )
    return rows, steps, len(positive), len(negative)


def train(args):
    folder = Path(args.output).with_suffix(".shards")
    folder.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        seed=args.seed,
        base_sha256=_hash(args.base),
        worlds=args.worlds,
        history_strength=args.history_strength,
        roots=args.roots,
        alternatives=args.alternatives,
        horizon=args.horizon,
        source_sha256=_hash(__file__),
    )
    init = (args.base, None, args.worlds, args.history_strength, None, args.horizon)
    _init(*init)
    cfg["actor_sha256"] = _MODELS.cfg["actor_sha256"]
    rows = []
    stats = Counter()
    with (
        ProcessPoolExecutor(args.workers, initializer=_init, initargs=init)
        if args.workers > 1
        else nullcontext() as pool
    ):
        for start in range(0, args.deals, 16):
            count = min(16, args.deals - start)
            path = folder / f"{start:06}-{count}.npz"
            if not path.exists():
                batch = []
                local = Counter()
                for data, cost, pos, neg in (pool.map if pool else map)(
                    _collect,
                    [(i, args.seed, args.roots, args.alternatives) for i in range(start, start + count)],
                ):
                    batch.extend(data)
                    local.update(actions=cost, positive_eligible=pos, negative_eligible=neg)
                data = (
                    list(zip(*batch))
                    if batch
                    else [[], [], [], np.empty((0, DIM)), np.empty((0, DIM)), [], []]
                )
                tmp = path.with_suffix(".partial.npz")
                np.savez_compressed(
                    tmp,
                    config=json.dumps(cfg),
                    stats=json.dumps(local),
                    deal=data[0],
                    weight=data[1],
                    was_loss=data[2],
                    recurrent=data[3],
                    literal=data[4],
                    target=data[5],
                    immediate=data[6],
                )
                tmp.replace(path)
            with np.load(path, allow_pickle=False) as z:
                if cfg != json.loads(z["config"].item()):
                    raise ValueError("Save shard provenance changed")
                rows.extend(
                    zip(
                        z["deal"],
                        z["weight"],
                        z["was_loss"],
                        z["recurrent"],
                        z["literal"],
                        z["target"],
                        z["immediate"],
                    )
                )
                stats.update(json.loads(z["stats"].item()))
            if (start + count) % 128 == 0:
                print("Terminal training deals", start + count, flush=True)
    deal, weight, positive, _, _, y, immediate = map(np.asarray, zip(*rows))
    weights = {}
    rng = np.random.default_rng(args.seed)
    ensemble = rng.poisson(1.0, (12, args.deals))
    for idx, mode in enumerate(MODES):
        X = np.stack([r[3 + idx] for r in rows]).astype(np.float64)
        fitted = []
        for draw in ensemble:
            w = weight * draw[deal]
            w *= len(w) / max(w.sum(), 1)
            Xt = X.T * w
            # Subtract the realized two-action change in attainable ceiling from the
            # terminal return, then add its public counterfactual expectation at inference.
            # This second fit isolates subsequent damage and progress from immediate card loss.
            targets = np.column_stack([y, y - immediate])
            fitted.append(np.linalg.solve(Xt @ X + args.ridge * np.eye(DIM), Xt @ targets))
        ensemble_weights = np.asarray(fitted, dtype=np.float32)
        weights[mode] = ensemble_weights[:, :, 0]
        anchored = ensemble_weights[:, :, 1].copy()
        for name in ("change_root_loss", "change_partner_loss"):
            anchored[:, BLOCK.index(name)] -= 1
        weights[mode + "_anchored"] = anchored
    cfg.update(
        ridge=args.ridge,
        margin=args.margin,
        uncertainty=args.uncertainty,
        minimum_prevented=args.minimum_prevented,
    )
    np.savez_compressed(
        args.output,
        format=FORMAT,
        features=_schema(args.horizon),
        config=json.dumps(cfg),
        base=np.frombuffer(Path(args.base).read_bytes(), np.uint8),
        **weights,
    )
    write_report(
        dict(
            config=cfg,
            sampled_contrasts=len(rows),
            positive_contrasts=int(positive.sum()),
            deals=args.deals,
            stats=dict(stats),
            model_sha256=_hash(args.output),
        ),
        Path(args.output).with_suffix(".json"),
    )


def _compare(job):
    i, seed, control = job
    deck, _ = deal_seeds("validation", seed, i)
    row = dict(index=i, deck=deck)
    actor = _MODELS["recurrent"].actor
    for mode in ("original", *(MODES if control else ("recurrent",))):
        g = Game(deck)
        states = [actor.initial_state(), actor.initial_state()]
        changes = Counter()
        while not g.over:
            s = g.current
            v = g.view(s)
            ref, states[s], obs, logits = _base_decision(actor, v, states[s])
            out = ref if mode == "original" else _MODELS[mode].override(v, ref, obs, logits, states[s])
            if out != ref:
                changes[ref["type"] + "-to-" + out["type"]] += 1
            g.apply(out)
        row[mode] = dict(score=g.score, end=g.end, changes=dict(changes))
    return row


def compare(args):
    init = (None, args.model, None, None, args.margin)
    _init(*init)
    rows = []
    with (
        ProcessPoolExecutor(args.workers, initializer=_init, initargs=init)
        if args.workers > 1
        else nullcontext() as pool
    ):
        for r in (pool.map if pool else map)(
            _compare, [(i, args.seed, args.literal) for i in range(args.deals)]
        ):
            rows.append(r)
            if len(rows) % 32 == 0:
                print("Validation games", len(rows), flush=True)
    summary = {}
    for m in ("original", *(MODES if args.literal else ("recurrent",))):
        vals = [r[m]["score"] for r in rows]
        changes = Counter()
        for r in rows:
            changes.update(r[m]["changes"])
        summary[m] = dict(
            score=float(np.mean(vals)),
            perfect=vals.count(25),
            fuse=sum(r[m]["end"] == "fuse" for r in rows),
            changes=dict(changes),
            vs_original=paired_lift(
                [r[m]["score"] - r["original"]["score"] for r in rows], "response-save/" + m
            ),
        )
    if args.literal:
        summary["recurrent"]["vs_literal"] = paired_lift(
            [r["recurrent"]["score"] - r["literal"]["score"] for r in rows], "response-save/ablation"
        )
    write_report(
        dict(
            split="validation",
            strict_clues=True,
            seed=args.seed,
            deals=args.deals,
            model_sha256=_hash(args.model),
            source_sha256=_hash(__file__),
            summary=summary,
            rows=rows,
        ),
        args.output,
    )
    print(json.dumps(summary), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="cmd", required=True)
    c = cmd.add_parser("configure")
    c.add_argument("--source", required=True)
    c.add_argument("--output", required=True)
    c.add_argument("--margin", type=float)
    c.add_argument("--minimum-prevented", type=float)
    c.add_argument("--late", action="store_true")
    c.add_argument(
        "--late-policy",
        choices=("frozen", "probe"),
        default="frozen",
        help="Use the embedded late search budget or the protective probe budget",
    )
    c.add_argument("--anchored", action="store_true")
    c.add_argument("--mode", choices=MODES, default="recurrent")
    t = cmd.add_parser("train")
    t.add_argument("--base", required=True)
    t.add_argument("--horizon", type=int, choices=range(2, 11), default=2)
    for k, v in (("worlds", 6), ("roots", 4), ("alternatives", 2)):
        t.add_argument("--" + k, type=int, default=v)
    for k, v in (
        ("history-strength", 0.35),
        ("ridge", 30.0),
        ("uncertainty", 1.0),
        ("margin", 0.18),
        ("minimum-prevented", 0.10),
    ):
        t.add_argument("--" + k, type=float, default=v)
    e = cmd.add_parser("compare")
    e.add_argument("--model", required=True)
    e.add_argument("--literal", action="store_true")
    e.add_argument("--margin", type=float)
    for sub in (t, e):
        sub.add_argument("--deals", type=int, required=True)
        sub.add_argument("--seed", type=int, required=True)
        sub.add_argument("--workers", type=int, default=1)
        sub.add_argument("--output", required=True)
    args = p.parse_args()
    if args.cmd == "configure":
        return configure(
            args.source,
            args.output,
            args.margin,
            args.minimum_prevented,
            args.late,
            args.mode,
            args.anchored,
            args.late_policy,
        )
    (train if args.cmd == "train" else compare)(args)


if __name__ == "__main__":
    main()
