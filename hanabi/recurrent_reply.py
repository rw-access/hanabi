"""Predict how a recurrent teammate answers each legal clue, then learn a terminal-score correction."""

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
from .evaluate import write_report
from .game import Game
from .pragmatic_belief import CARDS, encode
from .recurrent_search import RecurrentSearch
from .recurrent_saves import _fork_labels
from .response_clues import _hash, _training_deck
from .response_recurrent import _base_decision
from .response_saves import _ceilings

FORMAT = "hanabi-recurrent-reply-predictor-v1"
POLICY = "hanabi-recurrent-reply-saves-v1"
IDX = {card: i for i, card in enumerate(CARDS)}
OUTCOMES = (
    "own_loss",
    "partner_loss",
    "progress",
    "misplay",
    "tokens",
    "reply_discard",
    "reply_play",
    "reply_hint",
    "entropy",
    "critical_touches",
    "touches",
)
CONTEXT = ("always", "original_discard", "candidate_hint", "few_tokens", "early")
BLOCK = (
    "bias",
    "clue",
    "rank",
    "original_hint",
    "original_play",
    "original_discard",
    "gap",
    "near",
    "clues",
    "deck",
    "lives",
) + tuple(f"{side}_{k}" for side in ("original", "change") for k in OUTCOMES)
DIM = len(BLOCK) * len(CONTEXT)


def _public_features(base, v, ref, states, obs, logits):
    x, p = encode(v)
    frozen = base.belief.predict(x, p)
    q = base.posterior.predict(x, p, frozen, obs, states, logits)
    padded = np.zeros((5, 25), np.float32)
    padded[: len(q)] = q
    ctx = np.r_[obs, states, np.clip(logits - logits.max(), -40, 0) / 10, padded.ravel()].astype(np.float32)
    opts = [ref] + [
        m
        for m in sorted(v["legal"], key=move_id)
        if m != ref and (m["type"] == "hint" or (m["type"] == "discard" and ref["type"] == "discard"))
    ]
    cond = []
    for m in opts:
        act = np.zeros(20, np.float32)
        act[move_id(m)] = 1
        is_hint = m["type"] == "hint"
        hit = np.zeros(5)
        novel = np.zeros(5)
        if is_hint:
            for i, c in enumerate(v["partner"]):
                hit[i] = c[m["kind"]] == m["value"]
                novel[i] = hit[i] and c["knowledge"][m["kind"] + "s"] != [m["value"]]
        face = np.zeros(25) if is_hint else q[m["index"]]
        cond.append(
            np.r_[
                act,
                hit,
                novel,
                face,
                np.log1p(max(0.0, float(logits[move_id(ref)] - logits[move_id(m)]))) / 4,
                float(m == ref),
                v["clues"] / 8,
                v["remaining"] / 40,
            ]
        )
    return ctx, np.asarray(cond, dtype=np.float32), q, x, opts


class ReplyPredictor:
    def __init__(self, weights):
        self.w = weights

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            if z["format"].item() != FORMAT:
                raise ValueError("Wrong public reply predictor")
            return cls({k: z[k] for k in ("ctx", "ctxbias", "cond", "mixed", "mixbias", "out", "outbias")})

    def predict(self, ctx, cond):
        h = np.maximum(ctx @ self.w["ctx"] + self.w["ctxbias"] + cond @ self.w["cond"], 0)
        z = np.maximum(h @ self.w["mixed"] + self.w["mixbias"], 0) @ self.w["out"] + self.w["outbias"]
        p = np.exp(z - z.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)


def _public_reply_probs(v, move, q, prediction):
    """Condition predicted replies on legality that is certain from the speaker's view."""
    allowed = np.ones(20, dtype=bool)
    n = len(v["partner"])
    allowed[n:5] = False
    allowed[5 + n : 10] = False
    clues = v["clues"] + int(move["type"] == "discard") - int(move["type"] == "hint")
    if clues >= 8:
        allowed[:5] = False
    if clues == 0 and move["type"] != "play":
        allowed[10:] = False
    if move["type"] == "hint" and not v.get("empty_clues", False):
        # Only clues to the actor's physically possible colors and ranks can be returned.
        from .accelerated import COLORS

        possible = q.sum(0) > 0
        allowed[10:15] &= np.asarray(
            [any(p and card[0] == color for p, card in zip(possible, CARDS)) for color in COLORS]
        )
        allowed[15:] &= np.asarray(
            [any(p and card[1] == rank for p, card in zip(possible, CARDS)) for rank in range(1, 6)]
        )
    conditioned = prediction * allowed
    if conditioned.sum() == 0:
        return allowed / allowed.sum()
    return conditioned / conditioned.sum()


def _outcomes(v, moves, cond, q, x, reply):
    copies, ceiling = _ceilings(v)
    cards = v["partner"]
    heights = v["fireworks"]
    rows = []
    for m, features, prob in zip(moves, cond, reply):
        prob = _public_reply_probs(v, m, q, prob)
        own = np.zeros(25) if m["type"] == "hint" else q[m["index"]]
        removes = own.copy()
        played = np.zeros(25)
        if m["type"] == "play":
            playable = x[m["index"], :, 2] > 0
            played[playable] = own[playable]
            removes[playable] = 0
        own_loss = 0.0
        # The card property depends only on board and copies. The encoded tensor masks
        # identities impossible in each slot, so compute the relevant slot's own loss there.
        if m["type"] != "hint":
            own_loss = float(removes @ x[m["index"], :, 4])
        risk = []
        playable = []
        for c in cards:
            color, r = c["color"], c["rank"]
            j = IDX[color, r]
            h = heights[color]
            amount = ceiling[color] - r + 1 if h < r <= ceiling[color] else 0
            risk.append(
                amount * (float(copies[color, r] == 1) + (removes[j] if copies[color, r] == 2 else 0))
            )
            chance = float(r == h + 1) * (1 - played[j])
            if r == h + 2:
                chance += played[IDX[color, r - 1]]
            playable.append(chance)
        risk = np.asarray(risk)
        playable = np.asarray(playable)
        n = len(cards)
        discard = prob[:n]
        play = prob[5 : 5 + n]
        bad = play @ (1 - playable)
        next_loss = (discard + play * (1 - playable)) @ risk
        token = (
            v["clues"]
            + (m["type"] == "discard")
            - (m["type"] == "hint")
            + sum(played[j] for j, (_, r) in enumerate(CARDS) if r == 5)
        )
        hit = features[20 : 20 + n]
        rows.append(
            [
                own_loss,
                next_loss,
                played.sum() + play @ playable,
                bad + (m["type"] == "play") * (1 - played.sum()),
                token / 8,
                discard.sum(),
                play.sum(),
                prob[10:].sum(),
                -np.sum(prob * np.log(np.maximum(prob, 1e-12))) / 3,
                hit @ risk,
                hit.sum() / 5,
            ]
        )
    return np.asarray(rows)


def _rows(v, ref, logits, opts, out):
    z = []
    for m, stats in zip(opts, out):
        gap = max(0.0, float(logits[move_id(ref)] - logits[move_id(m)]))
        base = np.r_[
            1.0,
            m["type"] == "hint",
            m.get("kind") == "rank",
            ref["type"] == "hint",
            ref["type"] == "play",
            ref["type"] == "discard",
            np.log1p(gap) / 4,
            1 / (1 + gap),
            v["clues"] / 8,
            v["remaining"] / 40,
            v["lives"] / 3,
            out[0],
            stats - out[0],
        ]
        z.append(
            np.concatenate(
                [
                    a * base
                    for a in (
                        1.0,
                        ref["type"] == "discard",
                        m["type"] == "hint",
                        v["clues"] <= 2,
                        v["remaining"] >= 22,
                    )
                ]
            )
        )
    return np.asarray(z, dtype=np.float32)


class FastProtection:
    def __init__(self, base, reply, weights, cfg):
        self.base, self.actor, self.reply, self.weights, self.cfg = base, base.actor, reply, weights, cfg
        self.cost = Counter()

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            if z["format"].item() != POLICY or tuple(z["features"]) != BLOCK:
                raise ValueError("Wrong fast response model")
            base = RecurrentSearch.load(io.BytesIO(z["base"].tobytes()))
            reply = ReplyPredictor.load(io.BytesIO(z["reply"].tobytes()))
            cfg = json.loads(z["config"].item())
            return cls(base, reply, z["anchored" if cfg["anchored"] else "direct"], cfg)

    def initial_state(self):
        return self.actor.initial_state()

    def step(self, v, prev):
        ref, hidden, obs, logits = _base_decision(self.actor, v, prev)
        return self.search(v, ref, logits, hidden, obs), hidden

    def search(self, v, ref, logits, hidden, obs=None):
        if self.cfg["late"] and v["remaining"] <= self.base.cfg["remaining"]:
            return self.base.search(v, ref, logits, hidden)
        if v["remaining"] < 4 or not (v["clues"] or ref["type"] == "discard"):
            return ref
        ctx, cond, q, x, opts = _public_features(
            self.base, v, ref, hidden, observation(v) if obs is None else obs, logits
        )
        if len(opts) < 2:
            return ref
        probs = self.reply.predict(ctx, cond)
        out = _outcomes(v, opts, cond, q, x, probs)
        rows = _rows(v, ref, logits, opts, out)
        est = rows @ self.weights.T
        values = est.mean(1) - self.cfg["uncertainty"] * est.std(1)
        saved = out[0, :2].sum() - out[:, :2].sum(1)
        values = np.where(saved >= self.cfg["minimum"], values, -np.inf)
        values[0] = -np.inf
        index = int(np.argmax(values))
        self.cost.update(reply_roots=1, reply_proposals=len(opts))
        return opts[index] if values[index] > self.cfg["margin"] else ref


_BASE = None
_REPLY = None


def _init(base, reply=None):
    global _BASE, _REPLY
    _BASE = RecurrentSearch.load(base)
    _REPLY = ReplyPredictor.load(reply) if reply else None


def _play(i, seed, roots):
    g = Game(_training_deck(seed, i))
    actor = _BASE.actor
    h = [actor.initial_state(), actor.initial_state()]
    rng = Random(f"{FORMAT}/{seed}/{i}")
    count = 0
    kept = []
    caps = [25]
    while not g.over:
        if g.turn >= MAX_TURNS:
            raise RuntimeError("Reply roll-in exceeded turn limit")
        s = g.current
        v = g.view(s)
        ref, h[s], obs, logits = _base_decision(actor, v, h[s])
        if v["remaining"] >= 4 and (v["clues"] or ref["type"] == "discard"):
            count += 1
            k = len(kept) if len(kept) < roots else rng.randrange(count)
            if k < roots:
                item = deepcopy(g), tuple(h), ref, obs, logits
                if k < len(kept):
                    kept[k] = item
                else:
                    kept.append(item)
        g.apply(ref)
        caps.append(0 if g.end == "fuse" else sum(_ceilings(g.view(g.current))[1].values()))
    return g, kept, caps, rng


def _reply_game(job):
    i, seed, roots = job
    g, kept, _, rng = _play(i, seed, roots)
    entries = []
    for root, h, ref, obs, logits in kept:
        s = root.current
        v = root.view(s)
        ctx, cond, _, _, opts = _public_features(_BASE, v, ref, h[s], obs, logits)
        if len(opts) < 2:
            continue
        ids = [0]
        other = list(range(1, len(opts)))
        rng.shuffle(other)
        _, cap = _ceilings(v)
        targeted = [
            j
            for j in other
            if opts[j]["type"] == "hint"
            and any(
                c[opts[j]["kind"]] == opts[j]["value"] and c["rank"] == 5 and cap[c["color"]] == 5
                for c in v["partner"]
            )
        ]
        if targeted:
            ids.append(targeted[0])
        remaining = [j for j in other if j not in ids]
        if remaining:
            ids.append(
                max(remaining, key=lambda j: logits[move_id(opts[j])])
                if rng.random() < 0.5
                else rng.choice(remaining)
            )
        more = [j for j in other if j not in ids]
        if more:
            ids.append(rng.choice(more))
        targets = []
        cs = []
        for j in ids:
            fork = deepcopy(root)
            fork.apply(opts[j])
            if fork.over:
                continue
            partner = fork.current
            reply, _ = _BASE.actor.step(fork.view(partner), h[partner])
            targets.append(move_id(reply))
            cs.append(cond[j])
        if targets:
            entries.append((ctx, np.stack(cs), targets))
    return entries, g.turn


def collect(args):
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    cfg = dict(base_sha256=_hash(args.base), seed=args.seed, roots=args.roots, source_sha256=_hash(__file__))
    _init(args.base)
    manifest = []
    with (
        ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.base,))
        if args.workers > 1
        else nullcontext() as pool
    ):
        for split, n, offset in (("train", args.deals, 0), ("heldout", args.heldout, 1 << 30)):
            for start in range(0, n, 32):
                size = min(32, n - start)
                path = folder / f"{split}-{start:06}-{size}.npz"
                if not path.exists():
                    ctx = []
                    cond = []
                    ids = []
                    target = []
                    turns = 0
                    for samples, cost in (pool.map if pool else map)(
                        _reply_game, [(offset + i, args.seed, args.roots) for i in range(start, start + size)]
                    ):
                        turns += cost
                        for root, opts, t in samples:
                            ids.extend([len(ctx)] * len(t))
                            ctx.append(root)
                            cond.extend(opts)
                            target.extend(t)
                    tmp = path.with_suffix(".partial.npz")
                    np.savez_compressed(
                        tmp,
                        config=json.dumps(cfg),
                        ctx=np.asarray(ctx, np.float16),
                        cond=np.asarray(cond, np.float16),
                        index=np.asarray(ids, np.int32),
                        target=np.asarray(target, np.int8),
                        turns=turns,
                    )
                    tmp.replace(path)
                with np.load(path, allow_pickle=False) as z:
                    if json.loads(z["config"].item()) != cfg:
                        raise ValueError("Reply data provenance changed")
                    manifest.append(
                        dict(
                            split=split,
                            file=path.name,
                            deals=size,
                            rows=len(z["target"]),
                            turns=int(z["turns"]),
                            sha256=_hash(path),
                        )
                    )
                if (start + size) % 256 == 0:
                    print(split, start + size, flush=True)
    write_report(dict(config=cfg, shards=manifest), folder / "data.json")


def fit(args):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    folder = Path(args.data)
    man = json.loads((folder / "data.json").read_text())
    sets = {}
    for s in ("train", "heldout"):
        ctx = []
        conds = []
        ids = []
        t = []
        offset = 0
        for e in man["shards"]:
            if e["split"] != s:
                continue
            path = folder / e["file"]
            if _hash(path) != e["sha256"]:
                raise ValueError("Reply training shard hash mismatch")
            with np.load(path, allow_pickle=False) as z:
                ctx.append(z["ctx"])
                conds.append(z["cond"])
                ids.append(z["index"] + offset)
                t.append(z["target"])
                offset += len(z["ctx"])
        sets[s] = tuple(np.concatenate(a) for a in (ctx, conds, ids, t))
    tr = sets["train"]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.ctx = nn.Linear(tr[0].shape[1], 256)
            self.cond = nn.Linear(tr[1].shape[1], 256, bias=False)
            self.mixed = nn.Linear(256, 128)
            self.out = nn.Linear(128, 20)

        def forward(self, ctx, cond):
            return self.out(torch.relu(self.mixed(torch.relu(self.ctx(ctx) + self.cond(cond)))))

    net = Net().to(args.device)
    optim = torch.optim.AdamW(net.parameters(), lr=args.rate, weight_decay=0.002)

    def batch(data, which):
        ctx, cond, index, t = data
        return (
            torch.as_tensor(ctx[index[which]], dtype=torch.float32, device=args.device),
            torch.as_tensor(cond[which], dtype=torch.float32, device=args.device),
            torch.as_tensor(t[which], dtype=torch.long, device=args.device),
        )

    metrics = []
    best = float("inf")
    params = None
    for epoch in range(args.epochs):
        net.train()
        order = rng.permutation(len(tr[-1]))
        for start in range(0, len(order), args.batch):
            ctx, cond, y = batch(tr, order[start : start + args.batch])
            loss = nn.functional.cross_entropy(net(ctx, cond), y)
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optim.step()
        test = sets["heldout"]
        nt = len(test[-1])
        nll = 0.0
        correct = 0
        net.eval()
        with torch.no_grad():
            for start in range(0, nt, args.batch):
                ctx, cond, y = batch(test, slice(start, start + args.batch))
                z = net(ctx, cond)
                nll += float(nn.functional.cross_entropy(z, y, reduction="sum"))
                correct += int((z.argmax(-1) == y).sum())
        metrics.append([nll / nt, correct / nt])
        if nll < best:
            best = nll
            params = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}
        print("Epoch", epoch + 1, "held-out NLL/accuracy", metrics[-1], flush=True)
    w = dict(
        ctx=params["ctx.weight"].T,
        ctxbias=params["ctx.bias"],
        cond=params["cond.weight"].T,
        mixed=params["mixed.weight"].T,
        mixbias=params["mixed.bias"],
        out=params["out.weight"].T,
        outbias=params["out.bias"],
    )
    np.savez_compressed(args.output, format=FORMAT, config=json.dumps(man["config"]), **w)
    net.load_state_dict({k: torch.from_numpy(v) for k, v in params.items()})
    net.eval()
    ctx, cond, y = batch(sets["heldout"], slice(0, 128))
    with torch.no_grad():
        expected = net(ctx, cond).softmax(-1).cpu().numpy()
    model = ReplyPredictor.load(args.output)
    actual = model.predict(ctx.cpu().numpy(), cond.cpu().numpy())
    parity = float(np.abs(actual - expected).max())
    if parity > 2e-5:
        raise RuntimeError("Exported reply probabilities failed parity")
    write_report(
        dict(
            seed=args.seed,
            data_sha256=_hash(folder / "data.json"),
            model_sha256=_hash(args.output),
            metrics=metrics,
            best_epoch=int(np.argmin(np.asarray(metrics)[:, 0])) + 1,
            train_rows=len(tr[-1]),
            heldout_rows=len(sets["heldout"][-1]),
            numpy_max_error=parity,
        ),
        Path(args.output).with_suffix(".json"),
    )


def _value_game(job):
    i, seed, roots = job
    g, kept, caps, rng = _play(i, seed, roots)
    rows = []
    steps = g.turn
    for root, h, ref, obs, logits in kept:
        s = root.current
        v = root.view(s)
        ctx, cond, q, x, opts = _public_features(_BASE, v, ref, h[s], obs, logits)
        if len(opts) < 2:
            continue
        probs = _REPLY.predict(ctx, cond)
        out = _outcomes(v, opts, cond, q, x, probs)
        risk = out[0, :2].sum() - out[:, :2].sum(1)
        if np.max(risk[1:]) < 0.03:
            continue
        feats = _rows(v, ref, logits, opts, out)
        best = int(np.argmax(risk[1:]) + 1)
        choices = [best]
        rest = [j for j in range(1, len(opts)) if j != best and risk[j] > -0.10]
        if rest:
            choices.append(rng.choice(rest))
        for j in choices:
            score, cap, cost = _fork_labels(root, opts[j], h, _BASE.actor)
            steps += cost
            rows.append((i, feats[j], score - g.score, cap - caps[min(root.turn + 2, g.turn)]))
    return rows, steps


def value(args):
    _init(args.base, args.reply)
    folder = Path(args.output).with_suffix(".shards")
    folder.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        seed=args.seed,
        roots=args.roots,
        base_sha256=_hash(args.base),
        actor_sha256=_BASE.cfg["actor_sha256"],
        reply_sha256=_hash(args.reply),
        source_sha256=_hash(__file__),
    )
    rows = []
    steps = 0
    with (
        ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.base, args.reply))
        if args.workers > 1
        else nullcontext() as pool
    ):
        for start in range(0, args.deals, 32):
            size = min(32, args.deals - start)
            path = folder / f"{start:06}-{size}.npz"
            if not path.exists():
                data = []
                cost = 0
                for d, n in (pool.map if pool else map)(
                    _value_game, [(i, args.seed, args.roots) for i in range(start, start + size)]
                ):
                    data.extend(d)
                    cost += n
                cols = list(zip(*data)) if data else [[], np.empty((0, DIM)), [], []]
                tmp = path.with_suffix(".partial.npz")
                np.savez_compressed(
                    tmp,
                    config=json.dumps(cfg),
                    deal=cols[0],
                    features=cols[1],
                    score=cols[2],
                    cap=cols[3],
                    steps=cost,
                )
                tmp.replace(path)
            with np.load(path, allow_pickle=False) as z:
                if json.loads(z["config"].item()) != cfg:
                    raise ValueError("Value shard provenance changed")
                rows.extend(zip(z["deal"], z["features"], z["score"], z["cap"]))
                steps += int(z["steps"])
            if (start + size) % 256 == 0:
                print("Value deals", start + size, flush=True)
    deal, X, y, imm = map(np.asarray, zip(*rows))
    X = X.astype(np.float64)
    Y = np.column_stack([y, y - imm])
    rng = np.random.default_rng(args.seed)
    weights = []
    for _ in range(12):
        counts = rng.poisson(1.0, args.deals)[deal]
        xt = X.T * counts
        weights.append(np.linalg.solve(xt @ X + args.ridge * np.eye(DIM), xt @ Y))
    weights = np.asarray(weights, np.float32)
    direct = weights[:, :, 0]
    anchored = weights[:, :, 1].copy()
    for name in ("change_own_loss", "change_partner_loss"):
        anchored[:, BLOCK.index(name)] -= 1
    cfg.update(
        margin=args.margin, minimum=args.minimum, uncertainty=1.0, anchored=args.anchored, late=args.late
    )
    np.savez_compressed(
        args.output,
        format=POLICY,
        features=BLOCK,
        config=json.dumps(cfg),
        direct=direct,
        anchored=anchored,
        base=np.frombuffer(Path(args.base).read_bytes(), np.uint8),
        reply=np.frombuffer(Path(args.reply).read_bytes(), np.uint8),
    )
    write_report(
        dict(
            config=cfg, model_sha256=_hash(args.output), deals=args.deals, contrasts=len(rows), actions=steps
        ),
        Path(args.output).with_suffix(".json"),
    )


def configure(source, output, margin, minimum, anchored, late):
    with np.load(source, allow_pickle=False) as z:
        a = dict(z)
    if a["format"].item() != POLICY:
        raise ValueError("Unrecognized reply policy")
    cfg = json.loads(a["config"].item())
    cfg.update(anchored=anchored, late=late, fit_sha256=_hash(source))
    if margin is not None:
        cfg["margin"] = margin
    if minimum is not None:
        cfg["minimum"] = minimum
    a["config"] = json.dumps(cfg)
    with Path(output).open("xb") as f:
        np.savez_compressed(f, **a)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--heldout", type=int, default=384)
    f = sub.add_parser("fit")
    f.add_argument("--data", required=True)
    f.add_argument("--epochs", type=int, default=20)
    f.add_argument("--batch", type=int, default=512)
    f.add_argument("--rate", type=float, default=0.001)
    f.add_argument("--device", default="cpu")
    v = sub.add_parser("value")
    v.add_argument("--reply", required=True)
    v.add_argument("--ridge", type=float, default=30)
    cfg = sub.add_parser("configure")
    cfg.add_argument("--source", required=True)
    for g in (v, cfg):
        g.add_argument("--margin", type=float, default=0.18 if g is v else None)
        g.add_argument("--minimum", type=float, default=0.1 if g is v else None)
        g.add_argument("--anchored", action="store_true")
        g.add_argument("--late", action="store_true")
    for g in (c, v):
        g.add_argument("--base", required=True)
        g.add_argument("--deals", type=int, required=True)
        g.add_argument("--workers", type=int, default=1)
        g.add_argument("--roots", type=int, default=8)
    for g in (c, f, v):
        g.add_argument("--seed", type=int, required=True)
    for g in (c, f, v, cfg):
        g.add_argument("--output", required=True)
    a = p.parse_args()
    if a.cmd == "configure":
        return configure(a.source, a.output, a.margin, a.minimum, a.anchored, a.late)
    {"collect": collect, "fit": fit, "value": value}[a.cmd](a)


if __name__ == "__main__":
    main()
