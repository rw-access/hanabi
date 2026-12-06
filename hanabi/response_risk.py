"""Estimate own discard risk from previous opportunities for a partner to protect that slot."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
import io
import json
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile

import numpy as np

from .arena import MAX_TURNS
from .evaluate import write_report
from .game import COLORS, COPIES, RANKS, Game
from .group_policy import _identity
from .pragmatic_belief import CARDS, encode
from .response_clues import CARD_INDEX, _hash, _training_deck
from .response_saves import ProtectiveResponse

FORMAT = "hanabi-opportunity-discard-v1"
OBS = (
    "literal",
    "pragmatic",
    "correction",
    "rank",
    "playable",
    "dead",
    "loss",
    "copies",
    "distance",
    "slot",
    "painted",
    "chop",
    "signal",
    "signal_matches",
    "tokens",
    "deck",
    "entropy",
    "visible_duplicate",
)
HISTORY = (
    "chop_pass_discard",
    "chop_pass_play",
    "chop_other_hint",
    "next_pass_discard",
    "next_pass_play",
    "next_other_hint",
    "passed_without_tokens",
    "matched_save",
    "matched_color",
    "matched_other_rank",
    "opportunities",
    "current_age",
)
NAMES = OBS + HISTORY
UNITS = 32


def opportunities(view):
    """For each possible identity, count public partner decisions while it would have been last useful."""
    player = view["seat"]
    slots = list(range(5))
    painted = [False] * 5
    evidence = np.zeros((45, 25, len(HISTORY)), dtype=np.float32)
    born = [0] * 5
    draws = 40
    clues = 8
    copies = np.tile([COPIES[r] for r in RANKS], (5, 1))
    heights = np.zeros(5, np.int32)
    for turn, e in enumerate(view["history"]):
        ours = e["player"] == player
        if not ours:
            unsafe = np.zeros((5, 5), bool)
            for c, h in enumerate(heights):
                live = True
                for r in range(h, 5):
                    live = live and copies[c, r] > 0
                    unsafe[c, r] = live and copies[c, r] == 1
            critical = unsafe.reshape(-1)
            unmarked = [i for i, m in enumerate(painted) if not m][:2]
            for depth, position in enumerate(unmarked):
                out = evidence[slots[position]]
                out[:, 10] += 1
                if not clues:
                    out[:, 6] += critical
                elif e["type"] != "hint" or position not in e["matched"]:
                    kind = {"discard": 0, "play": 1, "hint": 2}[e["type"]]
                    out[:, 3 * depth + kind] += critical
                else:
                    signal = 7 if e["kind"] == "rank" and depth == 0 else (8 if e["kind"] == "color" else 9)
                    out[:, signal] += critical
        if e["type"] == "hint":
            clues -= 1
            if not ours:
                for i in e["matched"]:
                    painted[i] = True
        else:
            c = COLORS.index(e["card"]["color"])
            r = e["card"]["rank"]
            copies[c, r - 1] -= 1
            if e["type"] == "discard":
                clues += 1
            elif e["success"]:
                heights[c] = r
                if r == 5:
                    clues = min(8, clues + 1)
            if ours:
                i = e["index"]
                slots.pop(i)
                painted.pop(i)
                if draws:
                    slots.append(len(born))
                    painted.append(False)
                    born.append(turn + 1)
            draws = max(0, draws - 1)
    result = evidence[slots].copy()
    for i, token in enumerate(slots):
        result[i, :, -1] = len(view["history"]) - born[token]
    return np.log1p(result).astype("f")


def features(view, model):
    x, prior = encode(view)
    q = model.predict(x, prior) if model is not None else prior
    ratio = np.log(np.maximum(q, 1e-15) / np.maximum(prior, 1e-15))
    visible = {_identity(c) for c in view["partner"]}
    extra = np.array([c in visible for c in CARDS], dtype=np.float32)
    core = np.concatenate(
        (
            prior[..., None],
            q[..., None],
            np.clip(ratio, -12, 12)[..., None] / 6,
            x[:, :, 1:15],
            np.broadcast_to(extra, prior.shape)[..., None],
        ),
        axis=-1,
    )
    return np.concatenate((core, opportunities(view)), axis=-1), prior, q


class RiskDiscard:
    def __init__(self, parent, weights, variant, margin, mode):
        self.parent = parent
        self.actor = parent.actor
        self.belief = parent.team.late.belief
        self.weights, self.variant, self.margin, self.mode = weights, variant, margin, mode
        if (
            variant not in ("history", "static", "frozen")
            or mode not in ("belief", "literal")
            or not np.isfinite(margin)
            or margin < 0
        ):
            raise ValueError("Invalid discard risk variant")
        sizes = dict(w=(len(NAMES), UNITS), b=(UNITS,), out=(UNITS,))
        if any(weights[k].shape != s or not np.isfinite(weights[k]).all() for k, s in sizes.items()):
            raise ValueError("Invalid discard risk weights")
        self.cost = Counter()

    @classmethod
    def load(cls, path, *, mode="belief", variant=None, margin=None):
        with np.load(path, allow_pickle=False) as z:
            if z["format"].item() != FORMAT or tuple(z["features"]) != NAMES:
                raise ValueError("Wrong discard risk format")
            parent = ProtectiveResponse.load(io.BytesIO(z["parent"].tobytes()), mode=mode)
            opt = variant or str(z["variant"].item())
            key = "history" if opt == "frozen" else opt
            return cls(
                parent,
                {k: z[key + "_" + k] for k in ("w", "b", "out")},
                opt,
                float(z["margin"]) if margin is None else margin,
                mode,
            )

    def posterior(self, x, prior, q):
        if self.mode == "literal":
            return prior
        if self.variant == "frozen":
            return q
        if self.variant == "static":
            x = x.copy()
            x[:, :, len(OBS) :] = 0
        w = self.weights
        offset = np.tanh(x @ w["w"] + w["b"]) @ w["out"]
        weight = q * np.exp(np.clip(offset, -12, 12))
        return weight / weight.sum(-1, keepdims=True)

    def choose(self, view):
        baseline = self.parent.choose(view)
        if baseline["type"] != "discard" or view["final_turns"] is not None:
            return baseline
        x, p, q = features(view, self.belief if self.mode == "belief" else None)
        chance = self.posterior(x, p, q)
        loss = x[:, :, OBS.index("loss")]
        cost = (chance * loss).sum(-1)
        dead = (p * x[:, :, OBS.index("dead")]).sum(-1) > 0.99999
        painted = x[:, :, OBS.index("painted")].max(-1) > 0
        slot = baseline["index"]
        if dead[slot]:
            return baseline
        possible = (~painted) | dead
        if not possible.any():
            return baseline
        alt = int(np.argmin(np.where(possible, cost, np.inf)))
        self.cost["discard_risk_comparisons"] += 1
        return {"type": "discard", "index": alt} if cost[alt] + self.margin < cost[slot] else baseline


def _examples(i, *, parent, seed, roots):
    g = Game(_training_deck(seed, i))
    rng = Random(f"{FORMAT}/{seed}/{i}")
    kept = []
    seen = 0
    while not g.over:
        if g.turn >= MAX_TURNS:
            raise RuntimeError("Discard risk roll-in exceeded budget")
        v = g.view(g.current)
        baseline = parent.fast.choose(v)
        move = parent.choose_from(v, baseline)
        if move["type"] == "discard" and v["final_turns"] is None:
            seen += 1
            n = len(kept) if len(kept) < roots else rng.randrange(seen)
            if n < roots:
                x, p, q = features(v, parent.team.late.belief)
                # Each actual card is an offline target after action and features are fixed.
                labels = [CARD_INDEX[_identity(c)] for c in g.training_hand(g.current)]
                entry = x.astype(np.float16), p, q, labels
                if n < len(kept):
                    kept[n] = entry
                else:
                    kept.append(entry)
        g.apply(move)
    return kept, g.turn


def collect(output, parent, *, deals, heldout, roots, seed, workers):
    if min(deals, heldout, roots, workers) < 1:
        raise ValueError("Expected positive budgets")
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    teacher = ProtectiveResponse.load(parent)
    signature = json.dumps(
        dict(parent=_hash(parent), source=_hash(__file__), roots=roots, seed=seed), sort_keys=True
    )
    manager = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    shards = []
    cost = Counter()
    with manager as pool:
        for split, count, root in (("train", deals, seed), ("validation", heldout, seed + 1)):
            task = partial(_examples, parent=teacher, seed=root, roots=roots)
            for start in range(0, count, 32):
                stop = min(start + 32, count)
                path = output / f"{split}-{start:06}-{stop:06}.npz"
                if not path.exists():
                    items = []
                    local = Counter()
                    indices = range(start, stop)
                    for rows, steps in (
                        map(task, indices) if pool is None else pool.map(task, indices, chunksize=2)
                    ):
                        items.extend(rows)
                        local.update(deals=1, turns=steps, positions=len(rows))
                    x, p, q, y = (np.concatenate(values) for values in zip(*items))
                    with NamedTemporaryFile(dir=output, delete=False) as tmp:
                        np.savez_compressed(
                            tmp,
                            x=x,
                            p=p,
                            q=q,
                            y=y.astype(np.uint8),
                            cost=json.dumps(dict(local)),
                            signature=signature,
                        )
                    Path(tmp.name).replace(path)
                with np.load(path, allow_pickle=False) as z:
                    if z["signature"].item() != signature:
                        raise ValueError("Discard risk shard belongs to another run")
                    cost.update(json.loads(z["cost"].item()))
                shards.append(dict(file=path.name, split=split, sha256=_hash(path)))
                if stop % 256 == 0:
                    print(json.dumps(dict(cost)), flush=True)
    result = dict(
        seed=seed,
        deals=deals,
        heldout=heldout,
        roots=roots,
        parent_sha256=_hash(parent),
        source_sha256=_hash(__file__),
        cost=dict(cost),
        shards=shards,
    )
    write_report(result, output / "data.json")
    return dict(cost)


def fit(output, data, parent, *, epochs, batch, seed, rate, device, margin):
    import torch
    from torch import nn

    if min(epochs, batch, rate) <= 0:
        raise ValueError("Expected positive fit settings")
    torch.set_num_threads(1)
    manifest = json.loads((Path(data) / "data.json").read_text())
    if manifest["parent_sha256"] != _hash(parent):
        raise ValueError("Discard risk data used a different team")
    splits = {}
    for split in ("train", "validation"):
        chunks = {k: [] for k in ("x", "p", "q", "y")}
        for shard in manifest["shards"]:
            if shard["split"] != split:
                continue
            path = Path(data) / shard["file"]
            if _hash(path) != shard["sha256"]:
                raise ValueError("Corrupt risk shard")
            with np.load(path, allow_pickle=False) as z:
                for k in chunks:
                    chunks[k].append(z[k])
        splits[split] = [torch.as_tensor(np.concatenate(values)) for values in chunks.values()]
    train = splits["train"]
    valid = splits["validation"]
    results = {}
    weights = {}
    baselines = {}
    for mode in ("static", "history"):
        torch.manual_seed(seed)
        a = nn.Linear(len(NAMES), UNITS).to(device)
        b = nn.Linear(UNITS, 1, bias=False).to(device)
        nn.init.zeros_(b.weight)
        opt = torch.optim.AdamW([*a.parameters(), *b.parameters()], lr=rate)

        def batch_metrics(dataset, ids, predictor):
            raw, p, q, y = [f[ids].to(device) for f in dataset]
            x = raw.float()
            p = p.float()
            q = q.float()
            y = y.long()
            if predictor == "literal":
                estimate = p
            elif predictor == "frozen":
                estimate = q
            else:
                if predictor == "static":
                    x = x.clone()
                    x[:, :, len(OBS) :] = 0
                r = b(a(x).tanh()).squeeze(-1).clamp(-12, 12)
                estimate = (q.clamp_min(1e-25).log() + r).masked_fill(p == 0, -torch.inf).softmax(-1)
            actual = torch.arange(len(y), device=device)
            per_card = x[:, :, OBS.index("loss")]
            expected = (estimate * per_card).sum(-1)
            mse = (expected - per_card[actual, y]).square()
            nll = -estimate[actual, y].clamp_min(1e-25).log()
            return torch.stack((nll, mse), -1)

        def diagnose(predictor):
            with torch.no_grad():
                t = torch.cat(
                    [batch_metrics(valid, ids, predictor) for ids in torch.arange(len(valid[0])).split(batch)]
                ).mean(0)
                return dict(nll=float(t[0].cpu()), cost_mse=float(t[1].cpu()))

        if mode == "static":
            baselines = {k: diagnose(k) for k in ("literal", "frozen")}
        history = []
        best = np.inf
        for epoch in range(epochs):
            for ids in torch.randperm(len(train[0])).split(batch):
                metrics = batch_metrics(train, ids, mode)
                loss = metrics[:, 0].mean() + 0.8 * metrics[:, 1].mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            score = diagnose(mode)
            history.append(score)
            if score["cost_mse"] < best:
                best = score["cost_mse"]
                for name, v in (("w", a.weight.T), ("b", a.bias), ("out", b.weight[0])):
                    weights[mode + "_" + name] = v.detach().cpu().numpy().copy()
        results[mode] = dict(
            history=history, selected_epoch=int(np.argmin([j["cost_mse"] for j in history])) + 1
        )
    with Path(output).open("xb") as f:
        np.savez_compressed(
            f,
            format=FORMAT,
            features=NAMES,
            variant="history",
            margin=margin,
            **weights,
            parent=np.frombuffer(Path(parent).read_bytes(), np.uint8),
        )
    report = dict(
        epochs=epochs,
        batch=batch,
        seed=seed,
        margin=margin,
        rate=rate,
        baselines=baselines,
        validation=results,
        parent_sha256=_hash(parent),
        source_sha256=_hash(__file__),
        model_sha256=_hash(output),
        data_sha256=_hash(Path(data) / "data.json"),
    )
    write_report(report, Path(output).with_suffix(".json"))
    return report


def configure(model, output, *, variant, margin):
    RiskDiscard.load(model, variant=variant, margin=margin)
    with np.load(model, allow_pickle=False) as z, Path(output).open("xb") as f:
        fields = {k: z[k] for k in z if k not in ("variant", "margin")}
        np.savez_compressed(f, variant=variant, margin=margin, **fields)
    return dict(model_sha256=_hash(output), variant=variant, margin=margin)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="command", required=True)
    c, f, s = (modes.add_parser(k) for k in ("collect", "fit", "configure"))
    for v in (c, f, s):
        v.add_argument("--output", type=Path, required=True)
    for v in (c, f):
        v.add_argument("--parent", type=Path, required=True)
        v.add_argument("--seed", type=int, required=True)
    c.add_argument("--deals", type=int, required=True)
    c.add_argument("--heldout", type=int, default=192)
    c.add_argument("--roots", type=int, default=6)
    c.add_argument("--workers", type=int, default=1)
    f.add_argument("--epochs", type=int, default=10)
    f.add_argument("--batch", type=int, default=512)
    f.add_argument("--data", type=Path, required=True)
    f.add_argument("--rate", type=float, default=0.002)
    f.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    s.add_argument("--model", type=Path, required=True)
    s.add_argument("--variant", choices=("history", "static", "frozen"), required=True)
    for v in (f, s):
        v.add_argument("--margin", type=float, default=0.22)
    args = vars(p.parse_args())
    print(
        json.dumps({"collect": collect, "fit": fit, "configure": configure}[args.pop("command")](**args)),
        flush=True,
    )


if __name__ == "__main__":
    main()
