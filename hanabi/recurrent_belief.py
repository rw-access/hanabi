"""Calibrate a recurrent team's private hand probabilities from public histories and native self-play."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
from random import Random

import numpy as np

from .accelerated import AcceleratedPolicy
from .arena import MAX_TURNS
from .evaluate import write_report
from .game import Game
from .pragmatic_belief import CARDS, PragmaticBelief, encode
from .response_clues import _hash, _training_deck
from .response_recurrent import _base_decision

FORMAT = "hanabi-recurrent-hand-belief-v1"
INDEX = {card: i for i, card in enumerate(CARDS)}
LOCAL = tuple(range(15)) + tuple(range(47, 63))
HISTORY = 55


def _inputs(x, p, baseline, obs, hidden, logits):
    log_ratio = np.log(np.maximum(baseline, 1e-15)) - np.log(np.maximum(p, 1e-15))
    local = np.concatenate([x[:, :, LOCAL], np.clip(log_ratio, -6, 6)[:, :, None]], axis=-1)
    margin = np.clip(logits - logits.max(), -40, 0) / 10
    ctx = np.r_[hidden, margin, obs[253 : 253 + HISTORY]].astype(np.float32)
    return local.astype(np.float32), ctx


class RecurrentBelief:
    def __init__(self, weights):
        self.w = weights

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            if z["format"].item() != FORMAT:
                raise ValueError("Wrong recurrent belief format")
            return cls(
                {
                    name: z[name]
                    for name in ("local1", "localbias", "local2", "ctx1", "ctxbias", "ctx2", "outbias")
                }
            )

    def predict(self, x, p, baseline, obs, hidden, logits):
        local, ctx = _inputs(x, p, baseline, obs, hidden, logits)
        shared = np.maximum(local @ self.w["local1"] + self.w["localbias"], 0) @ self.w["local2"]
        absolute = (
            np.maximum(ctx @ self.w["ctx1"] + self.w["ctxbias"], 0) @ self.w["ctx2"] + self.w["outbias"]
        )
        update = shared[:, :, 0] + absolute.reshape(5, 25)[: len(p)]
        update = np.where(p > 0, update, -np.inf)
        score = p * np.exp(update - update.max(axis=1, keepdims=True))
        return score / score.sum(axis=1, keepdims=True)


_ACTOR = None
_PRIOR = None
_ROLLIN = None


def _init(actor, prior, rollin=None):
    global _ACTOR, _PRIOR, _ROLLIN
    _ACTOR = AcceleratedPolicy.load(actor)
    _PRIOR = PragmaticBelief.load(prior)
    if rollin:
        from .recurrent_search import load_policy, _hash_model_actor

        if _hash_model_actor(rollin) != _hash(actor):
            raise ValueError("The roll-in and feature actor must share weights")
        _ROLLIN = load_policy(rollin)
    else:
        _ROLLIN = None


def _sample(job):
    i, seed, roots, clue_roots = job
    game = Game(_training_deck(seed, i))
    rng = Random(f"{FORMAT}:{seed}:{i}")
    states = [_ACTOR.initial_state(), _ACTOR.initial_state()]
    seen = [0, 0]
    kept = [[], [], []]
    saw_new_clue = False
    opportunities = 0
    while not game.over:
        if game.turn >= MAX_TURNS:
            raise RuntimeError("Belief data roll-in exceeded turn bound")
        seat = game.current
        v = game.view(seat)
        ref, states[seat], obs, logits = _base_decision(_ACTOR, v, states[seat])
        # Half of each training deal's examples come from the part of the game searched at inference.
        bucket = int(v["remaining"] <= 10)
        seen[bucket] += 1
        size = (roots + bucket) // 2
        index = len(kept[bucket]) if len(kept[bucket]) < size else rng.randrange(seen[bucket])
        extra = (
            clue_roots
            if not saw_new_clue
            else (len(kept[2]) if len(kept[2]) < clue_roots else rng.randrange(opportunities + 1))
        )
        if saw_new_clue:
            opportunities += 1
        if index < size or extra < clue_roots:
            item = (
                v,
                obs,
                logits,
                states[seat],
                tuple(INDEX[c["color"], c["rank"]] for c in game.training_hand(seat)),
            )
            if index < size:
                if index < len(kept[bucket]):
                    kept[bucket][index] = item
                else:
                    kept[bucket].append(item)
            if extra < clue_roots:
                if extra < len(kept[2]):
                    kept[2][extra] = item
                else:
                    kept[2].append(item)
        action = _ROLLIN.search(v, ref, logits, states[seat]) if _ROLLIN else ref
        saw_new_clue = action != ref and action["type"] == "hint" and v["remaining"] > 6
        game.apply(action)
    examples = []
    for group_index, group in enumerate(kept):
        for v, obs, logits, h, target in group:
            x, p = encode(v)
            base = _PRIOR.predict(x, p)
            local, ctx = _inputs(x, p, base, obs, h, logits)
            length = len(target)
            padding = 5 - length
            examples.append(
                (
                    np.pad(local.astype(np.float16), ((0, padding), (0, 0), (0, 0))),
                    ctx.astype(np.float16),
                    np.pad(p.astype(np.float16), ((0, padding), (0, 0))),
                    np.pad(base.astype(np.float16), ((0, padding), (0, 0))),
                    list(target) + [-1] * padding,
                    int(group_index == 2),
                )
            )
    return examples, game.turn


def collect(args):
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    _init(args.actor, args.prior, args.rollin)
    cfg = dict(
        seed=args.seed,
        roots=args.roots,
        actor_sha256=_hash(args.actor),
        prior_sha256=_hash(args.prior),
        source_sha256=_hash(__file__),
    )
    cfg.update(rollin_sha256=_hash(args.rollin) if args.rollin else None, clue_roots=args.clue_roots)
    init = (args.actor, args.prior, args.rollin)
    manifest = []
    with (
        ProcessPoolExecutor(args.workers, initializer=_init, initargs=init)
        if args.workers > 1
        else nullcontext() as pool
    ):
        for split, deals, offset in (("train", args.deals, 0), ("heldout", args.heldout, 1 << 30)):
            for start in range(0, deals, 32):
                count = min(32, deals - start)
                path = folder / f"{split}-{start:06}-{count}.npz"
                if not path.exists():
                    data = []
                    cost = 0
                    for rows, turns in (pool.map if pool else map)(
                        _sample,
                        [
                            (offset + i, args.seed, args.roots, args.clue_roots)
                            for i in range(start, start + count)
                        ],
                    ):
                        data.extend(rows)
                        cost += turns
                    a, b, c, d, e, targeted = map(np.asarray, zip(*data))
                    temporary = path.with_suffix(".partial.npz")
                    np.savez_compressed(
                        temporary,
                        config=json.dumps(cfg, sort_keys=True),
                        local=a,
                        ctx=b,
                        prior=c,
                        frozen=d,
                        target=e.astype(np.int8),
                        targeted=targeted.astype(np.int8),
                        turns=cost,
                    )
                    temporary.replace(path)
                with np.load(path, allow_pickle=False) as z:
                    if json.loads(z["config"].item()) != cfg:
                        raise ValueError("Belief shard provenance changed")
                    manifest.append(
                        dict(
                            split=split,
                            file=path.name,
                            sha256=_hash(path),
                            deals=count,
                            rows=len(z["ctx"]),
                            turns=int(z["turns"]),
                        )
                    )
                if (start + count) % 256 == 0:
                    print(split, start + count, flush=True)
    result = dict(config=cfg, shards=manifest)
    write_report(result, folder / "data.json")
    print("Belief observations", sum(r["rows"] for r in manifest), flush=True)


def fit(args):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    folder = Path(args.data)
    manifest = json.loads((folder / "data.json").read_text())
    shards = manifest["shards"]
    by_split = {}
    for split in ("train", "heldout"):
        entries = [r for r in shards if r["split"] == split]
        arrays = {key: [] for key in ("local", "ctx", "prior", "frozen", "target", "targeted")}
        for entry in entries:
            path = folder / entry["file"]
            if _hash(path) != entry["sha256"]:
                raise ValueError("Belief data hash mismatch")
            with np.load(path, allow_pickle=False) as z:
                for k in arrays:
                    arrays[k].append(z[k] if k in z else np.zeros(len(z["ctx"]), np.int8))
        by_split[split] = {k: np.concatenate(rows) for k, rows in arrays.items()}
    a = by_split["train"]

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.local = nn.Sequential(
                nn.Linear(a["local"].shape[-1], 48), nn.ReLU(), nn.Linear(48, 1, bias=False)
            )
            self.context = nn.Sequential(nn.Linear(a["ctx"].shape[-1], 192), nn.ReLU(), nn.Linear(192, 125))
            nn.init.zeros_(self.local[2].weight)
            nn.init.zeros_(self.context[2].weight)
            nn.init.zeros_(self.context[2].bias)

        def forward(self, local, ctx, prior):
            delta = self.local(local).squeeze(-1) + self.context(ctx).reshape(-1, 5, 25)
            # Padded-hand rows contribute no loss.
            delta = delta + torch.log(torch.clamp(prior, min=1e-10))
            return torch.where(prior > 0, delta, -1e4)

    net = Network().to(args.device)
    if args.initial:
        w = RecurrentBelief.load(args.initial).w
        weights = {
            "local.0.weight": w["local1"].T,
            "local.0.bias": w["localbias"],
            "local.2.weight": w["local2"].T,
            "context.0.weight": w["ctx1"].T,
            "context.0.bias": w["ctxbias"],
            "context.2.weight": w["ctx2"].T,
            "context.2.bias": w["outbias"],
        }
        net.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in weights.items()})
    optim = torch.optim.AdamW(net.parameters(), lr=args.rate, weight_decay=0.003)

    def tensors(src, index):
        return [
            torch.as_tensor(
                src[key][index], device=args.device, dtype=torch.long if key == "target" else torch.float32
            )
            for key in ("local", "ctx", "prior", "target")
        ]

    def evaluate(only_targeted=False):
        d = by_split["heldout"]
        if only_targeted:
            use = d["targeted"].astype(bool)
            if not use.any():
                return None
            d = {k: v[use] for k, v in d.items()}
        sums = np.zeros(3)
        n = 0
        net.eval()
        with torch.no_grad():
            for start in range(0, len(d["ctx"]), args.batch):
                sl = slice(start, start + args.batch)
                local, ctx, p, y = tensors(d, sl)
                prob = net(local, ctx, p).softmax(-1)
                frozen = torch.as_tensor(d["frozen"][sl], device=args.device).float()
                good = y >= 0
                for j, probs in enumerate((p, frozen, prob)):
                    actual = probs.gather(2, y.clamp_min(0).unsqueeze(-1)).squeeze(-1)[good]
                    sums[j] -= torch.log(actual.clamp_min(1e-12)).sum().item()
                n += int(good.sum().item())
        return (sums / n).tolist()

    initial = evaluate() if args.initial else None
    initial_targeted = evaluate(True) if args.initial else None
    best = initial[-1] if initial else float("inf")
    history = []
    best_params = (
        {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()} if initial else None
    )
    for epoch in range(args.epochs):
        net.train()
        order = rng.permutation(len(a["ctx"]))
        for start in range(0, len(order), args.batch):
            local, ctx, p, y = tensors(a, order[start : start + args.batch])
            loss = nn.functional.cross_entropy(
                net(local, ctx, p).reshape(-1, 25), y.reshape(-1), ignore_index=-1
            )
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optim.step()
        metrics = evaluate()
        history.append(metrics)
        if metrics[-1] < best:
            best = metrics[-1]
            best_params = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}
        print("Epoch", epoch + 1, "held-out NLL", metrics, flush=True)
    params = best_params
    w = dict(
        local1=params["local.0.weight"].T,
        localbias=params["local.0.bias"],
        local2=params["local.2.weight"].T,
        ctx1=params["context.0.weight"].T,
        ctxbias=params["context.0.bias"],
        ctx2=params["context.2.weight"].T,
        outbias=params["context.2.bias"],
    )
    dest = Path(args.output)
    provenance = {**manifest["config"], "initial_sha256": _hash(args.initial) if args.initial else None}
    np.savez_compressed(dest, format=FORMAT, config=json.dumps(provenance), **w)
    # Verify NumPy against the selected tensor network on public held-out features.
    net.load_state_dict({k: torch.from_numpy(v) for k, v in params.items()})
    net.eval()
    d = by_split["heldout"]
    sl = slice(0, min(64, len(d["ctx"])))
    local, ctx, p, _ = tensors(d, sl)
    with torch.no_grad():
        expected = net(local, ctx, p).softmax(-1).cpu().numpy()
    features = local.cpu().numpy()
    c = ctx.cpu().numpy()
    pr = p.cpu().numpy()
    correction = (np.maximum(features @ w["local1"] + w["localbias"], 0) @ w["local2"])[..., 0] + (
        np.maximum(c @ w["ctx1"] + w["ctxbias"], 0) @ w["ctx2"] + w["outbias"]
    ).reshape(-1, 5, 25)
    good = pr.sum(-1) > 0
    r = pr * np.exp(correction - correction.max(axis=-1, keepdims=True))
    r /= np.maximum(r.sum(-1, keepdims=True), 1e-20)
    parity = float(np.abs(r[good] - expected[good]).max())
    if parity > 2e-5:
        raise RuntimeError("Recurrent belief export failed parity")
    report = dict(
        model_sha256=_hash(dest),
        dataset_sha256=_hash(folder / "data.json"),
        seed=args.seed,
        epochs=args.epochs,
        device_type=args.device,
        best_epoch=(
            0
            if initial and initial[-1] <= min(v[-1] for v in history)
            else int(np.argmin(np.asarray(history)[:, -1])) + 1
        ),
        initial_nll=initial,
        initial_targeted_nll=initial_targeted,
        selected_targeted_nll=evaluate(True),
        targeted_heldout_rows=int(d["targeted"].sum()),
        validation_columns=["literal", "frozen", "recurrent"],
        validation_nll=history,
        numpy_max_error=parity,
        train_rows=len(a["ctx"]),
        heldout_rows=len(d["ctx"]),
    )
    write_report(report, dest.with_suffix(".json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="cmd", required=True)
    c = cmd.add_parser("collect")
    c.add_argument("--rollin")
    c.add_argument("--clue-roots", type=int, default=0)
    for key in ("actor", "prior"):
        c.add_argument("--" + key, required=True)
    for key, n in (("deals", 2048), ("heldout", 256), ("roots", 8), ("workers", 1)):
        c.add_argument("--" + key, type=int, default=n)
    t = cmd.add_parser("fit")
    t.add_argument("--initial")
    t.add_argument("--data", required=True)
    t.add_argument("--device", default="cpu")
    t.add_argument("--rate", type=float, default=0.0015)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch", type=int, default=256)
    for sub in (c, t):
        sub.add_argument("--output", required=True)
        sub.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    (collect if args.cmd == "collect" else fit)(args)


if __name__ == "__main__":
    main()
