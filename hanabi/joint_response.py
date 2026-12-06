"""Train complete-hand likelihoods under the physical deck for public-view search."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
import io
import json
import math
from pathlib import Path
from random import Random

import numpy as np

from .arena import MAX_TURNS
from .distill_ranker import DistilledPolicy
from .evaluate import write_report
from .game import Game
from .group_policy import _identity, _public_copies
from .pragmatic_belief import CARDS, FEATURES, PragmaticBelief, encode
from .response_clues import CARD_INDEX, _hash, _training_deck

FORMAT = "hanabi-joint-hand-response-v1"
TEAM_FORMAT = "hanabi-joint-team-response-v1"
WIDTH = 24
DIM = len(FEATURES) + 1


def _factors(x, prior, base):
    ratio = np.log(np.maximum(base, 1e-15) / np.maximum(prior, 1e-15))
    return np.concatenate((x, np.clip(ratio, -12, 12)[..., None] / 6), axis=-1).astype(np.float32)


def _pool(view):
    copies = _public_copies(view)
    for c in view["partner"]:
        copies[_identity(c)] -= 1
    pool = [i for i, c in enumerate(CARDS) for _ in range(copies[c])]
    if len(pool) != len(view["hand"]) + view["remaining"]:
        raise ValueError("Physical card counts disagree")
    return pool


def joint_distribution(view, factors):
    """Exact per-slot probabilities and assignment partition with physical multiplicity."""
    pool = _pool(view)
    size = len(view["hand"])
    masks = np.arange(1 << size)
    with_slots = [masks[(masks & (1 << i)) != 0] for i in range(size)]
    weights = np.zeros((len(pool) + 1, len(masks)))
    weights[-1, 0] = 1
    for j in reversed(range(len(pool))):
        weights[j] = weights[j + 1]
        for i, subset in enumerate(with_slots):
            weights[j, subset] += weights[j + 1, subset ^ (1 << i)] * factors[i, pool[j]]
    total = weights[0, -1]
    if not 0 < total < np.inf:
        raise ValueError("No feasible complete physical hand")
    mass = np.zeros(len(masks))
    mass[-1] = 1
    out = np.zeros((size, len(CARDS)))
    for j, card in enumerate(pool):
        following = mass.copy()
        for i, subset in enumerate(with_slots):
            others = subset ^ (1 << i)
            assigned = mass[subset] * factors[i, card]
            following[others] += assigned
            out[i, card] += assigned @ weights[j + 1, others]
        mass = following
    return out / total, total


class JointHand:
    def __init__(self, original, weights):
        self.original = original
        self.weights = weights
        sizes = {"w": (DIM, WIDTH), "b": (WIDTH,), "v": (WIDTH,), "scale": ()}
        if any(weights[k].shape != s or not np.isfinite(weights[k]).all() for k, s in sizes.items()):
            raise ValueError("Invalid physical likelihood weights")

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            if z["format"].item() != FORMAT or tuple(z["features"]) != FEATURES:
                raise ValueError("Wrong complete-hand model")
            return cls(
                PragmaticBelief.load(io.BytesIO(z["base"].tobytes())),
                {k: z[k] for k in ("w", "b", "v", "scale")},
            )

    def factors(self, encoded, prior):
        base = self.original.predict(encoded, prior)
        x = _factors(encoded, prior, base)
        w = self.weights
        logits = w["scale"] * 6 * x[..., -1] + np.tanh(x @ w["w"] + w["b"]) @ w["v"]
        return np.where(prior > 0, np.exp(np.clip(logits, -10, 10)), 0)

    def predict(self, encoded, prior):
        # The search sampler divides these row weights by the literal marginals.
        q = self.factors(encoded, prior) * prior
        return q / q.sum(-1, keepdims=True)

    def marginals(self, view):
        encoded, prior = encode(view)
        return joint_distribution(view, self.factors(encoded, prior))[0]


def _draw_examples(i, *, actor, base, seed, roots):
    g = Game(_training_deck(seed, i))
    rng = Random(f"{FORMAT}/{seed}/{i}")
    selected = []
    while not g.over:
        if g.turn >= MAX_TURNS:
            raise RuntimeError("Collection exceeded turn budget")
        v = g.view(g.current)
        move = actor.choose(v)
        n = g.turn if g.turn < roots else rng.randrange(g.turn + 1)
        if n < roots:
            x, p = encode(v)
            z = _factors(x, p, base.predict(x, p))
            pool = _pool(v)
            # Only targets see the actual hidden cards. Draw order is never consulted.
            y = [CARD_INDEX[_identity(c)] for c in g.training_hand(g.current)]
            frequency = Counter(pool)
            mult = 0.0
            for c in y:
                mult += math.log(frequency[c])
                frequency[c] -= 1
            width = len(y)
            item = (
                np.pad(z, ((0, 5 - width), (0, 0), (0, 0))).astype(np.float16),
                np.pad(p > 0, ((0, 5 - width), (0, 0))),
                pool + [25] * (45 - len(pool)),
                y + [25] * (5 - width),
                width,
                mult,
            )
            if n < len(selected):
                selected[n] = item
            else:
                selected.append(item)
        g.apply(move)
    return selected, g.turn


def collect(output, actor, belief, *, deals, heldout, roots, seed, workers):
    if min(deals, heldout, roots, workers) <= 0:
        raise ValueError("Expected positive budgets")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    baseline, base = DistilledPolicy.load(actor), PragmaticBelief.load(belief)
    train_args = dict(actor=baseline, base=base, roots=roots)
    shards = []
    costs = Counter()
    manager = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    with manager as pool:
        for split, count, start in (("train", deals, seed), ("validation", heldout, seed + 1)):
            task = partial(_draw_examples, seed=start, **train_args)
            examples = []
            for i, (rows, turns) in enumerate(
                map(task, range(count)) if pool is None else pool.map(task, range(count), chunksize=2)
            ):
                examples.extend(rows)
                costs.update(deals=1, actions=turns, positions=len(rows))
                if (i + 1) % 64 == 0 or i + 1 == count:
                    x, mask, physical, y, n, mult = map(np.asarray, zip(*examples))
                    path = output / f"{split}-{i:06}.npz"
                    np.savez_compressed(
                        path,
                        x=x,
                        legal=mask,
                        pool=physical.astype("u1"),
                        y=y.astype("u1"),
                        width=n.astype("u1"),
                        multiplicity=mult.astype("f"),
                    )
                    shards.append({"name": path.name, "split": split, "sha256": _hash(path)})
                    examples = []
                if (i + 1) % 256 == 0:
                    print(json.dumps(dict(costs)), flush=True)
    report = dict(
        seed=seed,
        deals=deals,
        heldout=heldout,
        roots=roots,
        cost=dict(costs),
        shards=shards,
        actor_sha256=_hash(actor),
        belief_sha256=_hash(belief),
        source_sha256=_hash(__file__),
    )
    write_report(report, output / "data.json")
    return dict(costs)


def _torch_log_partition(logits, legal, pool, width):
    """Differentiable sum over ordered hidden hands, counting distinct copies."""
    import torch

    batch, slots, _ = logits.shape
    factors = logits.clamp(-10, 10).exp() * legal
    factors = torch.nn.functional.pad(factors, (0, 1), value=0.0)
    ordered = factors.gather(2, pool[:, None].expand(-1, slots, -1)).transpose(1, 2)
    masks = torch.arange(1 << slots, device=logits.device)
    bit = 1 << torch.arange(slots, device=logits.device)
    with_slot = (masks[:, None] & bit) > 0
    previous = masks[:, None] ^ bit
    z = torch.zeros((batch, len(masks)), device=logits.device, dtype=logits.dtype)
    z[:, 0] = 1
    for j in range(ordered.shape[1]):
        z = z + (z[:, previous] * ordered[:, j, None, :] * with_slot).sum(-1)
    return z.gather(1, ((1 << width) - 1)[:, None]).squeeze(1).log()


def fit(output, data, belief, *, epochs, batch, rate, seed, device):
    import torch
    from torch import nn

    if min(epochs, batch, rate) <= 0:
        raise ValueError("Expected positive fit settings")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    data = Path(data)
    cfg = json.loads((data / "data.json").read_text())
    if cfg["belief_sha256"] != _hash(belief):
        raise ValueError("Original belief hash mismatch")

    def dataset(split):
        buffers = {k: [] for k in ("x", "legal", "pool", "y", "width", "multiplicity")}
        for shard in cfg["shards"]:
            if shard["split"] != split:
                continue
            path = data / shard["name"]
            if _hash(path) != shard["sha256"]:
                raise ValueError("Corrupt complete hand shard")
            with np.load(path, allow_pickle=False) as z:
                for k in buffers:
                    buffers[k].append(z[k])
        return tuple(
            torch.as_tensor(
                np.concatenate(chunks),
                device="cpu",
                dtype=torch.float32
                if k in ("x", "multiplicity")
                else (torch.bool if k == "legal" else torch.long),
            )
            for k, chunks in buffers.items()
        )

    train, validation = dataset("train"), dataset("validation")
    net = nn.ModuleDict(dict(layer=nn.Linear(DIM, WIDTH), head=nn.Linear(WIDTH, 1, bias=False))).to(device)
    nn.init.zeros_(net["head"].weight)
    scale = nn.Parameter(torch.ones((), device=device))
    opt = torch.optim.AdamW([*net.parameters(), scale], lr=rate)

    def objective(data, ids, kind):
        x, legal, pool, y, width, mult = [field[ids].to(device) for field in data]
        base = 6 * x[..., -1]
        if kind == "literal":
            logits = torch.zeros_like(base)
        elif kind == "original":
            logits = base
        else:
            logits = scale * base + net["head"](net["layer"](x).tanh()).squeeze(-1)
        z = _torch_log_partition(logits, legal, pool, width)
        assigned = (
            torch.nn.functional.pad(logits.clamp(-10, 10), (0, 1), value=0.0)
            .gather(2, y[:, :, None])
            .squeeze(-1)
        )
        return (z - assigned.sum(-1) - mult) / width

    def diagnostic(mode):
        ids = torch.arange(len(validation[0]), device="cpu")
        return float(torch.cat([objective(validation, g, mode) for g in ids.split(batch)]).mean().cpu())

    with torch.no_grad():
        baseline = {k: diagnostic(k) for k in ("literal", "original")}
    history = []
    best = np.inf
    weights = None
    for epoch in range(epochs):
        for ids in torch.randperm(len(train[0]), device="cpu").split(batch):
            loss = objective(train, ids, "trained").mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*net.parameters(), scale], 5.0)
            opt.step()
        with torch.no_grad():
            nll = diagnostic("trained")
            history.append(nll)
            if nll < best:
                best = nll

                def extract(v):
                    return v.detach().cpu().numpy().copy()

                weights = dict(
                    w=extract(net["layer"].weight.T),
                    b=extract(net["layer"].bias),
                    v=extract(net["head"].weight[0]),
                    scale=extract(scale),
                )
        print(json.dumps(dict(epoch=epoch + 1, validation_nll=nll, **baseline)), flush=True)
    JointHand(PragmaticBelief.load(belief), weights)
    with Path(output).open("xb") as f:
        np.savez_compressed(
            f,
            format=FORMAT,
            features=FEATURES,
            **weights,
            base=np.frombuffer(Path(belief).read_bytes(), np.uint8),
        )
    report = dict(
        seed=seed,
        epochs=epochs,
        selected_epoch=int(np.argmin(history)) + 1,
        validation_slot_normalized_hand_nll=history,
        baselines=baseline,
        scale=float(weights["scale"]),
        rate=rate,
        batch=batch,
        model_sha256=_hash(output),
        source_sha256=_hash(__file__),
        data_sha256=_hash(data / "data.json"),
    )
    write_report(report, Path(output).with_suffix(".json"))
    return report


def _original_search(raw, mode):
    from .response_clues import SEARCH_FORMAT, ResponseSearch
    from .response_receiver import TEAM_FORMAT as COMBINED, ResponseTeam
    from .response_value import FORMAT as VALUE, ValueSearch

    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        cls = {COMBINED: ResponseTeam, VALUE: ValueSearch, SEARCH_FORMAT: ResponseSearch}[
            str(z["format"].item())
        ]
    return cls.load(io.BytesIO(raw), mode=mode)


class JointResponse:
    @classmethod
    def load(cls, path, mode="belief"):
        from .response_receiver import ResponseTeam

        with np.load(path, allow_pickle=False) as z:
            if z["format"].item() != TEAM_FORMAT:
                raise ValueError("Wrong physical-response team")
            team = _original_search(z["team"].tobytes(), mode)
            if mode == "belief":
                adapter = JointHand.load(io.BytesIO(z["joint"].tobytes()))
                if isinstance(team, ResponseTeam):
                    team.late.world_belief = adapter
                    team.final_belief = adapter
                    if team.value is not None:
                        team.value.world_belief = adapter
                else:
                    team.world_belief = adapter
            return team


def package(output, team, joint, frozen=False):
    from .response_receiver import ResponseTeam

    policy = _original_search(Path(team).read_bytes(), "belief")
    original = policy.late.belief if isinstance(policy, ResponseTeam) else policy.belief
    adjusted = JointHand.load(joint).original
    if any(not np.array_equal(original.w[k], adjusted.w[k]) for k in original.w):
        raise ValueError("Hand calibration used a different original belief")
    payload = Path(joint).read_bytes()
    if frozen:
        with np.load(io.BytesIO(payload), allow_pickle=False) as z:
            raw = {k: z[k] for k in z}
        raw["scale"] = np.ones_like(raw["scale"])
        raw["v"] = np.zeros_like(raw["v"])
        stream = io.BytesIO()
        np.savez_compressed(stream, **raw)
        payload = stream.getvalue()
    with Path(output).open("xb") as f:
        np.savez_compressed(
            f,
            format=TEAM_FORMAT,
            team=np.frombuffer(Path(team).read_bytes(), np.uint8),
            joint=np.frombuffer(payload, np.uint8),
        )
    JointResponse.load(output)
    return dict(model_sha256=_hash(output), team_sha256=_hash(team), joint_sha256=_hash(joint))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c, f, s = (sub.add_parser(k) for k in ("collect", "fit", "package"))
    for parser in (c, f, s):
        parser.add_argument("--output", required=True, type=Path)
    for parser in (c, f):
        parser.add_argument("--seed", required=True, type=int)
        parser.add_argument("--belief", required=True, type=Path)
    c.add_argument("--actor", required=True, type=Path)
    c.add_argument("--deals", required=True, type=int)
    c.add_argument("--heldout", type=int, default=192)
    c.add_argument("--roots", type=int, default=6)
    c.add_argument("--workers", type=int, default=1)
    f.add_argument("--data", required=True, type=Path)
    f.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    f.add_argument("--epochs", type=int, default=8)
    f.add_argument("--batch", type=int, default=256)
    f.add_argument("--rate", type=float, default=0.003)
    s.add_argument("--frozen", action="store_true")
    s.add_argument("--team", required=True, type=Path)
    s.add_argument("--joint", required=True, type=Path)
    args = vars(p.parse_args())
    print(
        json.dumps({"collect": collect, "fit": fit, "package": package}[args.pop("command")](**args)),
        flush=True,
    )


if __name__ == "__main__":
    main()
