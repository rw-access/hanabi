"""Learn the point value of a deviation with nonlinear regression on matched rollouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from math import isfinite
from pathlib import Path

import numpy as np

from .action_student import action_features, COLUMNS
from .bots import choose
from .clue_ranker import ClueRanker, DIM, ROOTS_PER_DEAL, _alternatives
from .evaluate import write_report
from .learner import action_id
from .ranker_iteration import collect_examples

FORMAT = "hanabi-counterfactual-mlp-v1"
WIDTH = DIM + 2 * len(COLUMNS) + 10
HIDDEN = 96


def encode_options(view, reference, alternatives):
    features, _ = action_features(view)
    base = features[action_id(reference)]
    heights = sorted(view["fireworks"].values())
    ready = sum(c["rank"] == view["fireworks"][c["color"]] + 1 for c in view["partner"])
    context = [h / 5 for h in heights] + [view["remaining"] / 40, view["clues"] / 8,
                                          view["lives"] / 3, ready / 5, view["score"] / 25]
    return [(move, np.concatenate((diff, base, features[action_id(move)], context)).astype("f"))
            for move, diff in alternatives]


def _collect(job):
    policy, seed, index = job
    positions, cost, rows = collect_examples(policy, seed, index, ROOTS_PER_DEAL, encode_options)
    return index, positions, cost, rows


def collect(initial, output, deals, workers, seed, margin):
    if min(deals, workers) < 1 or seed < 0:
        raise ValueError("Use positive budgets and a nonnegative seed")
    policy = ClueRanker.load(initial, margin=margin)
    output = Path(output)
    output.mkdir(exist_ok=False, parents=True)
    inputs, targets, indices = [], [], []
    steps = roots = 0
    with ProcessPoolExecutor(workers) as pool:
        for index, n, spent, examples in pool.map(_collect, ((policy, seed, i) for i in range(deals)), chunksize=4):
            roots += n
            steps += spent
            for x, y in examples:
                inputs.append(x)
                targets.append(y)
                indices.append(index)
    np.savez_compressed(output / "examples.npz", x=np.asarray(inputs), y=np.asarray(targets, dtype="f"),
                        deal=np.asarray(indices, dtype="i"), prior=np.asarray(policy.weights, dtype="f"))
    report = dict(seed=seed, deals=deals, positions=roots, examples=len(targets), environment_actions=steps,
                  parent_sha256=hashlib.sha256(Path(initial).read_bytes()).hexdigest(), parent_margin=policy.margin, flexible=policy.flexible,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write_report(report, output / "collection.json")
    return report


class AdvantageNet:
    def __init__(self, arrays, blend, margin, flexible=False):
        self.flexible = flexible
        self.arrays, self.blend, self.margin = arrays, blend, margin

    @classmethod
    def load(cls, path):
        shapes = {"prior": (DIM,), "w1": (WIDTH,HIDDEN), "b1": (HIDDEN,),
                  "w2": (HIDDEN,HIDDEN), "b2": (HIDDEN,), "w3": (HIDDEN,1), "b3": (1,)}
        with np.load(path, allow_pickle=False) as data:
            if data["format"].item() != FORMAT:
                raise ValueError("Unknown advantage network format")
            arrays = {key: data[key] for key in shapes}
            blend, margin = float(data["blend"]), float(data["margin"])
            flexible = bool(data["flexible"]) if "flexible" in data else False
        if not 0 <= blend <= 1 or not isfinite(margin) or margin < 0:
            raise ValueError("Invalid advantage network settings")
        if any(a.shape != shapes[k] or not np.isfinite(a).all() for k, a in arrays.items()):
            raise ValueError("Invalid advantage network weights")
        return cls(arrays, blend, margin, flexible)

    def predict(self, x):
        w = self.arrays
        h = np.maximum(0, x @ w["w1"] + w["b1"])
        h = np.maximum(0, h @ w["w2"] + w["b2"])
        return x[:, :DIM] @ w["prior"] + self.blend * (h @ w["w3"] + w["b3"]).ravel()

    def choose(self, view):
        reference = choose(view, "group")
        alternatives = _alternatives(view, reference, self.flexible)
        if not alternatives:
            return reference
        rows = encode_options(view, reference, alternatives)
        predicted = self.predict(np.stack([x for _, x in rows]))
        index = int(predicted.argmax())
        return rows[index][0] if predicted[index] > self.margin else reference


def fit(data, output, epochs, seed, device, blend, margin):
    import torch
    from torch import nn
    if epochs < 1 or not 0 <= blend <= 1 or not isfinite(margin) or margin < 0:
        raise ValueError("Invalid epoch count, blend or margin")
    output = Path(output)
    output.mkdir(exist_ok=False, parents=True)
    torch.manual_seed(seed)
    with np.load(Path(data) / "examples.npz", allow_pickle=False) as arrays:
        x = torch.as_tensor(arrays["x"], device=device)
        y = torch.as_tensor(arrays["y"], device=device)
        # Whole deals stay together. Fresh games in the arena select playing strength.
        valid = torch.as_tensor(arrays["deal"] % 10 == 9, device=device)
        prior = torch.as_tensor(arrays["prior"], device=device)
    if not valid.any() or valid.all():
        raise ValueError("Need both fitting and validation deals")
    residual = y - x[:, :DIM] @ prior
    xt, yt = x[~valid], residual[~valid]
    xv, yv = x[valid], residual[valid]
    net = nn.Sequential(nn.Linear(WIDTH,HIDDEN), nn.ReLU(), nn.Linear(HIDDEN,HIDDEN), nn.ReLU(), nn.Linear(HIDDEN,1)).to(device)
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    collection = json.loads((Path(data) / "collection.json").read_text())
    history = []
    best = float("inf")
    for epoch in range(epochs + 1):
        if epoch:
            for indices in torch.randperm(len(yt), device=device).split(512):
                loss = (net(xt[indices]).flatten() - yt[indices]).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            mse = (blend * net(xv).flatten() - yv).square().mean().item()
        history.append(mse)
        if mse < best:
            best, selected = mse, epoch
            weights = {"prior":prior.cpu().numpy()}
            for i, layer in enumerate((net[0], net[2], net[4]), start=1):
                weights[f"w{i}"] = layer.weight.detach().T.cpu().numpy()
                weights[f"b{i}"] = layer.bias.detach().cpu().numpy()
            np.savez_compressed(output / "final.npz", format=FORMAT, blend=blend, margin=margin, flexible=collection.get("flexible", False), **weights)
    report = dict(seed=seed, epochs=epochs, selected_epoch=selected, device=device, blend=blend, margin=margin,
                  examples=len(x), train_examples=len(yt), validation_examples=len(yv), validation_mse=history,
                  collection=collection,
                  checkpoint_sha256=hashlib.sha256((output / "final.npz").read_bytes()).hexdigest())
    write_report(report, output / "training.json")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    c = subs.add_parser("collect")
    c.add_argument("--initial", required=True)
    c.add_argument("--deals", required=True, type=int)
    c.add_argument("--workers", default=1, type=int)
    c.add_argument("--margin", default=0.0, type=float)
    f = subs.add_parser("fit")
    f.add_argument("--data", required=True)
    f.add_argument("--epochs", default=30, type=int)
    f.add_argument("--device", default="cuda", choices=("cpu","cuda"))
    f.add_argument("--blend", default=.75, type=float)
    f.add_argument("--margin", default=0.0, type=float)
    for parser in (c, f):
        parser.add_argument("--output", required=True)
        parser.add_argument("--seed", required=True, type=int)
    args = vars(p.parse_args())
    function = collect if args.pop("command") == "collect" else fit
    print(json.dumps(function(**args)))


if __name__ == "__main__":
    main()
