"""Fit own-card likelihood corrections to public observations from strong synthetic games."""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path

import numpy as np

from .arena import MAX_TURNS
from .beliefs import hand_beliefs
from .clue_ranker import ClueRanker, DIM, FORMAT as RANKER_FORMAT
from .evaluate import paired_lift, write_report
from .game import COLORS, RANKS, Game
from .group_policy import _chop, _public_copies, _replay_marks
from .train import hand_labels


FORMAT = "hanabi-pragmatic-belief-v1"
HISTORY = 6
UNITS = 32
CARDS = [(c, r) for c in COLORS for r in RANKS]
CARD_RANKS = np.array([r for _, r in CARDS])
CARD_COLORS = np.array([c for c, _ in CARDS])
BASE = ("literal_probability", "rank", "playable", "dead", "ceiling_loss", "public_copies",
        "height_distance", "slot_age_order", "painted", "chop", "has_play_signal", "matches_play_signal",
        "clue_tokens", "remaining", "entropy")
EVENT = ("play", "discard", "rank_hint", "color_hint", "touched", "same_color", "same_rank", "misplay")
FEATURES = BASE + tuple(f"event_{i}_{f}" for i in range(HISTORY) for f in EVENT)
SPLITS = ("train", "validation", "test", "comparison")


def deck_seed(split, seed, index):
    digest = hashlib.sha256(f"{FORMAT}/{seed}/{index}".encode()).digest()
    return (1 << 63) | (SPLITS.index(split) << 61) | (int.from_bytes(digest[:8], "big") % (1 << 61))


def _events(view):
    # Stable tokens align a historical clue with surviving slots despite removals.
    tokens = list(range(5))
    next_token = 5
    draws = 40
    events = deque(maxlen=HISTORY)
    for event in view["history"]:
        own = event["player"] == view["seat"]
        snapshot = tuple(tokens)
        matches = set()
        if event["type"] == "hint":
            if not own:
                matches = {tokens[i] for i in event["matched"]}
        else:
            if own:
                tokens.pop(event["index"])
                if draws:
                    tokens.append(next_token)
                    next_token += 1
            draws = max(0, draws - 1)
        events.append((event, snapshot, matches, own))
    return tokens, events


def encode(view):
    """Only the acting seat's observable data enters the predictor."""
    beliefs = view.get("beliefs")
    if beliefs is None:
        beliefs = hand_beliefs(view)
    n = len(beliefs)
    prior = np.zeros((n, 25), dtype=np.float32)
    x = np.zeros((n, 25, len(FEATURES)), dtype=np.float32)
    heights = view["fireworks"]
    copies = _public_copies(view)
    ceiling = {c: next((r - 1 for r in RANKS if r > h and copies[c, r] == 0), 5)
               for c, h in heights.items()}
    marks = _replay_marks(view["history"])[view["seat"]]
    chop = _chop(marks)
    x[:, :, 1] = CARD_RANKS / 5
    for j, (c, r) in enumerate(CARDS):
        h = heights[c]
        dead = r <= h or r > ceiling[c]
        cost = ceiling[c] - r + 1 if not dead and copies[c, r] == 1 else 0
        x[:, j, 2:7] = (r == h + 1, dead, cost, copies[c, r] / 3, (r - h) / 5)
    for i, (s, m) in enumerate(zip(beliefs, marks)):
        prior[i, s["possible"]] = s["probabilities"]
        x[i, :, 0] = prior[i]
        entropy = -sum(p * np.log(p) for p in s["probabilities"])
        x[i, :, 7:11] = (i / 4, m.painted, i == chop, m.play is not None)
        if m.play:
            x[i, :, 11] = [card in m.play for card in CARDS]
        x[i, :, 12:15] = (view["clues"] / 8, view["remaining"] / 40, entropy / 3)
    tokens, events = _events(view)
    for t, (e, old, matches, own) in enumerate(events, start=HISTORY-len(events)):
        start = len(BASE) + len(EVENT) * t
        sign = 1 if own else -1
        if e["type"] == "hint":
            rank = e["kind"] == "rank"
            kind = 2 if rank else 3
            same_color = CARD_COLORS == e["value"] if not rank else False
            same_rank = CARD_RANKS == e["value"] if rank else False
        else:
            kind = 0 if e["type"] == "play" else 1
            same_color = CARD_COLORS == e["card"]["color"]
            same_rank = CARD_RANKS == e["card"]["rank"]
        for i, token in enumerate(tokens):
            if token not in old:
                continue
            x[i, :, start + kind] = sign
            if e["type"] == "hint" and not own:
                x[i, :, start+4] = 1 if token in matches else -1
            x[i, :, start+5] = same_color
            x[i, :, start+6] = same_rank
            x[i, :, start+7] = e["type"] == "play" and not e["success"]
    x[prior == 0] = 0
    return x, prior


def _ranker(config):
    weights = tuple(config["weights"])
    margin = config["margin"]
    flexible = config.get("flexible", False)
    if (config["format"] != RANKER_FORMAT or len(weights) != DIM or not np.isfinite(weights).all()
            or not np.isfinite(margin) or margin < 0 or type(flexible) is not bool):
        raise ValueError("Invalid strong ranker")
    return ClueRanker(weights, margin, flexible)


def _shard(job):
    target, cfg, split, root, start, count = job
    teacher = _ranker(cfg)
    rows, priors, labels, indices = [], [], [], []
    turns = points = 0
    for i in range(start, start + count):
        g = Game(deck_seed(split, root, i), empty_clues=True)
        while not g.over and g.turn < MAX_TURNS:
            seat = g.current
            view = g.view(seat)
            move = teacher.choose(view)
            x, p = encode(view)
            # Offline targets are read only after action and model inputs are fixed.
            y = hand_labels(g, seat)
            rows.append(x.astype(np.float16))
            priors.append(p)
            labels.extend(y)
            indices.extend([i] * len(y))
            g.apply(move)
        if not g.over:
            raise RuntimeError("Synthetic game exceeded arena turn limit")
        turns += g.turn
        points += g.score
    path = target / f"{split}-{start:06d}.npz"
    with path.open("xb") as out:
        np.savez_compressed(out, x=np.concatenate(rows), p=np.concatenate(priors),
                            y=np.array(labels, dtype=np.uint8), deal=np.array(indices, dtype=np.int32))
    return {"file": path.name, "split": split, "deals": count, "turns": turns, "slots": len(labels),
            "score_sum": points, "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def collect(teacher, deals, seed, output, *, workers=1, validation_deals=64, test_deals=128,
            shard_deals=8, margin=None):
    if min(deals, workers, validation_deals, test_deals, shard_deals) <= 0 or seed < 0:
        raise ValueError("Use positive deal and worker budgets and a nonnegative seed")
    ranker = ClueRanker.load(teacher, margin=margin)
    cfg = {"format": RANKER_FORMAT, "weights": ranker.weights, "margin": ranker.margin, "flexible": ranker.flexible}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    jobs = [(output, cfg, split, seed, start, min(size - start, shard_deals))
            for split, size in (("train", deals), ("validation", validation_deals), ("test", test_deals))
            for start in range(0, size, shard_deals)]
    with (ProcessPoolExecutor(workers) if workers > 1 else nullcontext()) as pool:
        summaries = list(map(_shard, jobs) if pool is None else pool.map(_shard, jobs))
    manifest = {"format": FORMAT, "seed": seed, "teacher": cfg, "teacher_sha256": _hash(teacher),
                "feature_schema": FEATURES, "source_sha256": _sources(), "shards": summaries}
    write_report(manifest, output / "data.json")
    print(json.dumps({"shards": len(summaries), "turns": sum(s["turns"] for s in summaries),
                      "slots": sum(s["slots"] for s in summaries), "bytes": sum(s["bytes"] for s in summaries)}))


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sources():
    return {s: _hash(Path(__file__).with_name(s)) for s in
            ("pragmatic_belief.py", "group_policy.py", "clue_ranker.py", "game.py", "beliefs.py", "train.py")}


def _probs(residual, prior):
    logits = np.where(prior > 0, np.log(np.maximum(prior, 1e-30)) + residual, -np.inf)
    mass = np.exp(logits - logits.max(axis=1, keepdims=True))
    return mass / mass.sum(axis=1, keepdims=True)


class PragmaticBelief:
    def __init__(self, cfg, seed=0, *, risk=.25, literal=False):
        if not np.isfinite(risk) or risk < 0:
            raise ValueError("Risk threshold must be finite and nonnegative")
        self.cfg, self.base, self.risk, self.literal = cfg, _ranker(cfg), risk, literal
        rng = np.random.default_rng(seed)
        self.w = {"input": rng.normal(0, .16, (len(FEATURES), UNITS)).astype("f"),
                  "bias": np.zeros(UNITS, dtype="f"), "output": np.zeros(UNITS, dtype="f")}

    def predict(self, x, p):
        scores = np.tanh(x @ self.w["input"] + self.w["bias"]) @ self.w["output"]
        return _probs(scores, p)

    def choose(self, view):
        natural = self.base.choose(view)
        if natural["type"] != "discard":
            return natural
        x, p = encode(view)
        q = p if self.literal else self.predict(x, p)
        # Eligibility and provably dead cards always follow the literal support.
        dead = np.all((p == 0) | (x[:, :, BASE.index("dead")] == 1), axis=1)
        i = natural["index"]
        if dead[i]:
            return natural
        if dead.any():
            return {"type": "discard", "index": int(np.flatnonzero(dead)[0])}
        painted = x[:, :, BASE.index("painted")].max(axis=1)
        if painted[i]:
            return natural
        costs = (q * x[:, :, BASE.index("ceiling_loss")]).sum(axis=1)
        best = int(np.argmin(np.where(painted, np.inf, costs)))
        return {"type": "discard", "index": best} if costs[best] + self.risk < costs[i] else natural

    def save(self, path):
        with Path(path).open("xb") as out:
            np.savez_compressed(out, format=FORMAT, features=FEATURES, cfg=json.dumps(self.cfg),
                                risk=self.risk, **self.w)

    @classmethod
    def load(cls, path, *, risk=None, literal=False):
        with np.load(path, allow_pickle=False) as data:
            if str(data["format"].item()) != FORMAT or tuple(data["features"]) != FEATURES:
                raise ValueError("Unknown pragmatic-belief model format")
            m = cls(json.loads(str(data["cfg"].item())), risk=float(data["risk"]) if risk is None else risk,
                    literal=literal)
            for k, template in m.w.items():
                arr = data[k]
                if arr.shape != template.shape or arr.dtype != template.dtype or not np.isfinite(arr).all():
                    raise ValueError(f"Invalid parameter {k}")
                m.w[k] = arr
            return m


def _manifest(data):
    with (Path(data) / "data.json").open() as f:
        manifest = json.load(f)
    if manifest["format"] != FORMAT or tuple(manifest["feature_schema"]) != FEATURES:
        raise ValueError("Unexpected training dataset")
    return manifest


def _read_shard(data, s):
    path = Path(data) / s["file"]
    if _hash(path) != s["sha256"]:
        raise ValueError("Dataset shard hash mismatch")
    with np.load(path, allow_pickle=False) as f:
        return f["x"].astype("f"), f["p"], f["y"].astype(np.int64), f["deal"]


class _Optimizer:
    def __init__(self, model, device, rate):
        self.w, self.device, self.rate = model.w, device, rate
        if device == "cuda":
            import torch
            if not torch.cuda.is_available():
                raise ValueError("A CUDA device is required")
            self.torch = torch
            self.w = {k: torch.tensor(w, device="cuda", requires_grad=True) for k, w in model.w.items()}
            self.adam = torch.optim.Adam(self.w.values(), lr=rate)
        else:
            self.m = {k: np.zeros_like(w) for k, w in self.w.items()}
            self.v = {k: np.zeros_like(w) for k, w in self.w.items()}
            self.steps = 0

    def step(self, x, p, y):
        w = self.w
        if self.device == "cuda":
            t = self.torch
            h = t.tanh(x @ w["input"] + w["bias"])
            logits = t.log(p.clamp_min(1e-30)) + h @ w["output"]
            self.adam.zero_grad(set_to_none=True)
            t.nn.functional.cross_entropy(logits.masked_fill(p == 0, -t.inf), y).backward()
            self.adam.step()
        else:
            h = np.tanh(x @ w["input"] + w["bias"])
            delta = _probs(h @ w["output"], p)
            delta[np.arange(len(y)), y] -= 1
            delta /= len(y)
            dh = ((1 - h ** 2) * (delta[:, :, None] * w["output"])).reshape(-1, UNITS)
            gradients = {"input": x.reshape(-1, len(FEATURES)).T @ dh, "bias": dh.sum(axis=0),
                         "output": h.reshape(-1, UNITS).T @ delta.ravel()}
            self.steps += 1
            for k, g in gradients.items():
                self.m[k] = .9 * self.m[k] + .1 * g
                self.v[k] = .999 * self.v[k] + .001 * g ** 2
                w[k] -= self.rate * (self.m[k] / (1 - .9 ** self.steps)) / (
                    np.sqrt(self.v[k] / (1 - .999 ** self.steps)) + 1e-8)

    def sync(self, model):
        if self.device == "cuda":
            for k, wt in self.w.items():
                model.w[k] = wt.detach().cpu().numpy().copy()


def metrics(model, data, split):
    if split not in ("validation", "test"):
        raise ValueError("Evaluation requires a held-out dataset split")
    totals = np.zeros((2, 4), dtype=np.float64)
    counts = 0
    for s in _manifest(data)["shards"]:
        if s["split"] != split:
            continue
        x, p, y, _ = _read_shard(data, s)
        for start in range(0, len(y), 512):
            sl = slice(start, start + 512)
            obs, prior, labels = x[sl], p[sl], y[sl]
            actual = np.arange(len(labels)), labels
            playable = obs[:, :, BASE.index("playable")]
            cost = obs[:, :, BASE.index("ceiling_loss")]
            for i, pred in enumerate((prior, model.predict(obs, prior))):
                totals[i] += (np.sum(np.argmax(pred, axis=1) == labels),
                              -np.sum(np.log(np.maximum(pred[actual], 1e-30)), dtype=np.float64),
                              np.sum(((pred * playable).sum(axis=1) - playable[actual]) ** 2, dtype=np.float64),
                              np.sum(((pred * cost).sum(axis=1) - cost[actual]) ** 2, dtype=np.float64))
            counts += len(labels)
    return {"split": split, "slots": counts, **{name: dict(zip(("top1", "log_loss", "playable_brier", "cost_mse"),
                                                               (totals[i] / counts).tolist()))
                                              for i, name in enumerate(("literal", "learned"))}}


def fit(data, output, seed, *, device="cpu", epochs=6, batch_size=512, rate=.002, risk=.25):
    if (min(epochs, batch_size) < 1 or not np.isfinite(rate) or rate <= 0 or
            seed < 0 or device not in ("cpu", "cuda")):
        raise ValueError("Invalid fitting parameters")
    manifest = _manifest(data)
    train_shards = [s for s in manifest["shards"] if s["split"] == "train"]
    out = Path(output)
    out.mkdir(exist_ok=False, parents=True)
    model = PragmaticBelief(manifest["teacher"], seed, risk=risk)
    opt = _Optimizer(model, device, rate)
    rng = np.random.default_rng(seed)
    best = np.inf
    best_weights = None
    history = []
    for epoch in range(epochs):
        rng.shuffle(train_shards)
        for shard in train_shards:
            x, p, y, _ = _read_shard(data, shard)
            if device == "cuda":
                x, p, y = [opt.torch.as_tensor(a, device="cuda") for a in (x, p, y)]
            order = rng.permutation(len(y))
            for start in range(0, len(y), batch_size):
                idx = order[start:start + batch_size]
                if device == "cuda":
                    idx = opt.torch.as_tensor(idx, device="cuda")
                opt.step(x[idx], p[idx], y[idx])
        opt.sync(model)
        report = metrics(model, data, "validation")
        history.append(report)
        print(json.dumps({"epoch": epoch + 1, **report}), flush=True)
        if report["learned"]["log_loss"] < best:
            best = report["learned"]["log_loss"]
            best_weights = {k: w.copy() for k, w in model.w.items()}
    model.w = best_weights
    model.save(out / "final.npz")
    write_report({"format": FORMAT, "seed": seed, "dataset_sha256": _hash(Path(data) / "data.json"),
                  "source_sha256": _sources(), "epochs": epochs, "batch_size": batch_size,
                  "rate": rate, "risk": risk, "device": device, "validation": history,
                  "selected_epoch": 1 + min(range(epochs), key=lambda i: history[i]["learned"]["log_loss"]),
                  "final_sha256": _hash(out / "final.npz")}, out / "training.json")


def _paired_game(job):
    model, literal, seed, i = job
    scores = []
    for fn in (model.base.choose, literal.choose, model.choose):
        g = Game(deck_seed("comparison", seed, i), empty_clues=True)
        while not g.over and g.turn < MAX_TURNS:
            g.apply(fn(g.view(g.current)))
        if not g.over:
            raise RuntimeError("Policy comparison exceeded arena turn limit")
        scores.append((g.score, g.end))
    return scores


def compare(model, output, seed, deals, *, workers=1, risk=None):
    if min(deals, workers) < 1 or seed < 0:
        raise ValueError("Use positive deal/worker counts and a nonnegative seed")
    learned = PragmaticBelief.load(model, risk=risk)
    literal = PragmaticBelief.load(model, risk=risk, literal=True)
    jobs = [(learned, literal, seed, i) for i in range(deals)]
    with (ProcessPoolExecutor(workers) if workers > 1 else nullcontext()) as pool:
        rows = list(map(_paired_game, jobs) if pool is None else pool.map(_paired_game, jobs))
    names = ("base", "literal", "learned")
    summary = {name: {"mean_score": sum(row[j][0] for row in rows) / deals,
                      "fuse_outs": sum(row[j][1] == "fuse" for row in rows),
                      "perfect": sum(row[j][0] == 25 for row in rows)}
               for j, name in enumerate(names)}
    report = {"format": FORMAT, "split": "auxiliary-policy-validation", "seed": seed,
              "risk": learned.risk, "model_sha256": _hash(model), "source_sha256": _sources(), "summary": summary,
              "paired": {names[j]: paired_lift([row[2][0] - row[j][0] for row in rows], seed)
                         for j in (0, 1)},
              "deals": [{"deck": deck_seed("comparison", seed, i), "outcomes": dict(zip(names, row))}
                        for i, row in enumerate(rows)]}
    write_report(report, output)
    print(json.dumps({k: report[k] for k in ("summary", "paired")}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--teacher", type=Path, required=True)
    c.add_argument("--margin", type=float)
    c.add_argument("--deals", type=int, required=True)
    c.add_argument("--validation-deals", type=int, default=64)
    c.add_argument("--test-deals", type=int, default=128)
    c.add_argument("--shard-deals", type=int, default=8)
    c.add_argument("--workers", type=int, default=1)
    f = sub.add_parser("fit")
    f.add_argument("--data", type=Path, required=True)
    f.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    f.add_argument("--epochs", type=int, default=6)
    f.add_argument("--batch-size", type=int, default=512)
    f.add_argument("--rate", type=float, default=.002)
    f.add_argument("--risk", type=float, default=.25)
    e = sub.add_parser("evaluate")
    e.add_argument("--model", type=Path, required=True)
    e.add_argument("--data", type=Path, required=True)
    e.add_argument("--split", choices=("validation", "test"), required=True)
    s = sub.add_parser("compare")
    s.add_argument("--model", type=Path, required=True)
    s.add_argument("--risk", type=float)
    s.add_argument("--deals", type=int, required=True)
    s.add_argument("--workers", type=int, default=1)
    for cmd in (c, f, s):
        cmd.add_argument("--seed", type=int, required=True)
    for cmd in (c, f, e, s):
        cmd.add_argument("--output", type=Path, required=True)
    args = vars(p.parse_args())
    cmd = args.pop("command")
    if cmd == "evaluate":
        cp, data, split = args["model"], args["data"], args["split"]
        report = metrics(PragmaticBelief.load(cp), data, split)
        report.update(model_sha256=_hash(cp), dataset_sha256=_hash(data / "data.json"), source_sha256=_sources())
        write_report(report, args["output"])
        print(json.dumps(report))
    else:
        {"collect": collect, "fit": fit, "compare": compare}[cmd](**args)


if __name__ == "__main__":
    main()
