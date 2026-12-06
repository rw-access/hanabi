"""Distill a frozen scoring or discard teacher into a standalone neural move scorer."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from random import Random

import numpy as np

from .action_student import ActionStudent, COLUMNS, CudaOptimizer, action_features
from .arena import MAX_TURNS
from .clue_ranker import ClueRanker, FORMAT as RANKER_FORMAT
from .discard_policy import DiscardPolicy, FORMAT as DISCARD_FORMAT, discard_costs
from .evaluate import write_report
from .game import Game
from .group_policy import _identity, _narrow, _possibilities, _public_copies, _replay_marks, choose_group
from .learner import ACTIONS, action_id


FORMAT = "hanabi-neural-distillation-v1"
FEATURES = COLUMNS + (
    "safe_after", "new_safe_after", "touched_fives", "setup", "painted_touches", "new_dead_paint",
    "new_live_paint", "info", "certain_dead", "discard_cost", "low_tokens", "late", "any_known",
    "anchor_score", "anchor_choice",
)
UNITS = 64


def features(view, anchor=None):
    old, mask = action_features(view)
    rows = np.zeros((ACTIONS, len(FEATURES)), dtype=np.float32)
    rows[:, :len(COLUMNS)] = old
    extra = rows[:, len(COLUMNS):]
    partner = view["partner"]
    copies = _public_copies(view)
    heights = view["fireworks"]
    playable = {(c, h + 1) for c, h in heights.items() if h < 5}
    dead = {(c, r) for c, r in copies if r <= heights[c] or
            any(not copies[c, n] for n in range(heights[c] + 1, r))}
    marks = _replay_marks(view["history"])[1 - view["seat"]]
    options = [_possibilities(s["knowledge"], copies) for s in partner]
    costs = discard_costs(view)
    extra[:, 10:13] = (view["clues"] <= 2, view["remaining"] <= 8,
                        old[:5, COLUMNS.index("known_play")].any())
    for a in view["legal"]:
        i = action_id(a)
        if a["type"] != "hint":
            is_dead, cost = costs[a["index"]]
            extra[i, 8:10] = is_dead, cost
            continue
        touched = [n for n, c in enumerate(partner) if c[a["kind"]] == a["value"]]
        after = [_narrow(s, a, n in touched) for n, s in enumerate(options)]
        safe = [n for n, s in enumerate(after) if s and s <= playable]
        new = [n for n in touched if not marks[n].painted]
        extra[i, :8] = (
            len(safe) / 3, sum(not options[n] <= playable for n in safe) / 3,
            any(partner[n]["rank"] == 5 for n in touched),
            sum(partner[n]["rank"] == heights[partner[n]["color"]] + 2
                and _identity(partner[n]) not in dead for n in touched) / 3,
            (len(touched) - len(new)) / 3, sum(_identity(partner[n]) in dead for n in new) / 3,
            sum(_identity(partner[n]) not in dead for n in new) / 3,
            sum(1 - len(aft) / len(s) for aft, s in zip(after, options) if s) / 3,
        )
    if anchor is not None:
        anchor_scores = anchor.scores(old)
        extra[:, 13] = np.clip(anchor_scores / 15, -2, 2)
        extra[int(np.argmax(np.where(mask, anchor_scores, -np.inf))), 14] = 1
    return rows, mask


class DistilledPolicy(ActionStudent):
    def __init__(self, seed, anchor=None):
        self.anchor = anchor
        rng = np.random.default_rng(seed)
        self.weights = {
            "input": rng.normal(0, 1 / np.sqrt(len(FEATURES)), (len(FEATURES), UNITS)).astype("f"),
            "bias": np.zeros(UNITS, dtype="f"),
            "output": rng.normal(0, 1 / np.sqrt(UNITS), UNITS).astype("f"),
        }
        if anchor is not None:
            # The first half exactly reproduces the trained Group student's scores.
            # New units can learn a residual immediately through their output weights.
            w = anchor.weights
            n = len(w["bias"])
            self.weights["input"][:, :n] = 0
            self.weights["input"][:len(COLUMNS), :n] = w["input"]
            self.weights["bias"][:n] = w["bias"]
            self.weights["output"][:n] = w["output"]
            self.weights["output"][n:] = 0

    def choose(self, view):
        rows, mask = features(view, self.anchor)
        if not mask.any():
            raise ValueError("No legal moves for this player")
        i = np.argmax(np.where(mask, self.scores(rows), -np.inf))
        return next(a for a in view["legal"] if action_id(a) == i)

    def save(self, path):
        fixed = {"anchor_" + k: w for k, w in self.anchor.weights.items()} if self.anchor else {}
        with Path(path).open("xb") as file:
            np.savez_compressed(file, format=FORMAT, features=FEATURES, anchored=self.anchor is not None,
                                **self.weights, **fixed)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if str(data["format"].item()) != FORMAT or tuple(data["features"]) != FEATURES:
                raise ValueError("Wrong distillation checkpoint format")
            anchor = ActionStudent(0) if data["anchored"].item() else None
            result = cls(0, anchor)
            for prefix, network in (("", result), ("anchor_", anchor)):
                if network is None:
                    continue
                for k, w in network.weights.items():
                    arr = data[prefix + k]
                    if arr.dtype != w.dtype or arr.shape != w.shape or not np.isfinite(arr).all():
                        raise ValueError(f"Invalid parameter {prefix}{k}")
                    network.weights[k] = arr
            return result


def load_teacher(path, margin):
    with open(path) as source:
        config = json.load(source)
    if config.get("format") == RANKER_FORMAT:
        return ClueRanker.load(path, margin=margin)
    if config.get("format") == DISCARD_FORMAT:
        if margin is not None:
            if config["base"] != "ranker":
                raise ValueError("Only ranker-based teachers can override margin")
            config["ranker"]["margin"] = margin
        return DiscardPolicy.from_config(config)
    raise ValueError("Choose a frozen clue ranker or discard teacher")


def _collect(job):
    teacher, student, root, shard, count, heldout, fraction = job
    x = np.empty((count, ACTIONS, len(FEATURES)), dtype=np.float16)
    legal = np.empty((count, ACTIONS), dtype=bool)
    y = np.empty(count, dtype=np.int64)
    group = np.empty(count, dtype=np.int64)
    complete = points = student_steps = 0
    game = None
    rng = Random(f"{FORMAT}/choices/{root}/{shard}")
    for t in range(count):
        if game is None or game.over:
            key = f"{FORMAT}/deck/{root}/{shard}/{complete}".encode()
            low = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (1 << 62)
            # Keep official evaluation in the lower half; these diagnostics use
            # their own disjoint quarter of the synthetic training seed domain.
            game = Game((1 << 63) | (int(heldout) << 62) | low, empty_clues=True)
        if game.turn >= MAX_TURNS:
            raise RuntimeError("Distillation deal exceeded arena turn limit")
        view = game.view(game.current)
        group[t] = action_id(choose_group(view))
        target = teacher.choose(view)
        y[t] = action_id(target)
        rows, mask = features(view, student.anchor)
        x[t], legal[t] = rows, mask
        if fraction and rng.random() < fraction:
            move = np.argmax(np.where(mask, student.scores(rows), -np.inf))
            target = next(a for a in view["legal"] if action_id(a) == move)
            student_steps += 1
        game.apply(target)
        if game.over:
            complete += 1
            points += game.score
    return x, legal, y, group, complete, points, student_steps


class _CpuOptimizer:
    def __init__(self, model, rate):
        self.w = model.weights
        self.rate = rate
        self.m = {k: np.zeros_like(w) for k, w in self.w.items()}
        self.v = {k: np.zeros_like(w) for k, w in self.w.items()}
        self.step = 0

    def update(self, x, mask, y):
        h = np.tanh(x @ self.w["input"] + self.w["bias"])
        logits = np.where(mask, h @ self.w["output"], -np.inf)
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        p[np.arange(len(y)), y] -= 1
        p /= len(y)
        dh = ((1 - h ** 2) * (p[..., None] * self.w["output"])).reshape(-1, UNITS)
        gradients = {"input": x.reshape(-1, len(FEATURES)).T @ dh, "bias": dh.sum(axis=0),
                     "output": h.reshape(-1, UNITS).T @ p.ravel()}
        self.step += 1
        for k, grad in gradients.items():
            self.m[k] = .9 * self.m[k] + .1 * grad
            self.v[k] = .999 * self.v[k] + .001 * grad ** 2
            self.w[k] -= self.rate * (self.m[k] / (1 - .9 ** self.step)) / (
                np.sqrt(self.v[k] / (1 - .999 ** self.step)) + 1e-8)

    def sync(self):
        pass


def diagnostics(model, batch):
    x, mask, y, group = batch[:4]
    hard = group != y
    predictions = []
    for start in range(0, len(y), 256):
        stop = start + 256
        q = model.scores(x[start:stop].astype("f"))
        predictions.append(np.argmax(np.where(mask[start:stop], q, -np.inf), axis=1))
    correct = np.concatenate(predictions) == y
    return {"actions": len(y), "agreement": float(correct.mean()), "disagreements": int(hard.sum()),
            "agreement_when_teacher_changed_group": float(correct[hard].mean()) if hard.any() else None,
            "agreement_when_teacher_kept_group": float(correct[~hard].mean()) if (~hard).any() else None}


def train(teacher, steps, seed, output, *, workers=1, device="cpu", anchor=None, initial=None,
          margin=None, chunk=4096, shard_size=256, batch_size=128, epochs=8, rate=.003,
          hard_repeats=2, holdout=1024, student_fraction=0.0):
    if min(steps, workers, chunk, shard_size, batch_size, epochs, holdout) < 1 or seed < 0 or hard_repeats < 0:
        raise ValueError("Expected positive budgets, nonnegative seed and hard-example repeat count")
    if (not 0 <= student_fraction <= 1 or not np.isfinite(rate) or rate <= 0 or (initial and anchor)
            or device not in ("cpu", "cuda")):
        raise ValueError("Invalid rate, device, fraction or initialization")
    teacher_model = load_teacher(teacher, margin)
    student = (DistilledPolicy.load(initial) if initial else
               DistilledPolicy(seed, ActionStudent.load(anchor) if anchor else None))
    target = CudaOptimizer(student, rate) if device == "cuda" else _CpuOptimizer(student, rate)
    output = Path(output)
    output.mkdir(exist_ok=False, parents=True)
    student.save(output / "initial.npz")
    rng = np.random.default_rng(seed)
    # Spawn CPU feature workers without inheriting the parent's initialized CUDA context.
    manager = (ProcessPoolExecutor(workers, mp_context=get_context("spawn")) if workers > 1 else nullcontext())
    with manager as pool:
        def collect(total, shard_start, heldout):
            jobs = [(teacher_model, student, seed, shard_start + n // shard_size, min(total - n, shard_size),
                     heldout, 0 if heldout else student_fraction) for n in range(0, total, shard_size)]
            outputs = list(map(_collect, jobs) if pool is None else pool.map(_collect, jobs))
            return ([np.concatenate([o[k] for o in outputs]) for k in range(4)]
                    + [sum(o[k] for o in outputs) for k in range(4, 7)]), len(jobs)
        validation, _ = collect(holdout, 0, True)
        start_metrics = diagnostics(student, validation)
        spent = updates = shard = changed = games = scores = rolled_in = 0
        with (output / "updates.jsonl").open("x") as log:
            while spent < steps:
                data, n = collect(min(chunk, steps - spent), shard, False)
                shard += n
                x, m, y, group, complete, points, student_turns = data
                hard = np.flatnonzero(y != group)
                examples = np.concatenate((np.arange(len(y)), np.tile(hard, hard_repeats)))
                changed += len(hard)
                games += complete
                scores += points
                rolled_in += student_turns
                spent += len(y)
                # Keep each chunk resident on the accelerator for all replay epochs.
                x = x.astype("f")
                if device == "cuda":
                    x, m, y = [target.torch.as_tensor(a, device="cuda") for a in (x, m, y)]
                for _ in range(epochs):
                    order = rng.permutation(examples)
                    for i in range(0, len(order), batch_size):
                        ids = order[i:i + batch_size]
                        if device == "cuda":
                            ids = target.torch.as_tensor(ids, device="cuda")
                        target.update(x[ids], m[ids], y[ids])
                        updates += 1
                target.sync()
                log.write(json.dumps({"steps": spent, "updates": updates,
                                      "holdout": diagnostics(student, validation)}) + "\n")
                log.flush()
    student.save(output / "final.npz")
    report = {
        "format": FORMAT, "status": "complete", "seed": seed, "device": device, "workers": workers,
        "teacher_sha256": hashlib.sha256(Path(teacher).read_bytes()).hexdigest(), "teacher_margin_override": margin,
        "steps": spent, "holdout_steps": holdout, "training_disagreements": changed,
        "complete_training_games": games, "mean_collection_score": scores / games if games else None,
        "student_fraction": student_fraction, "student_steps": rolled_in, "hard_repeats": hard_repeats,
        "chunk": chunk, "shard_size": shard_size, "batch_size": batch_size, "epochs": epochs, "rate": rate,
        "updates": updates, "initial_holdout": start_metrics, "final_holdout": diagnostics(student, validation),
        "source_sha256": {s: hashlib.sha256(Path(__file__).with_name(s).read_bytes()).hexdigest()
                          for s in ("distill_ranker.py", "action_student.py", "clue_ranker.py", "discard_policy.py",
                                    "game.py", "beliefs.py", "group_policy.py")},
        "checkpoint_sha256": {s: hashlib.sha256((output / s).read_bytes()).hexdigest()
                              for s in ("initial.npz", "final.npz")},
    }
    if anchor or initial:
        report["anchor_sha256" if anchor else "parent_sha256"] = hashlib.sha256(Path(anchor or initial).read_bytes()).hexdigest()
    write_report(report, output / "training.json")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    start = p.add_mutually_exclusive_group()
    start.add_argument("--anchor", type=Path, help="Embed and warm-start from a trained ActionStudent NPZ")
    start.add_argument("--initial", type=Path, help="Continue a distilled checkpoint with a fresh optimizer")
    p.add_argument("--margin", type=float)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--chunk", type=int, default=4096)
    p.add_argument("--shard-size", type=int, default=256)
    p.add_argument("--holdout", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--rate", type=float, default=.003)
    p.add_argument("--hard-repeats", type=int, default=2)
    p.add_argument("--student-fraction", type=float, default=0)
    print(json.dumps(train(**vars(p.parse_args()))))


if __name__ == "__main__":
    main()
