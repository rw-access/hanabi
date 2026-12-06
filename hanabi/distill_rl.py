"""Fine-tune a neural student with paired terminal rollouts and a frozen KL anchor."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from random import Random

import numpy as np

from .arena import MAX_TURNS
from .distill_ranker import DistilledPolicy, FEATURES, features
from .evaluate import write_report
from .game import Game
from .learner import ACTIONS, action_id


FORMAT = "hanabi-distill-paired-rl-v1"


def _probability(logits, mask, temperature):
    scores = np.where(mask, logits / temperature, -np.inf)
    mass = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return mass / mass.sum(axis=-1, keepdims=True)


def _objective(logits, legal, sampled, rewards, root, prior, temperature, kl):
    """Loss gradient on scores, averaging root returns and all-state KL separately."""
    p = _probability(logits, legal, temperature)
    q = _probability(logits, sampled, temperature)
    value = (q * rewards).sum(axis=1, keepdims=True)
    gradient = kl * (p - prior) / len(root)
    gradient -= q * (rewards - value) * root[:, None] / max(1, root.sum())
    return gradient / temperature


def _act(model, view):
    x, mask = features(view, model.anchor)
    logits = model.scores(x)
    best = int(np.argmax(np.where(mask, logits, -np.inf)))
    return x, mask, logits, best


def _move(view, i):
    return next(a for a in view["legal"] if action_id(a) == i)


def _finish(game, model):
    start = game.turn
    while not game.over and game.turn < MAX_TURNS:
        game.apply(model.choose(game.view(game.current)))
    if not game.over:
        raise RuntimeError("Continuation exceeded arena turn limit")
    return game.score, game.turn - start


def _alternatives(logits, mask, best, number, temperature, rng):
    # Sample without replacement. Every legal alternative retains support even
    # if the incumbent has assigned its move type negligible probability.
    live = [int(i) for i in np.flatnonzero(mask) if i != best]
    result = []
    for _ in range(min(number, len(live))):
        scores = (logits[live] - np.max(logits[live])) / temperature
        p = np.exp(scores)
        p = .95 * p / p.sum() + .05 / len(live)
        chosen = rng.choices(live, weights=p, k=1)[0]
        live.remove(chosen)
        result.append(chosen)
    return result


def _deal(job):
    actor, frozen, first_batch, seed, index, roots_per_deal, alternatives, anchors, temp, control_every = job
    key = f"{FORMAT}/{seed}/{index}".encode()
    deck = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") | (1 << 63)
    rng = Random(f"{FORMAT}/choices/{seed}/{index}")
    game = Game(seed=deck, empty_clues=True)
    roots, regularizers = [], []
    while not game.over and game.turn < MAX_TURNS:
        view = game.view(game.current)
        x, mask, logits, best = _act(actor, view)
        if anchors:
            slot = len(regularizers) if len(regularizers) < anchors else rng.randrange(game.turn + 1)
            if slot < anchors:
                entry = (x, mask, best)
                if slot == len(regularizers):
                    regularizers.append(entry)
                else:
                    regularizers[slot] = entry
        if mask.sum() >= 2:
            p = _probability(logits, mask, temp)[mask]
            entropy = -float(np.dot(p, np.log(np.maximum(p, 1e-30))))
            # Weighted reservoir over the complete deal. A floor retains certain
            # positions, while high-entropy decisions receive more exploration.
            key = rng.random() ** (1 / (.1 + entropy))
            slot = len(roots) if len(roots) < roots_per_deal else min(range(len(roots)), key=lambda i: roots[i][0])
            if slot == len(roots) or key > roots[slot][0]:
                entry = (key, deepcopy(game), x, mask, logits, best)
                if slot == len(roots):
                    roots.append(entry)
                else:
                    roots[slot] = entry
        game.apply(_move(view, best))
    if not game.over:
        raise RuntimeError("Baseline exceeded arena turn limit")
    records = []
    spent = game.turn
    comparisons = []
    for _, world, x, mask, logits, best in roots:
        sampled = np.zeros(ACTIONS, dtype=bool)
        sampled[best] = True
        rewards = np.zeros(ACTIONS, dtype=np.float32)
        for i in _alternatives(logits, mask, best, alternatives, temp, rng):
            branch = deepcopy(world)
            branch.apply(_move(branch.view(branch.current), i))
            terminal, turns = _finish(branch, actor)
            spent += 1 + turns
            sampled[i] = True
            rewards[i] = terminal - game.score
            comparisons.append(terminal - game.score)
        records.append((x, mask, sampled, rewards, True))
    for x, mask, _ in regularizers:
        records.append((x, mask, mask, np.zeros(ACTIONS, dtype=np.float32), False))
    control = None
    if control_every > 0 and index % control_every == 0:
        if first_batch:
            control = 0
        else:
            original = Game(seed=deck, empty_clues=True)
            original_score, turns = _finish(original, frozen)
            control = game.score - original_score
            spent += turns
    return records, comparisons, spent, game.score, control


class _Trainer:
    def __init__(self, actor, device, rate):
        self.actor = actor
        self.device = device
        self.rate = rate
        self.step = 0
        if device == "cuda":
            import torch
            if not torch.cuda.is_available():
                raise ValueError("CUDA requested without an available CUDA device")
            self.torch = torch
            self.w = {k: torch.tensor(w, device="cuda", requires_grad=True) for k, w in actor.weights.items()}
            self.adam = torch.optim.Adam(self.w.values(), lr=rate)
        else:
            self.w = actor.weights
            self.m = {k: np.zeros_like(w) for k, w in self.w.items()}
            self.v = {k: np.zeros_like(w) for k, w in self.w.items()}

    def update(self, x, mask, sampled, rewards, root, prior, temp, kl):
        self.step += 1
        if self.device == "cuda":
            torch = self.torch
            x, mask, sampled, rewards, root, prior = [
                torch.as_tensor(a, device="cuda") for a in (x, mask, sampled, rewards, root, prior)]
            h = torch.tanh(x @ self.w["input"] + self.w["bias"])
            logits = (h @ self.w["output"]) / temp
            logp = torch.log_softmax(logits.masked_fill(~mask, -torch.inf), dim=1)
            # Cross entropy with the fixed parent differs from KL by a constant.
            anchor_loss = -(prior * logp.masked_fill(~mask, 0)).sum(dim=1).mean()
            q = torch.softmax(logits.masked_fill(~sampled, -torch.inf), dim=1)
            gain = ((q * rewards).sum(dim=1) * root).sum() / root.sum().clamp_min(1)
            self.adam.zero_grad(set_to_none=True)
            (kl * anchor_loss - gain).backward()
            self.adam.step()
            return
        h = np.tanh(x @ self.w["input"] + self.w["bias"])
        logits = h @ self.w["output"]
        grad = _objective(logits, mask, sampled, rewards, root, prior, temp, kl)
        levels = self.w["output"].size
        dh = ((1 - h ** 2) * (grad[..., None] * self.w["output"])).reshape(-1, levels)
        gradients = {"input": x.reshape(-1, len(FEATURES)).T @ dh, "bias": dh.sum(axis=0),
                     "output": h.reshape(-1, levels).T @ grad.ravel()}
        for k, g in gradients.items():
            self.m[k] = .9 * self.m[k] + .1 * g
            self.v[k] = .999 * self.v[k] + .001 * g**2
            self.w[k] -= self.rate * (self.m[k] / (1 - .9**self.step)) / (
                np.sqrt(self.v[k] / (1 - .999**self.step)) + 1e-8)

    def sync(self):
        if self.device == "cuda":
            for k, w in self.w.items():
                self.actor.weights[k] = w.detach().cpu().numpy().copy()


def _stats(scores, legal, sampled, rewards, root, prior, temp):
    p = _probability(scores, legal, temp)
    q = _probability(scores, sampled, temp)
    logp = np.log(np.maximum(p, 1e-30))
    logprior = np.log(np.maximum(prior, 1e-30))
    qq = q[root]
    return {
        "entropy": float(-(p * logp).sum(axis=1).mean()),
        "kl_from_parent": float((prior * (logprior - logp)).sum(axis=1).mean()),
        "parent_action_agreement": float((p.argmax(axis=1) == prior.argmax(axis=1)).mean()),
        "estimated_slate_gain": float((qq * rewards[root]).sum(axis=1).mean()),
    }


def train(initial, output, deals, seed, *, workers=1, device="cpu", batch_deals=32,
          roots_per_deal=2, alternatives=2, anchors=4, temperature=2.0, kl=1.0,
          epochs=4, batch_size=64, rate=.0005, control_every=4):
    if min(deals, workers, batch_deals, roots_per_deal, alternatives, epochs, batch_size) < 1:
        raise ValueError("Deal, rollout and update budgets must be positive")
    if (anchors < 0 or seed < 0 or control_every < 0 or device not in ("cpu", "cuda")
            or not all(np.isfinite(v) for v in (temperature, kl, rate)) or min(temperature, kl, rate) <= 0):
        raise ValueError("Invalid regularization, seed, sampling controls or device")
    actor, frozen = DistilledPolicy.load(initial), DistilledPolicy.load(initial)
    trainer = _Trainer(actor, device, rate)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    spent = examples = rollouts = gained = tied = n_control = control_sum = total_score = 0
    manager = ProcessPoolExecutor(workers, mp_context=get_context("spawn")) if workers > 1 else nullcontext()
    with manager as pool, (out / "updates.jsonl").open("x") as log:
        for start in range(0, deals, batch_deals):
            n = min(batch_deals, deals - start)
            jobs = [(actor, frozen, start == 0, seed, start + i, roots_per_deal, alternatives,
                     anchors, temperature, control_every) for i in range(n)]
            outputs = list(map(_deal, jobs) if pool is None else pool.map(_deal, jobs))
            records = [r for o in outputs for r in o[0]]
            diffs = [v for o in outputs for v in o[1]]
            controls = [o[4] for o in outputs if o[4] is not None]
            x, legal, sample, rewards, root = map(np.stack, zip(*records))
            spent += sum(o[2] for o in outputs)
            total_score += sum(o[3] for o in outputs)
            control_sum += sum(controls)
            n_control += len(controls)
            examples += int(root.sum())
            rollouts += len(diffs)
            gained += sum(v > 0 for v in diffs)
            tied += sum(v == 0 for v in diffs)
            prior = _probability(frozen.scores(x), legal, temperature)
            before = _stats(actor.scores(x), legal, sample, rewards, root, prior, temperature)
            for _ in range(epochs):
                order = rng.permutation(len(x))
                for ix in range(0, len(order), batch_size):
                    ids = order[ix:ix + batch_size]
                    trainer.update(x[ids], legal[ids], sample[ids], rewards[ids], root[ids],
                                   prior[ids], temperature, kl)
            trainer.sync()
            after = _stats(actor.scores(x), legal, sample, rewards, root, prior, temperature)
            log.write(json.dumps({"deals": start + n, "actions": spent, "before": before,
                                  "after": after, "paired_control_deals": len(controls),
                                  "paired_control_lift": np.mean(controls).item() if controls else None,
                                  "mean_rollout_delta": sum(diffs) / len(diffs)}) + "\n")
            log.flush()
    actor.save(out / "final.npz")
    report = {
        "format": FORMAT, "status": "complete", "seed": seed, "device": device, "workers": workers,
        "deals": deals, "training_roots": examples, "alternative_rollouts": rollouts,
        "environment_actions": spent, "positive_rollouts": gained, "tied_rollouts": tied,
        "negative_rollouts": rollouts - gained - tied, "mean_collection_score": total_score / deals,
        "paired_control_deals": n_control, "mean_training_control_lift": control_sum / n_control if n_control else None,
        "roots_per_deal": roots_per_deal, "alternatives": alternatives, "anchors": anchors,
        "temperature": temperature, "kl": kl, "epochs": epochs, "rate": rate, "batch_deals": batch_deals,
        "batch_size": batch_size, "control_every": control_every, "optimizer_updates": trainer.step,
        "final_batch_metrics": after,
        "parent_sha256": hashlib.sha256(Path(initial).read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256((out / "final.npz").read_bytes()).hexdigest(),
        "source_sha256": {s: hashlib.sha256(Path(__file__).with_name(s).read_bytes()).hexdigest()
                          for s in ("distill_rl.py", "distill_ranker.py", "action_student.py",
                                    "game.py", "beliefs.py", "group_policy.py", "discard_policy.py")},
    }
    write_report(report, out / "training.json")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--deals", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--batch-deals", type=int, default=32)
    p.add_argument("--roots-per-deal", type=int, default=2)
    p.add_argument("--alternatives", type=int, default=2)
    p.add_argument("--anchors", type=int, default=4)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--kl", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--rate", type=float, default=.0005)
    p.add_argument("--control-every", type=int, default=4)
    print(json.dumps(train(**vars(p.parse_args()))))


if __name__ == "__main__":
    main()
