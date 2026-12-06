"""Distill simulated last-copy protection into a public, rollout-free policy."""

import argparse
from collections import Counter
import io
import json
from pathlib import Path

import numpy as np

from .evaluate import write_report
from .pragmatic_belief import encode
from .recurrent_saves import BLOCK, STATIC, RecurrentSaves, _eligible, public_statistics
from .recurrent_search import RecurrentSearch, _early_candidates
from .response_clues import _hash
from .response_recurrent import _base_decision

FORMAT = "hanabi-public-light-protection-v1"
COLUMNS = [i for i, name in enumerate(STATIC) if name != "ess"]


def basis(x, mean, scale, projection, offset):
    z = np.clip((x - mean) / scale, -6, 6)
    return np.column_stack([np.ones(len(x)), z, np.maximum(0, z @ projection + offset)])


class LightProtection:
    def __init__(self, base, weights, cfg):
        self.base, self.actor, self.weights, self.cfg = base, base.actor, weights, cfg
        self.cost = Counter()

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            if z["format"].item() != FORMAT or list(z["features"]) != [STATIC[i] for i in COLUMNS]:
                raise ValueError("Wrong light protection format")
            base = RecurrentSearch.load(io.BytesIO(z["base"].tobytes()))
            return cls(
                base,
                {k: z[k] for k in ("mean", "scale", "projection", "offset", "weights")},
                json.loads(z["config"].item()),
            )

    def initial_state(self):
        return self.actor.initial_state()

    def step(self, view, previous):
        ref, state, obs, logits = _base_decision(self.actor, view, previous)
        return self.search(view, ref, logits, state, obs), state

    def search(self, view, ref, logits, state, obs=None):
        from .accelerated import observation

        if obs is None:
            obs = observation(view)
        if not _eligible(view, ref, obs):
            return ref
        x, p = encode(view)
        q = self.base.posterior.predict(x, p, self.base.belief.predict(x, p), obs, state, logits)
        moves = [m for m in _early_candidates(view, ref, logits, x, q) if m != ref]
        if not moves:
            return ref
        static = public_statistics(view, ref, moves, obs, logits, x, q, 0.0)[:, COLUMNS]
        w = self.weights
        feats = basis(static, w["mean"], w["scale"], w["projection"], w["offset"])
        teacher, terminal, risk = (feats @ w["weights"]).T
        mix = self.cfg["terminal_mix"]
        scores = np.where(risk >= self.cfg["minimum"], (1 - mix) * teacher + mix * terminal, -np.inf)
        i = int(scores.argmax())
        return moves[i] if scores[i] > self.cfg["margin"] else ref


def fit(source, shards, output, seed, terminal_mix, margin, minimum):
    teacher = RecurrentSaves.load(source)
    feature, ids, weights, targets = [], [], [], []
    for path in sorted(Path(shards).glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            provenance = json.loads(z["config"].item())
            if any(provenance[k] != teacher.cfg[k] for k in ("base_sha256", "seed", "worlds")):
                raise ValueError("Contrast provenance differs from frozen teacher")
            x = z["recurrent"]
            scores = x @ teacher.weights.T
            avoided = -x[:, BLOCK.index("change_root_loss")] - x[:, BLOCK.index("change_partner_loss")]
            feature.append(x[:, COLUMNS])
            targets.append(
                np.column_stack(
                    [scores.mean(1) - teacher.cfg["uncertainty"] * scores.std(1), z["target"], avoided]
                )
            )
            weights.append(z["weight"])
            ids.append(z["deal"])
    x = np.concatenate(feature)
    y = np.concatenate(targets)
    weight = np.concatenate(weights)
    deals = np.concatenate(ids)
    hold = (deals % 8) == 0
    mean, scale = x[~hold].mean(0), np.maximum(0.04, x[~hold].std(0))
    rng = np.random.default_rng(seed)
    projection = rng.normal(0, len(COLUMNS) ** -0.5, (len(COLUMNS), 256)).astype(np.float32)
    offset = rng.normal(0, 0.65, 256).astype(np.float32)
    X = basis(x, mean, scale, projection, offset)
    w = weight[~hold].astype(np.float64)
    w *= len(w) / w.sum()
    xt = X[~hold].T * w
    coef = np.linalg.solve(xt @ X[~hold] + 12 * np.eye(X.shape[1]), xt @ y[~hold])
    prediction = X[hold] @ coef
    with np.load(source, allow_pickle=False) as original:
        base = original["base"]
    cfg = dict(
        actor_sha256=teacher.cfg["actor_sha256"],
        fit_teacher_sha256=_hash(source),
        seed=seed,
        terminal_mix=terminal_mix,
        margin=margin,
        minimum=minimum,
    )
    np.savez_compressed(
        output,
        format=FORMAT,
        features=[STATIC[i] for i in COLUMNS],
        config=json.dumps(cfg),
        base=base,
        mean=mean,
        scale=scale,
        projection=projection,
        offset=offset,
        weights=coef.astype(np.float32),
    )
    write_report(
        dict(
            config=cfg,
            train_contrasts=int((~hold).sum()),
            heldout_contrasts=int(hold.sum()),
            heldout_deals=len(set(deals[hold])),
            heldout_rmse=np.sqrt(((prediction - y[hold]) ** 2).mean(0)).tolist(),
            model_sha256=_hash(output),
        ),
        Path(output).with_suffix(".json"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "shards", "output"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--terminal-mix", type=float, default=0.30)
    p.add_argument("--margin", type=float, default=0.24)
    p.add_argument("--minimum", type=float, default=0.08)
    fit(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
