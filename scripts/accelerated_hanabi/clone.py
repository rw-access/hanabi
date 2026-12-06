"""Fit action distributions and expected remaining score from complete demonstration sequences."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from network import Policy, apply_actor, masked, save, load


def dataset(path):
    with np.load(path / "labels.npz", allow_pickle=False) as f:
        labels = dict(f)
    labels["obs"] = np.load(path / "observations.npy", mmap_mode="r")
    return labels


def batch(data, rows):
    moves, scores = data.get("targets", data["moves"])[rows], data["scores"][rows]
    length = data["lengths"][rows]
    final = scores[np.arange(len(rows)), length - 1]
    prior = np.pad(scores[:, :-1], ((0, 0), (1, 0)))
    return (data["obs"][rows], data["masks"][rows], moves,
            (final[:, None] - prior).astype(np.float32), np.arange(moves.shape[1]) < length[:, None])


def objective(net, params, samples):
    obs, bits, moves, targets, valid = samples
    b, t = moves.shape
    def step(hidden, inputs):
        ob, legal, move, score, on, turn = inputs
        hidden, logits, v = apply_actor(net, params, ob, hidden, jnp.full((b,), turn % 2))
        logits = masked(logits, legal)
        move = jnp.minimum(move.astype(int), 19)
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, move)
        correct = logits.argmax(-1) == move
        return hidden, jnp.stack([loss * on, jnp.square(v - score) * on, correct * on])
    inputs = tuple(a.swapaxes(0, 1) for a in samples) + (jnp.arange(t),)
    _, stats = jax.lax.scan(step, jnp.zeros((b, 2, net.width)), inputs)
    ce, mse, acc = stats.sum(axis=(0, 2)) / valid.sum()
    return ce + .005 * mse, jnp.stack([ce, mse, acc])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train", type=Path); p.add_argument("validation", type=Path); p.add_argument("output", type=Path)
    p.add_argument("--epochs", type=int, default=20); p.add_argument("--width", type=int, default=128)
    p.add_argument("--batch", type=int, default=64); p.add_argument("--seed", type=int, default=64)
    p.add_argument("--start", type=Path); p.add_argument("--rate", type=float, default=.0008)
    p.add_argument("--recovery", type=Path, help="Replayed student trajectories")
    p.add_argument("--recovery-labels", type=Path, help="Teacher moves on student trajectories")
    a = p.parse_args()
    if bool(a.recovery) != bool(a.recovery_labels):
        p.error("Supply both recovery trajectories and teacher labels")
    train, val = dataset(a.train), dataset(a.validation)
    recovery = dataset(a.recovery) if a.recovery else None
    if recovery is not None:
        recovery["targets"] = np.load(a.recovery_labels, allow_pickle=False)
        if recovery["targets"].shape != recovery["moves"].shape:
            raise ValueError("Teacher labels do not match the recorded trajectory dimensions")
    train_n, val_n = len(train["lengths"]), len(val["lengths"])
    net = Policy(a.width)
    params = load(a.start) if a.start else net.init(jax.random.PRNGKey(a.seed), jnp.zeros((1, 658)), jnp.zeros((1, a.width)))["params"]
    optimizer = optax.chain(optax.clip_by_global_norm(2.), optax.adam(a.rate))
    state = optimizer.init(params)
    @jax.jit
    def update(params, state, samples):
        (_, stats), grad = jax.value_and_grad(lambda par: objective(net, par, samples), has_aux=True)(params)
        change, state = optimizer.update(grad, state, params)
        return optax.apply_updates(params, change), state, stats
    evaluate = jax.jit(lambda params, samples: objective(net, params, samples)[1])
    a.output.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(a.seed)
    best = float("inf")
    for epoch in range(1, a.epochs + 1):
        order = rng.permutation(train_n)
        for start in range(0, train_n - a.batch + 1, a.batch):
            params, state, _ = update(params, state, batch(train, order[start:start+a.batch]))
            if recovery is not None:
                rows = rng.choice(len(recovery["moves"]), a.batch, replace=False)
                params, state, _ = update(params, state, batch(recovery, rows))
        groups = [np.asarray(evaluate(params, batch(val, np.arange(start, min(start + a.batch, val_n)))))
                  for start in range(0, val_n, a.batch)]
        stats = np.mean(groups, axis=0)
        print(json.dumps({"epoch":epoch, "validation_ce":float(stats[0]), "value_mse":float(stats[1]),
                          "accuracy":float(stats[2])}), flush=True)
        if stats[0] < best:
            save(a.output / "best.npz", params)
            best = stats[0]
        if epoch in (1, 3, 6, 12, 20, a.epochs):
            save(a.output / f"epoch-{epoch}.npz", params)


if __name__ == "__main__":
    main()
