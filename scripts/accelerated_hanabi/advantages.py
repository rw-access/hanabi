"""Fit public per-action advantages to paired terminal returns and evaluate greedy improvements."""
import argparse
import json
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxmarl.environments.hanabi.hanabi import HanabiEnv

from hanabi.accelerated import card_features
from network import Policy, apply_actor, load, masked, save
from optimize import legal_bits
from replay import actor, advance


class Advantage(nn.Module):
    width: int = 160

    @nn.compact
    def __call__(self, obs, hidden, logits):
        obs, hidden = obs.astype(jnp.float32), hidden.astype(jnp.float32)
        own, clues = card_features(obs, jnp)
        proposals = jnp.concatenate([own, own, clues], axis=1)
        centered = jax.nn.log_softmax(logits).clip(-15, 0) / 5.
        descriptor = jnp.concatenate([jnp.repeat(jnp.eye(4), 5, axis=0), jnp.tile(jnp.eye(5), (4, 1))], axis=-1)
        descriptor = jnp.broadcast_to(descriptor, (len(obs), 20, 9))
        rows = jnp.concatenate([proposals, descriptor, centered[:, :, None]], axis=-1)
        x = jnp.concatenate([obs, hidden, centered, own.reshape(len(obs), -1), clues.reshape(len(obs), -1)], axis=-1)
        x = nn.gelu(nn.Dense(self.width)(x))
        x = nn.gelu(nn.Dense(96)(x))
        move = nn.gelu(nn.Dense(64)(rows) + nn.Dense(64)(x)[:, None])
        return nn.Dense(1)(move).squeeze(-1) + nn.Dense(20)(x)


def loss(net, params, sample):
    values = net.apply({"params": params}, sample["obs"], sample["hidden"], sample["logits"])
    q = jnp.take_along_axis(values, sample["moves"], 1)
    delta = q - q[:, :1]
    labels = sample["scores"].astype(jnp.float32)
    labels = labels - labels[:, :1]
    actions = sample["moves"]
    duplicate = (actions[:, :, None] == actions[:, None, :]) & jnp.tril(jnp.ones((actions.shape[1], actions.shape[1]), bool), -1)
    use = sample["valid"] & ~duplicate.any(-1) & (actions != actions[:, :1])
    mse = ((delta - labels) ** 2 * use).sum() / jnp.maximum(use.sum(), 1.)
    return mse


def train(args):
    rng = np.random.default_rng(args.seed)
    data_blocks = []
    for path in args.training:
        with np.load(path, allow_pickle=False) as f:
            data_blocks.append(dict(f))
    data = {k:np.concatenate([block[k] for block in data_blocks]) for k in data_blocks[0]}
    with np.load(args.validation, allow_pickle=False) as f:
        validation = dict(f)
    net = Advantage()
    params = net.init(jax.random.PRNGKey(args.seed), data["obs"][:1], data["hidden"][:1], data["logits"][:1])["params"]
    optimizer = optax.chain(optax.clip_by_global_norm(5.), optax.adamw(args.rate, weight_decay=.001))
    state = optimizer.init(params)
    @jax.jit
    def update(params, state, samples):
        grads = jax.grad(lambda par: loss(net, par, samples))(params)
        changes, state = optimizer.update(grads, state, params)
        return optax.apply_updates(params, changes), state
    evaluate = jax.jit(lambda par, samples: loss(net, par, samples))
    args.output.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        indices = rng.permutation(len(data["moves"]))
        for i in range(0, len(indices) - args.batch + 1, args.batch):
            rows = indices[i:i + args.batch]
            params, state = update(params, state, {k:v[rows] for k,v in data.items()})
        score = np.mean([float(evaluate(params, {k:v[i:i+args.batch] for k,v in validation.items()}))
                         for i in range(0, len(validation["moves"]), args.batch)])
        print(json.dumps({"epoch":epoch, "holdout_advantage_mse":score}), flush=True)
        if score < best:
            best = score
            save(args.output / "best.npz", params)


def choose_action(adv, learned, obs, memory, logits, bits, margin, penalty):
    raw = masked(logits, bits)
    order = jnp.argsort(-raw, axis=-1)
    q = adv.apply({"params":learned}, obs, memory, logits)
    base = order[:, :1]
    # Restrict proposals to the four high-prior legal moves used in training.
    # A positive margin is the minimum predicted game-score gain to switch.
    leading = order[:, :4]
    q = jnp.where(raw > -1e8, q, -1e9)
    prior_cost = penalty * (jnp.take_along_axis(raw, base, 1) - raw)
    advantage = q - jnp.take_along_axis(q, base, 1) - prior_cost
    gains = jnp.take_along_axis(advantage, leading, 1)
    best = jnp.take_along_axis(leading, gains.argmax(1)[:, None], 1)
    return jnp.where(gains.max(1, keepdims=True) > margin, best, base)[:, 0]


def assess(args):
    net, adv, env = Policy(), Advantage(), HanabiEnv()
    fixed, learned = load(args.base), load(args.head)
    with np.load(args.decks, allow_pickle=False) as f:
        decks = f["decks"]
    @jax.jit
    def play(ds, margin, penalty):
        obs, state = jax.vmap(env.reset_from_deck_of_pairs)(ds)
        n = len(ds)
        def turn(carry):
            obs, state, hidden, finished, final, counts, length = carry
            seat = state.cur_player_idx.argmax(1)
            features = actor(obs, state)
            hidden, logits, _ = apply_actor(net, fixed, features, hidden, seat)
            bits = legal_bits(env, state)
            move = choose_action(adv, learned, features, hidden[jnp.arange(n), seat], logits, bits, margin, penalty)
            count = (~finished) & (move != masked(logits, bits).argmax(1))
            obs, state, _, done, _ = advance(env, state, move)
            ended = done["__all__"]
            return obs, state, hidden, finished | ended, jnp.where(~finished & ended, state.score, final), counts + count, length + (~finished)
        carry = (obs, state, jnp.zeros((n, 2, net.width)), jnp.zeros(n, bool), jnp.zeros(n, int), jnp.zeros(n, int), jnp.zeros(n, int))
        _, _, _, done, scores, counts, lengths = jax.lax.while_loop(lambda c: (~c[3]).any() & (c[6].max() < 110), turn, carry)
        return done, scores, counts, lengths
    records = []
    for penalty in args.penalties:
        for margin in args.margins:
            done, scores, counts, lengths = jax.device_get(play(decks, margin, penalty))
            if not done.all():
                raise ValueError("Game turn bound exceeded")
            record = {"margin":margin, "prior_cost":penalty, "deals":len(scores), "mean_score":float(scores.mean()),
                      "perfect":int((scores == 25).sum()), "zeroes":int((scores == 0).sum()), "overrides":int(counts.sum())}
            print(json.dumps(record), flush=True)
            records.append({**record, "scores":scores.tolist(), "lengths":lengths.tolist()})
    with args.report.open("x") as file:
        json.dump(records, file)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    fit = modes.add_parser("fit")
    fit.add_argument("--training", type=Path, nargs="+", required=True)
    fit.add_argument("--validation", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--epochs", type=int, default=30)
    fit.add_argument("--batch", type=int, default=256)
    fit.add_argument("--seed", type=int, default=735)
    fit.add_argument("--rate", type=float, default=.0007)
    test = modes.add_parser("screen")
    for name in ("base", "head", "decks", "report"):
        test.add_argument("--" + name, type=Path, required=True)
    test.add_argument("--margins", type=float, nargs="+", default=[1000., 0., .125, .25, .5, 1.])
    test.add_argument("--penalties", type=float, nargs="+", default=[0., .1])
    args = p.parse_args()
    if args.mode == "fit":
        train(args)
    else:
        assess(args)


if __name__ == "__main__":
    main()
