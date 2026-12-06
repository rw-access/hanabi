"""Collect matched terminal returns for alternative moves at independently sampled training positions."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaxmarl.environments.hanabi.hanabi import HanabiEnv

from network import Policy, apply_actor, load, masked
from optimize import legal_bits
from replay import actor, advance


def select_rows(mask, left, right):
    return jax.tree.map(lambda a, b: jnp.where(mask.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), left, right)


def sample_roots(env, net, params, key, n, turns):
    reset, stop, alt = jax.random.split(key, 3)
    obs, state = jax.vmap(env.reset)(jax.random.split(reset, n))
    targets = jax.random.randint(stop, (n,), 0, turns)
    def advance_to(carry, t):
        obs, state, hidden = carry
        features = actor(obs, state)
        updated, logits, _ = apply_actor(net, params, features, hidden, state.cur_player_idx.argmax(-1))
        move = masked(logits, legal_bits(env, state)).argmax(-1)
        new_obs, new_state, _, _, _ = advance(env, state, move)
        use = (t < targets) & ~state.terminal
        return select_rows(use, (new_obs, new_state, updated), carry), None
    (obs, state, hidden), _ = jax.lax.scan(advance_to, (obs, state, jnp.zeros((n, 2, net.width))), jnp.arange(turns))
    features = actor(obs, state)
    seat = state.cur_player_idx.argmax(-1)
    hidden, logits, _ = apply_actor(net, params, features, hidden, seat)
    bits = legal_bits(env, state)
    scores = masked(logits, bits)
    ranking = jnp.argsort(-scores, axis=1)
    base_type = jnp.minimum(ranking[:, :1] // 5, 2)
    kind = jnp.minimum(jnp.arange(20) // 5, 2)
    other_type = jnp.where(kind == base_type, -1e10, scores).argmax(-1, keepdims=True)
    shuffled = jax.random.uniform(alt, (n, 20))
    random_legal = masked(shuffled, bits).argmax(-1, keepdims=True)
    proposed = jnp.concatenate([ranking[:, :4], other_type, random_legal], axis=1)
    valid = (jnp.take_along_axis(scores, proposed, axis=1) > -1e8) & ~state.terminal[:, None]
    roots = (features, hidden[jnp.arange(n), seat], logits, bits, proposed, valid)
    return roots, state, hidden


def collect(env, net, params, key, n, turns):
    roots, state, hidden = sample_roots(env, net, params, key, n, turns)
    actions, valid = roots[-2:]
    k = actions.shape[1]
    repeated, hidden = jax.tree.map(lambda a: jnp.repeat(a, k, axis=0), (state, hidden))
    actions = jnp.where(valid, actions, actions[:, :1]).reshape(-1)
    obs, state, _, done, _ = advance(env, repeated, actions)
    def turn(carry):
        obs, state, hidden, finished, terminal_score, steps = carry
        hidden, logits, _ = apply_actor(net, params, actor(obs, state), hidden, state.cur_player_idx.argmax(-1))
        moves = masked(logits, legal_bits(env, state)).argmax(-1)
        obs, state, _, done, _ = advance(env, state, moves)
        finished_now = done["__all__"]
        score = jnp.where(~finished & finished_now, state.score, terminal_score)
        return obs, state, hidden, finished | finished_now, score, steps + (~finished)
    carry = (obs, state, hidden, done["__all__"] | ~valid.ravel(), state.score, jnp.ones(n*k, int))
    _, _, _, done, scores, steps = jax.lax.while_loop(lambda c: (~c[3]).any() & (c[5].max() < 105), turn, carry)
    return (*roots, scores.reshape(n, k), done.reshape(n, k), steps.reshape(n, k))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--positions", type=int, default=65536)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--turns", type=int, default=70)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--width", type=int, default=128)
    args = p.parse_args()
    if args.positions % args.batch:
        p.error("positions must divide evenly into batches")
    env, net, params = HanabiEnv(), Policy(args.width), load(args.checkpoint)
    run = jax.jit(lambda key: collect(env, net, params, key, args.batch, args.turns))
    cols = [[] for _ in range(7)]
    actions = 0
    for index in range(args.positions // args.batch):
        key = jax.random.fold_in(jax.random.PRNGKey(args.seed), index)
        *root, done, steps = jax.device_get(run(key))
        if not done.all():
            raise ValueError("Counterfactual exceeded turn bound")
        root[0] = root[0].astype(np.float16)
        root[1] = root[1].astype(np.float16)
        root[-1] = root[-1].astype(np.int8)
        valid = root[-2]
        actions += int(steps[valid].sum())
        for col, rows in zip(cols, root, strict=True):
            col.append(rows[valid[:, 0]])
    keys = ("obs", "hidden", "logits", "bits", "moves", "valid", "scores")
    data = dict(zip(keys, map(np.concatenate, cols), strict=True))
    with args.output.open("xb") as f:
        np.savez_compressed(f, **data)
    print(json.dumps({"positions":len(data["obs"]), "continuation_actions":actions,
                      "valid_proposals":int(data["valid"].sum()), "seed":args.seed}), flush=True)


if __name__ == "__main__":
    main()
