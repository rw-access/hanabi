"""Recover actor observations from fixed teacher decks and audit both game engines."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaxmarl.environments.hanabi.hanabi import HanabiEnv


def actor(rows, state):
    return jnp.where(state.cur_player_idx[:, :1].astype(bool), rows["agent_0"], rows["agent_1"])


def advance(env, state, moves):
    # step_env selects the acting seat. The other seat always receives a no-op.
    first = state.cur_player_idx[:, 0].astype(bool)
    actions = {"agent_0": jnp.where(first, moves, 20), "agent_1": jnp.where(first, 20, moves)}
    return jax.vmap(env.step_env, in_axes=(None, 0, 0))(jax.random.PRNGKey(0), state, actions)


def collect(env, decks, moves):
    initial = jax.vmap(env.reset_from_deck_of_pairs)(decks)

    def step(carry, move):
        obs, state = carry
        mask = actor(jax.vmap(env.get_legal_moves)(state), state).astype(bool)
        obs2, state2, _, done, _ = advance(env, state, jnp.minimum(move.astype(int), 19))
        mask_bits = jnp.sum(mask[:, :20] * (1 << jnp.arange(20)), axis=-1)
        return (obs2, state2), (actor(obs, state).astype(jnp.float16), mask_bits, state2.score, done["__all__"])

    _, result = jax.lax.scan(step, initial, moves.T)
    return jax.tree.map(lambda x: x.swapaxes(0, 1), result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demonstrations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()
    data = dict(np.load(args.demonstrations, allow_pickle=False))
    n, steps = data["moves"].shape
    env = HanabiEnv()
    run = jax.jit(lambda decks, moves: collect(env, decks, moves))
    args.output.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(args.output / "observations.npy", "w+", np.float16, (n, steps, int(env.obs_size)))
    for start in range(0, n, args.batch):
        idx = np.minimum(start + np.arange(args.batch), n - 1)
        obs, legal, scores, done = jax.device_get(run(data["decks"][idx], data["moves"][idx]))
        length = data["lengths"][idx, None]
        turn = np.arange(steps)
        for name, valid in [("legal", legal == data["masks"][idx]), ("scores", scores == data["scores"][idx]),
                            ("termination", done == (turn == length - 1))]:
            errors = np.argwhere((turn < length) & ~valid)
            if errors.size:
                row, col = errors[0]
                raise ValueError(f"{name} differs at deal {idx[row]}, turn {col}")
        actual = min(n - start, args.batch)
        out[start:start + actual] = obs[:actual]
    out.flush()
    np.savez_compressed(args.output / "labels.npz", **{k: data[k] for k in ("moves", "masks", "scores", "lengths")})
    print(json.dumps({"deals": n, "verified_actions": int(data["lengths"].sum()), "features": int(env.obs_size)}), flush=True)


if __name__ == "__main__":
    main()
