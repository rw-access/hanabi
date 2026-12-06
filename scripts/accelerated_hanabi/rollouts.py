"""Record a frozen network's complete decisions on reproducible training decks."""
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


def record(env, net, params, decks):
    obs, state = jax.vmap(env.reset_from_deck_of_pairs)(decks)
    n = len(decks)
    def turn(carry, _):
        obs, state, hidden, finished = carry
        hidden, logits, _ = apply_actor(net, params, actor(obs, state), hidden, state.cur_player_idx.argmax(-1))
        bits = legal_bits(env, state)
        move = masked(logits, bits).argmax(-1)
        obs, state, _, done, _ = advance(env, state, move)
        row = (jnp.where(finished, 20, move), jnp.where(finished, 0, bits), jnp.where(finished, 0, state.score))
        return (obs, state, hidden, finished | done["__all__"]), row
    initial = obs, state, jnp.zeros((n, 2, net.width)), jnp.zeros(n, bool)
    (_, _, _, finished), rows = jax.lax.scan(turn, initial, None, length=100)
    return finished, tuple(row.T for row in rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path); p.add_argument("decks", type=Path); p.add_argument("output", type=Path)
    p.add_argument("--width", type=int, default=128); p.add_argument("--batch", type=int, default=256)
    a = p.parse_args()
    with np.load(a.decks, allow_pickle=False) as data:
        decks = data["decks"]
    params, net, env = load(a.checkpoint), Policy(a.width), HanabiEnv()
    run = jax.jit(lambda ds: record(env, net, params, ds))
    columns = [[], [], []]
    for start in range(0, len(decks), a.batch):
        group = decks[start:start + a.batch]
        finished, rows = jax.device_get(run(group))
        if not finished.all():
            raise ValueError("rollout turn limit reached")
        for col, row in zip(columns, rows, strict=True):
            col.append(row)
    moves, masks, scores = map(np.concatenate, columns)
    lengths = (moves != 20).sum(1).astype(np.int32)
    stop = lengths.max()
    with a.output.open("xb") as output:
        np.savez_compressed(output, decks=decks, lengths=lengths, moves=moves[:, :stop].astype(np.uint8),
                            scores=scores[:, :stop].astype(np.int8), masks=masks[:, :stop].astype(np.uint32))
    print(json.dumps({"deals":len(decks), "verified_complete":int(lengths.sum()),
                      "mean_score":float(scores[np.arange(len(decks)), lengths - 1].mean())}), flush=True)


if __name__ == "__main__":
    main()
