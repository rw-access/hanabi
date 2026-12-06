"""Separate points lost to discarded cards, unfinished stacks, and fuse-outs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaxmarl.environments.hanabi.hanabi import HanabiEnv

from evaluate_multiplayer_league import load_candidate
from multiplayer import acting_agent, advance, legal_mask, masked_logits, seeded_decks
from network import apply_actor
from structured_multiplayer import empty_history, view_with_history


def endings(env, net):
    @jax.jit
    def run(params, decks):
        rows, state = jax.vmap(env.reset_from_deck_of_pairs)(decks)
        count = len(decks)
        initial_flags = jnp.zeros(count, bool)
        scores = jnp.zeros((count, 4), jnp.int32)
        ranks = jnp.zeros((count, 5), jnp.int32)
        history = empty_history(env, count, getattr(net, "use_history", False),
                                getattr(net, "include_own_event", False), getattr(net, "event_snapshots", False))
        memory = jnp.zeros((count, env.num_agents, net.width), jnp.float32)

        def move(carry):
            obs, current, events, memory, finished, totals, first_missing, turn = carry
            view, events = view_with_history(env, obs, current, events)
            memory, values, _ = apply_actor(net, params, view, memory, acting_agent(current))
            action = masked_logits(values, legal_mask(env, current)).argmax(axis=1)
            obs, current, _, done, _ = advance(env, current, action)
            closed = ~finished & done["__all__"]
            spent = current.discard_pile.sum(axis=1) >= jnp.array([3, 2, 2, 2, 1])
            ceilings = jnp.where(spent, jnp.arange(5), 5).min(axis=-1)
            board = current.fireworks.sum(axis=(-2, -1)).astype(jnp.int32)
            data = jnp.stack((current.score, board, ceilings.sum(axis=1), current.out_of_lives), axis=1)
            return (obs, current, events, memory, finished | closed, jnp.where(closed[:, None], data, totals),
                    jnp.where(closed[:, None], ceilings, first_missing), turn + 1)

        result = jax.lax.while_loop(
            lambda c: (~c[4]).any() & (c[-1] < 128), move,
            (rows, state, history, memory, initial_flags, scores, ranks, jnp.int32(0)),
        )
        return result[4:7]

    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", nargs="+", type=Path)
    parser.add_argument("--players", type=int, choices=(3, 4), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--deals", type=int, default=512)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    env = HanabiEnv(num_agents=args.players, shuffle_player_order=False)
    decks = seeded_decks(args.players, args.deals, args.seed, "test")
    report = {"players": args.players, "deals": args.deals, "seed": args.seed,
              "deck_sha256": sha256(decks.tobytes()).hexdigest(), "checkpoints": {}}
    for path in args.checkpoint:
        net, params, meta = load_candidate(env, path)
        done, totals, first_missing = jax.device_get(endings(env, net)(params, decks))
        official, board, ceiling, fused = totals.T
        if not done.all() or np.any(board > ceiling) or np.any(official != np.where(fused, 0, board)):
            raise RuntimeError("A game failed official scoring or reachable-stack checks")
        by_rank = [(int((first_missing == rank).sum()), int((first_missing == rank).sum()) * (5 - rank))
                   for rank in range(5)]
        report["checkpoints"][path.name] = {
            "sha256": meta["sha256"], "mean": float(official.mean()), "fuse_outs": int(fused.sum()),
            "points_blocked": int((25 - ceiling).sum()), "reachable_points_left": int((ceiling - board).sum()),
            "points_lost_on_fuse_out": int((board - official).sum()),
            "first_missing_rank_counts": {str(rank + 1): count for rank, (count, _) in enumerate(by_rank)},
            "points_blocked_by_rank": {str(rank + 1): points for rank, (_, points) in enumerate(by_rank)},
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
