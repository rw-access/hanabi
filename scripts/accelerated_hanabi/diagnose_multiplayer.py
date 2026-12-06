"""Trace a legacy clone before and after applying the literal play guard."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax.errors import FlaxError
from jaxmarl.environments.hanabi.hanabi import HanabiEnv

from evaluate_multiplayer import HEURISTICS, MAX_TURNS, heuristic_logits, paired_lift, summarize
from multiplayer import COPIES, MultiplayerPolicy, acting_agent, actor, advance, legal_mask, masked_logits, seeded_decks
from network import apply_actor, load


def trace_games(env, net, params, priority_teacher):
    literal = jax.vmap(lambda row: heuristic_logits(row, env, priority=False))
    teacher = jax.vmap(lambda row: heuristic_logits(row, env, priority=True)) if priority_teacher else literal
    hand = env.hand_size

    def attainable(state):
        discarded = state.discard_pile.sum(axis=1)
        return jnp.where(discarded >= jnp.array(COPIES), jnp.arange(5), 5).min(axis=-1).sum(axis=-1)

    @jax.jit
    def run(decks, mode):
        observations, state = jax.vmap(env.reset_from_deck_of_pairs)(decks)
        count = len(decks)
        index = jnp.arange(count)

        def turn(carry):
            obs, state, memory, finished, score, fused, valid, tapes, step = carry
            seat = acting_agent(state)
            view = actor(env, obs, state)
            legal = legal_mask(env, state)
            memory, logits, _ = apply_actor(net, params, view, memory, seat)
            literal_ranks = literal(view)
            teach = teacher(view) if priority_teacher else literal_ranks
            target = masked_logits(teach, legal).argmax(axis=1)
            allowed = jnp.ones_like(legal).at[:, hand:2 * hand].set(literal_ranks[:, hand:2 * hand] >= 20)
            guard_can_act = (allowed & legal).any(axis=1)
            rules = legal & jnp.where((mode == 2) & guard_can_act[:, None], allowed, True)
            clone = masked_logits(logits, rules).argmax(axis=1)
            move = jnp.where(mode == 0, target, clone)
            uncertain = ~allowed[index, move]
            valid &= jnp.all(finished | (legal[index, move] & jnp.isfinite(logits).all(axis=1)))
            next_obs, next_state, _, done, _ = advance(env, state, move)
            misplay = next_state.life_tokens.sum(axis=1) < state.life_tokens.sum(axis=1)
            discard_loss = jnp.where(move < hand, attainable(state) - attainable(next_state), 0)
            closes = ~finished & done["__all__"]
            score = jnp.where(closes, next_state.score, score)
            fused = jnp.where(closes, next_state.out_of_lives, fused)
            tape = jnp.stack((move, target, seat, uncertain, misplay, discard_loss), axis=-1).astype(jnp.int32)
            tapes = tapes.at[:, step].set(jnp.where(finished[:, None], -1, tape))
            return next_obs, next_state, memory, finished | closes, score, fused, valid, tapes, step + 1

        initial = (
            observations, state, jnp.zeros((count, env.num_agents, net.width)),
            jnp.zeros(count, bool), jnp.zeros(count, int), jnp.zeros(count, bool), jnp.array(True),
            jnp.full((count, MAX_TURNS, 6), -1, dtype=jnp.int32), jnp.int32(0),
        )
        _, _, _, finished, score, fused, valid, tapes, _ = jax.lax.while_loop(
            lambda carry: (~carry[3]).any() & (carry[-1] < MAX_TURNS), turn, initial,
        )
        return score, fused, finished, valid, tapes

    return run


def action_info(move, seat, hand, players):
    if move < 2 * hand:
        return {"kind": "play" if move >= hand else "discard", "slot": int(move % hand) + 1}
    offset = int(move) - 2 * hand
    rank_clue, remainder = divmod(offset, (players - 1) * 5)
    distance, value = divmod(remainder, 5)
    return {"kind": "rank clue" if rank_clue else "color clue", "value_index": value,
            "recipient": (int(seat) + distance + 1) % players + 1}


def first_event(tape, matches, env):
    indexes = np.flatnonzero(matches)
    if not indexes.size:
        return None
    turn = int(indexes[0])
    move, target, seat, uncertain, misplay, discard_loss = tape[turn]
    return {
        "turn": turn + 1, "seat": int(seat) + 1,
        "chosen": action_info(move, seat, env.hand_size, env.num_agents),
        "teacher": action_info(target, seat, env.hand_size, env.num_agents),
        "uncertain_play": bool(uncertain), "misplay": bool(misplay),
        "points_lost_to_discard": int(discard_loss),
    }


def statistics(tapes, points, fuses, env):
    rows = []
    first_differences = Counter()
    clue_recipients_differ = 0
    for tape in tapes:
        live = tape[tape[:, 0] >= 0]
        moves, targets, _, uncertain, misplays, discard_loss = live.T
        difference = first_event(live, moves != targets, env)
        if difference:
            chosen, teacher = difference["chosen"], difference["teacher"]
            first_differences[f'{teacher["kind"]} -> {chosen["kind"]}'] += 1
            if "recipient" in chosen and "recipient" in teacher and chosen["recipient"] != teacher["recipient"]:
                clue_recipients_differ += 1
        rows.append({
            "turns": len(live), "teacher_agreements": int((moves == targets).sum()),
            "uncertain_plays": int(uncertain.sum()), "misplays": int(misplays.sum()),
            "discards_that_lowered_ceiling": int((discard_loss > 0).sum()),
            "points_lost_to_discard": int(discard_loss.sum()),
            "first_difference": difference, "first_uncertain_play": first_event(live, uncertain, env),
            "first_misplay": first_event(live, misplays, env),
            "first_ceiling_loss": first_event(live, discard_loss > 0, env),
        })
    stats = summarize(points, fuses)
    for name in (
        "turns", "teacher_agreements", "uncertain_plays", "misplays",
        "discards_that_lowered_ceiling", "points_lost_to_discard",
    ):
        stats[name] = sum(row[name] for row in rows)
    stats["deals_with_difference"] = sum(row["first_difference"] is not None for row in rows)
    stats["deals_with_uncertain_play"] = sum(row["first_uncertain_play"] is not None for row in rows)
    stats["first_difference_types"] = dict(first_differences)
    stats["first_difference_changed_clue_recipient"] = clue_recipients_differ
    return stats, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--players", choices=(3, 4), type=int, required=True)
    parser.add_argument("--clone", type=Path, required=True)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--teacher", choices=HEURISTICS, default="literal")
    parser.add_argument("--seed", type=int, default=8612061)
    parser.add_argument("--deals", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.width, args.seed + 1, args.deals) < 1:
        parser.error("Width and deals must be positive and seed nonnegative")
    if args.output.exists():
        parser.error("Choose a new output file")

    env = HanabiEnv(num_agents=args.players, shuffle_player_order=False)
    net = MultiplayerPolicy(args.width, env.num_moves - 1)
    params = load(args.clone)
    features = jnp.zeros((1, env.obs_size))
    memory = jnp.zeros((1, args.width))
    try:
        jax.eval_shape(lambda weights: net.apply({"params": weights}, features, memory), params)
    except (ValueError, FlaxError) as exc:
        parser.error(f"Checkpoint dimensions do not match {args.players} seats at width {args.width}: {exc}")
    decks = seeded_decks(args.players, args.deals, args.seed)
    run = trace_games(env, net, params, args.teacher == "priority")
    result = {
        "format": "hanabi-multiplayer-clone-diagnostic-v1", "players": args.players, "width": args.width,
        "seed": args.seed, "split": "validation", "deals": args.deals,
        "deck_sha256": sha256(decks.tobytes()).hexdigest(), "clone_sha256": sha256(args.clone.read_bytes()).hexdigest(),
        "teacher": args.teacher, "summary": {}, "per_deal": {},
    }
    points_by_mode = []
    for mode, name in enumerate(("teacher", "clone", "guarded_clone")):
        score, fused, finished, valid, tapes = jax.device_get(run(decks, jnp.int32(mode)))
        if not valid or not finished.all() or (score[fused] != 0).any():
            raise RuntimeError(f"Invalid evaluation trajectory for {name}")
        points_by_mode.append(score)
        summary, rows = statistics(tapes, score, fused, env)
        result["summary"][name] = summary
        result["per_deal"][name] = [
            dict(row, score=int(points), fuse_out=bool(failed)) for row, points, failed in zip(rows, score, fused)
        ]
    result["lift_guarded_over_clone"] = paired_lift(points_by_mode[2] - points_by_mode[1], args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["summary"]))


if __name__ == "__main__":
    main()
