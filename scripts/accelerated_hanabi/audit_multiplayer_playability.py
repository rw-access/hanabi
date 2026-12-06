"""Compare four-seat playability predictions with InfoBot and physical outcomes."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax.errors import FlaxError
from jaxmarl.environments.hanabi.hanabi import HanabiEnv

from clone_multiplayer_tape import read_tape, read_teacher_playability, replay_tape
from evaluate_multiplayer import MAX_TURNS, heuristic_logits, summarize
from evaluate_multiplayer_league import load_candidate
from multiplayer import acting_agent, advance, legal_mask, masked_logits, seeded_decks
from structured_multiplayer import empty_history, view_with_history


class Trace(NamedTuple):
    prediction: jax.Array
    playable: jax.Array
    present: jax.Array
    last_fuse: jax.Array
    chosen: jax.Array


def actor_prediction(net, params, view, memory, seat, legal):
    index = jnp.arange(len(seat))
    hidden, logits, _, play_logits = net.apply({"params": params}, view, memory[index, seat], method=net.predict)
    move = masked_logits(logits, legal).argmax(axis=-1)
    return memory.at[index, seat].set(hidden), jax.nn.sigmoid(play_logits), move


def physical_playability(env, state, seat):
    """Label a slot for the audit without passing its identity to the actor."""
    cards = state.player_hands[jnp.arange(len(seat)), seat].reshape(-1, env.hand_size, 5, 5).astype(bool)
    stack = state.fireworks.sum(axis=-1)
    next_ranks = stack[..., None] == jnp.arange(5)
    return (cards & next_ranks[:, None]).any(axis=(-2, -1)), cards.any(axis=(-2, -1))


def teacher_trace(env, net, params, decks, moves):
    views, legal, seats, _, points, legal_move, done = replay_tape(env, net, decks, moves)
    count = len(decks)
    literal_probability = jax.vmap(lambda obs: heuristic_logits(obs, env, priority=False, features=True)[2])

    def step(carry, inputs):
        state, memory = carry
        view, mask, seat, move = inputs
        memory, prediction, chosen = actor_prediction(net, params, view, memory, seat, mask)
        literal = literal_probability(view[:, :env.obs_size].astype(jnp.float32))
        playable, present = physical_playability(env, state, seat)
        trace = Trace(prediction, playable, present & (move >= 0)[:, None], state.life_tokens.sum(axis=-1) == 1, chosen)
        valid = mask[jnp.arange(count), move.clip(min=0)] & (move >= 0)
        _, state, _, _, _ = advance(env, state, jnp.where(valid, move, mask.argmax(axis=-1)))
        return (state, memory), (trace, literal)

    states = jax.vmap(env.reset_from_deck_of_pairs)(decks)[1]
    memory = jnp.zeros((count, env.num_agents, net.width))
    columns = (views, legal, seats, moves)
    _, traces = jax.lax.scan(step, (states, memory), tuple(column.swapaxes(0, 1) for column in columns))
    trace, literal = jax.tree.map(lambda column: column.swapaxes(0, 1), traces)
    return trace, literal, points, legal_move, done


def self_trace(env, net, params, decks):
    observations, state = jax.vmap(env.reset_from_deck_of_pairs)(decks)
    count = len(decks)
    slot_shape = (count, MAX_TURNS, env.hand_size)
    turn_shape = (count, MAX_TURNS)
    history = empty_history(env, count, net.use_history, net.include_own_event,
                            event_snapshots=getattr(net, "event_snapshots", False))
    memory = jnp.zeros((count, env.num_agents, net.width))
    finished = jnp.zeros(count, bool)
    trace = Trace(jnp.zeros(slot_shape), jnp.zeros(slot_shape, bool), jnp.zeros(slot_shape, bool),
                  jnp.zeros(turn_shape, bool), jnp.full(turn_shape, -1, dtype=jnp.int32))

    def turn(carry):
        obs, state, history, memory, finished, score, fused, valid, trace, step = carry
        seat = acting_agent(state)
        view, history = view_with_history(env, obs, state, history)
        legal = legal_mask(env, state)
        memory, prediction, move = actor_prediction(net, params, view, memory, seat, legal)
        playable, present = physical_playability(env, state, seat)
        record = Trace(prediction, playable, present & ~finished[:, None], state.life_tokens.sum(axis=-1) == 1,
                       jnp.where(finished, -1, move))
        trace = jax.tree.map(lambda col, entry: col.at[:, step].set(entry), trace, record)
        valid &= jnp.all(finished | legal[jnp.arange(count), move])
        obs, state, _, done, _ = advance(env, state, move)
        closes = ~finished & done["__all__"]
        return (obs, state, history, memory, finished | closes, jnp.where(closes, state.score, score),
                jnp.where(closes, state.out_of_lives, fused), valid, trace, step + 1)

    initial = (observations, state, history, memory, finished, jnp.zeros(count, int), finished,
               jnp.array(True), trace, 0)
    result = jax.lax.while_loop(lambda carry: (~carry[4]).any() & (carry[-1] < MAX_TURNS), turn, initial)
    return result[4:9]


def metrics(predictions, outcomes, labels=None):
    count = len(predictions)
    playable = int(outcomes.sum())
    result = {"slots": count, "actually_playable": playable, "actually_unplayable": count - playable}
    if not count:
        return result
    mean_prediction = float(predictions.mean())
    precision = float(outcomes.mean())
    result.update({
        "mean_prediction": mean_prediction, "fraction_actually_playable": precision,
        "overconfidence": mean_prediction - precision,
        "brier_against_actual": float(np.square(predictions - outcomes).mean()),
    })
    if labels is not None:
        result.update({
            "teacher_mean_probability": float(labels.mean()),
            "mean_absolute_error_against_teacher": float(np.abs(predictions - labels).mean()),
            "brier_against_teacher": float(np.square(predictions - labels).mean()),
        })
    return result


def breakdown(trace, threshold, teacher=None, recorded=None, literal=None):
    if not np.isfinite(trace.prediction[trace.present]).all():
        raise ValueError("Playability head emitted a nonfinite prediction")
    play_actions = np.arange(trace.present.shape[-1]) + trace.present.shape[-1]
    if teacher is not None:
        teacher = teacher.astype(np.float32) / 100.

    def slice_metrics(selected):
        return metrics(trace.prediction[selected], trace.playable[selected],
                       teacher[selected] if teacher is not None else None)

    def confidence_metrics(scope):
        all_slots = slice_metrics(scope)
        executable = slice_metrics(scope & (trace.prediction >= threshold))
        if all_slots["actually_playable"]:
            executable["recall_against_actual"] = executable["actually_playable"] / all_slots["actually_playable"]
        return {"all_slots": all_slots, "predicted_executable": executable}

    result = {}
    for name, scope in (("all", trace.present), ("last_fuse", trace.present & trace.last_fuse[..., None])):
        result[name] = confidence_metrics(scope)
        chosen = scope & (trace.chosen[..., None] == play_actions)
        result[name]["policy_chosen_plays"] = slice_metrics(chosen)
        if teacher is not None:
            certified = scope & (teacher == 1.)
            result[name]["teacher_certified"] = slice_metrics(certified)
            result[name]["teacher_chosen_plays"] = slice_metrics(scope & (recorded[..., None] == play_actions))
            if literal is not None:
                result[name]["teacher_certified_beyond_literal"] = confidence_metrics(certified & (literal < 1.))
    return result


def padded_batches(count, batch):
    width = min(count, batch)
    for start in range(0, count, width):
        yield np.minimum(start + np.arange(width), count - 1), min(width, count - start)


def collect_teacher(env, net, params, tape, labels, batch):
    decks, moves, lengths, final = tape
    run = jax.jit(lambda ds, ms: teacher_trace(env, net, params, ds, ms))
    parts = []
    for indices, size in padded_batches(len(decks), batch):
        trace, literal, points, legal, done = jax.device_get(run(decks[indices], moves[indices]))
        turn = np.arange(moves.shape[1])
        terminal = turn == lengths[indices, None] - 1
        live = turn < lengths[indices, None]
        checks = (
            ("illegal move", live & ~legal),
            ("wrong termination turn", live & (done != terminal)),
            ("wrong final score", terminal & (points != final[indices, None])),
        )
        for reason, failures in checks:
            errors = np.argwhere(failures)
            if len(errors):
                row, col = errors[0]
                raise ValueError(f"Teacher tape has {reason} at deal {indices[row] + 1}, turn {col + 1}")
        if not np.array_equal(trace.present, labels[indices] >= 0):
            raise ValueError(f"Teacher playability slot presence differs in batch starting at deal {indices[0] + 1}")
        if not np.isfinite(literal[trace.present]).all() or np.any((literal < 0.) | (literal > 1.)):
            raise ValueError("The literal heuristic emitted an invalid playability probability")
        parts.append(jax.tree.map(lambda column: column[:size], (trace, literal)))
    return jax.tree.map(lambda *columns: np.concatenate(columns, axis=0), *parts)


def collect_self(env, net, params, decks, batch):
    run = jax.jit(lambda ds: self_trace(env, net, params, ds))
    parts, points, fuses = [], [], []
    for indices, size in padded_batches(len(decks), batch):
        finished, score, fused, valid, trace = jax.device_get(run(decks[indices]))
        if not valid or not finished.all() or np.any(score[fused] != 0):
            raise ValueError("Self-play contains illegal actions, an unfinished game or an invalid fuse-out score")
        parts.append(jax.tree.map(lambda column: column[:size], trace))
        points.append(score[:size])
        fuses.append(fused[:size])
    trace = jax.tree.map(lambda *columns: np.concatenate(columns, axis=0), *parts)
    return trace, summarize(np.concatenate(points), np.concatenate(fuses))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tape", type=Path, help="Verified-format 4p action tape with teacher_playable labels")
    parser.add_argument("candidate", type=Path, help="Directory containing the model's settings.json and best.npz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, help="Root seed for generated self-play decks")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--deals", type=int, default=256)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=.95, help="Reporting threshold for predicted executable cards")
    args = parser.parse_args()
    if args.seed < 0 or min(args.deals, args.batch) < 1 or not 0. < args.threshold <= 1.:
        parser.error("Use a nonnegative seed, positive counts and a threshold in (0, 1]")
    if args.output.exists():
        parser.error("Choose a new output file")
    env = HanabiEnv(num_agents=4, shuffle_player_order=False)
    try:
        net, params, configured = load_candidate(env, args.candidate)
        if not getattr(net, "playability", False):
            raise ValueError("The candidate must have a trained playability head")
        tape = read_tape(args.tape, env.num_moves - 1)
        labels = read_teacher_playability(args.tape, tape, env.hand_size)
    except (KeyError, OSError, TypeError, ValueError, FlaxError) as exc:
        parser.error(str(exc))
    trace, literal = collect_teacher(env, net, params, tape, labels, args.batch)
    teacher_playability = breakdown(trace, args.threshold, teacher=labels, recorded=tape[1], literal=literal)
    literal_playability = breakdown(
        trace._replace(prediction=literal), args.threshold, teacher=labels, recorded=tape[1], literal=literal,
    )
    self_decks = seeded_decks(4, args.deals, args.seed, args.split)
    self_play, score = collect_self(env, net, params, self_decks, args.batch)
    self_playability = breakdown(self_play, args.threshold)
    last_fuse_plays = self_playability["last_fuse"]["policy_chosen_plays"]
    if last_fuse_plays["actually_unplayable"] != score["fuse_outs"]:
        raise ValueError("Last-fuse misplays do not match the simulator's fuse-out count")
    with args.tape.open("rb") as stream:
        tape_hash = file_digest(stream, "sha256").hexdigest()
    report = {
        "format": "hanabi-four-player-playability-audit-v1", "candidate": configured, "threshold": args.threshold,
        "teacher_tape": {
            "sha256": tape_hash, "deals": len(tape[0]), "actions": int(tape[2].sum()),
            "playability": teacher_playability, "literal_playability": literal_playability,
        },
        "self_play": {
            "seed": args.seed, "split": args.split, "deck_sha256": sha256(self_decks.tobytes()).hexdigest(),
            "score": score, "playability": self_playability,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"teacher_tape_deals": len(tape[0]), "self_play": score}), flush=True)


if __name__ == "__main__":
    main()
