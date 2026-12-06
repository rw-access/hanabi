"""Train a structured multiplayer actor from verified complete demonstration games."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxmarl.environments.hanabi.hanabi import HanabiEnv

from evaluate_multiplayer import MAX_TURNS
from multiplayer import acting_agent, advance, checked_decks, legal_mask, masked_logits, seeded_decks
from network import apply_actor, save
from optimize import evaluate
from structured_multiplayer import StructuredPolicy, empty_history, view_with_history


def read_tape(path, actions):
    with np.load(path, allow_pickle=False) as archive:
        decks = checked_decks(archive["decks"])
        moves, lengths, scores = (archive[key] for key in ("moves", "lengths", "final_scores"))
    if moves.ndim != 2 or moves.shape[0] != len(decks) or not 1 <= moves.shape[1] <= MAX_TURNS:
        raise ValueError("moves must contain one row per deck with 1 to 128 recorded turns")
    if lengths.shape != (len(decks),) or scores.shape != (len(decks),):
        raise ValueError("lengths and final_scores must contain one entry per deck")
    if not all(np.issubdtype(array.dtype, np.integer) for array in (moves, lengths, scores)):
        raise ValueError("moves, lengths and final_scores must contain integers")
    if np.any((lengths < 1) | (lengths > moves.shape[1])) or np.any((scores < 0) | (scores > 25)):
        raise ValueError("Each length must fit its move row and each final score must be between 0 and 25")
    live = np.arange(moves.shape[1]) < lengths[:, None]
    if np.any((moves[live] < 0) | (moves[live] >= actions)) or np.any(moves[~live] != -1):
        raise ValueError("Moves must be zero-based legal action IDs followed by -1 padding")
    return decks, moves[:, :int(lengths.max())], lengths, scores


def read_teacher_playability(path, tape, hand_size):
    decks, moves, lengths, _ = tape
    with np.load(path, allow_pickle=False) as archive:
        if "teacher_playable" not in archive:
            raise ValueError("The tape must include teacher_playable labels")
        labels = archive["teacher_playable"]
    if (labels.ndim != 3 or labels.shape[0] != len(decks) or labels.shape[1] < moves.shape[1]
            or labels.shape[2] != hand_size or not np.issubdtype(labels.dtype, np.integer)):
        raise ValueError("teacher_playable must contain integer percentages per turn and own slot")
    live = np.arange(labels.shape[1]) < lengths[:, None]
    if np.any((labels < -1) | (labels > 100)) or np.any(labels[~live] != -1):
        raise ValueError("Teacher percentages must be in [0, 100], with -1 for unobserved slots")
    if np.any(np.all(labels[live] == -1, axis=-1)):
        raise ValueError("Every live turn must contain at least one teacher percentage")
    return labels[:, :moves.shape[1]].astype(np.int8)


def read_search_comparisons(path, tape, action_count, legal):
    _, moves, lengths, _ = tape
    with np.load(path, allow_pickle=False) as archive:
        options, lifts = archive["search_options"], archive["search_lifts"]
    if (options.ndim != 3 or options.shape != lifts.shape or options.shape[0] != len(moves)
            or options.shape[1] < moves.shape[1] or not 2 <= options.shape[2] <= 12
            or not np.issubdtype(options.dtype, np.integer) or not np.issubdtype(lifts.dtype, np.floating)):
        raise ValueError("Search comparisons must match the action tape and list up to twelve options per turn")
    live = np.arange(options.shape[1]) < lengths[:, None]
    present = options >= 0
    counts = present.sum(axis=-1)
    if (np.any((options < -1) | (options >= action_count)) or not np.isfinite(lifts).all()
            or np.any(present & ~live[..., None]) or np.any(counts == 1) or not present.any()):
        raise ValueError("Search comparisons require two or more valid options on at least one live turn")
    options = options[:, :moves.shape[1]]
    lifts = lifts[:, :moves.shape[1]]
    permitted = np.take_along_axis(legal, options.clip(min=0), axis=-1)
    ordered = np.sort(options, axis=-1)
    duplicate = (np.diff(ordered, axis=-1) == 0) & (ordered[..., 1:] >= 0)
    if np.any((options >= 0) & ~permitted) or duplicate.any():
        raise ValueError("Search comparisons must contain distinct legal actions")
    return options.astype(np.int8), lifts.astype(np.float32)


def replay_tape(env, net, decks, moves):
    observations, state = jax.vmap(env.reset_from_deck_of_pairs)(decks)
    history = empty_history(env, len(decks), net.use_history, net.include_own_event, net.event_snapshots)
    index = jnp.arange(len(decks))

    def step(carry, recorded):
        observations, state, history = carry
        view, history = view_with_history(env, observations, state, history)
        seat = acting_agent(state)
        legal = legal_mask(env, state)
        move = recorded.clip(min=0)
        legal_move = legal[index, move]
        action = jnp.where(legal_move & (recorded >= 0), move, legal.argmax(axis=1))
        new_observations, new_state, _, done, _ = advance(env, state, action)
        transition = (
            view.astype(jnp.float16), legal, seat, state.score, new_state.score, legal_move, done["__all__"],
        )
        return (new_observations, new_state, history), transition

    _, columns = jax.lax.scan(step, (observations, state, history), moves.T)
    return tuple(column.swapaxes(0, 1) for column in columns)


def verify_and_encode(env, net, tape, batch, scratch, playability=None):
    decks, moves, lengths, final = tape
    count, steps = moves.shape
    views = np.lib.format.open_memmap(
        scratch / "views.npy", mode="w+", dtype=np.float16, shape=(count, steps, net.input_size),
    )
    masks = np.empty((count, steps, env.num_moves - 1), dtype=bool)
    seats = np.empty((count, steps), dtype=np.uint8)
    values = np.empty((count, steps), dtype=np.int8)
    replay = jax.jit(lambda ds, ms: replay_tape(env, net, ds, ms))
    turn = np.arange(steps)
    for start in range(0, count, batch):
        indices = np.minimum(start + np.arange(batch), count - 1)
        view, legal, seat, previous, points, legal_move, done = jax.device_get(replay(decks[indices], moves[indices]))
        terminal = turn == lengths[indices, None] - 1
        live = turn < lengths[indices, None]
        checks = (
            ("illegal action", live & ~legal_move),
            ("unexpected termination", live & (done != terminal)),
            ("final score mismatch", terminal & (points != final[indices, None])),
        )
        if playability is not None:
            occupied = legal[:, :, env.hand_size:2 * env.hand_size]
            labeled = playability[indices] >= 0
            checks += (("playability label on wrong slot", live & (occupied != labeled).any(axis=-1)),)
        for explanation, failure in checks:
            errors = np.argwhere(failure)
            if len(errors):
                row, step = errors[0]
                raise ValueError(f"{explanation} at deal {indices[row] + 1}, turn {step + 1}")
        size = min(batch, count - start)
        end = start + size
        views[start:end] = view[:size]
        masks[start:end] = legal[:size]
        seats[start:end] = seat[:size]
        values[start:end] = final[indices[:size], None] - previous[:size]
    views.flush()
    return views, masks, seats, values


def make_update(net, env, optimizer, belief_weight=0., search_weight=0.):
    def loss(params, views, masks, seats, moves, targets, live, teacher, move_weights, search_options, search_lifts):
        def turn(memory, row):
            view, legal, seat, move, target, on, belief, weight, options, lifts = row
            if belief_weight:
                index = jnp.arange(len(seat))
                updated, logits, value, play_logits = net.apply(
                    {"params": params}, view, memory[index, seat], method=net.predict,
                )
                memory = memory.at[index, seat].set(updated)
            else:
                memory, logits, value = apply_actor(net, params, view, memory, seat)
            logits = masked_logits(logits, legal)
            ce = optax.softmax_cross_entropy_with_integer_labels(logits, move)
            stats = (ce, jnp.square(value - target), logits.argmax(axis=-1) == move, ce * weight)
            if belief_weight:
                observed = belief >= 0
                count = jnp.maximum(1, observed.sum(axis=-1))
                label = belief.clip(min=0).astype(jnp.float32) / 100.
                bce = (optax.sigmoid_binary_cross_entropy(play_logits, label) * observed).sum(axis=-1) / count
                brier = (jnp.square(jax.nn.sigmoid(play_logits) - label) * observed).sum(axis=-1) / count
                stats += (bce, brier)
            if search_weight:
                has_option = options >= 0
                choice_logits = jnp.take_along_axis(logits, options.clip(min=0), axis=-1)
                target = jax.nn.softmax(jnp.where(has_option, lifts / .75, -1e9), axis=-1)
                predicted = jax.nn.log_softmax(jnp.where(has_option, choice_logits, -1e9), axis=-1)
                comparisons = has_option.any(axis=-1)
                stats += (-(target * predicted).sum(axis=-1) * comparisons, comparisons)
            stats = jnp.stack(stats)
            return memory, jnp.where(on, stats, 0.)

        columns = (views, masks, seats, moves, targets, live, teacher, move_weights, search_options, search_lifts)
        initial = jnp.zeros((len(views), env.num_agents, net.width))
        _, stats = jax.lax.scan(turn, initial, tuple(col.swapaxes(0, 1) for col in columns))
        means = stats.sum(axis=(0, 2)) / live.sum()
        objective = means[3] / jnp.maximum(1., (move_weights * live).sum() / live.sum()) + .005 * means[1]
        if belief_weight:
            objective += belief_weight * means[4]
        if search_weight:
            objective += search_weight * means[-2] / jnp.maximum(1 / live.sum(), means[-1])
        return objective, means

    @jax.jit
    def update(weights, state, arrays):
        (_, stats), gradient = jax.value_and_grad(loss, has_aux=True)(weights, *arrays)
        delta, state = optimizer.update(gradient, state, weights)
        return optax.apply_updates(weights, delta), state, stats

    return update


def fit(args, env, net, tape, encoded, validation, tape_hash, playability=None, move_weights=None, comparisons=None):
    decks, moves, lengths, scores = tape
    views, masks, seats, values = encoded
    optimizer = optax.chain(optax.clip_by_global_norm(.5), optax.adam(args.rate))
    params = net.init(
        jax.random.PRNGKey(args.seed), jnp.zeros((1, net.input_size)), jnp.zeros((1, net.width)),
    )["params"]
    state = optimizer.init(params)
    update = make_update(net, env, optimizer, args.playability_weight, args.search_value_weight)
    eval_net = net.clone(fuse_guard=args.fuse_guard, play_threshold=args.play_threshold)
    validate = jax.jit(lambda weights: evaluate(env, eval_net, weights, validation))
    rng = np.random.default_rng(args.seed)
    turns = np.arange(moves.shape[1])
    batch = min(args.batch, len(decks))
    best = (-1., 0)
    meta = {key: val for key, val in vars(args).items() if not isinstance(val, Path)}
    meta.update({
        "fuse_guard": eval_net.fuse_guard, "priority_prior": net.prior_scale, "public_prior": 0.,
        "tempo_weights": net.tempo_weights,
        "focus_weights": net.focus_weights,
        "focus_rank_plays": net.focus_rank_plays,
        "playability": net.playability, "include_own_event": net.include_own_event,
        "teacher_tape_sha256": tape_hash, "teacher_games": len(decks),
        "teacher_actions": int(lengths.sum()), "teacher_mean_score": float(scores.mean()),
        "observation_size": int(net.input_size), "policy_actions": int(env.num_moves - 1),
        "validation_sha256": sha256(validation.tobytes()).hexdigest(),
    })
    settings = json.dumps(meta, indent=2, allow_nan=False) + "\n"
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "settings.json").open("x") as stream:
        stream.write(settings)
    print(json.dumps({key: meta[key] for key in ("teacher_games", "teacher_actions", "teacher_mean_score")}), flush=True)

    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
        groups = rng.permutation(len(decks))
        total = np.zeros(4 + 2 * int(bool(args.playability_weight)) + 2 * int(comparisons is not None), dtype=np.float64)
        for start in range(0, len(decks), batch):
            indices = groups[start:start + batch]
            size = len(indices)
            indices = np.pad(indices, (0, batch - size), mode="edge")
            on = (turns < lengths[indices, None]) & (np.arange(batch) < size)[:, None]
            beliefs = playability[indices] if playability is not None else np.empty((*on.shape, 0), dtype=np.int8)
            weights = move_weights[indices] if move_weights is not None else np.ones(on.shape, dtype=np.float32)
            if comparisons is None:
                options = np.empty((*on.shape, 0), dtype=np.int8)
                lifts = np.empty((*on.shape, 0), dtype=np.float32)
            else:
                options, lifts = (column[indices] for column in comparisons)
            samples = (views[indices], masks[indices], seats[indices], moves[indices].clip(min=0),
                       values[indices], on, beliefs, weights, options, lifts)
            params, state, stats = update(params, state, samples)
            total += np.asarray(stats) * on.sum()
        points, fused, _, done = jax.device_get(validate(params))
        if not done.all() or np.any(points[fused.astype(bool)] != 0) or not np.isfinite(total).all():
            raise RuntimeError("Training or official-score validation failed")
        score, fuse_outs = float(points.mean()), int(fused.sum())
        ce, mse, accuracy, _, *belief_metrics = (total / lengths.sum()).tolist()
        record = {
            "epoch": epoch, "mean_score": score, "fuses": fuse_outs, "perfect": int((points == 25).sum()),
            "loss": ce, "value_mse": mse, "teacher_agreement": accuracy,
            "seconds": round(time.monotonic() - started, 2),
        }
        if args.playability_weight:
            record.update(playability_loss=belief_metrics[0], playability_brier=belief_metrics[1])
        if comparisons is not None:
            record["search_value_loss"] = float(total[-2] / max(1, total[-1]))
        print(json.dumps(record), flush=True)
        if (score, -fuse_outs) > best:
            best = (score, -fuse_outs)
            save(args.output / "best.npz", params)
        save(args.output / "latest.npz", params)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tape", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--players", choices=(3, 4), type=int, required=True)
    parser.add_argument("--architecture", choices=("moves", "history"), default="history")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--validation-seed", type=int, default=8612061)
    parser.add_argument("--validation-deals", type=int, default=256)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--rate", type=float, default=.0006)
    parser.add_argument("--playability-weight", type=float, default=0.,
                        help="Train a slot scorer from teacher_playable probabilities")
    parser.add_argument("--play-threshold", type=float, default=0.,
                        help="In validation and inference, require this probability for an uncertain play")
    parser.add_argument("--include-own-event", action="store_true",
                        help="Include the actor's previous move in the public history")
    parser.add_argument("--event-snapshots", action="store_true",
                        help="Include the acting seat's visible hands and board after each historical event")
    parser.add_argument("--priority-prior", type=float, default=0., help="Start from the direct clue heuristic")
    teachers = parser.add_mutually_exclusive_group()
    teachers.add_argument("--tempo-teacher", type=Path, help="Set the direct heuristic's tuned weights")
    teachers.add_argument("--focus-teacher", type=Path, help="Set the focus convention's tuned weights")
    parser.add_argument("--fuse-guard", action="store_true", help="Require literal certainty on the last fuse")
    parser.add_argument("--intervention-weight", type=float, default=1.,
                        help="Extra action-loss weight for a move changed by the search teacher")
    parser.add_argument("--search-value-weight", type=float, default=0.,
                        help="Match the search teacher's relative scores for explored alternatives")
    args = parser.parse_args()
    if min(args.width, args.batch, args.epochs, args.validation_deals, args.seed + 1, args.validation_seed + 1) < 1:
        parser.error("Widths and counts must be positive and seeds nonnegative")
    if not np.isfinite(args.rate) or args.rate <= 0.:
        parser.error("Learning rate must be finite and positive")
    if not np.isfinite(args.playability_weight) or args.playability_weight < 0.:
        parser.error("Playability loss weight must be finite and nonnegative")
    if not np.isfinite(args.search_value_weight) or args.search_value_weight < 0.:
        parser.error("Search value loss weight must be finite and nonnegative")
    if not 0. <= args.play_threshold <= 1. or (args.play_threshold and not args.playability_weight):
        parser.error("A play threshold between 0 and 1 requires playability training")
    if not 0. <= args.priority_prior <= 1. or ((args.tempo_teacher or args.focus_teacher) and not args.priority_prior):
        parser.error("Choose a priority prior scale between 0 and 1 and a positive scale for tuned teachers")
    if not np.isfinite(args.intervention_weight) or args.intervention_weight < 1.:
        parser.error("Search intervention weight must be finite and at least one")
    if (args.include_own_event or args.event_snapshots) and args.architecture != "history":
        parser.error("Extra public events require the history architecture")
    if (args.output / "settings.json").exists():
        parser.error("Choose a new training output directory")

    tempo_weights = ()
    focus_weights = ()
    focus_rank_plays = 0
    if args.tempo_teacher:
        from tempo_teacher import WEIGHT_NAMES

        teacher = json.loads(args.tempo_teacher.read_text())
        tempo_weights = tuple(teacher["weights"])
        if (len(tempo_weights) != len(WEIGHT_NAMES) or teacher["players"] != args.players
                or teacher.get("policy", "tempo") != "tempo" or not np.isfinite(tempo_weights).all()):
            parser.error("The tempo teacher must match the table size and provide valid weights")
    if args.focus_teacher:
        from focus_teacher import FOCUS_WEIGHT_NAMES

        teacher = json.loads(args.focus_teacher.read_text())
        focus_weights = tuple(teacher["weights"])
        focus_rank_plays = teacher.get("focus_rank_plays", 0)
        if (args.architecture != "history" or teacher.get("policy") != "focus" or teacher["players"] != args.players
                or len(focus_weights) != len(FOCUS_WEIGHT_NAMES) or not np.isfinite(focus_weights).all()
                or type(focus_rank_plays) is not int or not 0 <= focus_rank_plays <= 2):
            parser.error("The focus teacher must match the table size, provide valid weights, and use history")
    env = HanabiEnv(num_agents=args.players, shuffle_player_order=False)
    net = StructuredPolicy(env, args.width, prior_scale=args.priority_prior, fuse_guard=False,
                           use_history=args.architecture == "history",
                           playability=bool(args.playability_weight), include_own_event=args.include_own_event,
                           tempo_weights=tempo_weights, event_snapshots=args.event_snapshots,
                           focus_weights=focus_weights, focus_rank_plays=focus_rank_plays)
    tape = read_tape(args.tape, env.num_moves - 1)
    playability = read_teacher_playability(args.tape, tape, env.hand_size) if args.playability_weight else None
    weights = None
    if args.intervention_weight > 1.:
        with np.load(args.tape, allow_pickle=False) as archive:
            changes = archive["search_interventions"]
        if (changes.ndim != 2 or changes.shape[0] != len(tape[0]) or changes.shape[1] < tape[1].shape[1]
                or changes.dtype != np.bool_):
            parser.error("Search interventions must be boolean and match the action tape")
        live = np.arange(changes.shape[1]) < tape[2][:, None]
        if np.any(changes & ~live) or not changes.any():
            parser.error("Search interventions must mark at least one live turn and no padded turns")
        weights = np.where(changes[:, :tape[1].shape[1]], args.intervention_weight, 1.).astype(np.float32)
    validation = seeded_decks(args.players, args.validation_deals, args.validation_seed)
    if {deck.tobytes() for deck in validation}.intersection(deck.tobytes() for deck in tape[0]):
        parser.error("The validation deals overlap the teacher tape")
    with args.tape.open("rb") as stream:
        tape_hash = file_digest(stream, "sha256").hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".hanabi-tape-", dir=args.output.parent) as scratch:
        encoded = verify_and_encode(env, net, tape, min(args.batch, len(tape[0])), Path(scratch), playability)
        comparisons = None
        if args.search_value_weight:
            comparisons = read_search_comparisons(args.tape, tape, env.num_moves - 1, encoded[1])
        fit(args, env, net, tape, encoded, validation, tape_hash, playability, weights, comparisons)


if __name__ == "__main__":
    main()
