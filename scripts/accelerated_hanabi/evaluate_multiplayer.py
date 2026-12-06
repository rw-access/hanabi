"""Evaluate a frozen three- or four-seat policy on matched physical deals."""

import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax.errors import FlaxError
from jaxmarl.environments.hanabi.hanabi import HanabiEnv

from multiplayer import (
    MultiplayerPolicy, actor, acting_agent, advance, legal_mask, masked_logits, seeded_decks,
)
from network import load


HEURISTICS = ("literal", "priority")
MAX_TURNS = 128


def heuristic_logits(obs, env, priority, *, features=False):
    """Evaluate actions from the acting seat's canonical observation and rule dimensions."""
    players, hand = env.num_agents, env.hand_size
    seen = obs[:(players - 1) * hand * 25].reshape(players - 1, hand, 5, 5)
    stacks = env.hands_n_feats + env.deck_size - players * hand
    height = (obs[stacks:stacks + 25].reshape(5, 5) * jnp.arange(1, 6)).sum(axis=1)
    ranks = jnp.arange(5)
    playable = ranks == height[:, None]
    built = ranks < height[:, None]
    clues = obs[stacks + 25:stacks + 33].sum()
    lives = obs[stacks + 33:stacks + 36].sum()
    start = env.hands_n_feats + env.board_n_feats
    pile = obs[start:start + env.discards_n_feats].reshape(5, 10)
    discarded = jnp.stack([pile[:, a:b].sum(axis=1)
                           for a, b in ((0, 3), (3, 5), (5, 7), (7, 9), (9, 10))], axis=1)
    remaining = jnp.maximum(jnp.array([3, 2, 2, 2, 1]) - discarded - built, 0)
    unreachable = jnp.cumsum((remaining == 0) & ~built, axis=1) > 0
    dead = built | unreachable
    critical = (remaining == 1) & ~dead
    knowledge = obs[-env.v0_belief_n_feats:].reshape(players, hand, 35)
    support = knowledge[:, :, :25].reshape(players, hand, 5, 5) > 0
    visible_by_seat = seen.sum(axis=1)
    visible = visible_by_seat.sum(axis=0)

    def probability(weights, mask):
        return (weights * mask).sum(axis=(-2, -1)) / jnp.maximum(1, weights.sum(axis=(-2, -1)))

    own = support[0] * jnp.maximum(remaining - visible, 0)
    play_odds = probability(own, playable)
    five_odds = probability(own, ranks == 4)
    play = jnp.where(play_odds == 1, 20 + five_odds, -6 + play_odds)
    dead_odds = probability(own, dead)
    critical_odds = probability(own, critical)
    unmarked = knowledge[0, :, 25:].sum(axis=1) == 0
    discard = 1.2 + 3 * dead_odds - 2.7 * critical_odds - play_odds
    discard += .15 * unmarked
    if priority:
        # The fast policy will risk a probable play with a spare fuse.
        risk_allowed = (lives > 1) & (play_odds >= jnp.where(lives > 2, .8, .9))
        play = jnp.where(risk_allowed & (play_odds < 1), 4.5 + play_odds, play)

    # When estimating the target's deductions, count cards visible to both seats.
    # The giver's hand faces never enter this calculation.
    target_copies = jnp.maximum(remaining - visible + visible_by_seat, 0)
    prior = support[1:] * target_copies[:, None, :, :]
    same_color = jnp.broadcast_to(jnp.eye(5, dtype=bool)[:, :, None], (5, 5, 5))
    same_rank = same_color.transpose(0, 2, 1)
    matches = jnp.concatenate([same_color, same_rank], axis=0)
    touched = jnp.einsum("shcr,kcr->skh", seen, matches) > 0
    constraints = matches[None, :, None, :, :] == touched[..., None, None]
    posterior = prior[:, None, :, :, :] * constraints
    old_odds = probability(prior, playable)[:, None, :]
    new_odds = probability(posterior, playable)
    actual_playable = (seen * playable).sum(axis=(-2, -1)).astype(bool)
    actual_critical = (seen * critical).sum(axis=(-2, -1)).astype(bool)
    new_plays = ((new_odds == 1) & (old_odds < 1) & actual_playable[:, None, :]).sum(axis=-1)
    informative = ((posterior > 0).sum(axis=(-2, -1)) < (prior > 0).sum(axis=(-2, -1))[:, None, :])
    saves = (touched & informative & actual_critical[:, None, :]).sum(axis=-1)
    play_gain = ((new_odds - old_odds).clip(min=0) * actual_playable[:, None, :]).sum(axis=-1)
    information = informative.sum(axis=-1)
    hint = 6 * new_plays + 2 * play_gain + .5 * saves + .25 * information
    if priority:
        # Positional convention: an otherwise ambiguous clue can focus the newest
        # newly marked card. Protect an unmarked last copy before a likely discard.
        marked = knowledge[:, :, 25:].any(axis=2)
        fresh_target = touched & ~marked[1:, None, :]
        newest = jnp.where(fresh_target, jnp.arange(hand), -1).max(axis=-1)
        newest_ready = jnp.take_along_axis(actual_playable[:, None, :], newest.clip(min=0)[..., None], axis=-1)
        oldest_unmarked = jnp.argmax(~marked[1:] & seen.any(axis=(-2, -1)), axis=-1)
        protected = jnp.take_along_axis(
            fresh_target & actual_critical[:, None, :],
            oldest_unmarked[:, None, None],
            axis=-1,
        ).squeeze(axis=-1)
        hint += 2.8 * ((newest >= 0) & newest_ready.squeeze(axis=-1)) + 1.6 * protected
        hint -= .12 * jnp.arange(players - 1)[:, None]
        last = obs[start + env.discards_n_feats:start + env.discards_n_feats + env.last_action_n_feats]
        received = (last[players + 2:players + 4].sum() > 0) & (last[players + 4] > 0)
        last_matches = last[2 * players + 14:2 * players + 14 + hand] > 0
        focus = jnp.where(last_matches, jnp.arange(hand), -1).max()
        use_signal = received & (lives > 1) & (jnp.arange(hand) == focus) & (play_odds >= .42)
        play = jnp.where(use_signal & (play_odds < 1), 4.2 + play_odds, play)
    hint -= .08 * (clues < 3)
    # JaxMARL lists all recipients' color clues, followed by all rank clues.
    logits = jnp.concatenate([discard, play, hint[:, :5].ravel(), hint[:, 5:].ravel()])
    if not features:
        return logits

    next_hole = jnp.where(unreachable, ranks, 5).min(axis=1)
    blocked = (next_hole[:, None] - ranks).clip(min=0) * critical
    loss = (own * blocked).sum(axis=(-2, -1)) / jnp.maximum(1, own.sum(axis=(-2, -1)))
    slots = jnp.arange(hand) / (hand - 1)
    card_rows = jnp.stack([play_odds, five_odds, dead_odds, critical_odds, loss / 5, unmarked, slots], axis=-1)
    recipients = jnp.broadcast_to(jnp.arange(1, players)[:, None] / (players - 1), new_plays.shape)
    hint_rows = jnp.stack([
        new_plays / hand, play_gain / hand, saves / hand, information / hand,
        touched.sum(axis=-1) / hand, recipients, jnp.broadcast_to(jnp.arange(10) % 5 / 4, new_plays.shape),
    ], axis=-1)
    rows = jnp.concatenate([card_rows, card_rows, hint_rows[:, :5].reshape(-1, 7), hint_rows[:, 5:].reshape(-1, 7)])
    types = jax.nn.one_hot(jnp.repeat(jnp.arange(4), jnp.array([hand, hand, 5 * (players - 1), 5 * (players - 1)]),
                                     total_repeat_length=env.num_moves - 1), 4)
    return logits, jnp.concatenate([rows, types, logits[:, None] / 20], axis=-1), play_odds


def public_prior(obs, env, scale):
    """Prioritize literal information and downweight plays that could cost a fuse."""
    logits = jax.vmap(lambda row: heuristic_logits(row, env, priority=False))(obs)
    play = slice(env.hand_size, 2 * env.hand_size)
    penalty = jnp.where(logits[:, play] >= 20, 0., -1e9)
    return (scale * logits).at[:, play].add(penalty)


def guided_policy(env, width, scale):
    return MultiplayerPolicy(width, int(env.num_moves) - 1, guide=partial(public_prior, env=env, scale=scale))


def rollout(env, net, checkpoints, candidate_policy=None):
    def model(obs, hidden, models, i):
        policy = candidate_policy if i == 0 and candidate_policy is not None else net
        hidden, logits, _ = policy.apply({"params": models[i]}, obs, hidden)
        return hidden, logits

    def rules(obs, hidden, priority):
        return hidden, jax.vmap(lambda row: heuristic_logits(row, env, priority))(obs)

    options = tuple(
        (lambda args, i=i: model(*args, i)) for i in range(len(checkpoints))
    ) + (
        lambda args: rules(args[0], args[1], False),
        lambda args: rules(args[0], args[1], True),
    )

    @jax.jit
    def run(decks, team, models):
        observations, state = jax.vmap(env.reset_from_deck_of_pairs)(decks)
        n = len(decks)
        batch = jnp.arange(n)
        zeros = jnp.zeros(n, jnp.int32)

        def turn(carry):
            obs, current, memory, finished, points, fuses, turns, valid, step = carry
            seat = acting_agent(current)
            active = step % env.num_agents
            legal = legal_mask(env, current)
            args = (actor(env, obs, current), memory[batch, seat], models)
            updated, logits = jax.lax.switch(team[active], options, args)
            move = masked_logits(logits, legal).argmax(axis=1)
            valid &= jnp.all(finished | ((seat == active) & legal[batch, move] & jnp.isfinite(logits).all(axis=1)))
            obs, state, _, done, _ = advance(env, current, move)
            close = ~finished & done["__all__"]
            return (
                obs, state, memory.at[batch, seat].set(updated), finished | close,
                jnp.where(close, state.score, points), jnp.where(close, state.out_of_lives, fuses),
                turns + (~finished), valid, step + 1,
            )

        initial = (
            observations, state, jnp.zeros((n, env.num_agents, net.width)),
            jnp.zeros(n, bool), zeros, jnp.zeros(n, bool), zeros, jnp.array(True), jnp.array(0),
        )
        _, _, _, finished, scores, fuses, turns, valid, _ = jax.lax.while_loop(
            lambda c: (~c[3]).any() & (c[-1] < MAX_TURNS), turn, initial,
        )
        return finished, scores, fuses, turns, valid

    return run


def summarize(points, fuses):
    return {"mean": float(points.mean()), "games": int(points.size),
            "perfect": int((points == 25).sum()), "fuse_outs": int(fuses.sum())}


def paired_lift(difference, seed):
    rng = np.random.default_rng(seed)
    bootstrap = [difference[rng.integers(len(difference), size=len(difference))].mean() for _ in range(2000)]
    return {"mean": float(difference.mean()), "ci95": np.quantile(bootstrap, [.025, .975]).tolist()}


def named_checkpoint(argument):
    name, sep, path = argument.partition("=")
    if not sep or not name or not path or name in (*HEURISTICS, "candidate", "baseline"):
        raise argparse.ArgumentTypeError("Choose a unique partner name and path, NAME=CHECKPOINT")
    return name, Path(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--players", type=int, choices=(3, 4), required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="Checkpoint to substitute for the candidate")
    parser.add_argument("--partner", action="append", type=named_checkpoint, default=[],
                        help="Independent learned partner checkpoint, NAME=CHECKPOINT")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--public-prior", type=float, default=0., help="Literal prior scale used to train the candidate")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--deals", type=int, default=512)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--per-deal", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.width, args.seed + 1, args.deals, args.batch) < 1:
        parser.error("Width, deals and batch must be positive, with a nonnegative seed")
    if not 0 <= args.public_prior <= 1:
        parser.error("Public prior scale must be in [0, 1]")
    if args.output.exists():
        parser.error("Choose a new output file")
    paths = [("candidate", args.candidate)]
    if args.baseline:
        paths.append(("baseline", args.baseline))
    paths.extend(args.partner)
    if len({name for name, _ in paths}) != len(paths):
        parser.error("Use distinct names for each policy")

    env = HanabiEnv(num_agents=args.players)
    net = MultiplayerPolicy(args.width, int(env.num_moves) - 1)
    guided = guided_policy(env, args.width, args.public_prior) if args.public_prior else None
    names = [name for name, _ in paths] + list(HEURISTICS)
    ids = {name: i for i, name in enumerate(names)}
    hashes = {name: sha256(path.read_bytes()).hexdigest() for name, path in paths}
    for name, _ in args.partner:
        if hashes[name] == hashes["candidate"]:
            parser.error(f"Partner {name} has the candidate's checkpoint")
    models = tuple(load(path) for _, path in paths)
    inputs = jnp.zeros((1, env.obs_size), jnp.float32)
    memory = jnp.zeros((1, args.width), jnp.float32)
    try:
        for params in models:
            jax.eval_shape(lambda p: net.apply({"params": p}, inputs, memory), params)
    except (ValueError, FlaxError) as exc:
        parser.error(f"Checkpoint dimensions do not match {args.players}-seat width-{args.width} model: {exc}")
    evaluate = rollout(env, net, models, candidate_policy=guided)
    decks = seeded_decks(args.players, args.deals, args.seed, args.split)
    batch = min(args.batch, args.deals)
    matches = {}

    def play(seats):
        if seats in matches:
            return matches[seats]
        chunks = []
        team = jnp.asarray([ids[name] for name in seats], dtype=jnp.int32)
        for start in range(0, len(decks), batch):
            group = decks[start:start + batch]
            n = len(group)
            if n < batch:
                group = np.pad(group, ((0, batch - n), (0, 0), (0, 0)), mode="edge")
            finished, points, fuses, turns, valid = jax.device_get(evaluate(group, team, models))
            if not valid or not finished.all() or (points[fuses] != 0).any():
                raise RuntimeError(f"Invalid evaluation trajectory in seat order {seats}")
            chunks.append(np.stack([points[:n], fuses[:n], turns[:n]]))
        matches[seats] = np.concatenate(chunks, axis=1)
        return matches[seats]

    def homogeneous(name):
        return play((name,) * args.players)

    result = {
        "format": "hanabi-multiplayer-crossplay-v1", "players": args.players, "seed": args.seed,
        "split": args.split, "deals": args.deals, "deck_sha256": sha256(decks.tobytes()).hexdigest(),
        "touch_required": True, "fuse_score": 0, "checkpoint_sha256": hashes,
        "width": net.width, "observation_size": int(env.obs_size), "action_size": net.actions,
        "candidate_public_prior": args.public_prior,
        "self_play": {}, "one_candidate": {},
    }
    for name in names:
        points, fuses, _ = homogeneous(name)
        result["self_play"][name] = summarize(points, fuses)
    if args.public_prior:
        result["self_play"]["candidate"]["lift_over_literal"] = paired_lift(
            homogeneous("candidate")[0] - homogeneous("literal")[0], args.seed,
        )
    if args.baseline:
        result["self_play"]["candidate"]["lift_over_baseline"] = paired_lift(
            homogeneous("candidate")[0] - homogeneous("baseline")[0], args.seed,
        )
    for name in [partner for partner, _ in args.partner] + list(HEURISTICS):
        orders = [(name,) * i + ("candidate",) + (name,) * (args.players - 1 - i) for i in range(args.players)]
        points, fuses, _ = np.stack([play(order) for order in orders], axis=1)
        stats = summarize(points, fuses)
        stats["by_candidate_seat"] = [summarize(points[i], fuses[i]) for i in range(args.players)]
        stats["lift_over_homogeneous_partner"] = paired_lift(points.mean(axis=0) - homogeneous(name)[0], args.seed)
        if args.baseline:
            replacement = [tuple("baseline" if n == "candidate" else n for n in order) for order in orders]
            old_points, old_fuses, _ = np.stack([play(order) for order in replacement], axis=1)
            stats["one_baseline"] = summarize(old_points, old_fuses)
            stats["lift_over_baseline_in_same_lineup"] = paired_lift(
                (points - old_points).mean(axis=0), args.seed,
            )
        if args.public_prior:
            replacement = [tuple("literal" if n == "candidate" else n for n in order) for order in orders]
            literal_points, literal_fuses, _ = np.stack([play(order) for order in replacement], axis=1)
            stats["one_literal"] = summarize(literal_points, literal_fuses)
            stats["lift_over_literal_in_same_lineup"] = paired_lift(
                (points - literal_points).mean(axis=0), args.seed,
            )
        result["one_candidate"][name] = stats
    if args.per_deal:
        result["ordered_teams"] = [
            {"seats": order, "points": rows[0].tolist(), "fuse_outs": rows[1].astype(bool).tolist(),
             "turns": rows[2].tolist()} for order, rows in matches.items()
        ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({key: result[key] for key in ("players", "deals", "self_play", "one_candidate")}))


if __name__ == "__main__":
    main()
