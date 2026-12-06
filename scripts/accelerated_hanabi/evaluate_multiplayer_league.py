"""Compare multiplayer policies on identical deals with ordered partner lineups."""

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

from evaluate_multiplayer import MAX_TURNS, guided_policy, paired_lift, summarize
from multiplayer import MultiplayerPolicy, acting_agent, advance, legal_mask, masked_logits, seeded_decks
from network import load
from partner_styles import STYLE_NAMES, TRAINING_STYLES, held_out_lineups, style_logits
from structured_multiplayer import StructuredPolicy, empty_history, event_size, history_size, view_with_history


def named_directory(argument):
    name, separator, directory = argument.partition("=")
    if not separator or not name or not directory or name in STYLE_NAMES:
        raise argparse.ArgumentTypeError("Use a distinct candidate name and directory, NAME=DIR")
    return name, Path(directory)


def load_candidate(env, directory):
    with (directory / "settings.json").open() as stream:
        settings = json.load(stream)
    if settings.get("players") != env.num_agents:
        raise ValueError("settings.json player count does not match the environment")
    width = settings["width"]
    if type(width) is not int or width < 1:
        raise ValueError("settings.json requires a positive integer width")
    architecture = settings.get("architecture", "flat")
    literal_prior = float(settings.get("public_prior", 0.))
    priority_prior = float(settings.get("priority_prior", 0.))
    fuse_guard = settings.get("fuse_guard", False)
    playability = settings.get("playability", False)
    include_own_event = settings.get("include_own_event", False)
    event_snapshots = settings.get("event_snapshots", False)
    play_threshold = float(settings.get("play_threshold", 0.))
    tempo_weights = tuple(settings.get("tempo_weights", ()))
    focus_weights = tuple(settings.get("focus_weights", ()))
    focus_rank_plays = settings.get("focus_rank_plays", 0)
    belief_bonus = float(settings.get("belief_bonus", 0.))
    clue_guard = settings.get("clue_guard", False)
    if not (0. <= literal_prior <= 1. and 0. <= priority_prior <= 1.):
        raise ValueError("settings.json prior scales must be within [0, 1]")
    if not all(type(flag) is bool for flag in (fuse_guard, playability, include_own_event, event_snapshots, clue_guard)):
        raise ValueError("Guard, playability and event settings must be boolean")
    if not 0. <= play_threshold <= 1. or (play_threshold and not playability):
        raise ValueError("A play threshold between 0 and 1 requires a playability head")
    if not np.isfinite(belief_bonus) or belief_bonus < 0. or (belief_bonus and not play_threshold):
        raise ValueError("A belief-assisted policy requires a threshold and a nonnegative bonus")
    if (include_own_event or event_snapshots) and architecture != "history":
        raise ValueError("Extra public events require the history architecture")
    if tempo_weights:
        from tempo_teacher import WEIGHT_NAMES

        if not priority_prior or len(tempo_weights) != len(WEIGHT_NAMES) or not np.isfinite(tempo_weights).all():
            raise ValueError("Tempo weights require a priority prior and finite named weights")
    if focus_weights:
        from focus_teacher import FOCUS_WEIGHT_NAMES

        if (tempo_weights or not priority_prior or architecture != "history"
                or len(focus_weights) != len(FOCUS_WEIGHT_NAMES) or not np.isfinite(focus_weights).all()):
            raise ValueError("Focus weights require public history, a single prior, and finite named weights")
    if type(focus_rank_plays) is not int or not 0 <= focus_rank_plays <= 2 or (focus_rank_plays and not focus_weights):
        raise ValueError("Focus rank clues require focus weights and a count between zero and two")
    if architecture in ("moves", "history"):
        if literal_prior:
            raise ValueError("Structured architectures use the priority prior")
        net = StructuredPolicy(env, width, prior_scale=priority_prior, fuse_guard=fuse_guard,
                               use_history=architecture == "history", playability=playability,
                               include_own_event=include_own_event, play_threshold=play_threshold,
                               tempo_weights=tempo_weights, event_snapshots=event_snapshots, belief_bonus=belief_bonus,
                               clue_guard=clue_guard, focus_weights=focus_weights, focus_rank_plays=focus_rank_plays)
    elif architecture in ("flat", "multiplayer-gru-v1"):
        if priority_prior or fuse_guard or clue_guard or playability:
            raise ValueError("Priority prior, guards and playability require a structured architecture")
        net = guided_policy(env, width, literal_prior) if literal_prior else MultiplayerPolicy(width, env.num_moves - 1)
    else:
        raise ValueError(f"Unknown architecture {architecture!r}")

    path = directory / "best.npz"
    weights = load(path)
    obs = jnp.zeros((1, getattr(net, "input_size", env.obs_size)))
    memory = jnp.zeros((1, width))
    expected = jax.eval_shape(lambda: net.init(jax.random.key(0), obs, memory))["params"]
    if jax.tree.structure(expected) != jax.tree.structure(weights):
        raise ValueError("Checkpoint parameters do not match the configured network")
    if any(a.shape != b.shape for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(weights))):
        raise ValueError("Checkpoint parameter shapes do not match the configured network")
    metadata = dict(players=env.num_agents, architecture=architecture, width=width, fuse_guard=fuse_guard,
                    public_prior=literal_prior, priority_prior=priority_prior, sha256=sha256(path.read_bytes()).hexdigest(),
                    playability=playability, include_own_event=include_own_event, play_threshold=play_threshold,
                    tempo_weights=tempo_weights,
                    focus_weights=focus_weights,
                    focus_rank_plays=focus_rank_plays,
                    event_snapshots=event_snapshots,
                    belief_bonus=belief_bonus,
                    clue_guard=clue_guard,
                    bytes=path.stat().st_size, parameters=sum(x.size for x in jax.tree.leaves(weights)))
    return net, weights, metadata


def league_rollout(env, nets):
    max_width = max((net.width for net in nets), default=1)
    use_history = any(getattr(net, "use_history", False) for net in nets)
    include_own_event = any(getattr(net, "include_own_event", False) for net in nets)
    event_snapshots = any(getattr(net, "event_snapshots", False) for net in nets)

    def candidate(index, view, memory, models, style):
        net = nets[index]
        width = net.width
        inputs = view[:, :env.obs_size]
        if getattr(net, "use_history", False):
            history = view[:, env.obs_size:].reshape(len(view), -1, event_size(env, event_snapshots))
            turns = history_size(env, True, getattr(net, "include_own_event", False))
            columns = event_size(env, getattr(net, "event_snapshots", False))
            context = history[:, -turns:, :columns].reshape(len(view), -1)
            inputs = jnp.concatenate([inputs, context], axis=-1)
        memory, logits, _ = net.apply({"params": models[index]}, inputs, memory[:, :width])
        return jnp.pad(memory, ((0, 0), (0, max_width - width))), logits

    def heuristic(view, memory, models, style):
        logits = jax.vmap(lambda row: style_logits(row, env, style))(view[:, :env.obs_size])
        return memory, logits

    options = (*[partial(candidate, index) for index in range(len(nets))], heuristic)

    @jax.jit
    def run(decks, team, models):
        observations, state = jax.vmap(env.reset_from_deck_of_pairs)(decks)
        batch = jnp.arange(len(decks))
        zero = jnp.zeros(len(decks), jnp.int32)
        flag = jnp.zeros(len(decks), bool)
        memory = jnp.zeros((len(decks), env.num_agents, max_width), jnp.float32)
        history = empty_history(env, len(decks), use_history, include_own_event, event_snapshots)

        def turn(carry):
            obs, state, history, memory, finished, score, fuses, length, valid, step = carry
            seat = acting_agent(state)
            current = step % env.num_agents
            view, history = view_with_history(env, obs, state, history)
            legal = legal_mask(env, state)
            policy = team[current]
            branch = jnp.minimum(policy, len(nets))
            style = jnp.maximum(policy - len(nets), 0)
            updated, logits = jax.lax.switch(branch, options, view, memory[batch, seat], models, style)
            move = masked_logits(logits, legal).argmax(axis=-1)
            valid &= jnp.all(finished | ((seat == current) & legal[batch, move] & jnp.isfinite(logits).all(axis=-1)))
            obs, state, _, done, _ = advance(env, state, move)
            close = ~finished & done["__all__"]
            return (obs, state, history, memory.at[batch, seat].set(updated), finished | close,
                    jnp.where(close, state.score, score), jnp.where(close, state.out_of_lives, fuses),
                    length + (~finished), valid, step + 1)

        initial = observations, state, history, memory, flag, zero, flag, zero, jnp.array(True), jnp.array(0)
        final = jax.lax.while_loop(lambda c: (~c[4]).any() & (c[-1] < MAX_TURNS), turn, initial)
        return final[4:9]

    return run


def lineups(players, partners):
    training = [(name,) * (players - 1) for name in TRAINING_STYLES]
    training.extend(tuple(TRAINING_STYLES[(seat + start) % len(TRAINING_STYLES)] for seat in range(players - 1))
                    for start in (0, 2))
    held_out = list(held_out_lineups(players))
    if partners == "training":
        return training
    if partners == "held-out":
        return held_out
    return training + held_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--players", type=int, choices=(3, 4), required=True)
    parser.add_argument("--candidate", type=named_directory, action="append", required=True)
    parser.add_argument("--reference", help="Compare every candidate directly with this additional reference candidate")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--partners", choices=("training", "held-out", "all"),
                        help="Training lineups by default for validation, all lineups for a test")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--deals", type=int, default=256)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--per-deal", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    names = [name for name, _ in args.candidate]
    if args.seed < 0 or min(args.deals, args.batch) < 1 or args.output.exists():
        parser.error("Use a nonnegative seed, positive counts and a new output path")
    if len(set(names)) != len(names) or (args.reference and args.reference not in names):
        parser.error("Candidates must have distinct names, and the reference must name a supplied candidate")

    env = HanabiEnv(num_agents=args.players, shuffle_player_order=False)
    configured = []
    for name, path in args.candidate:
        try:
            configured.append(load_candidate(env, path))
        except (OSError, ValueError, KeyError, TypeError, FlaxError) as exc:
            parser.error(f"Cannot load candidate {name!r}: {exc}")
    nets, models, metadata = map(tuple, zip(*configured))
    ids = {name: index for index, name in enumerate((*names, *STYLE_NAMES))}
    decks = seeded_decks(args.players, args.deals, args.seed, args.split)
    run = league_rollout(env, nets)
    batch = min(args.batch, args.deals)
    matches = {}

    def play(seats):
        if seats not in matches:
            team = jnp.asarray([ids[name] for name in seats])
            chunks = []
            for offset in range(0, len(decks), batch):
                group = decks[offset:offset + batch]
                padded = np.pad(group, ((0, batch - len(group)), (0, 0), (0, 0)), mode="edge")
                done, score, fused, turns, valid = jax.device_get(run(padded, team, models))
                if not valid or not done.all() or (score[fused] != 0).any():
                    raise RuntimeError(f"Invalid evaluation trajectory in seat order {seats}")
                chunks.append(np.stack((score, fused, turns))[:, :len(group)])
            matches[seats] = np.concatenate(chunks, axis=1)
        return matches[seats]

    def rotated(name, partners):
        order = (name, *partners)
        games = [play(order[-i:] + order[:-i]) if i else play(order) for i in range(len(order))]
        return np.stack(games, axis=1)

    def stats(outcome):
        points, fuses, _ = outcome
        return summarize(points, fuses)

    def compare(outcome, reference):
        difference = outcome[0] - reference[0]
        return paired_lift(difference.reshape(-1, len(decks)).mean(axis=0), args.seed)

    partners = args.partners or ("all" if args.split == "test" else "training")
    groups = lineups(args.players, partners)
    controls = tuple(dict.fromkeys(("literal", "priority", *(p for group in groups for p in group))))
    homogeneous = {name: play((name,) * args.players) for name in (*names, *controls)}
    report = {"format": "hanabi-multiplayer-league-v1", "players": args.players, "deals": len(decks),
              "split": args.split, "partner_split": partners, "seed": args.seed,
              "deck_sha256": sha256(decks.tobytes()).hexdigest(), "touch_required": True, "fuse_score": 0,
              "checkpoints": dict(zip(names, metadata)), "reference": args.reference,
              "self_play": {}, "lineups": []}
    for name, outcome in homogeneous.items():
        result = stats(outcome)
        if name in names:
            result["lift_over_priority"] = compare(outcome, homogeneous["priority"])
            if args.reference and name != args.reference:
                result["lift_over_reference"] = compare(outcome, homogeneous[args.reference])
        report["self_play"][name] = result

    for group in groups:
        outcomes = {name: rotated(name, group) for name in (*names, "literal", "priority")}
        comparison = {"clockwise_from_measured_seat": group, "measured_seat": {}}
        for name, outcome in outcomes.items():
            result = stats(outcome)
            result["by_seat"] = [stats(outcome[:, seat]) for seat in range(args.players)]
            if name in names:
                result["lift_over_literal"] = compare(outcome, outcomes["literal"])
                result["lift_over_priority"] = compare(outcome, outcomes["priority"])
                if args.reference and name != args.reference:
                    result["lift_over_reference"] = compare(outcome, outcomes[args.reference])
            comparison["measured_seat"][name] = result
        report["lineups"].append(comparison)

    if args.per_deal:
        report["ordered_teams"] = [{"seats": order, "points": rows[0].tolist(),
                                    "fuse_outs": rows[1].astype(bool).tolist(), "turns": rows[2].tolist()}
                                   for order, rows in matches.items()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(self_play=report["self_play"], lineups=len(report["lineups"]))))


if __name__ == "__main__":
    main()
