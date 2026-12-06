"""Tune a public Hanabi teacher on synthetic deals and evaluate its transfer."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaxmarl.environments.hanabi.hanabi import HanabiEnv

from evaluate_multiplayer import MAX_TURNS, heuristic_logits, paired_lift, summarize
from multiplayer import actor, acting_agent, advance, legal_mask, masked_logits, seeded_decks
from partner_styles import STYLE_NAMES, held_out_lineups, style_logits
from structured_multiplayer import empty_history, view_with_history
from tempo_teacher import DEFAULT_WEIGHTS, WEIGHT_NAMES, tempo_logits


def rollout(env, mixed=False, policy="tempo", *, rank_plays=0):
    """Play one table for each row of decks, weights and fixed seat assignments."""
    focus = policy != "tempo"
    if focus:
        from focus_teacher import focus_logits

        def rank(view, weights):
            proposed = focus_logits(view, env, weights, next_turn=policy == "next-turn-focus", rank_plays=rank_plays)
            priority = heuristic_logits(view[:env.obs_size], env, priority=True)
            return jnp.where(weights.any(), proposed, priority)
    else:
        def rank(view, weights):
            return tempo_logits(view, env, weights)

    @jax.jit
    def run(decks, weights, teams):
        observations, state = jax.vmap(env.reset_from_deck_of_pairs)(decks)
        batch = jnp.arange(len(decks))

        def turn(carry):
            obs, state, history, finished, points, fuses, turns = carry
            if focus:
                view, history = view_with_history(env, obs, state, history)
            else:
                view = actor(env, obs, state)
            scores = jax.vmap(rank)(view, weights)
            if mixed:
                style = teams[batch, acting_agent(state)]
                alternate = jax.vmap(lambda row, i: style_logits(row, env, i))(view[:, :env.obs_size], style.clip(min=0))
                scores = jnp.where(style[:, None] < 0, scores, alternate)
            moves = masked_logits(scores, legal_mask(env, state)).argmax(axis=1)
            obs, state, _, done, _ = advance(env, state, moves)
            close = ~finished & done["__all__"]
            return (obs, state, history, finished | close, jnp.where(close, state.score, points),
                    jnp.where(close, state.out_of_lives, fuses), turns + 1)

        zeros = jnp.zeros(len(decks), jnp.int32)
        history = empty_history(env, len(decks), focus)
        initial = observations, state, history, zeros.astype(bool), zeros, zeros.astype(bool), jnp.int32(0)
        return jax.lax.while_loop(lambda c: (~c[3]).any() & (c[-1] < MAX_TURNS), turn, initial)[3:6]

    return run


def scored(run, decks, population, teams):
    count = len(decks)
    finished, points, fuses = jax.device_get(run(
        np.tile(decks, (len(population), 1, 1)), np.repeat(population, count, axis=0),
        np.tile(teams, (len(population), 1)),
    ))
    if not finished.all() or np.any(points[fuses] != 0):
        raise RuntimeError("A game failed strict termination and scoring checks")
    return points.reshape(len(population), count), fuses.reshape(len(population), count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--players", type=int, choices=(3, 4), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--population", type=int, default=32)
    parser.add_argument("--generations", type=int, default=24)
    parser.add_argument("--train-deals", type=int, default=96)
    parser.add_argument("--test-deals", type=int, default=256)
    parser.add_argument("--test-seed", type=int, required=True)
    parser.add_argument("--policy", choices=("tempo", "focus", "next-turn-focus", "focus-save-fives"), default="tempo")
    args = parser.parse_args()
    if args.population < 8 or min(args.train_deals, args.test_deals, args.generations) < 1:
        parser.error("Use at least eight candidates and positive deal and generation counts")
    if args.output.exists() or min(args.seed, args.test_seed) < 0:
        parser.error("Choose a new output path and nonnegative seeds")
    env = HanabiEnv(num_agents=args.players, shuffle_player_order=False)
    homogeneous, mixed = rollout(env, policy=args.policy), rollout(env, mixed=True, policy=args.policy)
    rng = np.random.default_rng(args.seed)
    if args.policy == "focus-save-fives":
        from focus_teacher import DEFAULT_FOCUS_FIVE_WEIGHTS, FOCUS_FIVE_WEIGHT_NAMES

        default = np.asarray(DEFAULT_FOCUS_FIVE_WEIGHTS, dtype=np.float32)
        names_of_weights = FOCUS_FIVE_WEIGHT_NAMES
    elif args.policy in ("focus", "next-turn-focus"):
        from focus_teacher import DEFAULT_FOCUS_WEIGHTS, FOCUS_WEIGHT_NAMES

        default = np.asarray(DEFAULT_FOCUS_WEIGHTS, dtype=np.float32)
        names_of_weights = FOCUS_WEIGHT_NAMES
    else:
        default = np.asarray(DEFAULT_WEIGHTS, dtype=np.float32)
        names_of_weights = WEIGHT_NAMES
    original = np.zeros_like(default)
    elites = np.stack((default, original))
    best, best_score = default, -1.
    selection = seeded_decks(args.players, args.test_deals, args.seed, "validation")
    selection_seats = np.full((len(selection), env.num_agents), -1, dtype=np.int32)
    empty = np.full((args.train_deals, env.num_agents), -1, dtype=np.int32)

    for generation in range(args.generations):
        base = elites[rng.integers(len(elites), size=args.population - 4)]
        spread = max(.08, .75 * (.92 ** generation))
        mutation = rng.normal(0., spread, size=base.shape) * np.maximum(.5, default)
        candidates = (base + mutation).clip(0, 3 * np.maximum(1, default))
        population = np.vstack((original, default, best, elites[0], candidates)).astype(np.float32)
        decks = seeded_decks(args.players, args.train_deals, args.seed + generation, "train")
        points, fuses = scored(homogeneous, decks, population, empty)
        scores = points.mean(axis=1) - fuses.mean(axis=1)
        elites = population[np.argsort(scores)[-4:][::-1]]
        check = np.vstack((original, default, best, elites)).astype(np.float32)
        points, fuses = scored(homogeneous, selection, check, selection_seats)
        scores = points.mean(axis=1) - fuses.mean(axis=1)
        winner = int(scores.argmax())
        if scores[winner] > best_score:
            best, best_score = check[winner].copy(), float(scores[winner])
        print(json.dumps({"generation": generation, "selection_mean": float(points[winner].mean()),
                          "selection_fuses": int(fuses[winner].sum())}), flush=True)

    test = seeded_decks(args.players, args.test_deals, args.test_seed, "test")
    population = np.stack((original, default, best))
    points, fuses = scored(homogeneous, test, population, selection_seats)
    names = ("priority", "untuned", "selected")
    report = {
        "players": args.players, "policy": args.policy, "deals": args.test_deals, "test_seed": args.test_seed,
        "deck_sha256": sha256(test.tobytes()).hexdigest(), "weight_names": names_of_weights,
        "weights": best.tolist(), "self_play": {},
        "lift_over_priority": paired_lift(points[2] - points[0], args.test_seed), "mixed": [],
    }
    for i, name in enumerate(names):
        report["self_play"][name] = summarize(points[i], fuses[i])
    for partners in held_out_lineups(args.players):
        lineup = [-1, *(STYLE_NAMES.index(name) for name in partners)]
        orders = [np.roll(lineup, i) for i in range(args.players)]
        teams = np.repeat(orders, len(test), axis=0)
        tiled = np.tile(test, (args.players, 1, 1))
        points, fuses = scored(mixed, tiled, population[[0, 2]], teams)
        contrast = (points[1] - points[0]).reshape(env.num_agents, len(test)).mean(axis=0)
        report["mixed"].append({
            "partners": partners, "priority": summarize(points[0], fuses[0]),
            "selected": summarize(points[1], fuses[1]), "lift_over_priority": paired_lift(contrast, args.test_seed),
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
