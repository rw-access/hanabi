"""Evaluate endgame search over possible hands and future draws in strict Hanabi."""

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
from sample_multiplayer_world import sample_world
from partner_styles import STYLE_NAMES, TRAINING_STYLES, held_out_lineups, style_logits
from structured_multiplayer import empty_history, view_with_history
from tempo_teacher import DEFAULT_WEIGHTS, WEIGHT_NAMES, tempo_logits


def planner(env, weights, samples, width, horizon, endgame_deck, min_lift, diverse=False, mixed=False,
            policy="tempo", confidence=0., focus_rank_plays=0, record_values=False, partner_ensemble=False):
    """Use common sampled worlds for all the candidate moves."""
    focus = policy != "tempo"
    if focus:
        from focus_teacher import focus_logits

        scores = jax.vmap(lambda view: focus_logits(
            view, env, weights, next_turn=policy == "next-turn-focus", rank_plays=focus_rank_plays,
        ))
    else:
        scores = jax.vmap(lambda view: tempo_logits(view, env, weights))
    candidate_floor = -1e4 if focus else -1e8
    hand = env.hand_size
    boundaries = jnp.asarray([hand, 2 * hand, 2 * hand + 5 * (env.num_agents - 1)])
    kinds = (jnp.arange(env.num_moves - 1)[:, None] >= boundaries).sum(axis=1)

    def observed(rows, state, history):
        if focus:
            return view_with_history(env, rows, state, history)
        return actor(env, rows, state), history

    def move(rows, state, history, imagined_teams):
        legal = legal_mask(env, state)
        view, history = observed(rows, state, history)
        logits = scores(view)
        if partner_ensemble:
            styles = imagined_teams[jnp.arange(len(view)), acting_agent(state)]
            proposals = jax.vmap(lambda row, style: style_logits(row, env, style))(
                view[:, :env.obs_size], styles.clip(min=0),
            )
            logits = jnp.where(styles[:, None] < 0, logits, proposals)
        return masked_logits(logits, legal).argmax(axis=-1), history

    def after_move(rows, state, history, finished, imagined_teams):
        actions, history = move(rows, state, history, imagined_teams)
        rows, state, _, done, _ = advance(env, state, actions)
        ended = done["__all__"]
        return rows, state, history, finished | ended, ~finished & ended

    def terminal_value(state, done):
        # At a truncated leaf retain a small value for still reachable points.
        discard = state.discard_pile.sum(axis=1)
        spent = discard >= jnp.array([3, 2, 2, 2, 1])
        ceiling = jnp.where(spent, jnp.arange(5), 5).min(axis=-1).sum(axis=-1)
        remaining = jnp.maximum(0, ceiling - state.score)
        clues = state.info_tokens.sum(axis=-1)
        fuses = state.life_tokens.sum(axis=-1)
        return jnp.where(done, state.score, state.score + .22 * remaining + .06 * clues + .12 * fuses)

    def decide(rows, state, history, finished, turn, key, search, teams):
        legal = legal_mask(env, state)
        root_view, history = observed(rows, state, history)
        literal_view = root_view[:, :env.obs_size]
        base_scores = masked_logits(scores(root_view), legal)
        priority = base_scores
        if diverse:
            options = jnp.where(kinds[None, None, :] == jnp.arange(4)[None, :, None], base_scores[:, None], -1e9)
            group_moves = options.argmax(axis=-1)
            real_options = options.max(axis=-1) > candidate_floor
            preferred = jax.nn.one_hot(group_moves, env.num_moves - 1, dtype=bool) & real_options[..., None]
            baseline = jax.nn.one_hot(base_scores.argmax(axis=-1), env.num_moves - 1, dtype=bool)
            priority = priority + 1e4 * preferred.any(axis=1) + 1e5 * baseline
        _, moves = jax.lax.top_k(priority, width)
        top_scores = jnp.take_along_axis(base_scores, moves, axis=-1)
        base = moves[:, 0]
        remaining = state.remaining_deck_size.sum(axis=-1)
        active = ~finished & (remaining <= endgame_deck) & (legal.sum(axis=-1) > 1)
        if mixed:
            style = teams[jnp.arange(len(base)), acting_agent(state)]
            fixed = jax.vmap(lambda row, index: style_logits(row, env, index))(literal_view, style.clip(min=0))
            fixed = masked_logits(fixed, legal).argmax(axis=-1)
            base = jnp.where(style < 0, base, fixed)
            active &= style < 0
        n = len(base)
        label_shape = (n, width if record_values else 0)
        no_options = jnp.full(label_shape, -1, dtype=jnp.int8)
        no_values = jnp.zeros(label_shape, dtype=jnp.float16)
        if not search:
            return base, jnp.zeros_like(active), history, no_options, no_values

        def explore(_):
            turn_key = jax.random.fold_in(key, turn)
            keys = jax.random.split(turn_key, (n, samples))
            seat = acting_agent(state)
            worlds, possible = jax.vmap(
                lambda current, who, row: jax.vmap(lambda k: sample_world(env, current, who, k))(row)
            )(state, seat, keys)
            worlds = jax.tree.map(lambda x: jnp.repeat(x.reshape((n * samples, *x.shape[2:])), width, axis=0), worlds)
            candidate = jnp.where(top_scores > candidate_floor, moves, base[:, None])
            candidate = jnp.broadcast_to(candidate[:, None], (n, samples, width)).reshape(-1)
            rows, states, _, ended, _ = advance(env, worlds, candidate)
            done = ended["__all__"]
            simulated_history = jnp.repeat(history, samples * width, axis=0)
            imagined_teams = None
            if partner_ensemble:
                guess = jax.random.randint(jax.random.fold_in(turn_key, 451), (n, samples, env.num_agents),
                                           -2, len(TRAINING_STYLES))
                guess = guess.at[jnp.arange(n), :, seat].set(-1)
                # All proposals see the same imagined partners as well as the same cards.
                imagined_teams = jnp.repeat(guess.reshape(n * samples, env.num_agents), width, axis=0)
            immediate = states.fireworks.sum(axis=(-2, -1)).reshape(n, samples, width)
            successful_play = immediate > state.fireworks.sum(axis=(-2, -1))[:, None, None]

            def step(carry):
                observations, world, events, terminal, terminal_scores, turns = carry
                observations, world, events, terminal, new_end = after_move(
                    observations, world, events, terminal, imagined_teams,
                )
                return observations, world, events, terminal, jnp.where(new_end, world.score, terminal_scores), turns + 1

            _, states, _, done, terminal_scores, _ = jax.lax.while_loop(
                lambda c: (~c[3]).any() & (c[-1] < horizon),
                step, (rows, states, simulated_history, done, states.score, jnp.int32(1)),
            )
            values = jnp.where(done, terminal_scores, terminal_value(states, done)).reshape(n, samples, width)
            count = jnp.maximum(1, possible.sum(axis=1, keepdims=True))
            mean = (values * possible[..., None]).sum(axis=1) / count
            probability = (successful_play * possible[..., None]).sum(axis=1) / count
            play = (moves >= env.hand_size) & (moves < 2 * env.hand_size)
            fuses = state.life_tokens.sum(axis=-1)
            _, _, literal = jax.vmap(lambda row: heuristic_logits(row, env, True, features=True))(literal_view)
            literal = jnp.take_along_axis(literal, (moves - env.hand_size).clip(0, env.hand_size - 1), axis=1)
            permitted = ~play | jnp.where(fuses[:, None] > 1, probability >= .65, literal == 1)
            permitted = permitted.at[:, 0].set(True)
            trial_scores = mean
            if confidence:
                paired = values - values[:, :, :1]
                lift = mean - mean[:, :1]
                residual = (paired - lift[:, None, :]) * possible[..., None]
                variance = jnp.square(residual).sum(axis=1) / jnp.maximum(1, count - 1)
                trial_scores -= confidence * jnp.sqrt(variance / count)
            ranking = jnp.where(permitted & (top_scores > candidate_floor), trial_scores, -1e9)
            best = ranking.argmax(axis=1)
            index = jnp.arange(n)
            changes = active & possible.any(axis=1) & (ranking[index, best] > mean[:, 0] + min_lift)
            options, lifts = no_options, no_values
            if record_values:
                comparable = permitted & (top_scores > candidate_floor) & active[:, None] & possible.any(axis=1)[:, None]
                comparable &= comparable.sum(axis=1, keepdims=True) >= 2
                options = jnp.where(comparable, moves, -1).astype(jnp.int8)
                lifts = jnp.where(comparable, trial_scores - mean[:, :1], 0.).astype(jnp.float16)
            return jnp.where(changes, moves[index, best], base), changes, options, lifts

        selected, changes, options, lifts = jax.lax.cond(
            active.any(), explore, lambda _: (base, jnp.zeros_like(active), no_options, no_values), operand=None,
        )
        return selected, changes, history, options, lifts

    def make_run(search):
        @jax.jit
        def run(decks, key, teams):
            obs, state = jax.vmap(env.reset_from_deck_of_pairs)(decks)
            counts = jnp.zeros(len(decks), jnp.int32)
            flags = counts.astype(bool)

            def step(carry):
                rows, current, events, finished, points, fuses, changes, lengths, tape, interventions, options, lifts, turn = carry
                moves, applied, events, alternatives, values = decide(rows, current, events, finished, turn, key, search, teams)
                rows, current, _, terminal, _ = advance(env, current, moves)
                close = ~finished & terminal["__all__"]
                points = jnp.where(close, current.score, points)
                fuses = jnp.where(close, current.out_of_lives, fuses)
                lengths = jnp.where(close, turn + 1, lengths)
                tape = tape.at[:, turn].set(jnp.where(finished, -1, moves).astype(jnp.int8))
                interventions = interventions.at[:, turn].set(applied)
                options = options.at[:, turn].set(alternatives)
                lifts = lifts.at[:, turn].set(values)
                return (rows, current, events, finished | close, points, fuses, changes + applied, lengths,
                        tape, interventions, options, lifts, turn + 1)

            tape = jnp.full((len(decks), MAX_TURNS), -1, dtype=jnp.int8)
            events = empty_history(env, len(decks), focus)
            label_shape = (len(decks), MAX_TURNS, width if record_values else 0)
            alternatives = jnp.full(label_shape, -1, dtype=jnp.int8)
            lifts = jnp.zeros(label_shape, dtype=jnp.float16)
            final = jax.lax.while_loop(lambda c: (~c[3]).any() & (c[-1] < MAX_TURNS), step,
                                       (obs, state, events, flags, counts, flags, counts, counts, tape,
                                        jnp.zeros_like(tape, dtype=bool), alternatives, lifts, jnp.int32(0)))
            return final[3:12]

        return run

    return make_run(False), make_run(True)


def run_deals(run, decks, teams, batch, key, collect_tape=False):
    records, moves, lengths, interventions, options, lifts = [], [], [], [], [], []
    for start in range(0, len(decks), batch):
        index = np.minimum(start + np.arange(batch), len(decks) - 1)
        done, points, fuses, changes, turns, tape, chosen, ids, values = jax.device_get(
            run(decks[index], jax.random.fold_in(key, start), teams[index]),
        )
        if not done.all() or np.any(points[fuses] != 0):
            raise RuntimeError("A game failed strict termination or scoring checks")
        count = min(batch, len(decks) - start)
        records.append(np.stack([points[:count], fuses[:count], changes[:count]]))
        if collect_tape:
            moves.append(tape[:count])
            lengths.append(turns[:count])
            interventions.append(chosen[:count])
            if ids.shape[-1]:
                options.append(ids[:count])
                lifts.append(values[:count])
            if (start + count) % 512 == 0:
                print(json.dumps({"recorded_training_deals": start + count, "total_deals": len(decks)}), flush=True)
    return np.concatenate(records, axis=1), moves, lengths, interventions, options, lifts


def report_games(outcome):
    stats = summarize(outcome[0], outcome[1])
    stats["changed_moves"] = int(outcome[2].sum())
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--players", type=int, choices=(3, 4), required=True)
    parser.add_argument("--teacher", type=Path, help="Tuned tempo parameters")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--deals", type=int, default=64)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--endgame-deck", type=int, default=12)
    parser.add_argument("--min-lift", type=float, default=.25)
    parser.add_argument("--planning-seed", type=int, default=841401)
    parser.add_argument("--confidence", type=float, default=0.,
                        help="Discount proposed gains by this many paired standard errors")
    parser.add_argument("--diverse", action="store_true", help="Consider top actions from different move types")
    parser.add_argument("--held-out-partners", action="store_true", help="Also evaluate one planner with unfamiliar styles")
    parser.add_argument("--partner-ensemble", action="store_true",
                        help="Imagine a mix of training partner styles when planning with strangers")
    parser.add_argument("--tape", type=Path, help="Save the searched games for imitation on the train split")
    parser.add_argument("--action-values", action="store_true", help="Save ranked alternatives and score gains in the tape")
    args = parser.parse_args()
    if (min(args.deals, args.batch, args.samples, args.horizon) < 1 or not 2 <= args.width <= 12
            or not 0 <= args.endgame_deck <= 35 or not np.isfinite(args.min_lift) or args.min_lift < 0):
        parser.error("Choose valid search dimensions and a nonnegative minimum expected gain")
    if not np.isfinite(args.confidence) or args.confidence < 0.:
        parser.error("The confidence discount must be finite and nonnegative")
    if (args.output.exists() or (args.tape and args.tape.exists())
            or min(args.seed, args.planning_seed) < 0):
        parser.error("Choose a new output path")
    if args.tape and args.split != "train":
        parser.error("Training tape output requires the train split")
    if args.action_values and not args.tape:
        parser.error("Action value labels require a training tape")
    if args.partner_ensemble and not args.held_out_partners:
        parser.error("The partner ensemble requires mixed-table evaluation")
    weights = DEFAULT_WEIGHTS
    policy = "tempo"
    focus_rank_plays = 0
    if args.teacher:
        teacher = json.loads(args.teacher.read_text())
        weights = tuple(teacher["weights"])
        policy = teacher.get("policy", "tempo")
        focus_rank_plays = teacher.get("focus_rank_plays", 0)
        if policy == "focus-save-fives":
            from focus_teacher import FOCUS_FIVE_WEIGHT_NAMES
            weight_names = FOCUS_FIVE_WEIGHT_NAMES
        elif policy in ("focus", "next-turn-focus"):
            from focus_teacher import FOCUS_WEIGHT_NAMES
            weight_names = FOCUS_WEIGHT_NAMES
        else:
            weight_names = WEIGHT_NAMES
        if (teacher["players"] != args.players or policy not in ("tempo", "focus", "next-turn-focus", "focus-save-fives")
                or len(weights) != len(weight_names) or not np.isfinite(weights).all()
                or type(focus_rank_plays) is not int or not 0 <= focus_rank_plays <= 2
                or (focus_rank_plays and policy != "focus")):
            parser.error("The teacher must match the table size and provide valid weights")
    env = HanabiEnv(num_agents=args.players, shuffle_player_order=False)
    settings = (env, weights, args.samples, args.width, args.horizon, args.endgame_deck, args.min_lift, args.diverse)
    plan_options = dict(policy=policy, confidence=args.confidence, focus_rank_plays=focus_rank_plays)
    pair = planner(*settings, **plan_options, record_values=args.action_values)
    decks = seeded_decks(args.players, args.deals, args.seed, args.split)
    rng = jax.random.key(args.planning_seed)
    result = {key: value for key, value in vars(args).items() if not isinstance(value, Path)}
    result.update(deck_sha256=sha256(decks.tobytes()).hexdigest(), teacher=policy, weights=weights)
    if focus_rank_plays:
        result["focus_rank_plays"] = focus_rank_plays
    results = []
    batch = min(args.batch, len(decks))
    teams = np.full((len(decks), args.players), -1, dtype=np.int32)
    for name, run in zip((policy, "search"), pair):
        outcomes, moves, lengths, interventions, ids, lifts = run_deals(
            run, decks, teams, batch, rng, args.tape and name == "search",
        )
        result[name] = report_games(outcomes)
        results.append(outcomes[0])
        print(json.dumps({"completed_self_play": name, **result[name]}), flush=True)
        if moves:
            comparisons = {}
            if ids:
                comparisons = {"search_options": np.concatenate(ids), "search_lifts": np.concatenate(lifts)}
                result["action_value_turns"] = int((comparisons["search_options"] >= 0).any(axis=-1).sum())
            args.tape.parent.mkdir(parents=True, exist_ok=True)
            with args.tape.open("xb") as handle:
                np.savez_compressed(handle, decks=decks, moves=np.concatenate(moves),
                                    lengths=np.concatenate(lengths), final_scores=outcomes[0],
                                    search_interventions=np.concatenate(interventions), **comparisons)
    result["paired_lift"] = paired_lift(results[1] - results[0], args.seed)
    if args.held_out_partners:
        mixed_pair = planner(*settings, mixed=True, partner_ensemble=args.partner_ensemble, **plan_options)
        result["mixed"] = []
        mixed_decks = np.tile(decks, (args.players, 1, 1))
        for partners in held_out_lineups(args.players):
            lineup = [-1, *(STYLE_NAMES.index(name) for name in partners)]
            orders = [np.roll(lineup, i) for i in range(args.players)]
            teams = np.repeat(orders, len(decks), axis=0)
            base, search = [run_deals(run, mixed_decks, teams, batch, rng)[0] for run in mixed_pair]
            paired = (search[0] - base[0]).reshape(args.players, len(decks)).mean(axis=0)
            row = {"partners": partners, policy: report_games(base), "search": report_games(search),
                   "paired_lift": paired_lift(paired, args.seed)}
            result["mixed"].append(row)
            print(json.dumps({"completed_mixed": partners, "paired_lift": row["paired_lift"]}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps({key: result[key] for key in (policy, "search", "paired_lift")}), flush=True)


if __name__ == "__main__":
    main()
