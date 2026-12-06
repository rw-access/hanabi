"""Tune and evaluate a convention that transmits several recommendations per clue.

The clue's recipient and kind encode a sum modulo the number of such pairs.
Each listener derives the other recommendations from their visible hands and subtracts
them to recover its own. Each seat keeps its decoded knowledge separately.
This convention is intended for homogeneous experimental tables.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import jax
import jax.numpy as jnp
from jaxmarl.environments.hanabi.hanabi import HanabiEnv
import numpy as np

from evaluate_multiplayer import MAX_TURNS, heuristic_logits, paired_lift, summarize
from multiplayer import acting_agent, advance, legal_mask, seeded_decks
from tempo_teacher import _deduct_copies, _probability


WEIGHT_NAMES = (
    "new_play_clue", "three_fuse_threshold", "two_fuse_threshold", "last_copy_priority",
    "rank_priority", "oldest_play_priority", "discard_dead", "discard_last_copy_cost",
    "oldest_discard_priority", "uncertain_play", "safe_discard_clue", "literal_information",
)
DEFAULT_WEIGHTS = (3.2, .80, .94, 3., 0., .1, 4., 3.5, .16, 1.75, .60, .24)
RESIDUAL_WIDTH = 8
RESIDUAL_INPUTS = 14
RESIDUAL_SIZE = RESIDUAL_INPUTS * RESIDUAL_WIDTH + 2 * RESIDUAL_WIDTH + 1


def simulator(players=4, *, learned=False, expanded_clues=False, infer_unplayable=False, infer_play_order=False,
              last_turn_risk=False):
    env = HanabiEnv(num_agents=players, shuffle_player_order=False)
    seats, hand = env.num_agents, env.hand_size
    ranks = jnp.arange(5)
    slots = jnp.arange(hand)
    modulus = 2 * (seats - 1)
    clue_code = jnp.repeat(jnp.arange(modulus), env.num_colors)
    target_offsets = jnp.arange(1, seats)
    first_discard = hand + 1
    protect_oldest = hand + 2
    discard_symbols = jnp.where(slots == 0, first_discard, hand + 2 + slots)

    def clue_layout(obs, sender_relative):
        if not expanded_clues:
            return jnp.zeros(modulus, bool), jnp.arange(modulus), jnp.int32(modulus)
        # Every recipient has a card in slot zero. Add an extra color/rank
        # symbol only if literal knowledge proves another occupied slot differs.
        candidates = obs[-env.v0_belief_n_feats:].reshape(seats, hand, 35)[..., :25].reshape(seats, hand, 5, 5) > 0
        may_match = jnp.stack((candidates.any(axis=-1), candidates.any(axis=-2)), axis=0)
        occupied = candidates.any(axis=(-2, -1))
        distinct = occupied[None] & ~(may_match & may_match[:, :, :1, :]).any(axis=-1)
        receivers = (target_offsets + sender_relative) % seats
        available = distinct.any(axis=-1)[:, receivers].reshape(-1)
        return available, modulus + available.cumsum() - 1, modulus + available.sum()

    def public_view(obs):
        visible = obs[:(seats - 1) * hand * 25].reshape(seats - 1, hand, 5, 5)
        board = env.hands_n_feats + env.deck_size - seats * hand
        height = (obs[board:board + 25].reshape(5, 5) * (ranks + 1)).sum(axis=1)
        built = ranks < height[:, None]
        ready = ranks == height[:, None]
        fuses = obs[board + 33:board + 36].sum()
        deck = obs[env.hands_n_feats:board].sum()
        start = env.hands_n_feats + env.board_n_feats
        pile = obs[start:start + env.discards_n_feats].reshape(5, 10)
        discarded = jnp.stack([pile[:, lo:hi].sum(axis=1)
                               for lo, hi in ((0, 3), (3, 5), (5, 7), (7, 9), (9, 10))], axis=1)
        remaining = jnp.maximum(jnp.asarray((3, 2, 2, 2, 1)) - discarded - built, 0)
        dead = built | (jnp.cumsum((remaining == 0) & ~built, axis=-1) > 0)
        return visible, ready, dead, remaining, fuses, deck

    def playable_positions(obs, ready):
        if seats == 4:
            return jnp.broadcast_to(slots, (seats, hand))
        # Even when a clue names only some slots, every seat builds the same
        # ordering from literal clues and public card counts.
        mass = obs[-env.v0_belief_n_feats:].reshape(seats, hand, 35)[..., :25].reshape(seats, hand, 5, 5)
        odds = _probability(mass, ready)
        value = jnp.where(odds < 1, odds, 0.)
        return jnp.argsort(-value, axis=-1)

    def recommendations(visible, ready, dead, remaining, weights, positions, message_count):
        playable = (visible * ready).any(axis=(-2, -1))
        fifth = (visible * (ranks == 4)).any(axis=(-2, -1))
        last = (visible * (remaining == 1)).any(axis=(-2, -1))
        can_discard = (visible * dead).any(axis=(-2, -1)) & (discard_symbols < message_count)
        can_protect = last[:, 0] & ~(visible[:, 0] * dead).any(axis=(-2, -1)) & (protect_oldest < message_count)
        rank = (visible * ranks).sum(axis=(-2, -1))
        score = jnp.where(playable, 10 + 4 * fifth + weights[3] * last + weights[4] * rank - weights[5] * slots, -100.)
        named_scores = jnp.take_along_axis(score, positions, axis=-1)
        named_plays = jnp.take_along_axis(playable, positions, axis=-1) & ((slots + 1) < message_count)
        play = 1 + jnp.where(named_plays, named_scores, -1e6).argmax(axis=-1)
        discard = jnp.where(can_discard.any(axis=-1), discard_symbols[can_discard.argmax(axis=-1)], 0)
        backup = jnp.where(can_protect, protect_oldest, discard)
        return jnp.where(named_plays.any(axis=-1), play, backup)

    def proposal(obs, weights, bounds, previous_ready, turns_since_clue, network, final_turns):
        visible, ready, dead, remaining, fuses, deck = public_view(obs)
        names = playable_positions(obs, ready)
        previous_names = playable_positions(obs, previous_ready)
        extended, indices, count = clue_layout(obs, 0)
        answers = recommendations(visible, ready, dead, remaining, weights, names[1:], count)
        old_answers = recommendations(visible, previous_ready, dead, remaining, weights, previous_names[1:], count)
        knowledge = obs[-env.v0_belief_n_feats:].reshape(seats, hand, 35)
        support = knowledge[0, :, :25].reshape(hand, 5, 5) > 0
        mass = _deduct_copies(support & bounds, jnp.maximum(remaining - visible.sum(axis=(0, 1)), 0))
        playable = _probability(mass, ready)
        expendable = _probability(mass, dead)
        fifth = _probability(mass, ranks == 4)
        last = _probability(mass, (remaining == 1) & ~dead)
        direct = heuristic_logits(obs, env, priority=False)[2 * hand:]
        discard = 1.1 + weights[6] * expendable - weights[7] * last - playable - weights[8] * slots
        safe = playable == 1
        risk = (fuses > 1) & (playable >= jnp.where(fuses > 2, weights[1], weights[2]))
        priority = jnp.where(safe, 15 + 3 * fifth, weights[9] + 4 * playable)
        waiting = jnp.arange(1, seats) + turns_since_clue < seats
        unchanged = (answers == old_answers) & waiting
        helps = ((answers > 0) & (answers <= hand) & ~unchanged).sum()
        releases = ((answers > hand) & ~unchanged).sum()
        hint = -.2 + weights[0] * helps + weights[10] * releases + weights[11] * direct.clip(max=10)
        hint = jnp.where((deck == 0) & ~helps.astype(bool), -100., hint)
        scores = jnp.concatenate((discard, priority, hint))
        code_by_move = clue_code
        if expanded_clues:
            anchor = visible[:, 0]
            touches_oldest = jnp.concatenate((anchor.any(axis=-1).ravel(), anchor.any(axis=-2).ravel()))
            code_by_move = jnp.where(touches_oldest | (count == modulus), clue_code,
                                     jnp.where(extended[clue_code], indices[clue_code], -1))
        allowed = jnp.concatenate((jnp.ones(hand, bool), safe | risk, code_by_move == answers.sum() % count))
        if learned:
            card = jnp.stack((playable, expendable, last, fifth, slots / hand,
                              jnp.zeros(hand), jnp.zeros(hand), jnp.zeros(hand)), axis=1)
            clue = jnp.stack((jnp.zeros_like(direct), jnp.zeros_like(direct), jnp.zeros_like(direct),
                              jnp.zeros_like(direct), clue_code / modulus, direct.clip(-10, 10) / 10,
                              jnp.full_like(direct, helps / (seats - 1)),
                              jnp.full_like(direct, releases / (seats - 1))), axis=1)
            kind = jnp.arange(len(scores))[:, None] >= jnp.asarray((hand, 2 * hand))
            kinds = jax.nn.one_hot(kind.sum(axis=1), 3)
            board = env.hands_n_feats + env.deck_size - seats * hand
            tokens = obs[board + 25:board + 33].sum()
            context = jnp.broadcast_to(jnp.stack((deck / env.deck_size, fuses / 3, tokens / 8)), (len(scores), 3))
            features = jnp.concatenate((jnp.concatenate((card, card, clue)), kinds, context), axis=-1)
            offsets = (RESIDUAL_INPUTS * RESIDUAL_WIDTH, (RESIDUAL_INPUTS + 1) * RESIDUAL_WIDTH)
            kernel, bias, output = jnp.split(network[:-1], offsets)
            hidden = jnp.tanh(features @ kernel.reshape(RESIDUAL_INPUTS, RESIDUAL_WIDTH) + bias)
            scores += 2 * jnp.tanh(hidden @ output + network[-1])
        if last_turn_risk:
            # With another fuse in reserve and nobody left to clue, even an
            # uncertain final play cannot lose the accumulated score.
            candidate = (final_turns == 1) & (fuses > 1) & (playable > 0)
            scores = scores.at[hand:2 * hand].set(jnp.where(candidate, 50 + playable, scores[hand:2 * hand]))
            allowed = allowed.at[hand:2 * hand].set(allowed[hand:2 * hand] | candidate)
        return scores, allowed, answers

    def acknowledge(row, listener, sender, clue_kind, touched_oldest, weights, previous):
        visible, ready, dead, remaining, _, _ = public_view(row)
        names = playable_positions(row, ready)
        _, extra_code, count = clue_layout(row, (sender - listener) % seats)
        answers = recommendations(visible, ready, dead, remaining, weights, names[1:], count)
        observed_seats = (listener + target_offsets) % seats
        code = jnp.where(touched_oldest | (count == modulus), clue_kind, extra_code[clue_kind])
        decoded = (code - jnp.where(observed_seats != sender, answers, 0).sum()) % count
        play = (decoded > 0) & (decoded <= hand)
        selected = names[0, (decoded - 1).clip(0, hand - 1)]
        updated = previous & (~(play & (slots == selected))[:, None, None] | ready)
        updated &= (discard_symbols != decoded)[:, None, None] | dead
        if infer_unplayable or infer_play_order:
            named = jnp.zeros(hand, bool).at[names[0]].set((slots + 1) < count)
        if infer_unplayable:
            # The sender recommends a play whenever any encodable card is ready.
            updated &= ~(~play & named)[:, None, None] | ~ready
        if infer_play_order:
            # A different slot cannot contain a play that outranks every possible
            # identity of the slot selected by the sender.
            ranked = (10 + 4 * (ranks == 4) + weights[3] * (remaining == 1)
                      + weights[4] * ranks)[None] - weights[5] * slots[:, None, None]
            knowledge = row[-env.v0_belief_n_feats:].reshape(seats, hand, 35)
            support = knowledge[0, selected, :25].reshape(5, 5) > 0
            selected_support = previous[selected] & ready & support
            upper_bound = jnp.where(selected_support, ranked[selected], -jnp.inf).max()
            tested = (play & selected_support.any() & named & (slots != selected))[:, None, None]
            updated &= ~(tested & ready & (ranked > upper_bound + 1e-5))
        updated = updated.at[0].set(jnp.where(decoded == protect_oldest, updated[0] & (remaining == 1) & ~dead, updated[0]))
        return jnp.where(listener != sender, updated, previous), decoded

    @jax.jit
    def run(decks, weights, network):
        rows, state = jax.vmap(env.reset_from_deck_of_pairs)(decks)
        n = len(decks)
        batch = jnp.arange(n)
        empty = jnp.zeros(n, bool)
        zeros = jnp.zeros(n, jnp.int32)
        seat_ids = jnp.arange(seats)
        initial = (
            rows, state, jnp.ones((n, seats, hand, 5, 5), bool), jnp.zeros((n, 5, 5), bool),
            jnp.full(n, seats, jnp.int32), empty, zeros, empty, zeros, jnp.full(n, -1), jnp.int32(0),
        )

        def turn(carry):
            rows, state, bounds, recent, elapsed, finished, scores, fused, failures, final_turns, t = carry
            seat = acting_agent(state)
            obs = jnp.stack([rows[name] for name in env.agents], axis=1)
            current = obs[batch, seat]
            candidates, allowed, answers = jax.vmap(proposal)(
                current, weights, bounds[batch, seat], recent, elapsed, network, final_turns,
            )
            permitted = allowed & legal_mask(env, state)
            move = jnp.where(permitted, candidates, -jnp.inf).argmax(axis=-1)
            valid = permitted[batch, move] & jnp.isfinite(candidates[batch, move])
            is_clue = move >= 2 * hand
            code = ((move - 2 * hand) // env.num_colors).clip(0, modulus - 1)
            next_rows, next_state, _, done, _ = advance(env, state, move)
            touched = jnp.zeros((n, seats), bool)
            if expanded_clues:
                touched_index = env.hands_n_feats + env.board_n_feats + env.discards_n_feats + 2 * seats + 14
                touched = jnp.stack([next_rows[name][:, touched_index] > 0 for name in env.agents], axis=1)
            updated, codes = jax.vmap(
                lambda table, sender, symbol, hits, w, memory: jax.vmap(
                    acknowledge, in_axes=(0, 0, None, None, 0, None, 0),
                )(table, seat_ids, sender, symbol, hits, w, memory),
            )(obs, seat, code, touched, weights, bounds)
            # This cross-check is used only for reporting. No decision reads the other seats' decoded data.
            target_index = ((seat_ids[None, :] - seat[:, None] - 1) % seats).clip(max=seats - 2)
            truth = answers[batch[:, None], target_index]
            mismatched = (codes != truth) & (seat[:, None] != seat_ids[None, :])
            failures += ~finished & (~valid | (is_clue & mismatched.any(axis=-1)))
            own = bounds[batch, seat]
            after = slots[None, :] + (slots[None, :] >= move[:, None] % hand)
            shifted = own[batch[:, None], after.clip(max=hand - 1)] | (after >= hand)[..., None, None]
            bounds = jnp.where(is_clue[:, None, None, None, None], updated, bounds.at[batch, seat].set(shifted))
            ready = jax.vmap(lambda row: public_view(row)[1])(current)
            recent = jnp.where(is_clue[:, None, None], ready, recent)
            elapsed = jnp.where(is_clue, 1, elapsed + 1)
            rows, state = next_rows, next_state
            if last_turn_risk:
                board = env.hands_n_feats + env.deck_size - seats * hand
                deck_empty = ~rows[env.agents[0]][:, env.hands_n_feats:board].any(axis=1)
                final_turns = jnp.where(final_turns >= 0, (final_turns - 1).clip(min=0),
                                        jnp.where(deck_empty, seats, -1))
            close = ~finished & done["__all__"]
            return (rows, state, bounds, recent, elapsed, finished | close, jnp.where(close, state.score, scores),
                    jnp.where(close, state.out_of_lives, fused), failures, final_turns, t + 1)

        return jax.lax.while_loop(lambda c: (~c[5]).any() & (c[-1] < MAX_TURNS), turn, initial)[5:9]

    return run


def evaluate(run, decks, settings, models=None):
    weights = np.repeat(np.asarray(settings, dtype=np.float32), len(decks), axis=0)
    rows = np.tile(decks, (len(settings), 1, 1))
    if models is None:
        models = np.empty((len(settings), 0), dtype=np.float32)
    networks = np.repeat(np.asarray(models, dtype=np.float32), len(decks), axis=0)
    done, points, fused, failures = jax.device_get(run(rows, weights, networks))
    if not done.all() or failures.any() or (points[fused] != 0).any():
        raise ValueError(("Game or broadcast invariant failed", int((~done).sum()), int(failures.sum())))
    return points.reshape(len(settings), len(decks)), fused.reshape(len(settings), len(decks))


def tune(run, incumbent, validation, players, seed, generations):
    lower = np.array((.2, .3, .5, -3., -2., -.8, .5, .2, -.5, -2., -.5, 0.))
    upper = np.array((9., 1., 1., 7., 2., .8, 9., 16., .6, 5., 6., 1.2))
    spread = np.array((1.4, .12, .08, 2., 1.15, .21, 1.5, 2.6, .24, 1.5, 1.1, .19))
    rng = np.random.default_rng(seed)
    elites = incumbent[None, :]
    selected, selected_score = incumbent, -1.
    for generation in range(generations):
        perturb = rng.normal(size=(28, len(incumbent))) * spread * max(.22, .96 ** generation)
        parents = elites[rng.integers(len(elites), size=len(perturb))]
        candidates = np.vstack((incumbent, selected, elites[0], (parents + perturb).clip(lower, upper)))
        train = seeded_decks(players, 112, seed + 3 + generation, "train")
        points, fused = evaluate(run, train, candidates)
        score = points.mean(axis=1) - fused.mean(axis=1)
        elites = candidates[np.argsort(score)[-4:][::-1]]
        nominees = np.vstack((incumbent, selected, elites))
        points, fused = evaluate(run, validation, nominees)
        score = points.mean(axis=1) - fused.mean(axis=1)
        winner = int(score.argmax())
        if score[winner] > selected_score:
            selected, selected_score = nominees[winner], float(score[winner])
        print(json.dumps({"generation": generation, "validation": summarize(points[winner], fused[winner]),
                          "settings": selected.tolist()}), flush=True)
    return selected, selected_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--players", type=int, choices=(3, 4), default=4)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--test-seed", type=int, required=True)
    parser.add_argument("--generations", type=int, default=28)
    parser.add_argument("--validation-deals", type=int, default=384)
    parser.add_argument("--test-deals", type=int, default=1024)
    parser.add_argument("--per-deal", action="store_true", help="Include test scores in physical deal order")
    parser.add_argument("--expanded-clues", action="store_true", help="Tune a code with extra public clue symbols")
    parser.add_argument("--infer-unplayable", action="store_true", help="Deduce unplayable cards from nonplay recommendations")
    parser.add_argument("--infer-play-order", action="store_true", help="Deduce which plays the sender ruled out in ranking")
    parser.add_argument("--last-turn-risk", action="store_true", help="Try any possible play on the last turn with a spare fuse")
    frozen = parser.add_mutually_exclusive_group()
    frozen.add_argument("--settings", type=Path, help="Evaluate frozen rule weights on new decks")
    frozen.add_argument("--network", type=Path, help="Evaluate a frozen neural score adjustment on new decks")
    args = parser.parse_args()
    if args.output.exists() or min(args.seed, args.test_seed) < 0:
        parser.error("Use nonnegative seeds and a new output path")
    if min(args.generations, args.validation_deals, args.test_deals) < 1:
        parser.error("Choose positive trial dimensions")
    frozen_model = args.settings or args.network
    if frozen_model and (args.expanded_clues or args.infer_unplayable or args.infer_play_order):
        parser.error("The frozen checkpoint specifies its clue code")
    settings = json.loads(frozen_model.read_text()) if frozen_model else {}
    expanded = settings.get("expanded_clues", args.expanded_clues)
    infer_unplayable = settings.get("infer_unplayable", args.infer_unplayable)
    infer_play_order = settings.get("infer_play_order", args.infer_play_order)
    if not all(type(flag) is bool for flag in (expanded, infer_unplayable, infer_play_order)):
        parser.error("Clue interpretation settings must be boolean")
    run = simulator(args.players, learned=bool(args.network), expanded_clues=expanded,
                    infer_unplayable=infer_unplayable, infer_play_order=infer_play_order,
                    last_turn_risk=args.last_turn_risk)
    incumbent = np.asarray(DEFAULT_WEIGHTS, dtype=np.float32)
    models = None
    if args.settings:
        selected = np.asarray(settings["settings"], dtype=np.float32)
        if (settings.get("players", args.players) != args.players or selected.shape != incumbent.shape
                or not np.isfinite(selected).all()):
            parser.error("The report must match the player count and contain a finite value for each weight")
        selected_score = None
    elif args.network:
        network = np.asarray(settings["network"], dtype=np.float32)
        selected = np.asarray(settings["rule_weights"], dtype=np.float32)
        if (settings.get("players") != args.players or selected.shape != incumbent.shape
                or network.shape != (RESIDUAL_SIZE,) or not np.isfinite(selected).all()
                or not np.isfinite(network).all()):
            parser.error("The network must match the player count and contain finite rule and model weights")
        incumbent = selected
        models = np.stack((np.zeros_like(network), network))
        selected_score = None
    else:
        validation = seeded_decks(args.players, args.validation_deals, args.seed, "validation")
        selected, selected_score = tune(run, incumbent, validation, args.players, args.seed, args.generations)
    decks = seeded_decks(args.players, args.test_deals, args.test_seed, "test")
    points, fused = evaluate(run, decks, [incumbent, selected], models)
    report = {"players": args.players, "expanded_clues": expanded, "last_turn_risk": args.last_turn_risk,
              "infer_unplayable": infer_unplayable,
              "infer_play_order": infer_play_order,
              "weight_names": WEIGHT_NAMES, "settings": selected.tolist(),
              "seed": args.test_seed, "validation_objective": selected_score,
              "deck_sha256": sha256(decks.tobytes()).hexdigest(), "baseline": summarize(points[0], fused[0]),
              "test": summarize(points[1], fused[1]), "paired_lift": paired_lift(points[1] - points[0], args.test_seed)}
    if args.network:
        report["network_sha256"] = sha256(args.network.read_bytes()).hexdigest()
    if args.per_deal:
        report["per_deal_scores"] = points.tolist()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key != "per_deal_scores"}), flush=True)


if __name__ == "__main__":
    main()
