"""Recurrent clipped policy optimization in touch-required Hanabi."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxmarl.environments.hanabi.hanabi import HanabiEnv

import multiplayer
from network import Policy, apply_actor, masked, load, save
from replay import actor, advance
from structured_multiplayer import StructuredPolicy, empty_history, reset_history, view_with_history


def legal_bits(env, state):
    mask = actor(jax.vmap(env.get_legal_moves)(state), state)
    return (mask[:, :20].astype(int) * (1 << jnp.arange(20))).sum(-1)


def current_observation(env, rows, state):
    return actor(rows, state) if env.num_agents == 2 else multiplayer.actor(env, rows, state)


def actor_view(env, obs, state, history):
    if history.shape[2]:
        return view_with_history(env, obs, state, history)
    return current_observation(env, obs, state), history


def action_mask(env, state):
    return legal_bits(env, state) if env.num_agents == 2 else multiplayer.legal_mask(env, state)


def mask_logits(env, logits, mask):
    return masked(logits, mask) if env.num_agents == 2 else multiplayer.masked_logits(logits, mask)


def turn_actions(env, state, seat, move):
    if env.num_agents == 2:
        return {"agent_0": jnp.where(seat == 0, move, 20), "agent_1": jnp.where(seat == 1, move, 20)}
    return multiplayer.actions(env, state, move)


def remaining_attainable_points(state):
    """Public upper bound on additional fireworks, using the first exhausted rank of each color."""
    discarded = state.discard_pile.sum(axis=1)
    exhausted = discarded >= jnp.array([3, 2, 2, 2, 1])
    ceilings = jnp.where(exhausted, jnp.arange(5), 5).min(axis=-1)
    return ceilings.sum(axis=-1) - state.score


def league_teams(key, batch, players, frequency, recurrent_count=0):
    from partner_styles import TRAINING_STYLES

    mix, learner, style = jax.random.split(key, 3)
    mixed = jax.random.bernoulli(mix, frequency, (batch, 1))
    learner_seat = jax.random.randint(learner, (batch, 1), 0, players)
    partners = jax.random.randint(style, (batch, players), 0, len(TRAINING_STYLES) + recurrent_count)
    return jnp.where(mixed & (jnp.arange(players) != learner_seat), partners, -1)


def partner_moves(env, view, style, legal):
    from partner_styles import TRAINING_STYLES, style_logits

    indices = style.clip(min=0, max=len(TRAINING_STYLES) - 1)
    scores = jax.vmap(lambda row, index: style_logits(row, env, index))(view[:, :env.obs_size], indices)
    return mask_logits(env, scores, legal).argmax(axis=-1)


def partner_turn(env, net, view, style, legal, memory, seat, frozen, anchor_index=-1):
    from partner_styles import TRAINING_STYLES

    move = partner_moves(env, view, style, legal)
    anchor_logits = jnp.zeros((len(seat), 0))
    if not frozen:
        return move, memory, anchor_logits
    rows = jnp.arange(len(seat))
    previous = memory[rows, seat]
    updated = previous
    for index, params in enumerate(frozen, start=len(TRAINING_STYLES)):
        selected = style == index
        hidden, logits, _ = net.apply({"params": params}, view, previous)
        move = jnp.where(selected, mask_logits(env, logits, legal).argmax(axis=-1), move)
        if index == anchor_index:
            anchor_logits = logits
            # Each learner seat can also maintain a shadow copy of the reference
            # actor's state. It advances from the same public observations.
            selected |= style < 0
        updated = jnp.where(selected[:, None], hidden, updated)
    return move, memory.at[rows, seat].set(updated), anchor_logits


def league_validation(env, net, decks, opponents=(), device=None):
    from partner_styles import TRAINING_STYLES

    names = (*TRAINING_STYLES, *(name for name, _ in opponents))
    frozen = tuple(params for _, params in opponents)
    seats = jnp.arange(env.num_agents)
    if env.num_agents == 2:
        # Evaluate every fixed family on the same deals in both seat orders.
        rotation = np.tile(np.arange(env.num_agents), len(decks))
        group_decks = np.repeat(decks, env.num_agents, axis=0)
        controls = [jnp.where(seats[None, :] == rotation[:, None], -1, i) for i in range(len(names))]
    else:
        offsets = (seats[None, :] - jnp.arange(len(decks))[:, None]) % env.num_agents
        controls = [jnp.where(offsets == 0, -1, i) for i in range(len(names))]
        controls.append(jnp.where(offsets == 0, -1, (offsets - 1) % len(names)))
        names += ("mixed",)
        group_decks = decks
    team_decks = np.tile(group_decks, (len(controls), 1, 1))
    teams = jnp.concatenate(controls)
    if device is not None:
        teams, frozen = jax.device_put((teams, frozen), device)
    run = jax.jit(lambda params: evaluate(env, net, params, team_decks, teams, frozen), device=device)

    def score(params, self_score):
        points, fuses, _, finished = jax.device_get(run(params))
        if not finished.all():
            raise ValueError("mixed validation exceeded the game turn bound")
        means = points.reshape(len(controls), len(group_decks)).mean(axis=1)
        if env.num_agents == 2:
            selection = .50 * self_score + .25 * means.mean() + .25 * means.min()
        else:
            selection = .75 * means.min() + .25 * self_score
        return {
            "mixed_scores": dict(zip(names, means.tolist())),
            "mixed_fuse_outs": fuses.reshape(len(controls), len(group_decks)).sum(axis=1).tolist(),
            "selection_score": float(selection),
        }

    return score


def evaluate(env, net, params, decks, teams=None, frozen=()):
    obs, state = jax.vmap(env.reset_from_deck_of_pairs)(decks)
    step = advance if env.num_agents == 2 else multiplayer.advance
    n = len(decks)
    def turn(carry):
        obs, state, history, hidden, partner_memory, finished, score, end, length = carry
        seat = state.cur_player_idx.argmax(1)
        view, history = actor_view(env, obs, state, history)
        hidden, logits, _ = apply_actor(net, params, view, hidden, seat)
        mask = action_mask(env, state)
        move = mask_logits(env, logits, mask).argmax(1)
        if teams is not None:
            style = teams[jnp.arange(n), seat]
            partner, partner_memory, _ = partner_turn(env, net, view, style, mask, partner_memory, seat, frozen)
            move = jnp.where(style < 0, move, partner)
        obs, state, _, done, _ = step(env, state, move)
        close = ~finished & done["__all__"]
        return (obs, state, history, hidden, partner_memory, finished | close, jnp.where(close, state.score, score),
                jnp.where(close, state.out_of_lives.astype(int), end), length + (~finished))
    history = empty_history(env, n, getattr(net, "use_history", False), getattr(net, "include_own_event", False),
                            getattr(net, "event_snapshots", False))
    partner_memory = jnp.zeros((n, env.num_agents, net.width if frozen else 0))
    initial = (obs, state, history, jnp.zeros((n, env.num_agents, net.width)), partner_memory, jnp.zeros(n, bool),
               jnp.zeros(n, int), jnp.zeros(n, int), jnp.zeros(n, int))
    _, _, _, _, _, finished, scores, fuses, lengths = jax.lax.while_loop(
        lambda c: (~c[5]).any() & (c[8].max() < 128), turn, initial)
    return scores, fuses, lengths, finished


def optimize(env, net, optimizer, cfg, deck_pool=None, frozen=()):
    n, horizon = cfg.envs, cfg.steps
    step_all = jax.vmap(env.step)
    use_partners = bool(cfg.partner_fraction)
    anchor_index = cfg.anchor_index
    def rollout(params, carry):
        def act(carry, _):
            key, obs, state, history, teams, partner_memory, hidden = carry
            key, sampling, reset = jax.random.split(key, 3)
            seat = state.cur_player_idx.argmax(1)
            features, history = actor_view(env, obs, state, history)
            mask = action_mask(env, state)
            hidden, logits, value = apply_actor(net, params, features, hidden, seat)
            log_probs = jax.nn.log_softmax(mask_logits(env, logits, mask))
            move = jax.random.categorical(sampling, log_probs).astype(int)
            if use_partners:
                style = teams[jnp.arange(n), seat]
                learning = style < 0
                partner, partner_memory, anchor_logits = partner_turn(
                    env, net, features, style, mask, partner_memory, seat, frozen, anchor_index,
                )
                move = jnp.where(learning, move, partner)
            prob = jnp.take_along_axis(log_probs, move[:, None], axis=1)[:, 0]
            actions = turn_actions(env, state, seat, move)
            if deck_pool is None:
                obs2, state2, rewards, end, _ = step_all(jax.random.split(reset, n), state, actions)
            else:
                obs2, state2, rewards, end, _ = jax.vmap(env.step_env)(jax.random.split(reset, n), state, actions)
                draw, shuffle, mixture = jax.random.split(reset, 3)
                pool_decks = deck_pool[jax.random.randint(draw, (n,), 0, len(deck_pool))]
                # Shuffling a complete physical deck restores the uniform distribution.
                fresh_decks = jax.vmap(jax.random.permutation)(jax.random.split(shuffle, n), pool_decks)
                fixed = jax.random.bernoulli(mixture, cfg.pool_fraction, (n, 1, 1))
                reset_obs, reset_state = jax.vmap(env.reset_from_deck_of_pairs)(jnp.where(fixed, pool_decks, fresh_decks))
                def restart(new, continuing):
                    shape = (n,) + (1,) * (new.ndim - 1)
                    return jnp.where(end["__all__"].reshape(shape), new, continuing)
                obs2, state2 = jax.tree.map(restart, (reset_obs, reset_state), (obs2, state2))
            done, reward = end["__all__"], rewards["__all__"]
            score = jnp.where(done, state.score + reward, 0)
            if cfg.ceiling_shaping:
                # Terminal potential must be zero even when step_all returns a reset state.
                now = remaining_attainable_points(state)
                next_value = jnp.where(done, 0, remaining_attainable_points(state2))
                reward = reward + cfg.ceiling_shaping * (cfg.gamma * next_value - now)
            next_hidden = jnp.where(done[:, None, None], 0, hidden)
            transition = (features.astype(jnp.float16), mask, seat, move, prob, value, reward, done, score)
            if cfg.belief_loss:
                # The simulator supplies labels only after the actor has chosen its move.
                cards = state.player_hands[jnp.arange(n), seat].reshape(n, 5, 25)
                labels = jnp.where(cards.any(-1), cards.argmax(-1), 25)
                transition += (labels.astype(jnp.uint8),)
            if use_partners:
                if anchor_index >= 0:
                    compatible = ((teams < 0) | (teams == anchor_index)).all(axis=-1)
                    transition += (anchor_logits.astype(jnp.float16), compatible & learning)
                transition += (learning,)
                fresh_teams = league_teams(
                    jax.random.fold_in(reset, 147), n, env.num_agents, cfg.partner_fraction, len(frozen),
                )
                teams = jnp.where(done[:, None], fresh_teams, teams)
                partner_memory = jnp.where(done[:, None, None], 0, partner_memory)
            return (key, obs2, state2, reset_history(history, done), teams, partner_memory, next_hidden), transition
        initial_hidden = carry[-1]
        carry, batch = jax.lax.scan(act, carry, None, length=horizon)
        _, obs, state, history, _, _, hidden = carry
        view, _ = actor_view(env, obs, state, history)
        _, _, bootstrap = apply_actor(net, params, view, hidden, state.cur_player_idx.argmax(1))
        def estimate(acc, transition):
            advantage, successor = acc
            reward, value, finished = transition
            discount = cfg.gamma * (1 - finished.astype(jnp.float32))
            delta = reward + discount * successor - value
            advantage = delta + discount * cfg.gae * advantage
            return (advantage, value), advantage
        _, adv = jax.lax.scan(estimate, (jnp.zeros(n), bootstrap), (batch[6], batch[5], batch[7]), reverse=True)
        targets = adv + batch[5]
        return carry, initial_hidden, batch, adv, targets

    def loss(params, h0, batch, advantage, target):
        def step(hidden, transition):
            obs, mask, seat, move, done = transition[:5]
            hidden, logits, value = apply_actor(net, params, obs, hidden, seat)
            log_probs = jax.nn.log_softmax(mask_logits(env, logits, mask))
            chosen = jnp.take_along_axis(log_probs, move[:, None], 1)[:, 0]
            entropy = -(jnp.exp(log_probs) * log_probs).sum(-1)
            predictions = (chosen, value, entropy)
            if cfg.belief_loss:
                labels = transition[5]
                memory = hidden[jnp.arange(len(seat)), seat]
                head = params["auxiliary_belief"]
                prediction = (memory @ head["kernel"] + head["bias"]).reshape(-1, 5, 25)
                literal = obs[:, 308:483].reshape(-1, 5, 35)[:, :, :25]
                prediction = jnp.where(literal > 0, prediction, -1.e9)
                ce = optax.softmax_cross_entropy_with_integer_labels(prediction, jnp.minimum(labels, 24))
                valid = labels < 25
                predictions += ((ce * valid).sum() / jnp.maximum(1, valid.sum()),)
            if anchor_index >= 0:
                predictions += (log_probs,)
            return jnp.where(done[:, None, None], 0, hidden), predictions
        inputs = (batch[0], batch[1], batch[2], batch[3], batch[7])
        if cfg.belief_loss:
            inputs += (batch[9],)
        _, outputs = jax.lax.scan(step, h0, inputs)
        log_prob, value, entropy = outputs[:3]
        if use_partners:
            learning = batch[-1]
            count = jnp.maximum(1, learning.sum())
            mean = (advantage * learning).sum() / count
            variance = ((advantage - mean) ** 2 * learning).sum() / count
            advantage = (advantage - mean) / (jnp.sqrt(variance) + 1e-8)
            ratio = jnp.exp(jnp.where(learning, log_prob - batch[4], 0))
            gain = jnp.minimum(ratio * advantage, jnp.clip(ratio, .8, 1.2) * advantage)
            policy = -(gain * learning).sum() / count
            policy_entropy = (entropy * learning).sum() / count
        else:
            ratio = jnp.exp(log_prob - batch[4])
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
            policy = -jnp.minimum(ratio * advantage, jnp.clip(ratio, .8, 1.2) * advantage).mean()
            policy_entropy = entropy.mean()
        vloss = ((value - target) ** 2).mean()
        objective = policy + .25 * vloss - cfg.entropy * policy_entropy
        if cfg.belief_loss:
            objective += cfg.belief_loss * outputs[3].mean()
        if anchor_index >= 0:
            reference = jax.vmap(lambda logits, mask: mask_logits(env, logits, mask))(
                batch[-3].astype(jnp.float32), batch[1],
            )
            reference = jax.nn.log_softmax(reference)
            kl = (jnp.exp(reference) * (reference - outputs[-1])).sum(axis=-1)
            compatible = batch[-2]
            objective += cfg.anchor_weight * (kl * compatible).sum() / jnp.maximum(1, compatible.sum())
        return objective

    def update(train, _):
        params, opt, carry, key = train
        carry, h0, batch, adv, targets = rollout(params, carry)
        def epoch(pair, _):
            params, opt, key = pair
            key, shuffle = jax.random.split(key)
            groups = jax.random.permutation(shuffle, n).reshape(cfg.minibatches, -1)
            def mini(pair, group):
                params, opt = pair
                samples = jax.tree.map(lambda x: x[:, group], batch)
                grad = jax.grad(loss)(params, h0[group], samples, adv[:, group], targets[:, group])
                updates, opt = optimizer.update(grad, opt, params)
                return (optax.apply_updates(params, updates), opt), None
            (params, opt), _ = jax.lax.scan(mini, (params, opt), groups)
            return (params, opt, key), None
        (params, opt, key), _ = jax.lax.scan(epoch, (params, opt, key), None, length=cfg.epochs)
        return (params, opt, carry, key), jnp.array([batch[7].sum(), batch[8].sum()])
    return jax.jit(lambda train: jax.lax.scan(update, train, None, length=cfg.interval))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path); p.add_argument("--decks", type=Path)
    p.add_argument("--players", type=int, choices=(2, 3, 4), default=2)
    p.add_argument("--validation-deals", type=int, default=256, help="Generated validation decks when --decks is omitted")
    p.add_argument("--validation-seed", type=int, default=7319)
    p.add_argument("--validation-on-cpu", action="store_true",
                   help="Run validation on CPU while keeping training on the selected backend")
    p.add_argument("--public-prior", type=float, default=0., help="Use a literal prior and protect uncertain plays")
    p.add_argument("--architecture", choices=("flat", "moves", "history"), default="flat")
    p.add_argument("--priority-prior", type=float, default=0., help="Scale of the structured priority-clue prior")
    p.add_argument("--fuse-guard", action="store_true", help="Require literal certainty when playing on the last fuse")
    p.add_argument("--clue-guard", action="store_true", help="Penalize potentially misleading clues")
    p.add_argument("--playability", action="store_true", help="Load a model that has a trained playability head")
    p.add_argument("--include-own-event", action="store_true", help="Include the previous own move in public history")
    p.add_argument("--event-snapshots", action="store_true", help="Include visible tables after historical events")
    p.add_argument("--play-threshold", type=float, default=0., help="Require this probability for an uncertain play")
    teachers = p.add_mutually_exclusive_group()
    teachers.add_argument("--tempo-teacher", type=Path, help="Use tuned direct-clue weights as the priority prior")
    teachers.add_argument("--focus-teacher", type=Path, help="Use tuned convention weights as the priority prior")
    p.add_argument("--partner-fraction", type=float, default=0.,
                   help="Fraction of training games with one learner seat and independently sampled partners")
    p.add_argument("--frozen-partner", action="append", default=[], metavar="NAME=CHECKPOINT",
                   help="Add a fixed recurrent checkpoint to the two-player training roster")
    p.add_argument("--self-play-anchor", metavar="NAME",
                   help="Regularize toward this fixed policy in self-play or with that partner")
    p.add_argument("--anchor-weight", type=float, default=.2,
                   help="Weight on preserving the anchor's move distribution in compatible games")
    p.add_argument("--seed", type=int, default=131); p.add_argument("--start", type=Path)
    p.add_argument("--iterations", type=int, default=1000); p.add_argument("--interval", type=int, default=10)
    p.add_argument("--envs", type=int, default=256); p.add_argument("--steps", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3); p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--width", type=int, default=128); p.add_argument("--rate", type=float, default=.0003)
    p.add_argument("--gamma", type=float, default=.999); p.add_argument("--gae", type=float, default=.9)
    p.add_argument("--entropy", type=float, default=.05); p.add_argument("--evaluate-only", action="store_true")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--belief-loss", type=float, default=0., help="Auxiliary own-card loss on the actor memory during training")
    p.add_argument("--ceiling-shaping", type=float, default=0.,
                   help="Potential based on the remaining achievable stack height")
    p.add_argument("--training-pool", type=Path, help="Fixed training-only decks for resetting some games")
    p.add_argument("--pool-fraction", type=float, default=.4)
    args = p.parse_args()
    if not 0 <= args.pool_fraction <= 1:
        p.error("pool-fraction must be within [0, 1]")
    if not 0. <= args.ceiling_shaping <= 1.:
        p.error("ceiling-shaping must be in [0, 1]")
    if not np.isfinite(args.belief_loss) or args.belief_loss < 0:
        p.error("belief-loss must be finite and nonnegative")
    if args.players == 2 and args.decks is None:
        p.error("two-seat training requires --decks")
    if args.players != 2 and args.belief_loss:
        p.error("belief-loss is supported for two seats")
    if not 0 <= args.public_prior <= 1 or (args.public_prior and args.players == 2):
        p.error("Choose a public prior scale in [0, 1] for three or four players")
    if args.architecture != "flat" and (args.players == 2 or args.public_prior):
        p.error("Structured architectures require three or four players and do not use the literal prior")
    if (not 0 <= args.priority_prior <= 1
            or (args.architecture == "flat" and (args.priority_prior or args.fuse_guard or args.clue_guard))):
        p.error("Choose a priority prior scale in [0, 1] and use guards only with a structured architecture")
    if args.playability and (not args.start or args.architecture == "flat"):
        p.error("Playability requires starting from an existing structured checkpoint")
    if not 0. <= args.play_threshold <= 1. or (args.play_threshold and not args.playability):
        p.error("A play threshold between 0 and 1 requires a playability head")
    if (args.include_own_event or args.event_snapshots) and args.architecture != "history":
        p.error("Extra public events require the history architecture")
    tempo_weights = ()
    focus_weights = ()
    focus_rank_plays = 0
    if args.tempo_teacher:
        from tempo_teacher import WEIGHT_NAMES

        with args.tempo_teacher.open() as stream:
            teacher = json.load(stream)
        tempo_weights = tuple(teacher["weights"])
        if (not args.priority_prior or len(tempo_weights) != len(WEIGHT_NAMES)
                or teacher["players"] != args.players or teacher.get("policy", "tempo") != "tempo"
                or not np.isfinite(tempo_weights).all()):
            p.error("The tempo teacher must match the table size and provide finite weights and a positive prior scale")
    if args.focus_teacher:
        from focus_teacher import FOCUS_WEIGHT_NAMES

        teacher = json.loads(args.focus_teacher.read_text())
        focus_weights = tuple(teacher["weights"])
        focus_rank_plays = teacher.get("focus_rank_plays", 0)
        if (not args.priority_prior or args.architecture != "history" or teacher.get("policy") != "focus"
                or teacher["players"] != args.players or len(focus_weights) != len(FOCUS_WEIGHT_NAMES)
                or not np.isfinite(focus_weights).all() or type(focus_rank_plays) is not int
                or not 0 <= focus_rank_plays <= 2):
            p.error("The focus teacher must match the table size, provide finite weights, and use a positive history prior")
    if not 0 <= args.partner_fraction <= 1:
        p.error("Choose a partner fraction in [0, 1]")
    if args.frozen_partner and (args.players != 2 or not args.partner_fraction):
        p.error("Fixed recurrent partners require a two-player partner fraction")
    if not np.isfinite(args.anchor_weight) or args.anchor_weight < 0:
        p.error("Anchor weight must be finite and nonnegative")
    if args.decks is None and args.validation_deals < 1:
        p.error("validation-deals must be positive")
    if args.envs % args.minibatches or args.iterations % args.interval:
        p.error("envs must divide evenly into minibatches and iterations into intervals")
    env = HanabiEnv(num_agents=args.players, shuffle_player_order=False)
    net = Policy(args.width) if args.players == 2 else multiplayer.MultiplayerPolicy(args.width, env.num_moves - 1)
    if args.architecture != "flat":
        net = StructuredPolicy(
            env, args.width, prior_scale=args.priority_prior, fuse_guard=args.fuse_guard,
            use_history=args.architecture == "history", playability=args.playability,
            include_own_event=args.include_own_event, play_threshold=args.play_threshold,
            tempo_weights=tempo_weights, event_snapshots=args.event_snapshots, clue_guard=args.clue_guard,
            focus_weights=focus_weights, focus_rank_plays=focus_rank_plays,
        )
    if args.public_prior:
        from evaluate_multiplayer import guided_policy

        net = guided_policy(env, args.width, args.public_prior)
    key, init, reset, rollout = jax.random.split(jax.random.PRNGKey(args.seed), 4)
    initial_params = None
    if not args.start or args.players != 2:
        initial_params = net.init(init, jnp.zeros((1, getattr(net, "input_size", env.obs_size))),
                                  jnp.zeros((1, args.width)))["params"]
    params = load(args.start) if args.start else initial_params
    if args.start and args.players != 2:
        compatible = jax.tree.structure(params) == jax.tree.structure(initial_params)
        if not compatible or any(a.shape != b.shape for a, b in zip(jax.tree.leaves(params), jax.tree.leaves(initial_params))):
            p.error("checkpoint shapes do not match the requested player count and width")
    opponents = []
    frozen_metadata = {}
    args.anchor_index = -1
    if args.frozen_partner:
        from partner_styles import TRAINING_STYLES

        prototype = net.init(init, jnp.zeros((1, env.obs_size)), jnp.zeros((1, args.width)))["params"]
        expected = jax.tree.map(lambda value: value.shape, prototype)
        for argument in args.frozen_partner:
            name, separator, filename = argument.partition("=")
            if not separator or not name.isidentifier() or name in TRAINING_STYLES or name in frozen_metadata:
                p.error("Use NAME=CHECKPOINT with unique partner names")
            checkpoint = Path(filename).read_bytes()
            weights = load(BytesIO(checkpoint))
            if "auxiliary_belief" in weights:
                weights.pop("auxiliary_belief")
            if jax.tree.map(lambda value: value.shape, weights) != expected:
                p.error("Fixed partners must match the learner's recurrent network")
            opponents.append((name, weights))
            frozen_metadata[name] = hashlib.sha256(checkpoint).hexdigest()
    if args.self_play_anchor:
        from partner_styles import TRAINING_STYLES

        if args.self_play_anchor not in frozen_metadata:
            p.error("The self-play anchor must name a fixed partner")
        args.anchor_index = len(TRAINING_STYLES) + list(frozen_metadata).index(args.self_play_anchor)
    if args.start and args.ceiling_shaping:
        # A strong incumbent's predicted remaining score is near its attainable
        # remainder. Change only the value head's initial scale for the shifted target.
        value_head = "Dense_6" if args.players == 2 else ("Dense_3" if args.architecture == "flat" else "value")
        params[value_head] = jax.tree.map(lambda x: (1 - args.ceiling_shaping) * x, params[value_head])
    if args.belief_loss:
        if "auxiliary_belief" not in params:
            params["auxiliary_belief"] = {
                "kernel": jnp.zeros((args.width, 125)),
                "bias": jnp.zeros(125),
            }
    if args.decks is None:
        decks = multiplayer.seeded_decks(args.players, args.validation_deals, args.validation_seed)
    else:
        with np.load(args.decks, allow_pickle=False) as data:
            decks = data["decks"]
    if args.players != 2:
        decks = multiplayer.checked_decks(decks)
    evaluation_device = jax.devices("cpu")[0] if args.validation_on_cpu else None
    evalnet = jax.jit(lambda params, ds: evaluate(env, net, params, ds), device=evaluation_device)
    mixed_validation = (
        league_validation(env, net, decks, opponents, device=evaluation_device) if args.partner_fraction else None
    )
    args.output.mkdir(exist_ok=True, parents=True)
    def assess(params, iteration):
        if evaluation_device is not None:
            params = jax.device_put(params, evaluation_device)
        scores, fused, lengths, done = jax.device_get(evalnet(params, decks))
        if not done.all():
            raise ValueError("evaluation exceeded the game turn bound")
        record = {"iteration":iteration, "actions":iteration * args.envs * args.steps,
                  "deals":len(scores), "mean_score":float(scores.mean()), "perfect":int((scores == 25).sum()),
                  "fuses":int(fused.sum()), "mean_turns":float(lengths.mean())}
        if mixed_validation:
            record.update(mixed_validation(params, record["mean_score"]))
        print(json.dumps(record), flush=True)
        return record.get("selection_score", record["mean_score"]), record["mean_score"]
    best, best_self = assess(params, 0)
    if args.evaluate_only:
        return
    metadata = {k:v for k,v in vars(args).items() if not isinstance(v, Path) and k != "frozen_partner"}
    if frozen_metadata:
        metadata["frozen_partners"] = frozen_metadata
    metadata["initial_weights_sha256"] = hashlib.sha256(args.start.read_bytes()).hexdigest() if args.start else None
    metadata["evaluation_decks_sha256"] = hashlib.sha256(
        args.decks.read_bytes() if args.decks else decks.tobytes()
    ).hexdigest()
    metadata.update(
        architecture=("slot-recurrent-v1" if args.players == 2 else
                      "multiplayer-gru-v1" if args.architecture == "flat" else args.architecture),
        observation_size=int(getattr(net, "input_size", env.obs_size)),
        hand_size=env.hand_size,
        policy_actions=int(env.num_moves - 1),
        no_op=int(env.num_moves - 1),
        tempo_weights=tempo_weights,
        focus_weights=focus_weights,
        focus_rank_plays=focus_rank_plays,
    )
    if args.training_pool:
        metadata["training_pool_sha256"] = hashlib.sha256(args.training_pool.read_bytes()).hexdigest()
    metadata["updates_per_iteration"] = args.epochs * args.minibatches
    with (args.output / "settings.json").open("x") as f:
        json.dump(metadata, f, indent=2)
    save(args.output / "best.npz", params)
    if args.partner_fraction:
        save(args.output / "best-self.npz", params)
    opt = optax.chain(optax.clip_by_global_norm(.5), optax.adam(args.rate, eps=1e-5))
    obs, state = jax.vmap(env.reset)(jax.random.split(reset, args.envs))
    history = empty_history(env, args.envs, getattr(net, "use_history", False), getattr(net, "include_own_event", False),
                            getattr(net, "event_snapshots", False))
    frozen = tuple(weights for _, weights in opponents)
    teams = (league_teams(jax.random.fold_in(reset, 147), args.envs, env.num_agents, args.partner_fraction, len(frozen))
             if args.partner_fraction else jnp.empty((args.envs, 0), dtype=jnp.int32))
    partner_memory = jnp.zeros((args.envs, env.num_agents, args.width if frozen else 0))
    carry = (rollout, obs, state, history, teams, partner_memory, jnp.zeros((args.envs, env.num_agents, args.width)))
    train = (params, opt.init(params), carry, key)
    deck_pool = None
    if args.training_pool:
        with np.load(args.training_pool, allow_pickle=False) as data:
            pool = data["decks"]
        deck_pool = jnp.asarray(pool if args.players == 2 else multiplayer.checked_decks(pool))
    fitted = optimize(env, net, opt, args, deck_pool, frozen)
    for iteration in range(args.interval, args.iterations + 1, args.interval):
        start = time.monotonic()
        train, stats = fitted(train)
        n, score = np.array(stats).sum(axis=0)
        print(json.dumps({"iteration":iteration,"rollout_games":int(n),"sampled_mean":float(score / max(n, 1)),
                          "seconds":round(time.monotonic() - start, 2)}), flush=True)
        save(args.output / "latest.npz", train[0])
        score, self_score = assess(train[0], iteration)
        if score > best:
            save(args.output / "best.npz", train[0])
            best = score
        if args.partner_fraction and self_score > best_self:
            save(args.output / "best-self.npz", train[0])
            best_self = self_score
        if args.save_every and iteration % args.save_every == 0:
            save(args.output / f"iteration-{iteration}.npz", train[0])


if __name__ == "__main__":
    main()
