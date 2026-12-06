"""Recurrent clipped policy optimization in touch-required Hanabi self-play."""
import argparse
import hashlib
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


def legal_bits(env, state):
    mask = actor(jax.vmap(env.get_legal_moves)(state), state)
    return (mask[:, :20].astype(int) * (1 << jnp.arange(20))).sum(-1)


def current_observation(env, rows, state):
    return actor(rows, state) if env.num_agents == 2 else multiplayer.actor(env, rows, state)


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


def evaluate(env, net, params, decks):
    obs, state = jax.vmap(env.reset_from_deck_of_pairs)(decks)
    step = advance if env.num_agents == 2 else multiplayer.advance
    n = len(decks)
    def turn(carry):
        obs, state, hidden, finished, score, end, length = carry
        seat = state.cur_player_idx.argmax(1)
        view = current_observation(env, obs, state)
        hidden, logits, _ = apply_actor(net, params, view, hidden, seat)
        move = mask_logits(env, logits, action_mask(env, state)).argmax(1)
        obs, state, _, done, _ = step(env, state, move)
        close = ~finished & done["__all__"]
        return (obs, state, hidden, finished | close, jnp.where(close, state.score, score),
                jnp.where(close, state.out_of_lives.astype(int), end), length + (~finished))
    initial = (obs, state, jnp.zeros((n, env.num_agents, net.width)), jnp.zeros(n, bool),
               jnp.zeros(n, int), jnp.zeros(n, int), jnp.zeros(n, int))
    _, _, _, finished, scores, fuses, lengths = jax.lax.while_loop(
        lambda c: (~c[3]).any() & (c[6].max() < 128), turn, initial)
    return scores, fuses, lengths, finished


def optimize(env, net, optimizer, cfg, deck_pool=None):
    n, horizon = cfg.envs, cfg.steps
    step_all = jax.vmap(env.step)
    def rollout(params, carry):
        def act(carry, _):
            key, obs, state, hidden = carry
            key, sampling, reset = jax.random.split(key, 3)
            seat = state.cur_player_idx.argmax(1)
            features = current_observation(env, obs, state)
            mask = action_mask(env, state)
            hidden, logits, value = apply_actor(net, params, features, hidden, seat)
            log_probs = jax.nn.log_softmax(mask_logits(env, logits, mask))
            move = jax.random.categorical(sampling, log_probs).astype(int)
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
            return (key, obs2, state2, next_hidden), transition
        initial_hidden = carry[-1]
        carry, batch = jax.lax.scan(act, carry, None, length=horizon)
        _, obs, state, hidden = carry
        view = current_observation(env, obs, state)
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
            return jnp.where(done[:, None, None], 0, hidden), predictions
        inputs = (batch[0], batch[1], batch[2], batch[3], batch[7])
        if cfg.belief_loss:
            inputs += (batch[9],)
        _, outputs = jax.lax.scan(step, h0, inputs)
        log_prob, value, entropy = outputs[:3]
        ratio = jnp.exp(log_prob - batch[4])
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        policy = -jnp.minimum(ratio * advantage, jnp.clip(ratio, .8, 1.2) * advantage).mean()
        vloss = ((value - target) ** 2).mean()
        objective = policy + .25 * vloss - cfg.entropy * entropy.mean()
        if cfg.belief_loss:
            objective += cfg.belief_loss * outputs[3].mean()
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
    p.add_argument("--public-prior", type=float, default=0., help="Use a literal prior and protect uncertain plays")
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
    if args.decks is None and args.validation_deals < 1:
        p.error("validation-deals must be positive")
    if args.envs % args.minibatches or args.iterations % args.interval:
        p.error("envs must divide evenly into minibatches and iterations into intervals")
    env = HanabiEnv(num_agents=args.players, shuffle_player_order=False)
    net = Policy(args.width) if args.players == 2 else multiplayer.MultiplayerPolicy(args.width, env.num_moves - 1)
    if args.public_prior:
        from evaluate_multiplayer import guided_policy

        net = guided_policy(env, args.width, args.public_prior)
    key, init, reset, rollout = jax.random.split(jax.random.PRNGKey(args.seed), 4)
    initial_params = None
    if not args.start or args.players != 2:
        initial_params = net.init(init, jnp.zeros((1, env.obs_size)), jnp.zeros((1, args.width)))["params"]
    params = load(args.start) if args.start else initial_params
    if args.start and args.players != 2:
        compatible = jax.tree.structure(params) == jax.tree.structure(initial_params)
        if not compatible or any(a.shape != b.shape for a, b in zip(jax.tree.leaves(params), jax.tree.leaves(initial_params))):
            p.error("checkpoint shapes do not match the requested player count and width")
    if args.start and args.ceiling_shaping:
        # A strong incumbent's predicted remaining score is near its attainable
        # remainder. Change only the value head's initial scale for the shifted target.
        value_head = "Dense_6" if args.players == 2 else "Dense_3"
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
    evalnet = jax.jit(lambda params, ds: evaluate(env, net, params, ds))
    args.output.mkdir(exist_ok=True, parents=True)
    def assess(params, iteration):
        scores, fused, lengths, done = jax.device_get(evalnet(params, decks))
        if not done.all():
            raise ValueError("evaluation exceeded the game turn bound")
        record = {"iteration":iteration, "actions":iteration * args.envs * args.steps,
                  "deals":len(scores), "mean_score":float(scores.mean()), "perfect":int((scores == 25).sum()),
                  "fuses":int(fused.sum()), "mean_turns":float(lengths.mean())}
        print(json.dumps(record), flush=True)
        return record["mean_score"]
    best = assess(params, 0)
    if args.evaluate_only:
        return
    metadata = {k:v for k,v in vars(args).items() if not isinstance(v, Path)}
    metadata["initial_weights_sha256"] = hashlib.sha256(args.start.read_bytes()).hexdigest() if args.start else None
    metadata["evaluation_decks_sha256"] = hashlib.sha256(
        args.decks.read_bytes() if args.decks else decks.tobytes()
    ).hexdigest()
    metadata.update(
        architecture="slot-recurrent-v1" if args.players == 2 else "multiplayer-gru-v1",
        observation_size=int(env.obs_size),
        hand_size=env.hand_size,
        policy_actions=int(env.num_moves - 1),
        no_op=int(env.num_moves - 1),
    )
    if args.training_pool:
        metadata["training_pool_sha256"] = hashlib.sha256(args.training_pool.read_bytes()).hexdigest()
    metadata["updates_per_iteration"] = args.epochs * args.minibatches
    with (args.output / "settings.json").open("x") as f:
        json.dump(metadata, f, indent=2)
    save(args.output / "best.npz", params)
    opt = optax.chain(optax.clip_by_global_norm(.5), optax.adam(args.rate, eps=1e-5))
    obs, state = jax.vmap(env.reset)(jax.random.split(reset, args.envs))
    carry = (rollout, obs, state, jnp.zeros((args.envs, env.num_agents, args.width)))
    train = (params, opt.init(params), carry, key)
    deck_pool = None
    if args.training_pool:
        with np.load(args.training_pool, allow_pickle=False) as data:
            pool = data["decks"]
        deck_pool = jnp.asarray(pool if args.players == 2 else multiplayer.checked_decks(pool))
    fitted = optimize(env, net, opt, args, deck_pool)
    for iteration in range(args.interval, args.iterations + 1, args.interval):
        start = time.monotonic()
        train, stats = fitted(train)
        n, score = np.array(stats).sum(axis=0)
        print(json.dumps({"iteration":iteration,"rollout_games":int(n),"sampled_mean":float(score / max(n, 1)),
                          "seconds":round(time.monotonic() - start, 2)}), flush=True)
        score = assess(train[0], iteration)
        if score > best:
            save(args.output / "best.npz", train[0])
            best = score
        if args.save_every and iteration % args.save_every == 0:
            save(args.output / f"iteration-{iteration}.npz", train[0])
        save(args.output / "latest.npz", train[0])


if __name__ == "__main__":
    main()
