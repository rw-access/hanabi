"""Warm-start a multiplayer Hanabi policy from a public-information teacher."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxmarl.environments.hanabi.hanabi import HanabiEnv

from evaluate_multiplayer import heuristic_logits
from multiplayer import MultiplayerPolicy, actions, actor, acting_agent, legal_mask, masked_logits, seeded_decks
from network import apply_actor, save
from optimize import evaluate


def clone(env, net, optimizer, config):
    step_all = jax.vmap(env.step)
    teacher = jax.vmap(lambda observation: heuristic_logits(observation, env, priority=False))

    def collect(params, rollout, teacher_fraction):
        def step(carry, _):
            key, observations, state, memory = carry
            key, sample, selection, reset = jax.random.split(key, 4)
            seat = acting_agent(state)
            view = actor(env, observations, state)
            legal = legal_mask(env, state)
            memory, logits, _ = apply_actor(net, params, view, memory, seat)
            target = masked_logits(teacher(view), legal).argmax(axis=-1)
            student = jax.random.categorical(sample, masked_logits(logits, legal)).astype(int)
            move = jnp.where(jax.random.bernoulli(selection, teacher_fraction, target.shape), target, student)
            observations, state, _, done, _ = step_all(
                jax.random.split(reset, config.envs), state, actions(env, state, move),
            )
            ended = done["__all__"]
            memory = jnp.where(ended[:, None, None], 0, memory)
            transition = (view.astype(jnp.float16), legal, target, seat, ended)
            return (key, observations, state, memory), transition

        return jax.lax.scan(step, rollout, None, length=config.steps)

    def loss(params, initial_memory, transitions):
        def step(memory, transition):
            view, legal, target, seat, ended = transition
            memory, logits, _ = apply_actor(net, params, view, memory, seat)
            logit = masked_logits(logits, legal)
            error = optax.softmax_cross_entropy_with_integer_labels(logit, target)
            return jnp.where(ended[:, None, None], 0, memory), error

        _, error = jax.lax.scan(step, initial_memory, transitions)
        return error.mean()

    def update(train, teacher_fraction):
        params, opt, rollout, key = train
        initial_memory = rollout[-1]
        rollout, transitions = collect(params, rollout, teacher_fraction)

        def epoch(carry, _):
            params, opt, key = carry
            key, shuffle = jax.random.split(key)
            groups = jax.random.permutation(shuffle, config.envs).reshape(config.minibatches, -1)

            def minibatch(pair, group):
                params, opt = pair
                examples = jax.tree.map(lambda array: array[:, group], transitions)
                value, gradient = jax.value_and_grad(loss)(params, initial_memory[group], examples)
                updates, opt = optimizer.update(gradient, opt, params)
                return (optax.apply_updates(params, updates), opt), value

            (params, opt), values = jax.lax.scan(minibatch, (params, opt), groups)
            return (params, opt, key), values.mean()

        (params, opt, key), values = jax.lax.scan(epoch, (params, opt, key), None, length=config.epochs)
        return (params, opt, rollout, key), values.mean()

    return jax.jit(lambda train, fraction: jax.lax.scan(
        lambda state, _: update(state, fraction), train, None, length=config.interval,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--players", type=int, choices=(3, 4), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--validation-seed", type=int, default=8612061)
    parser.add_argument("--validation-deals", type=int, default=256)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--minibatches", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--rate", type=float, default=.0006)
    parser.add_argument("--iterations", type=int, default=512)
    parser.add_argument("--interval", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=192, help="Use only teacher actions for this many iterations")
    parser.add_argument("--teacher-fraction", type=float, default=.85)
    args = parser.parse_args()
    if min(args.envs, args.steps, args.minibatches, args.epochs, args.iterations, args.interval,
           args.width, args.validation_deals) < 1:
        parser.error("All dimensions, batch sizes, and iteration counts must be positive")
    if args.envs % args.minibatches or args.iterations % args.interval or args.warmup % args.interval:
        parser.error("Environments must divide into minibatches, and both iteration counts into intervals")
    if not 0 <= args.warmup <= args.iterations or not 0 <= args.teacher_fraction <= 1:
        parser.error("Warmup must fit inside the run and teacher fraction must be within [0, 1]")

    args.output.mkdir(parents=True, exist_ok=True)
    env = HanabiEnv(num_agents=args.players, shuffle_player_order=False)
    net = MultiplayerPolicy(args.width, env.num_moves - 1)
    key, init, reset, sampling = jax.random.split(jax.random.PRNGKey(args.seed), 4)
    params = net.init(init, jnp.zeros((1, env.obs_size)), jnp.zeros((1, args.width)))["params"]
    optimizer = optax.chain(optax.clip_by_global_norm(.5), optax.adam(args.rate))
    obs, state = jax.vmap(env.reset)(jax.random.split(reset, args.envs))
    rollout = (sampling, obs, state, jnp.zeros((args.envs, args.players, args.width)))
    train = (params, optimizer.init(params), rollout, key)
    fit = clone(env, net, optimizer, args)
    decks = seeded_decks(args.players, args.validation_deals, args.validation_seed)
    validate = jax.jit(lambda weights: evaluate(env, net, weights, decks))

    settings = {key: value for key, value in vars(args).items() if key != "output"}
    settings.update(teacher="literal", validation_sha256=sha256(decks.tobytes()).hexdigest())
    with (args.output / "settings.json").open("x") as stream:
        json.dump(settings, stream, indent=2)

    best = -1.
    for iteration in range(0, args.iterations + 1, args.interval):
        record = {"iteration": iteration, "actions": iteration * args.envs * args.steps}
        if iteration:
            start = time.monotonic()
            fraction = jnp.asarray(1. if iteration <= args.warmup else args.teacher_fraction, dtype=jnp.float32)
            train, losses = fit(train, fraction)
            record.update(loss=float(np.asarray(losses).mean()), seconds=round(time.monotonic() - start, 2))
        scores, fuses, _, done = jax.device_get(validate(train[0]))
        if not done.all():
            raise RuntimeError("Validation did not finish every deal")
        score = float(scores.mean())
        record.update(mean_score=score, fuse_outs=int(fuses.sum()), perfect=int((scores == 25).sum()))
        print(json.dumps(record), flush=True)
        if iteration and score > best:
            best = score
            save(args.output / "best.npz", train[0])
        if iteration:
            save(args.output / "latest.npz", train[0])


if __name__ == "__main__":
    main()
