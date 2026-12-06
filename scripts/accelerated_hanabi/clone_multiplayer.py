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
from flax.errors import FlaxError
from jaxmarl.environments.hanabi.hanabi import HanabiEnv

from evaluate_multiplayer import heuristic_logits
from evaluate_multiplayer_league import load_candidate
from multiplayer import MultiplayerPolicy, actions, acting_agent, legal_mask, masked_logits, seeded_decks
from network import apply_actor, save
from optimize import evaluate, league_teams, league_validation, partner_moves
from structured_multiplayer import StructuredPolicy, empty_history, reset_history, view_with_history


def clone(env, net, optimizer, config, neural_teacher=None):
    step_all = jax.vmap(env.step)
    teacher = jax.vmap(lambda observation: heuristic_logits(observation, env, priority=config.teacher == "priority"))

    def collect(params, rollout, teacher_fraction):
        def step(carry, _):
            key, observations, state, history, teacher_state, teams, memory = carry
            key, sample, selection, reset = jax.random.split(key, 4)
            seat = acting_agent(state)
            view, history = view_with_history(env, observations, state, history)
            legal = legal_mask(env, state)
            memory, logits, _ = apply_actor(net, params, view, memory, seat)
            if neural_teacher is None:
                teach_move = masked_logits(teacher(view[:, :env.obs_size]), legal).argmax(axis=-1)
                target = teach_move
            else:
                teacher_net, teacher_params = neural_teacher
                teacher_history, teacher_memory = teacher_state
                teacher_view, teacher_history = view_with_history(env, observations, state, teacher_history)
                teacher_memory, teacher_logits, _ = apply_actor(
                    teacher_net, teacher_params, teacher_view, teacher_memory, seat,
                )
                teacher_logits = jnp.where(legal, teacher_logits, -jnp.inf)
                teach_move = teacher_logits.argmax(axis=-1)
                target = jax.nn.softmax(teacher_logits, axis=-1)
            student = jax.random.categorical(sample, masked_logits(logits, legal)).astype(int)
            move = jnp.where(jax.random.bernoulli(selection, teacher_fraction, teach_move.shape), teach_move, student)
            if config.partner_fraction:
                style = teams[jnp.arange(len(seat)), seat]
                learning = style < 0
                move = jnp.where(learning, move, partner_moves(env, view, style, legal))
            else:
                learning = jnp.ones(len(seat), dtype=bool)
            observations, state, _, done, _ = step_all(
                jax.random.split(reset, config.envs), state, actions(env, state, move),
            )
            ended = done["__all__"]
            if neural_teacher is not None:
                teacher_state = (reset_history(teacher_history, ended), jnp.where(ended[:, None, None], 0, teacher_memory))
            memory = jnp.where(ended[:, None, None], 0, memory)
            if config.partner_fraction:
                fresh = league_teams(jax.random.fold_in(reset, 147), config.envs, env.num_agents, config.partner_fraction)
                teams = jnp.where(ended[:, None], fresh, teams)
            transition = (view.astype(jnp.float16), legal, target, seat, ended, learning)
            return (key, observations, state, reset_history(history, ended), teacher_state, teams, memory), transition

        return jax.lax.scan(step, rollout, None, length=config.steps)

    def loss(params, initial_memory, transitions):
        def step(memory, transition):
            view, legal, target, seat, ended, learning = transition
            memory, logits, _ = apply_actor(net, params, view, memory, seat)
            logit = masked_logits(logits, legal)
            if neural_teacher is None:
                error = optax.softmax_cross_entropy_with_integer_labels(logit, target)
            else:
                error = optax.softmax_cross_entropy(logit, target)
            return jnp.where(ended[:, None, None], 0, memory), error * learning

        _, error = jax.lax.scan(step, initial_memory, transitions)
        return error.sum() / jnp.maximum(1, transitions[-1].sum())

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
    teachers = parser.add_mutually_exclusive_group()
    teachers.add_argument("--teacher", choices=("literal", "priority"), default="literal")
    teachers.add_argument("--teacher-model", type=Path, help="Directory containing settings.json and best.npz")
    parser.add_argument("--architecture", choices=("flat", "moves", "history"), default="flat")
    parser.add_argument("--fuse-guard", action="store_true")
    parser.add_argument("--priority-prior", type=float, default=0., help="Optional structured prior for the student")
    parser.add_argument("--partner-fraction", type=float, default=0.,
                        help="Fraction of games with one student seat and frozen synthetic partners")
    args = parser.parse_args()
    if min(args.envs, args.steps, args.minibatches, args.epochs, args.iterations, args.interval,
           args.width, args.validation_deals) < 1:
        parser.error("All dimensions, batch sizes, and iteration counts must be positive")
    if args.envs % args.minibatches or args.iterations % args.interval or args.warmup % args.interval:
        parser.error("Environments must divide into minibatches, and both iteration counts into intervals")
    if not 0 <= args.warmup <= args.iterations or not 0 <= args.teacher_fraction <= 1:
        parser.error("Warmup must fit inside the run and teacher fraction must be within [0, 1]")
    if not 0 <= args.priority_prior <= 1 or (args.architecture == "flat" and (args.priority_prior or args.fuse_guard)):
        parser.error("A priority prior in [0, 1] and the last-fuse guard require a structured architecture")
    if not 0 <= args.partner_fraction <= 1:
        parser.error("Partner fraction must be within [0, 1]")

    env = HanabiEnv(num_agents=args.players, shuffle_player_order=False)
    teacher_state, neural_teacher, provenance = None, None, None
    if args.teacher_model is not None:
        try:
            teacher, teacher_params, provenance = load_candidate(env, args.teacher_model)
        except (KeyError, OSError, TypeError, ValueError, FlaxError) as exc:
            parser.error(f"Could not load teacher model: {exc}")
        neural_teacher = (teacher, teacher_params)
        teacher_state = (
            empty_history(env, args.envs, getattr(teacher, "use_history", False),
                          getattr(teacher, "include_own_event", False), getattr(teacher, "event_snapshots", False)),
            jnp.zeros((args.envs, args.players, teacher.width)),
        )
    use_history = args.architecture == "history"
    net = (MultiplayerPolicy(args.width, env.num_moves - 1) if args.architecture == "flat"
           else StructuredPolicy(env, args.width, args.priority_prior, args.fuse_guard, use_history))
    key, init, reset, sampling = jax.random.split(jax.random.PRNGKey(args.seed), 4)
    params = net.init(init, jnp.zeros((1, getattr(net, "input_size", env.obs_size))), jnp.zeros((1, args.width)))["params"]
    optimizer = optax.chain(optax.clip_by_global_norm(.5), optax.adam(args.rate))
    obs, state = jax.vmap(env.reset)(jax.random.split(reset, args.envs))
    teams = (league_teams(jax.random.fold_in(reset, 147), args.envs, env.num_agents, args.partner_fraction)
             if args.partner_fraction else jnp.empty((args.envs, 0), dtype=jnp.int32))
    rollout = (sampling, obs, state, empty_history(env, args.envs, use_history),
               teacher_state, teams, jnp.zeros((args.envs, args.players, args.width)))
    train = (params, optimizer.init(params), rollout, key)
    fit = clone(env, net, optimizer, args, neural_teacher)
    decks = seeded_decks(args.players, args.validation_deals, args.validation_seed)
    validate = jax.jit(lambda weights: evaluate(env, net, weights, decks))
    mixed_validation = league_validation(env, net, decks) if args.partner_fraction else None

    settings = {key: value for key, value in vars(args).items() if key not in ("output", "teacher_model")}
    if provenance is not None:
        settings.update(teacher="neural", teacher_model=provenance)
    settings.update(validation_sha256=sha256(decks.tobytes()).hexdigest())
    args.output.mkdir(parents=True, exist_ok=True)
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
        if mixed_validation:
            record.update(mixed_validation(train[0], score))
            score = record["selection_score"]
        print(json.dumps(record), flush=True)
        if iteration and score > best:
            best = score
            save(args.output / "best.npz", train[0])
        if iteration:
            save(args.output / "latest.npz", train[0])


if __name__ == "__main__":
    main()
