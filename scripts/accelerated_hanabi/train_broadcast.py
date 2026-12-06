"""Train a small neural move scorer while preserving the shared clue encoding."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from broadcast_teacher import RESIDUAL_INPUTS, RESIDUAL_SIZE, RESIDUAL_WIDTH, WEIGHT_NAMES, evaluate, simulator
from evaluate_multiplayer import paired_lift, summarize
from multiplayer import seeded_decks


def compare(run, decks, rule_weights, networks):
    return evaluate(run, decks, np.repeat(rule_weights[None, :], len(networks), axis=0), networks)


def train(run, rule_weights, zero, rng, validation, args, original):
    elites = original[None, :]
    accepted = original
    best = -1.
    for generation in range(args.generations):
        parents = elites[rng.integers(len(elites), size=24)]
        perturbations = rng.normal(0., max(.04, .22 * .97 ** generation), size=parents.shape)
        candidates = np.vstack((zero, accepted, elites[0], parents + perturbations)).astype(np.float32)
        decks = seeded_decks(args.players, 128, args.seed + generation, "train")
        points, fuses = compare(run, decks, rule_weights, candidates)
        objective = points.mean(axis=1) - fuses.mean(axis=1)
        elites = candidates[np.argsort(objective)[-4:][::-1]]
        choices = np.vstack((zero, accepted, elites))
        points, fuses = compare(run, validation, rule_weights, choices)
        objective = points.mean(axis=1) - fuses.mean(axis=1)
        eligible = fuses.sum(axis=1) <= fuses[0].sum()
        winner = int(np.where(eligible, objective, -np.inf).argmax())
        if objective[winner] >= best:
            accepted, best = choices[winner].copy(), float(objective[winner])
        print(json.dumps({"generation": generation, "baseline": summarize(points[0], fuses[0]),
                          "selected": summarize(points[winner], fuses[winner])}), flush=True)
    return accepted


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("teacher", type=Path, help="Report containing the frozen rule weights")
    cli.add_argument("output", type=Path)
    cli.add_argument("--players", type=int, choices=(3, 4), default=4)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--test-seed", type=int, required=True)
    cli.add_argument("--generations", type=int, default=32)
    cli.add_argument("--validation-deals", type=int, default=384)
    cli.add_argument("--test-deals", type=int, default=1024)
    cli.add_argument("--start", type=Path, help="Continue from a network with the same frozen rule weights")
    args = cli.parse_args()
    if (args.output.exists() or min(args.generations, args.test_deals, args.validation_deals) < 1
            or min(args.seed, args.test_seed) < 0):
        cli.error("Use a new output path, nonnegative seeds, and positive trial dimensions")
    teacher = json.loads(args.teacher.read_text())
    weights = np.asarray(teacher["settings"], dtype=np.float32)
    expanded = teacher.get("expanded_clues", False)
    infer_unplayable = teacher.get("infer_unplayable", False)
    infer_play_order = teacher.get("infer_play_order", False)
    if (teacher.get("players", args.players) != args.players or weights.shape != (len(WEIGHT_NAMES),)
            or not np.isfinite(weights).all() or not all(type(flag) is bool
                                                       for flag in (expanded, infer_unplayable, infer_play_order))):
        cli.error("The teacher requires matching player count and finite named weights")

    run = simulator(args.players, learned=True, expanded_clues=expanded, infer_unplayable=infer_unplayable,
                    infer_play_order=infer_play_order)
    rng = np.random.default_rng(args.seed)
    zero = np.zeros(RESIDUAL_SIZE, dtype=np.float32)
    if args.start:
        checkpoint = json.loads(args.start.read_text())
        initial = np.asarray(checkpoint["network"], dtype=np.float32)
        if (checkpoint.get("players") != args.players or initial.shape != zero.shape or not np.isfinite(initial).all()
                or checkpoint.get("expanded_clues", False) is not expanded
                or checkpoint.get("infer_unplayable", False) is not infer_unplayable
                or checkpoint.get("infer_play_order", False) is not infer_play_order
                or not np.array_equal(weights, np.asarray(checkpoint["rule_weights"], dtype=np.float32))):
            cli.error("Starting weights must match the player count, model shape, and frozen rules")
    else:
        initial = zero.copy()
        # Nonzero hidden features let evolution explore while the zero head preserves the initial policy.
        hidden_weights = RESIDUAL_INPUTS * RESIDUAL_WIDTH
        initial[:hidden_weights] = rng.normal(0., .2, hidden_weights)
    validation = seeded_decks(args.players, args.validation_deals, args.seed, "validation")
    selected = train(run, weights, zero, rng, validation, args, initial)
    test = seeded_decks(args.players, args.test_deals, args.test_seed, "test")
    candidates = (zero, selected, initial) if args.start else (zero, selected)
    points, fused = compare(run, test, weights, np.stack(candidates))
    result = {"parameters": int(selected.size), "players": args.players, "expanded_clues": expanded,
              "infer_unplayable": infer_unplayable, "infer_play_order": infer_play_order,
              "rule_weights": weights.tolist(),
              "network": selected.tolist(), "seed": args.seed, "test_seed": args.test_seed,
              "deck_sha256": sha256(test.tobytes()).hexdigest(),
              "baseline": summarize(points[0], fused[0]), "trained": summarize(points[1], fused[1]),
              "paired_lift": paired_lift(points[1] - points[0], args.test_seed)}
    if args.start:
        result["starting_network"] = summarize(points[2], fused[2])
        result["paired_lift_over_start"] = paired_lift(points[1] - points[2], args.test_seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key != "network"}), flush=True)


if __name__ == "__main__":
    main()
