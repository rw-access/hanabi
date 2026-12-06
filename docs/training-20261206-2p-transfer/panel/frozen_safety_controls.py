"""Compare small public-information move guards on familiar validation partners."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from hanabi.accelerated import AcceleratedPolicy, move_id, observation
from hanabi.beliefs import hand_beliefs, identity_weights
from hanabi.bots import choose
from hanabi.evaluate import deal_seeds
from hanabi.game import COLORS, COPIES, Game


@dataclass(frozen=True)
class RecurrentGuard:
    actor: AcceleratedPolicy
    rule: str
    clue_penalty: float = 0

    def initial_state(self):
        return self.actor.initial_state()

    def step(self, view, previous):
        logits, memory = self.actor.predict(observation(view), previous)
        legal = sorted(view["legal"], key=move_id)
        if self.clue_penalty:
            danger = clue_risks(view)
            for move in legal:
                if move["type"] == "hint":
                    logits[move_id(move)] -= self.clue_penalty * danger[move_id(move)]
        if self.rule != "none":
            current_best = max(legal, key=lambda move: logits[move_id(move)])
            if current_best["type"] == "play":
                beliefs = [identity_weights(slot) for slot in hand_beliefs(view)]
                possible = [sum(p for (suit, rank), p in slot.items() if view["fireworks"][suit] + 1 == rank)
                            for slot in beliefs]
                threshold = 1 - 1e-9 if view["lives"] == 1 else (1e-9 if self.rule == "public" else 0)
                safe = [move for move in legal if move["type"] != "play" or possible[move["index"]] >= threshold]
                legal = safe or legal
        return max(legal, key=lambda move: logits[move_id(move)]), memory


def clue_risks(view):
    """Count false play focuses the recipient cannot rule out under a literal reading."""
    lost = Counter((card["color"], card["rank"]) for card in view["discard"])
    playable = {(color, height + 1) for color, height in view["fireworks"].items()
                if height < 5 and lost[color, height + 1] < COPIES[height + 1]}
    possible_copies = {(color, rank) for color, height in view["fireworks"].items()
                       for rank in range(1, 6) if lost[color, rank] + (rank <= height) < COPIES[rank]}
    rows = np.zeros(20, dtype=np.float32)
    for move in view["legal"]:
        if move["type"] != "hint":
            continue
        kind = int(move["kind"] == "rank")
        value = move["value"]
        for card in view["partner"]:
            if card[move["kind"]] != value or (card["color"], card["rank"]) in playable:
                continue
            knowledge = card["knowledge"]
            possible = [(color, rank) for color in knowledge["colors"] for rank in knowledge["ranks"]
                        if (color, rank) in possible_copies and (color, rank)[kind] == value]
            if possible:
                rows[move_id(move)] += sum(identity in playable for identity in possible) / len(possible)
    return rows


class Heuristic:
    def __init__(self, name):
        self.name = name

    def initial_state(self):
        return None

    def step(self, view, state):
        return choose(view, self.name), state


def initialize(actor, opponent, mode):
    global players, partners
    base = AcceleratedPolicy.load(actor)
    plans = (
        ("raw", "none", 0), ("casual", "last", 0), ("impossible", "public", 0),
        ("clearer-clues", "public", 1.5), ("stronger-clues", "public", 3.),
    )
    players = {name: RecurrentGuard(base, rule, penalty) for name, rule, penalty in plans
               if mode == "all" or name in ("casual", mode)}
    partners = {"twin": base, "independent": AcceleratedPolicy.load(opponent),
                **{name: Heuristic(name) for name in ("lantern", "group", "spark")}}


def play(seed, table):
    game = Game(seed)
    memory = [policy.initial_state() for policy in table]
    blinds = [0, 0]
    while not game.over and game.turn < 100:
        seat = game.current
        view = game.view(seat)
        action, memory[seat] = table[seat].step(view, memory[seat])
        game.apply(action)
        blinds[seat] += game.lives < view["lives"]
    if not game.over:
        raise ValueError("Game did not end")
    return game.score, game.end == "fuse", blinds


def games(seed):
    result = {}
    for name, first in players.items():
        result[name] = {pname: [play(seed, (first, second)), play(seed, (second, first))]
                        for pname, second in partners.items()}
        result[name]["self"] = [play(seed, (first, first))]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--independent", type=Path, required=True)
    parser.add_argument("--deals", type=int, default=128)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mode", default="all")
    args = parser.parse_args()
    seeds = [deal_seeds("validation", args.seed, i)[0] for i in range(args.deals)]
    with ProcessPoolExecutor(args.workers, initializer=initialize,
                             initargs=(args.actor, args.independent, args.mode)) as pool:
        played = list(pool.map(games, seeds, chunksize=2))
    report = {"split": "validation", "seed": args.seed, "deals": args.deals, "results": {}}
    boot = np.random.default_rng(args.seed).integers(args.deals, size=(2000, args.deals))
    for name in played[0]:
        summary = report["results"][name] = {}
        for partner in played[0][name]:
            points = np.array([[score for score, _, _ in row[name][partner]] for row in played])
            original = np.array([[score for score, _, _ in row["casual"][partner]] for row in played])
            delta = (points - original).mean(axis=-1)
            summary[partner] = {
                "mean": float(points.mean()),
                "fuse_outs": sum(end for row in played for _, end, _ in row[name][partner]),
                "perfect": int((points == 25).sum()),
                "paired_vs_casual": [float(delta.mean()), *np.quantile(delta[boot].mean(axis=1), (.025, .975)).tolist()],
            }
            if partner != "self":
                summary[partner]["candidate_misplays"] = sum(
                    blinds[seat] for row in played for seat, (_, _, blinds) in enumerate(row[name][partner])
                )
                summary[partner]["partner_misplays"] = sum(
                    blinds[1 - seat] for row in played for seat, (_, _, blinds) in enumerate(row[name][partner])
                )
        print(json.dumps({"policy": name, **summary}), flush=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
