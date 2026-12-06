"""Learn when an alternative to Group improves its eventual team score.

Fit from matched terminal continuations of synthetic Group games. Each training
root supplies one sampled hidden world. Inference requires just game.view(seat).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from math import fsum, isfinite, sqrt
from pathlib import Path
from random import Random

from .arena import MAX_TURNS
from .beliefs import hand_beliefs, identity_weights
from .bots import choose
from .game import Game
from .group_policy import (
    _chop, _identity, _known_play, _meaning, _narrow, _possibilities,
    _public_copies, _replay_marks,
)


FORMAT = "hanabi-group-clue-ranker-v1"
FEATURES = (
    "play", "discard", "color_clue", "rank_clue", "play_probability",
    "dead_probability", "critical_probability", "is_five", "safe_partner_play",
    "new_safe_partner_play", "honest_play_signal", "sets_up_next_rank",
    "saves_last_copy", "wasted_touch", "new_dead_paint", "new_live_paint",
    "partner_already_has_play", "information",
)
CONTEXT = ("always", "clues_low", "late", "countdown")
DIM = 1 + len(FEATURES) * len(CONTEXT)
ROOTS_PER_DEAL = 4


def _options(view, natural, flexible=False):
    """Return (move, features), keeping known plays and honest Group meanings."""
    if natural["type"] == "play":
        return []
    heights = view["fireworks"]
    playable = {(c, h + 1) for c, h in heights.items() if h < 5}
    copies = _public_copies(view)
    dead = {card for card in copies if card[1] <= heights[card[0]] or
            any(not copies[card[0], r] for r in range(heights[card[0]] + 1, card[1]))}
    critical = {card for card, count in copies.items() if count == 1 and card not in dead}

    own = [identity_weights(slot) for slot in (view.get("beliefs") or hand_beliefs(view))]
    partner = view["partner"]
    marks = _replay_marks(view["history"])[1 - view["seat"]]
    knowledge = [_possibilities(slot["knowledge"], copies) for slot in partner]
    partner_ready = any(_known_play(options, mark, playable)
                        for options, mark in zip(knowledge, marks))
    end = view["final_turns"]
    options = []
    for action in view["legal"]:
        kind = action["type"]
        is_natural = action == natural
        features = [0.0] * len(FEATURES)
        if kind == "hint":
            if end == 1 and not is_natural:
                continue
            touched = {i for i, card in enumerate(partner)
                       if card[action["kind"]] == action["value"]}
            narrowed = [_narrow(old, action, i in touched) for i, old in enumerate(knowledge)]
            safe = [i for i, after in enumerate(narrowed) if after and after <= playable]
            new_safe = [i for i in safe if not knowledge[i] <= playable]
            signal = saves = False
            if touched:
                focus, intended = _meaning(action, touched, marks, heights)
                identity = _identity(partner[focus])
                signal = intended is not None and identity in intended
                saves = intended is None and identity in critical and focus == _chop(marks)
                if not is_natural and intended and narrowed[focus] & intended and not signal:
                    continue
            if not is_natural and not (signal or saves or new_safe):
                continue
            features[2] = float(action["kind"] == "color")
            features[3] = float(action["kind"] == "rank")
            features[7] = float(any(partner[i]["rank"] == 5 for i in touched))
            features[8:11] = (len(safe), len(new_safe), float(signal))
            features[11] = sum(partner[i]["rank"] == heights[partner[i]["color"]] + 2
                               and _identity(partner[i]) not in dead for i in touched)
            features[12] = float(saves)
            features[13] = sum(marks[i].painted for i in touched)
            features[14] = sum(not marks[i].painted and _identity(partner[i]) in dead for i in touched)
            features[15] = sum(not marks[i].painted and _identity(partner[i]) not in dead for i in touched)
            features[16] = float(partner_ready)
            features[17] = sum(1 - len(after) / len(old) for old, after in zip(knowledge, narrowed) if old)
        else:
            weights = own[action["index"]]
            play_p = fsum(prob for card, prob in weights.items() if card in playable)
            dead_p = fsum(prob for card, prob in weights.items() if card in dead)
            if kind == "discard" and not is_natural and not flexible and not weights.keys() <= dead:
                continue
            explore_play = flexible and view["lives"] > 1 and play_p >= (.65 if view["lives"] == 3 else .85)
            if kind == "play" and not (explore_play or (end and view["lives"] > 1 and play_p > 0)):
                continue
            features[:2] = (float(kind == "play"), float(kind == "discard"))
            features[4:8] = (play_p, dead_p, fsum(prob for card, prob in weights.items() if card in critical),
                             fsum(prob for (_, rank), prob in weights.items() if rank == 5))
        options.append((action, features))
    return options


def _alternatives(view, natural, flexible=False):
    candidates = _options(view, natural, flexible)
    if not candidates:
        return []
    base = next(features for move, features in candidates if move == natural)
    context = (1, view["clues"] <= 2, view["remaining"] <= 8, view["final_turns"] is not None)
    alternatives = []
    for move, features in candidates:
        if move == natural:
            continue
        diff = [a - b for a, b in zip(features, base)]
        factors = [1.0] + [value * active for active in context for value in diff]
        alternatives.append((move, factors))
    return alternatives


@dataclass(frozen=True)
class ClueRanker:
    weights: tuple
    margin: float = 0.25
    flexible: bool = False

    @classmethod
    def load(cls, path, *, margin=None):
        with open(path) as source:
            model = json.load(source)
        weights = tuple(model["weights"])
        if model.get("format") != FORMAT or len(weights) != DIM or not all(map(isfinite, weights)):
            raise ValueError("Invalid clue ranker checkpoint")
        threshold = model["margin"] if margin is None else margin
        if not isfinite(threshold) or threshold < 0:
            raise ValueError("Invalid clue ranker margin")
        flexible = model.get("flexible", False)
        if type(flexible) is not bool:
            raise ValueError("Invalid candidate-set flag")
        return cls(weights, threshold, flexible)

    def choose(self, view):
        best = choose(view, "group")
        value = self.margin
        for move, features in _alternatives(view, best, self.flexible):
            gain = sum(w * x for w, x in zip(self.weights, features))
            if gain > value:
                best, value = move, gain
        return best


def _finish(game, move):
    before = game.turn
    game.apply(move)
    while not game.over:
        if game.turn >= MAX_TURNS:
            raise RuntimeError("Rollout exceeded arena turn limit")
        game.apply(choose(game.view(game.current), "group"))
    return game.score, game.turn - before


def _examples(job):
    seed, index, wanted, empty_clues = job
    rng = Random(f"{FORMAT}/{seed}/{index}")
    # The evaluator owns the lower half of the deck seed range.
    deck = rng.getrandbits(63) | (1 << 63)
    game = Game(deck, empty_clues=empty_clues)
    # Reservoir sample eligible turns from the entire natural trajectory.
    roots = []
    eligible = 0
    while not game.over:
        if game.turn >= MAX_TURNS:
            raise RuntimeError("Training deal exceeded arena turn limit")
        view = game.view(game.current)
        natural = choose(view, "group")
        if natural["type"] != "play":
            # Only compute the feature set at positions which may enter the reservoir.
            slot = len(roots) if len(roots) < wanted else rng.randrange(eligible + 1)
            # Eligibility here means "Group did not play". A position may have
            # no legal alternative satisfying the policy's convention filter.
            eligible += 1
            if slot < wanted:
                entry = (deepcopy(game), _alternatives(view, natural))
                if slot == len(roots):
                    roots.append(entry)
                else:
                    roots[slot] = entry
        game.apply(natural)
    rows = []
    actions = game.turn
    for root, moves in roots:
        for move, features in moves:
            branch_score, cost = _finish(deepcopy(root), move)
            actions += cost
            rows.append((features, branch_score - game.score))
    return len(roots), actions, rows


def _solve(matrix, rhs):
    """Small positive-definite ridge system, Cholesky factorization."""
    n = len(rhs)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            residual = matrix[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            lower[i][j] = sqrt(residual) if i == j else residual / lower[j][j]
    forward = [0.0] * n
    for i in range(n):
        forward[i] = (rhs[i] - sum(lower[i][j] * forward[j] for j in range(i))) / lower[i][i]
    answer = [0.0] * n
    for i in reversed(range(n)):
        answer[i] = (forward[i] - sum(lower[j][i] * answer[j] for j in range(i + 1, n))) / lower[i][i]
    return answer


def train(positions, seed, workers=1, *, empty_clues=True, ridge=8.0, margin=0.25):
    if positions < 1 or workers < 1 or ridge <= 0 or not isfinite(ridge) or margin < 0 or not isfinite(margin):
        raise ValueError("Use positive position, worker, and ridge budgets and a nonnegative margin")
    matrix = [[0.0] * DIM for _ in range(DIM)]
    rhs = [0.0] * DIM
    for i in range(DIM):
        matrix[i][i] = ridge
    rows = actions = collected = index = 0
    manager = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    with manager as pool:
        while collected < positions:
            left = positions - collected
            batch = [(seed, index + i // ROOTS_PER_DEAL, min(ROOTS_PER_DEAL, left - i), empty_clues)
                     for i in range(0, min(left, ROOTS_PER_DEAL * 64), ROOTS_PER_DEAL)]
            index += len(batch)
            results = map(_examples, batch) if pool is None else pool.map(_examples, batch)
            for count, spent, examples in results:
                collected += count
                actions += spent
                for x, outcome in examples:
                    rows += 1
                    active = [(i, value) for i, value in enumerate(x) if value]
                    for pos, (i, value) in enumerate(active):
                        rhs[i] += value * outcome
                        for j, other in active[:pos + 1]:
                            matrix[i][j] += value * other
    return {
        "format": FORMAT, "weights": _solve(matrix, rhs), "margin": margin,
        "features": FEATURES, "context": CONTEXT, "seed": seed, "ridge": ridge,
        "empty_clues": empty_clues, "positions": collected, "deals": index,
        "alternative_rollouts": rows, "environment_actions": actions,
        "continuation": "group+group", "root": "group+group",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--ridge", type=float, default=8.0)
    parser.add_argument("--margin", type=float, default=0.25)
    parser.add_argument("--classic-clues", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh checkpoint filename")
    model = train(args.positions, args.seed, args.workers, empty_clues=not args.classic_clues,
                  ridge=args.ridge, margin=args.margin)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(model, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps({k: model[k] for k in ("positions", "alternative_rollouts", "environment_actions")}))


if __name__ == "__main__":
    main()
