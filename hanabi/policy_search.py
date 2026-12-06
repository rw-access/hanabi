"""Cross-entropy search over public-action priorities, warm-started from an ActionStudent."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .action_student import ActionStudent, COLUMNS, action_features
from .arena import MAX_TURNS
from .beliefs import hand_beliefs, identity_weights
from .evaluate import write_report
from .game import Game
from .group_policy import _identity, _public_copies, choose_group
from .learner import action_id


FORMAT = "hanabi-score-search-v1"
FEATURES = (
    "discard_expected_points_destroyed", "discard_dead_probability",
    "discard_visible_duplicate_probability", "discard_playable_probability",
    "countdown_play_probability", "last_turn_play_with_spare_fuse",
    "play_with_high_literal_probability", "play_known_with_low_clues",
    "clue_honest_play", "clue_save_last", "clue_to_play_five",
    "clue_new_safe_play", "clue_paints_bystanders", "clue_when_tokens_low",
    "clue_when_partner_has_play", "discard_when_tokens_low",
)
DIM = len(FEATURES)
# In compressed parent-logit units. A prior action gap of 20 becomes 3.04.
SCALES = np.array([3, 2, 2, 1, 5, 4, 2, 1, 1.5, 2.5, 1, 1.5, 1.5, 1, 1.5, 1])
TACTICAL = np.array([-4, 2, 1.5, -1, 4, 2.5, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0])
COL = {name: i for i, name in enumerate(COLUMNS)}


def _discard_values(view):
    """Expected drop in physically attainable ceiling and visible-duplicate probability."""
    copies = _public_copies(view)
    visible = {_identity(card) for card in view["partner"]}
    loss = {}
    for color, height in view["fireworks"].items():
        ceiling = next((r - 1 for r in range(height + 1, 6) if copies[color, r] == 0), 5)
        for rank in range(height + 1, ceiling + 1):
            if copies[color, rank] == 1:
                loss[color, rank] = ceiling - rank + 1
    beliefs = view["beliefs"] if "beliefs" in view else hand_beliefs(view)
    values = []
    for belief in beliefs:
        weights = identity_weights(belief)
        values.append((sum(p * loss.get(card, 0) for card, p in weights.items()),
                       sum(p for card, p in weights.items() if card in visible)))
    return values


def decision_inputs(model, view):
    rows, mask = action_features(view)
    scores = model.scores(rows).astype(np.float64)
    # A monotone transform keeps the exact no-residual action but lets a
    # score-trained priority improve upon a highly confident imitation teacher.
    base = np.full(len(scores), -np.inf)
    base[mask] = -np.log1p(scores[mask].max() - scores[mask])
    x = np.zeros((len(rows), DIM))
    play, discard = rows[:, COL["play"]], rows[:, COL["discard"]]
    chance = rows[:, COL["prob_play"]]
    hint = rows[:, COL["color_hint"]] + rows[:, COL["rank_hint"]]
    low_clues = view["clues"] <= 2
    if discard.any():
        for i, (lost, duplicate) in enumerate(_discard_values(view)):
            x[5 + i, 0] = lost
            x[5 + i, 2] = duplicate
    x[:, 1] = discard * rows[:, COL["prob_dead"]]
    x[:, 3] = discard * chance
    if view["lives"] > 1:
        if view["final_turns"]:
            x[:, 4] = play * chance
            if view["final_turns"] == 1:
                x[:, 5] = play * (chance > 0)
        x[:, 6] = play * np.maximum(0, (chance - .65) / .35)
    x[:, 7] = play * rows[:, COL["known_play"]] * low_clues
    x[:, 8] = rows[:, COL["play_focus_matches"]]
    x[:, 9] = rows[:, COL["save_focus"]] * rows[:, COL["focus_last"]]
    x[:, 10] = rows[:, COL["play_focus_matches"]] * rows[:, COL["focus_five"]]
    x[:, 11] = rows[:, COL["newly_safe"]] * 5
    x[:, 12] = rows[:, COL["bystanders"]]
    x[:, 13] = hint * low_clues
    x[:, 14] = hint * rows[:, COL["partner_has_play"]]
    x[:, 15] = discard * low_clues
    return base, x


class SearchPolicy:
    def __init__(self, model, residual, parent_hash):
        self.model = model
        self.residual = np.array(residual, dtype=np.float64)
        self.parent_hash = parent_hash

    def choose(self, view):
        base, x = decision_inputs(self.model, view)
        best = int(np.argmax(base + x @ self.residual))
        return next(move for move in view["legal"] if action_id(move) == best)

    def save(self, path):
        # Publish the complete composite atomically so a monitor may evaluate
        # the latest completed generation while the following one trains.
        path = Path(path)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            try:
                np.savez_compressed(temp, format=FORMAT, features=FEATURES, columns=COLUMNS,
                                    residual=self.residual, parent_sha256=self.parent_hash,
                                    **self.model.weights)
                temp.flush()
                os.fsync(temp.fileno())
                os.link(temp.name, path)
            finally:
                os.unlink(temp.name)

    @classmethod
    def load(cls, path):
        model = ActionStudent(0)
        with np.load(path, allow_pickle=False) as data:
            if (str(data["format"].item()) != FORMAT or tuple(data["features"]) != FEATURES
                    or tuple(data["columns"]) != COLUMNS):
                raise ValueError("Invalid search policy format")
            for k, w in model.weights.items():
                value = data[k]
                if value.shape != w.shape or value.dtype != w.dtype or not np.isfinite(value).all():
                    raise ValueError(f"Invalid search policy parameter {k}")
                model.weights[k] = value
            residual = data["residual"]
            if residual.shape != (DIM,) or not np.isfinite(residual).all():
                raise ValueError("Invalid search policy residual")
            return cls(model, residual, str(data["parent_sha256"].item()))


def _one_game(deck, vectors, model, fixed_seat):
    """Share deterministic trajectory prefixes across candidates on one deck."""
    n = len(vectors)
    scores = np.zeros(n, dtype=int)
    turns = np.zeros(n, dtype=int)
    unique_actions = 0
    todo = [(Game(deck, empty_clues=True), np.arange(n))]
    while todo:
        game, idx = todo.pop()
        while not game.over:
            if game.turn >= MAX_TURNS:
                raise RuntimeError("Policy search exceeded maximum game length")
            view = game.view(game.current)
            if game.current == fixed_seat:
                game.apply(choose_group(view))
                unique_actions += 1
                continue
            base, features = decision_inputs(model, view)
            choices = np.argmax(base + vectors[idx] @ features.T, axis=1)
            distinct = np.unique(choices)
            if len(distinct) > 1:
                legal = {action_id(move): move for move in view["legal"]}
                for different in distinct[1:]:
                    branch = deepcopy(game)
                    branch.apply(legal[different])
                    todo.append((branch, idx[choices == different]))
                idx = idx[choices == distinct[0]]
                game.apply(legal[distinct[0]])
            else:
                game.apply(next(move for move in view["legal"] if action_id(move) == choices[0]))
            unique_actions += len(distinct)
        scores[idx], turns[idx] = game.score, game.turn
    return scores, turns, unique_actions


def _deal(deck, *, vectors, model, partner):
    fixed_seats = (None,) if partner == "self" else (0, 1)
    score_sum = np.zeros(len(vectors), dtype=int)
    actions = transitions = 0
    for fixed in fixed_seats:
        scores, counts, cost = _one_game(deck, vectors, model, fixed)
        score_sum += scores
        actions += int(counts.sum())
        transitions += cost
    return score_sum / len(fixed_seats), actions, transitions


def _decks(seed, generation, stage, deals):
    prefix = f"{FORMAT}/{seed}/{generation}/{stage}/"
    return [int.from_bytes(hashlib.sha256(f"{prefix}{i}".encode()).digest()[:8], "big") | (1 << 63)
            for i in range(deals)]


def _measure(pool, decks, vectors, model, partner):
    run = partial(_deal, vectors=vectors, model=model, partner=partner)
    rows = list(map(run, decks) if pool is None else pool.map(run, decks))
    scores = np.stack([row[0] for row in rows])
    return scores, sum(r[1] for r in rows), sum(r[2] for r in rows)


def train(initial, output, seed, generations, population, deals, workers=1,
          *, partner="self", confirm_deals=None, sigma=1.0):
    confirm = deals if confirm_deals is None else confirm_deals
    if (min(generations, deals, confirm, workers) < 1 or population < 4 or seed < 0 or
            not np.isfinite(sigma) or sigma <= 0 or partner not in ("self", "group")):
        raise ValueError("Choose positive budgets, population >= 4, valid partner and positive sigma")
    initial = Path(initial)
    parent_hash = hashlib.sha256(initial.read_bytes()).hexdigest()
    with np.load(initial, allow_pickle=False) as data:
        composite = data["format"].item() == FORMAT
    warm_start = SearchPolicy.load(initial) if composite else SearchPolicy(ActionStudent.load(initial), np.zeros(DIM), parent_hash)
    model = warm_start.model
    incumbent = warm_start.residual.copy()
    center = incumbent.copy()
    spread = SCALES * sigma
    rng = np.random.default_rng(seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    SearchPolicy(model, incumbent, parent_hash).save(output / "initial.npz")
    costs = {"environment_actions": 0, "shared_simulator_transitions": 0, "team_games": 0}
    manager = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    with manager as pool, (output / "progress.jsonl").open("x") as progress:
        for generation in range(1, generations + 1):
            proposals = [np.zeros(DIM), incumbent.copy()]
            # Zero and incumbent can coincide. Retain both labels for reporting.
            proposals.append(TACTICAL.copy() if generation == 1 else center.copy())
            while len(proposals) < population:
                noise = rng.normal(size=DIM) * spread
                proposals.extend((center + noise, center - noise))
            vectors = np.stack(proposals[:population])
            search_scores, train_actions, train_shared = _measure(
                pool, _decks(seed, generation, "search", deals), vectors, model, partner)
            objective = search_scores.mean(axis=0)
            ranked = np.argsort(-objective, kind="stable")
            elite = vectors[ranked[:max(2, (population + 3) // 4)]]
            center = .25 * center + .75 * elite.mean(axis=0)
            spread = np.maximum(SCALES * sigma * .20, .35 * spread + .65 * elite.std(axis=0))
            finalists = np.stack([incumbent, np.zeros(DIM), vectors[ranked[0]]])
            confirmation, conf_actions, conf_shared = _measure(
                pool, _decks(seed, generation, "confirm", confirm), finalists, model, partner)
            means = confirmation.mean(axis=0)
            winner = int(np.argmax(means))  # Exact ties retain current incumbent.
            incumbent = finalists[winner].copy()
            checkpoint = output / f"generation-{generation:04d}.npz"
            SearchPolicy(model, incumbent, parent_hash).save(checkpoint)
            costs["environment_actions"] += train_actions + conf_actions
            costs["shared_simulator_transitions"] += train_shared + conf_shared
            costs["team_games"] += (population * deals + 3 * confirm) * (1 if partner == "self" else 2)
            report = {
                "generation": generation, "search_mean_scores": objective.tolist(),
                "search_winner": int(ranked[0]), "confirm_incumbent_baseline_challenger": means.tolist(),
                "confirm_winner": ("incumbent", "baseline", "challenger")[winner],
                "incumbent": incumbent.tolist(), "center": center.tolist(), "spread": spread.tolist(),
                "checkpoint": checkpoint.name, "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                **costs,
            }
            progress.write(json.dumps(report, allow_nan=False) + "\n")
            progress.flush()
    SearchPolicy(model, incumbent, parent_hash).save(output / "final.npz")
    final = {"format": FORMAT, "status": "complete", "seed": seed, "parent_sha256": parent_hash,
             "parent_format": "search" if composite else "action-student", "root_apprentice_sha256": warm_start.parent_hash if not composite else None,
             "generations": generations, "population": population, "deals_per_generation": deals,
             "confirmation_deals_per_generation": confirm, "sigma": sigma, "partner": partner,
             "empty_clues": True, "features": FEATURES, "final_residual": incumbent.tolist(), **costs,
             "checkpoint_sha256": {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                                   for name in ("initial.npz", "final.npz")},
             "source_sha256": {f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                               for f in ("policy_search.py", "action_student.py", "group_policy.py", "beliefs.py", "game.py")}}
    write_report(final, output / "training.json")
    return final


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--generations", required=True, type=int)
    p.add_argument("--population", required=True, type=int)
    p.add_argument("--deals", required=True, type=int)
    p.add_argument("--workers", default=1, type=int)
    p.add_argument("--confirm-deals", type=int)
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--partner", choices=("self", "group"), default="self")
    a = p.parse_args()
    print(json.dumps(train(**vars(a))))


if __name__ == "__main__":
    main()
