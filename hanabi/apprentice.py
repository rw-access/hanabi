"""Imitate Group decisions with the existing recurrent, legal-action-masked policy."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random

import numpy as np

from .arena import MAX_TURNS
from .evaluate import write_report
from .game import Game
from .group_policy import choose_group
from .learner import ACTIONS, FORMAT, Learner, action_id, encode
from .train import game_seeds


def greedy_action(model, view, hidden):
    """Run a frozen v2 checkpoint; callers keep independent memory per seat."""
    if model.format != FORMAT:
        raise ValueError("Expected a belief-v2 checkpoint")
    moves = view["legal"]
    if not moves:
        raise ValueError("No legal actions for this seat")
    ids = [action_id(move) for move in moves]
    state, probabilities = model._forward(encode(view), hidden, ids)
    return moves[int(np.argmax(probabilities[ids]))], state


class Apprentice(Learner):
    """Use Learner's actor, checkpoint format and Adam update with imitation gradients."""

    def _gradients(self, episodes):
        # Each column is one uninterrupted seat history starting at a new deal.
        trajectories = [turns for seats in episodes for turns in seats if turns]
        length = max(map(len, trajectories))
        shape = (length, len(trajectories))
        observations = np.zeros((*shape, self.features))
        # Padded entries permit one dummy action to keep softmax finite.
        legal = np.zeros((*shape, ACTIONS), dtype=bool)
        legal[:, :, 0] = True
        labels = np.zeros(shape, dtype=int)
        active = np.zeros(shape, dtype=bool)
        for column, trajectory in enumerate(trajectories):
            for t, (observation, ids, label) in enumerate(trajectory):
                observations[t, column] = observation
                legal[t, column] = False
                legal[t, column, ids] = True
                labels[t, column] = label
                active[t, column] = True

        w = self.weights
        x = observations.reshape(-1, self.features)
        projected = (x @ w["input"].T + w["hidden_bias"]).reshape(*shape, -1)
        states = np.zeros((length + 1, len(trajectories), w["hidden_bias"].size))
        for t in range(length):
            states[t + 1] = np.tanh(projected[t] + states[t] @ w["recurrent"].T)
        h = states[1:].reshape(-1, states.shape[-1])
        logits = (h @ w["output"].T + w["output_bias"]).reshape(*shape, ACTIONS)
        logits[~legal] = -np.inf
        shifted = logits - logits.max(axis=2, keepdims=True)
        probability = np.exp(shifted)
        totals = probability.sum(axis=2, keepdims=True)
        probability /= totals
        target = (*np.indices(shape), labels)
        self.batch_loss = float((np.log(totals[..., 0]) - shifted[target])[active].mean())
        self.batch_accuracy = float((np.argmax(logits, axis=2) == labels)[active].mean())

        delta = -probability
        delta[target] += 1
        delta *= active[:, :, None] / active.sum()
        out = delta.reshape(-1, ACTIONS)
        direct = (out @ w["output"]).reshape(states[1:].shape)
        units = np.zeros_like(direct)
        future = np.zeros_like(states[0])
        for t in reversed(range(length)):
            units[t] = (direct[t] + future) * (1 - states[t + 1] ** 2)
            future = units[t] @ w["recurrent"]
        dz = units.reshape(-1, states.shape[-1])
        return {
            "input": dz.T @ x,
            "recurrent": dz.T @ states[:-1].reshape(h.shape),
            "hidden_bias": dz.sum(axis=0),
            "output": out.T @ h,
            "output_bias": out.sum(axis=0),
        }, 0.0  # Imitation has no team-return baseline.


def collect(model, seed, game_index, limit, student_fraction, *, empty_clues=True):
    """Record the teacher label even when a student action drives the trajectory."""
    deck, streams = game_seeds(seed, game_index)
    game = Game(seed=deck, empty_clues=empty_clues)
    rng = [Random(s) for s in streams]
    hidden = [model.initial_state(), model.initial_state()]
    episode = [[], []]
    labels = Counter()
    student_turns = 0
    for _ in range(min(limit, MAX_TURNS)):
        seat = game.current
        view = game.view(seat)
        move = choose_group(view)
        observation = encode(view)
        ids = [action_id(action) for action in view["legal"]]
        episode[seat].append((observation, ids, action_id(move)))
        labels[move["type"]] += 1
        if student_fraction:
            hidden[seat], probabilities = model._forward(observation, hidden[seat], ids)
            if rng[seat].random() < student_fraction:
                move = view["legal"][int(np.argmax(probabilities[ids]))]
                student_turns += 1
        game.apply(move)
        if game.over:
            break
    if game.turn >= MAX_TURNS and not game.over:
        raise RuntimeError("Game exceeded arena turn limit")
    return episode, game, labels, student_turns


def train(steps, seed, output, *, initial=None, student_fraction=0.0, batch_games=8, epochs=3):
    if min(steps, batch_games, epochs) < 1 or seed < 0 or not 0 <= student_fraction <= 1:
        raise ValueError("Positive budgets, a nonnegative seed and a student fraction in [0,1] are required")
    model = Apprentice.load(initial) if initial else Apprentice(seed)
    if model.format != FORMAT:
        raise ValueError("A warm start requires a belief-v2 checkpoint")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model.save(output / "initial.npz")

    spent = games = score_sum = partial = student_turns = 0
    batch = []
    labels = Counter()
    with (output / "updates.jsonl").open("x") as log:
        while spent < steps:
            episode, game, counts, student = collect(model, seed, games, steps - spent, student_fraction)
            spent += game.turn
            batch.append(episode)
            labels.update(counts)
            student_turns += student
            if game.over:
                games += 1
                score_sum += game.score
            else:
                partial = game.turn
            if len(batch) == batch_games or spent == steps:
                # Regenerate all hidden states for each update. Partial games carry
                # valid teacher labels and do not need a terminal return.
                for _ in range(epochs):
                    model.update(batch)
                log.write(json.dumps({"steps": spent, "games": games, "updates": model.updates,
                                      "last_batch_loss": model.batch_loss,
                                      "last_batch_accuracy": model.batch_accuracy}) + "\n")
                log.flush()
                batch.clear()

    model.save(output / "final.npz")
    sources = ("apprentice.py", "learner.py", "game.py", "group_policy.py", "beliefs.py", "train.py")
    report = {
        "format": "hanabi-apprentice-v1", "status": "complete", "teacher": "group",
        "seed": seed, "environment_steps": spent, "epochs_per_batch": epochs, "batch_games": batch_games,
        "empty_clues": True, "student_fraction": student_fraction, "student_turns": student_turns,
        "completed_games": games, "partial_game_steps": partial, "teacher_actions": dict(labels),
        "mean_collection_score": score_sum / games if games else None, "optimizer_updates": model.updates,
        "source_sha256": {s: hashlib.sha256(Path(__file__).with_name(s).read_bytes()).hexdigest() for s in sources},
        "checkpoint_sha256": {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                              for name in ("initial.npz", "final.npz")},
    }
    if initial:
        report["parent_sha256"] = hashlib.sha256(Path(initial).read_bytes()).hexdigest()
    write_report(report, output / "training.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--student-fraction", type=float, default=0.0)
    parser.add_argument("--batch-games", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    try:
        report = train(**vars(args))
    except (ValueError, FileExistsError) as e:
        parser.error(str(e))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
