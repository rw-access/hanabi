"""Learn a shared legal-move scorer from Group demonstrations and public conventions."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random

import numpy as np

from .beliefs import hand_beliefs, identity_weights
from .evaluate import write_report
from .game import Game
from .group_policy import (
    _chop, _identity, _known_play, _meaning, _narrow, _possibilities, _public_copies,
    _replay_marks, choose_group,
)
from .learner import ACTIONS, action_id
from .train import game_seeds


FORMAT = "hanabi-action-student-v1"
COLUMNS = (
    "play", "discard", "rank_hint", "color_hint", "index", "tokens", "lives", "deck",
    "last_turn", "penultimate", "partner_has_play", "all_painted", "painted", "chop",
    "known_play", "literal_play", "prob_play", "prob_dead", "prob_last", "certain_five",
    "empty", "save_focus", "play_focus_matches", "signal_excluded", "focus_dead",
    "focus_last", "focus_five", "bystanders", "newly_safe", "eliminated", "clue_order",
)
HIDDEN = 32


def action_features(view):
    """One feature vector per legal move; the unobserved hand enters only as a belief."""
    rows = np.zeros((ACTIONS, len(COLUMNS)), dtype=np.float32)
    mask = np.zeros(ACTIONS, dtype=bool)
    marks = _replay_marks(view["history"])
    own_marks, partner_marks = marks[view["seat"]], marks[1 - view["seat"]]
    partner = view["partner"]
    heights = view["fireworks"]
    playable = {(c, h + 1) for c, h in heights.items() if h < 5}
    copies = _public_copies(view)
    dead = {(c, r) for c, r in copies if r <= heights[c] or
            any(copies[c, n] == 0 for n in range(heights[c] + 1, r))}
    last = {card for card in copies if copies[card] == 1 and card not in dead}
    partner_options = [_possibilities(c["knowledge"], copies) for c in partner]
    partner_has_play = any(_known_play(options, mark, playable)
                           for options, mark in zip(partner_options, partner_marks))
    chop = _chop(own_marks)
    common = (view["clues"] / 8, view["lives"] / 3, view["remaining"] / 40,
              view["final_turns"] == 1, view["final_turns"] == 2, partner_has_play, chop is None)
    own = view.get("beliefs")
    if own is None:
        own = hand_beliefs(view)
    slot_features = []
    for index, (belief, mark) in enumerate(zip(own, own_marks)):
        weights = identity_weights(belief)
        options = set(weights)
        slot_features.append((
            mark.painted, index == chop, _known_play(options, mark, playable),
            options <= playable, sum(weights[c] for c in options & playable),
            sum(weights[c] for c in options & dead), sum(weights[c] for c in options & last),
            all(r == 5 for _, r in options),
        ))
    for move in view["legal"]:
        i = action_id(move)
        mask[i] = True
        row = rows[i]
        row[5:12] = common
        if move["type"] in ("play", "discard"):
            index = move["index"]
            row[1 if move["type"] == "discard" else 0] = 1
            row[4] = index / 4
            row[12:20] = slot_features[index]
            continue
        color_hint = move["kind"] == "color"
        row[3 if color_hint else 2] = 1
        row[30] = (i - 10) / 9
        touched = {n for n, card in enumerate(partner) if card[move["kind"]] == move["value"]}
        if not touched:
            row[20] = 1
            after = [_narrow(options, move, False) for options in partner_options]
            row[28] = sum(bool(a) and a <= playable and not b <= playable
                          for b, a in zip(partner_options, after)) / 5
            row[29] = sum(len(b) - len(a) for b, a in zip(partner_options, after)) / 25
            continue
        focus, intended = _meaning(move, touched, partner_marks, heights)
        actual = _identity(partner[focus])
        compatible = _narrow(partner_options[focus], move, True)
        row[21:28] = (intended is None, intended is not None and actual in intended,
                      intended is not None and not (compatible & intended), actual in dead,
                      actual in last, actual[1] == 5,
                      sum(not partner_marks[j].painted for j in touched - {focus}) / 4)
    return rows, mask


class ActionStudent:
    """Shared MLP scores each move independently; selection is greedy among legal moves."""

    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.weights = {
            "input": rng.normal(0, 1 / np.sqrt(len(COLUMNS)), (len(COLUMNS), HIDDEN)).astype("f"),
            "bias": np.zeros(HIDDEN, dtype="f"),
            "output": rng.normal(0, 1 / np.sqrt(HIDDEN), HIDDEN).astype("f"),
        }

    def scores(self, rows):
        w = self.weights
        return np.tanh(rows @ w["input"] + w["bias"]) @ w["output"]

    def choose(self, view):
        rows, mask = action_features(view)
        if not np.any(mask):
            raise ValueError("No legal actions for this seat")
        best = int(np.argmax(np.where(mask, self.scores(rows), -np.inf)))
        return next(move for move in view["legal"] if action_id(move) == best)

    def save(self, path):
        with Path(path).open("xb") as file:
            np.savez_compressed(file, format=FORMAT, features=COLUMNS, **self.weights)

    @classmethod
    def load(cls, path):
        student = cls(0)
        with np.load(path, allow_pickle=False) as data:
            if str(data["format"].item()) != FORMAT or tuple(data["features"]) != COLUMNS:
                raise ValueError("Wrong action-student checkpoint format")
            for k, w in student.weights.items():
                arr = data[k]
                if arr.dtype != w.dtype or arr.shape != w.shape or not np.isfinite(arr).all():
                    raise ValueError(f"Invalid action-student parameter {k}")
                student.weights[k] = arr
        return student


class NumpyOptimizer:
    def __init__(self, model, rate):
        self.model = model
        self.rate = rate
        self.first = {k: np.zeros_like(w) for k, w in model.weights.items()}
        self.second = {k: np.zeros_like(w) for k, w in model.weights.items()}
        self.n = 0

    def update(self, rows, mask, labels):
        w = self.model.weights
        hidden = np.tanh(rows @ w["input"] + w["bias"])
        score = np.where(mask, hidden @ w["output"], -np.inf)
        shifted = score - score.max(axis=1, keepdims=True)
        p = np.exp(shifted)
        p /= p.sum(axis=1, keepdims=True)
        delta = p
        delta[np.arange(len(labels)), labels] -= 1
        delta /= len(labels)
        dh = (delta[..., None] * w["output"]) * (1 - hidden ** 2)
        flat = dh.reshape(-1, HIDDEN)
        gradients = {"input": rows.reshape(-1, len(COLUMNS)).T @ flat, "bias": flat.sum(axis=0),
                     "output": hidden.reshape(-1, HIDDEN).T @ delta.ravel()}
        self.n += 1
        for k, grad in gradients.items():
            self.first[k] *= 0.9
            self.first[k] += 0.1 * grad
            self.second[k] *= 0.999
            self.second[k] += 0.001 * grad ** 2
            w[k] -= self.rate * (self.first[k] / (1 - 0.9 ** self.n)) / (
                np.sqrt(self.second[k] / (1 - 0.999 ** self.n)) + 1e-8)

    def sync(self):
        pass  # NumPy parameters are shared with the inference model.


class CudaOptimizer:
    def __init__(self, model, rate):
        import torch
        if not torch.cuda.is_available():
            raise ValueError("CUDA backend requested without an available CUDA device")
        self.torch = torch
        self.model = model
        self.weights = {k: torch.tensor(w, device="cuda", requires_grad=True) for k, w in model.weights.items()}
        self.optimizer = torch.optim.Adam(list(self.weights.values()), lr=rate)

    def update(self, rows, mask, labels):
        torch = self.torch
        w = self.weights
        x = torch.as_tensor(rows, device="cuda")
        legal = torch.as_tensor(mask, device="cuda")
        y = torch.as_tensor(labels, device="cuda")
        hidden = torch.tanh(x @ w["input"] + w["bias"])
        logits = (hidden @ w["output"]).masked_fill(~legal, -torch.inf)
        self.optimizer.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(logits, y).backward()
        self.optimizer.step()

    def sync(self):
        for k, w in self.weights.items():
            self.model.weights[k] = w.detach().cpu().numpy().copy()


def train(steps, seed, output, *, initial=None, student_fraction=0.0, device="cpu",
          chunk=1024, batch_size=64, epochs=6, rate=0.004):
    if min(steps, chunk, batch_size, epochs) < 1 or seed < 0 or not 0 <= student_fraction <= 1:
        raise ValueError("Invalid action budget, seed, batch parameters or student fraction")
    if device not in ("cpu", "cuda") or not np.isfinite(rate) or rate <= 0:
        raise ValueError("Choose CPU or CUDA and a positive finite learning rate")
    model = ActionStudent.load(initial) if initial else ActionStudent(seed)
    optimizer = NumpyOptimizer(model, rate) if device == "cpu" else CudaOptimizer(model, rate)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model.save(output / "initial.npz")
    shuffle = np.random.default_rng(seed)
    rows = np.empty((chunk, ACTIONS, len(COLUMNS)), dtype=np.float32)
    masks = np.empty((chunk, ACTIONS), dtype=bool)
    labels = np.empty(chunk, dtype=np.int64)
    games = score_sum = student_turns = updates = collected = 0
    kinds = Counter()
    game = None
    with (output / "updates.jsonl").open("x") as log:
        while collected < steps:
            count = min(steps - collected, chunk)
            for index in range(count):
                if game is None or game.over:
                    deck, streams = game_seeds(seed, games)
                    game = Game(seed=deck, empty_clues=True)
                    coins = [Random(s) for s in streams]
                seat = game.current
                view = game.view(seat)
                moves = view["legal"]
                teacher = choose_group(view)
                rows[index], masks[index] = action_features(view)
                labels[index] = action_id(teacher)
                kinds[teacher["type"]] += 1
                if student_fraction and coins[seat].random() < student_fraction:
                    best = np.argmax(np.where(masks[index], model.scores(rows[index]), -np.inf))
                    action = next(move for move in moves if action_id(move) == best)
                    student_turns += 1
                else:
                    action = teacher
                game.apply(action)
                if game.over:
                    score_sum += game.score
                    games += 1
            # Pre-update teacher agreement measures performance on freshly visited states.
            predictions = np.where(masks[:count], model.scores(rows[:count]), -np.inf).argmax(axis=1)
            agreement = float(np.mean(predictions == labels[:count]))
            for _ in range(epochs):
                order = shuffle.permutation(count)
                for start in range(0, count, batch_size):
                    ids = order[start:start + batch_size]
                    optimizer.update(rows[ids], masks[ids], labels[ids])
                    updates += 1
            optimizer.sync()
            collected += count
            log.write(json.dumps({"steps": collected, "updates": updates, "games": games,
                                  "pre_update_teacher_agreement": agreement}) + "\n")
            log.flush()
    model.save(output / "final.npz")
    report = {
        "format": FORMAT, "status": "complete", "device": device, "seed": seed,
        "environment_steps": collected, "completed_games": games, "partial_game_steps": 0 if game.over else game.turn,
        "mean_collection_score": score_sum / games if games else None, "teacher": "group",
        "student_fraction": student_fraction, "student_turns": student_turns, "teacher_actions": dict(kinds),
        "chunk": chunk, "batch_size": batch_size, "epochs": epochs, "rate": rate, "updates": updates,
        "empty_clues": True, "inference": "greedy", "features": COLUMNS,
        "checkpoint_sha256": {n: hashlib.sha256((output / n).read_bytes()).hexdigest()
                              for n in ("initial.npz", "final.npz")},
        "source_sha256": {s: hashlib.sha256(Path(__file__).with_name(s).read_bytes()).hexdigest()
                          for s in ("action_student.py", "group_policy.py", "game.py", "beliefs.py", "train.py")},
    }
    if initial:
        report["parent_sha256"] = hashlib.sha256(Path(initial).read_bytes()).hexdigest()
    write_report(report, output / "training.json")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--initial", type=Path)
    p.add_argument("--student-fraction", type=float, default=0)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--rate", type=float, default=.004)
    args = p.parse_args()
    print(json.dumps(train(**vars(args))))


if __name__ == "__main__":
    main()
