"""Learn terminal-score improvements for one seat paired with frozen Lantern."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
from math import fsum, isfinite, prod
from pathlib import Path
from random import Random

from .arena import MAX_TURNS
from .beliefs import hand_beliefs, identity_weights
from .bots import choose
from .clue_ranker import ClueRanker, DIM as RANKER_DIM
from .evaluate import write_report
from .game import Game
from .group_policy import _identity, _public_copies
from .partner_model import PartnerModel


FORMAT = "hanabi-lantern-specialist-v1"
FEATURES = (
    "play", "discard", "color-clue", "rank-clue", "slot-age",
    "play-success", "play-success-squared", "play-literal-safe", "play-recent-touch",
    "play-recent-focus", "play-recent-miss", "play-critical-failure-cost",
    "discard-dead", "discard-certain-dead", "discard-visible-duplicate", "discard-ceiling-loss",
    "discard-playable", "discard-recent-touch", "discard-uninformed",
    "empty-clue", "new-safe-plays", "safe-play-present", "playable-odds-gain",
    "best-playable-odds", "best-false-play-odds", "new-identity-info", "new-dead-info",
    "critical-protection", "prerequisite-preparation", "safe-five", "touches",
    "potential-safe-gain", "new-known-safe-present", "useful-information",
)
CONTEXT = ("always", "low-clues", "spare-fuse-lost", "late-deck", "countdown")
TYPE_INDEX = {"play": 0, "discard": 1, "hint": 2}
DIM = 1 + 9 + len(FEATURES) * len(CONTEXT)
ROOTS_PER_DEAL = 4


class Features:
    """Public probabilities and clue effects, shared across the legal moves at a root."""

    def __init__(self, view):
        self.view = view
        copies = _public_copies(view)
        self.copies = copies
        heights = view["fireworks"]
        self.playable = {(c, h + 1) for c, h in heights.items() if h < 5}
        ceilings = {c: next((r - 1 for r in range(h + 1, 6) if not copies[c, r]), 5)
                    for c, h in heights.items()}
        self.loss = {card: ceilings[card[0]] - card[1] + 1 for card, count in copies.items()
                     if count == 1 and heights[card[0]] < card[1] <= ceilings[card[0]]}
        self.dead = {card for card in copies if not heights[card[0]] < card[1] <= ceilings[card[0]]}
        self.partner = [_identity(card) for card in view["partner"]]
        self.visible = set(self.partner)
        beliefs = view.get("beliefs") or hand_beliefs(view)
        self.own = [identity_weights(b) for b in beliefs]
        held = Counter()
        for weights in self.own:
            held.update(weights)
        # Approximate the cards visible to the recipient but hidden from us.
        # A type present in the recipient's actual hand cannot be entirely in ours.
        self.excluded = {card: 0.0 if card in self.visible else min(1.0, held[card] / n) ** n
                         for card, n in copies.items() if n}
        self.receiver_copies = {card: max(.0001, n - held[card]) for card, n in copies.items() if n}
        self.old = [tuple((c, r) for c in slot["knowledge"]["colors"] for r in slot["knowledge"]["ranks"]
                          if copies[c, r]) for slot in view["partner"]]
        self.old_metrics = [self.metrics(opts) for opts in self.old]
        last = view["history"][-1] if view["history"] else None
        self.recent = (last["matched"] if last is not None and last["type"] == "hint"
                       and last["player"] != view["seat"] else None)

    def metrics(self, options):
        """Literal play chance, certainty and estimated chance of private-copy deductions."""
        unsafe = [card for card in options if card not in self.playable]
        total = sum(self.receiver_copies[c] for c in options)
        playable = 1 - sum(self.receiver_copies[c] for c in unsafe) / total
        return playable, not unsafe, prod(self.excluded[c] for c in unsafe)

    def one(self, move):
        f = [0.0] * len(FEATURES)
        kind = move["type"]
        if kind != "hint":
            i = move["index"]
            own = self.own[i]
            p = fsum(v for c, v in own.items() if c in self.playable)
            f[4] = i / 4
            touched = self.recent is not None and i in self.recent
            if kind == "play":
                f[0] = 1
                f[5:12] = (p, p * p, own.keys() <= self.playable, p * touched,
                           p * (touched and i == max(self.recent)), p * (self.recent is not None and not touched),
                           fsum(v * self.loss.get(c, 0) for c, v in own.items() if c not in self.playable))
            else:
                f[1] = 1
                dead = fsum(v for c, v in own.items() if c in self.dead)
                f[12:19] = (dead, own.keys() <= self.dead, fsum(v for c, v in own.items() if c in self.visible),
                            fsum(v * self.loss.get(c, 0) for c, v in own.items()), p, touched, len(own) / 25)
            return f

        attr = int(move["kind"] == "rank")
        f[2 + attr] = 1
        touched = [card[attr] == move["value"] for card in self.partner]
        f[19] = not any(touched)
        f[30] = sum(touched) / 5
        for actual, match, before, (old_p, old_safe, old_maybe) in zip(
                self.partner, touched, self.old, self.old_metrics):
            after = tuple(c for c in before if (c[attr] == move["value"]) == match)
            p, safe, maybe = self.metrics(after)
            if actual in self.playable:
                f[20] += int(safe and not old_safe)
                f[21] = max(f[21], safe)
                f[22] += max(0, p - old_p)
                f[23] = max(f[23], p)
                f[29] += int(safe and actual[1] == 5)
                f[31] += max(0, maybe - old_maybe)
            else:
                f[24] = max(f[24], p)
            reduction = 1 - len(after) / len(before)
            f[25] += reduction
            f[26] += int(all(c in self.dead for c in after) and any(c not in self.dead for c in before))
            if match and len(after) < len(before):
                f[27] += self.loss.get(actual, 0) * reduction
                f[28] += int(actual[1] == self.view["fireworks"][actual[0]] + 2) * reduction
            if actual not in self.dead:
                f[33] += reduction
        f[32] = bool(f[20])
        return f


def _candidates(view, base):
    calc = Features(view)
    reference = calc.one(base)
    context = (1, view["clues"] <= 2, view["lives"] < 3, view["remaining"] <= 10,
               view["final_turns"] is not None)
    alternatives = []
    for move in view["legal"]:
        if move == base:
            continue
        kind = move["type"]
        f = calc.one(move)
        if kind == "play":
            # The specialist can discover pragmatic plays, while its final-fuse
            # moves retain literal certainty outside the unavoidable final turn.
            if f[5] < .08 or (view["lives"] == 1 and not f[7] and view["final_turns"] != 1):
                continue
            if reference[7] and not f[7]:
                continue
        if kind == "hint" and (view["final_turns"] == 1 or f[25] == 0):
            continue
        if reference[7] and kind == "discard":
            continue
        pair = 3 * TYPE_INDEX[base["type"]] + TYPE_INDEX[kind]
        header = [1.0] + [float(j == pair) for j in range(9)]
        diff = [x - y for x, y in zip(f, reference)]
        vector = header + [x * active for active in context for x in diff]
        alternatives.append((move, vector))
    return alternatives


class LiteralSpecialist:
    def __init__(self, weights, margin, *, ranker=None, classifier=None, group_threshold=.6):
        self.weights = weights
        self.margin = margin
        self.ranker = ranker
        self.classifier = classifier
        self.group_threshold = group_threshold

    @classmethod
    def load(cls, path, *, margin=None, mode=None):
        with open(path) as stream:
            data = json.load(stream)
        mode = mode or data["default_mode"]
        margin = data["margin"] if margin is None else margin
        w = data["weights"]
        if (data.get("format") != FORMAT or len(w) != DIM or not all(map(isfinite, w))
                or not isfinite(margin) or margin < 0 or mode not in ("literal", "mixed")):
            raise ValueError("Invalid literal specialist model, margin or mode")
        if mode == "literal":
            return cls(tuple(w), margin)
        parent = data.get("mixed")
        if not parent:
            raise ValueError("Mixed mode requires embedded style classifier and ranker")
        weights = parent["ranker_weights"]
        if len(weights) != RANKER_DIM or not all(map(isfinite, weights)):
            raise ValueError("Invalid frozen ranker")
        return cls(tuple(w), margin,
                   ranker=ClueRanker(tuple(weights), parent["ranker_margin"], parent.get("flexible", False)),
                   classifier=PartnerModel(parent["style_table"], .5, parent["tempering"]),
                   group_threshold=parent["group_threshold"])

    def choose(self, view):
        if self.classifier and view["lives"] == 3:
            if self.classifier.group_probability(view) >= self.group_threshold:
                return self.ranker.choose(view)
        base = choose(view, "lantern")
        best, value = base, self.margin
        for move, vector in _candidates(view, base):
            gain = sum(w * x for w, x in zip(self.weights, vector))
            if gain > value:
                best, value = move, gain
        return best


def _finish(snapshot, move, actor, incumbent):
    game = deepcopy(snapshot)
    before = game.turn
    game.apply(move)
    while not game.over:
        if game.turn >= MAX_TURNS:
            raise RuntimeError("Literal specialist continuation exceeded turn limit")
        view = game.view(game.current)
        action = incumbent.choose(view) if incumbent and game.current == actor else choose(view, "lantern")
        game.apply(action)
    return game.score, game.turn - before


def _sample(candidates, count, rng, anchor):
    """Include a heuristic comparison; stratify the other draws by move type."""
    if len(candidates) <= count:
        return candidates
    by_kind = {k: [] for k in TYPE_INDEX}
    out = []
    for row in candidates:
        if row[0] == anchor:
            out.append(row)
        else:
            by_kind[row[0]["type"]].append(row)
    for pool in by_kind.values():
        rng.shuffle(pool)
    kinds = list(by_kind)
    rng.shuffle(kinds)
    while len(out) < count:
        for kind in kinds:
            if by_kind[kind]:
                out.append(by_kind[kind].pop())
            if len(out) == count:
                break
    return out


def _examples(job):
    seed, index, wanted, alternatives, incumbent = job
    rng = Random(f"{FORMAT}/{seed}/{index}")
    game = Game(rng.getrandbits(63) | (1 << 63), empty_clues=True)
    actor = rng.randrange(2)
    roots = []
    seen = 0
    while not game.over:
        if game.turn >= MAX_TURNS:
            raise RuntimeError("Literal specialist deal exceeded turn limit")
        view = game.view(game.current)
        base = choose(view, "lantern")
        natural = incumbent.choose(view) if incumbent and game.current == actor else base
        if game.current == actor:
            slot = len(roots) if len(roots) < wanted else rng.randrange(seen + 1)
            seen += 1
            if slot < wanted:
                root = (deepcopy(game), base, natural)
                if slot == len(roots):
                    roots.append(root)
                else:
                    roots[slot] = root
        game.apply(natural)
    actions = game.turn
    rows = []
    kinds = Counter()
    for snapshot, base, natural in roots:
        view = snapshot.view(actor)
        candidates = _sample(_candidates(view, base), alternatives, rng, choose(view, "adaptive"))
        baseline_score = game.score
        if base != natural:
            baseline_score, spent = _finish(snapshot, base, actor, incumbent)
            actions += spent
        for move, features in candidates:
            score = game.score
            if move != natural:
                score, spent = _finish(snapshot, move, actor, incumbent)
                actions += spent
            rows.append((features, score - baseline_score))
            kinds[move["type"]] += 1
    return len(roots), actions, rows, kinds


def train(positions, seed, workers=1, *, alternatives=6, ridge=24.0, margin=.25, initial=None,
          ranker=None, partner_model=None, ranker_margin=None, group_threshold=.6):
    import numpy as np
    if (min(positions, workers, alternatives) < 1 or not isfinite(ridge) or ridge <= 0
            or not isfinite(margin) or margin < 0 or not 0 <= group_threshold <= 1
            or bool(ranker) != bool(partner_model)):
        raise ValueError("Invalid budgets, regularization, margin, threshold or mixed parents")
    incumbent = LiteralSpecialist.load(initial, mode="literal") if initial else None
    gram = np.eye(DIM) * ridge
    rhs = ridge * np.array(incumbent.weights) if incumbent else np.zeros(DIM)
    counts = Counter()
    roots = deals = actions = rows_seen = 0
    manager = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    with manager as pool:
        while roots < positions:
            left = positions - roots
            jobs = [(seed, deals + offset // ROOTS_PER_DEAL, min(ROOTS_PER_DEAL, left - offset), alternatives, incumbent)
                    for offset in range(0, min(left, 256), ROOTS_PER_DEAL)]
            deals += len(jobs)
            for count, cost, rows, kinds in (map(_examples, jobs) if pool is None else pool.map(_examples, jobs)):
                roots += count
                actions += cost
                rows_seen += len(rows)
                counts.update(kinds)
                if rows:
                    x = np.array([v for v, _ in rows])
                    y = np.array([delta for _, delta in rows])
                    gram += x.T @ x
                    rhs += x.T @ y
    mixed = None
    parents = {}
    if initial:
        parents["previous_specialist"] = hashlib.sha256(Path(initial).read_bytes()).hexdigest()
    if ranker:
        group = ClueRanker.load(ranker, margin=ranker_margin)
        cls = PartnerModel.load(partner_model)
        mixed = {"flexible": group.flexible, "ranker_weights": group.weights, "ranker_margin": group.margin, "style_table": cls.table,
                 "tempering": cls.tempering, "group_threshold": group_threshold}
        for name, path in (("ranker", ranker), ("classifier", partner_model)):
            parents[name] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return {"format": FORMAT, "weights": np.linalg.solve(gram, rhs).tolist(), "margin": margin,
            "named_features": FEATURES, "context": CONTEXT, "ridge": ridge, "empty_clues": True,
            "positions": roots, "seed": seed, "deals": deals, "maximum_alternatives_per_root": alternatives,
            "counterfactuals": rows_seen, "intervention_types": dict(counts), "environment_actions": actions,
            "partner": "lantern", "actor_continuation": "frozen-specialist" if initial else "lantern",
            "mixed": mixed, "default_mode": "mixed" if mixed else "literal", "parents_sha256": parents,
            "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                              for name in ("literal_specialist.py", "bots.py", "game.py", "beliefs.py",
                                           "group_policy.py", "partner_model.py", "clue_ranker.py")}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--positions", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--alternatives", type=int, default=6)
    p.add_argument("--ridge", type=float, default=24.0)
    p.add_argument("--margin", type=float, default=.25)
    p.add_argument("--initial", type=Path)
    p.add_argument("--ranker", type=Path)
    p.add_argument("--ranker-margin", type=float)
    p.add_argument("--partner-model", type=Path)
    p.add_argument("--group-threshold", type=float, default=.6)
    p.add_argument("--output", type=Path, required=True)
    args = vars(p.parse_args())
    output = args.pop("output")
    if output.exists():
        p.error("Choose a new output filename")
    model = train(**args)
    write_report(model, output)
    print(json.dumps({key: model[key] for key in ("positions", "deals", "counterfactuals", "environment_actions")}))


if __name__ == "__main__":
    main()
