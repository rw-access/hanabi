"""Learn what a partner's clues imply about playability and calibrate a mixed team policy."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import partial
import hashlib
import json
from math import exp, isfinite, log
from pathlib import Path
from random import Random

from .arena import MAX_TURNS
from .bots import choose
from .clue_ranker import ClueRanker, DIM
from .discard_policy import discard_costs
from .endgame import _play_probabilities, final_action
from .evaluate import write_report
from .game import Game
from .group_policy import partner_clue
from .partner_model import PartnerModel


FORMAT = "hanabi-partner-team-v1"
STYLES = ("group", "lantern")


@dataclass(frozen=True)
class Settings:
    convention_gate: float
    risky_gate: float
    extra_play_gate: float
    help_first: bool


def _settings():
    return [Settings(gate, caution, chance, help_first)
            for gate, caution in ((.03, .35), (.15, .70), (.40, .90))
            for chance, help_first in ((1.0, True), (.89, True), (.82, False))]


def _clue_slots(view, probabilities):
    if not view["history"]:
        return []
    event = view["history"][-1]
    if event["type"] != "hint" or event["player"] == view["seat"]:
        return []
    touched = event["matched"]
    out = []
    for index, p in enumerate(probabilities):
        if not 0 < p < 1:
            continue
        role = "miss" if index not in touched else "newest" if index == max(touched) else "other"
        bucket = min(9, int(p * 10))
        keys = (f"{bucket}/{event['kind']}/{role}", f"{bucket}/{event['kind']}/{role}/{len(touched)}")
        out.append((index, p, keys))
    return out


def _deck(seed, stage, index):
    rng = Random(f"{FORMAT}/{seed}/{stage}/{index}")
    return rng.getrandbits(63) | (1 << 63), rng


def _observations(job):
    seed, index = job
    deck, rng = _deck(seed, "clue-labels", index)
    seat = rng.randrange(2)
    prober = rng.choice(("adaptive", "lantern", "group"))
    stats = [defaultdict(lambda: [0, 0.0, 0.0]) for _ in STYLES]
    actions = 0
    for label, partner in enumerate(STYLES):
        game = Game(deck, empty_clues=True)
        while not game.over:
            if game.turn >= MAX_TURNS:
                raise RuntimeError("Partner clue training exceeded turn limit")
            view = game.view(game.current)
            move = choose(view, prober if game.current == seat else partner)
            if game.current == seat:
                slots = _clue_slots(view, _play_probabilities(view))
                if slots:
                    hand = game.training_hand(seat)  # Private labels after selecting this move.
                    for i, p, keys in slots:
                        card = hand[i]
                        success = card["rank"] == view["fireworks"][card["color"]] + 1
                        for key in keys:
                            row = stats[label][key]
                            row[0] += 1
                            row[1] += success
                            row[2] += p
            game.apply(move)
        actions += game.turn
    return [dict(table) for table in stats], actions


def _odds_table(stats):
    """Shrink observed playability toward the literal expected rate in each stratum."""
    result = {}
    for key, (n, hits, expected_hits) in sorted(stats.items()):
        p = min(1 - 1e-9, max(1e-9, expected_hits / n))
        fitted = min(1 - 1e-12, max(1e-12, (hits + 20 * p) / (n + 20)))
        result[key] = (n, log(fitted / (1 - fitted)) - log(p / (1 - p)))
    return result


def _estimate(table, p, keys):
    for key in reversed(keys):
        n, delta = table.get(key, (0, 0))
        if n >= 12:
            odds = p / (1 - p) * exp(delta)
            return odds / (1 + odds)
    return p


class PartnerTeam:
    def __init__(self, ranker, classifier, tables, settings):
        self.ranker = ranker
        self.classifier = classifier
        self.tables = tables
        self.settings = settings

    @classmethod
    def load(cls, path):
        with open(path) as source:
            state = json.load(source)
        if state["format"] != FORMAT:
            raise ValueError("Wrong mixed-partner policy format")
        rank = state["ranker"]
        if (len(rank["weights"]) != DIM or not all(map(isfinite, rank["weights"]))
                or not isfinite(rank["margin"]) or rank["margin"] < 0):
            raise ValueError("Invalid frozen ranker weights")
        cls_data = state["classifier"]
        tables = state["clue_playability_log_odds"]
        if len(tables) != 2 or any(n < 1 or not isfinite(d) for t in tables for n, d in t.values()):
            raise ValueError("Invalid clue playability table")
        settings = Settings(**state["selected"])
        if (not 0 <= settings.convention_gate <= settings.risky_gate <= 1
                or not 0 <= settings.extra_play_gate <= 1 or type(settings.help_first) is not bool
                or not 0 < cls_data["tempering"] <= 1):
            raise ValueError("Invalid partner controller thresholds")
        return cls(ClueRanker(tuple(rank["weights"]), rank["margin"], rank.get("flexible", False)),
                   PartnerModel(cls_data["table"], .5, cls_data["tempering"]), tables, settings)

    def prepare(self, view):
        conventional = self.ranker.choose(view)
        literal = choose(view, "lantern")
        help_move = partner_clue(view) or literal
        probability = self.classifier.group_probability(view)
        chances = _play_probabilities(view)
        estimates = []
        for i, p, keys in _clue_slots(view, chances):
            a, b = (_estimate(t, p, keys) for t in self.tables)
            estimates.append((probability * a + (1 - probability) * b, -i))
        extra_p, neg_index = max(estimates, default=(0, 0))
        dead = None
        if literal["type"] == "discard" or help_move["type"] == "discard":
            dead = next((i for i, (safe, _) in enumerate(discard_costs(view)) if safe), None)
        # Outgoing clues that literal Lantern would also send need no extra
        # partner-style confidence. A convention-only play can lose a fuse.
        unsafe = ((conventional["type"] == "play" and chances[conventional["index"]] < .999999)
                  or (conventional["type"] == "hint" and conventional not in (literal, help_move)))
        final = final_action(view) if view["final_turns"] == 1 else None
        return conventional, literal, help_move, probability, unsafe, extra_p, -neg_index, dead, final

    @staticmethod
    def decide(view, state, settings):
        conventional, literal, help_move, pg, risky, chance, slot, dead, final = state
        threshold = settings.risky_gate if risky else settings.convention_gate
        if pg >= threshold and view["lives"] == 3:
            move = conventional
        else:
            move = help_move if settings.help_first else literal
            if move["type"] != "play" and view["lives"] > 1 and chance > settings.extra_play_gate:
                move = {"type": "play", "index": slot}
            if move["type"] == "discard" and dead is not None:
                move = {"type": "discard", "index": dead}
        if final and move["type"] != "play":
            return final
        return move

    def choose(self, view):
        return self.decide(view, self.prepare(view), self.settings)


def _calibration_deal(index, *, seed, stage, prototype, settings):
    """Compare controllers on both partner styles and both seats on a fresh deck."""
    deck, _ = _deck(seed, stage, index)
    scores = [[0, 0] for _ in settings]
    actions = transitions = 0
    for style, partner in enumerate(STYLES):
        for subject in (0, 1):
            stack = [(Game(deck, empty_clues=True), list(range(len(settings))))]
            while stack:
                game, ids = stack.pop()
                while not game.over:
                    if game.turn >= MAX_TURNS:
                        raise RuntimeError("Partner calibration exceeded turn limit")
                    view = game.view(game.current)
                    if game.current != subject:
                        game.apply(choose(view, partner))
                        transitions += 1
                        continue
                    state = prototype.prepare(view)
                    groups = {}
                    for idx in ids:
                        move = prototype.decide(view, state, settings[idx])
                        signature = tuple(sorted(move.items()))
                        groups.setdefault(signature, (move, []))[1].append(idx)
                    first, *others = groups.values()
                    for move, group in others:
                        copy = deepcopy(game)
                        copy.apply(move)
                        stack.append((copy, group))
                    game.apply(first[0])
                    ids = first[1]
                    transitions += len(groups)
                for idx in ids:
                    scores[idx][style] += game.score
                    actions += game.turn
    return scores, actions, transitions


def _measure(pool, seed, stage, deals, prototype, options):
    # Each deck is its own independent unit. Two seats contribute equally.
    run = partial(_calibration_deal, seed=seed, stage=stage, prototype=prototype, settings=options)
    total = [[0, 0] for _ in options]
    actions = transitions = 0
    for scores, cost, physical in (map(run, range(deals)) if pool is None else pool.map(run, range(deals))):
        for target, row in zip(total, scores):
            for i, value in enumerate(row):
                target[i] += value
        actions += cost
        transitions += physical
    return [[v / (2 * deals) for v in row] for row in total], actions, transitions


def train(ranker, partner_model, deals, calibration_deals, seed, workers=1, ranker_margin=None):
    if min(deals, calibration_deals, workers) < 1 or seed < 0:
        raise ValueError("Use positive deal and worker counts and a nonnegative seed")
    r = ClueRanker.load(ranker, margin=ranker_margin)
    classifier = PartnerModel.load(partner_model)
    stats = [defaultdict(lambda: [0, 0.0, 0.0]) for _ in STYLES]
    actions = 0
    options = _settings()
    manager = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    with manager as pool:
        jobs = [(seed, i) for i in range(deals)]
        for observations, spent in (map(_observations, jobs) if pool is None else pool.map(_observations, jobs)):
            for target, table in zip(stats, observations):
                for key, values in table.items():
                    row = target[key]
                    for i, value in enumerate(values):
                        row[i] += value
            actions += spent
        tables = [_odds_table(data) for data in stats]
        model = PartnerTeam(r, classifier, tables, options[0])
        scores, cost, transitions = _measure(pool, seed, "controller-selection", calibration_deals, model, options)
        ranked = sorted(range(len(options)), key=lambda i: (min(scores[i]), sum(scores[i]), -i), reverse=True)
        finalists = ranked[:3]
        final_scores, final_cost, final_transitions = _measure(
            pool, seed, "controller-confirmation", calibration_deals, model, [options[i] for i in finalists])
        best = max(range(len(finalists)), key=lambda i: (min(final_scores[i]), sum(final_scores[i]), -i))
    return {"format": FORMAT, "ranker": {"weights": r.weights, "margin": r.margin, "flexible": r.flexible},
            "classifier": {"table": classifier.table, "tempering": classifier.tempering},
            "clue_playability_log_odds": tables, "selected": asdict(options[finalists[best]]),
            "styles": STYLES, "seed": seed, "matched_label_deals": deals, "label_actions": actions,
            "calibration_deals_per_stage": calibration_deals, "calibration_actions": cost + final_cost,
            "calibration_simulator_transitions": transitions + final_transitions,
            "calibration_games": 4 * calibration_deals * (len(options) + len(finalists)),
            "candidates": [asdict(s) for s in options], "calibration_score_group_lantern": scores,
            "finalist_indices": finalists, "confirmation_score_group_lantern": final_scores,
            "selection": "highest worst partner mean, then highest overall mean, then first",
            "parents_sha256": {name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                               for name, path in (("ranker", ranker), ("classifier", partner_model))},
            "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                               for name in ("partner_team.py", "partner_model.py", "clue_ranker.py",
                                            "discard_policy.py", "group_policy.py", "bots.py", "endgame.py")}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ranker", type=Path, required=True)
    p.add_argument("--ranker-margin", type=float)
    p.add_argument("--partner-model", type=Path, required=True)
    p.add_argument("--deals", type=int, required=True)
    p.add_argument("--calibration-deals", type=int, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = vars(p.parse_args())
    output = a.pop("output")
    if output.exists():
        p.error("Choose a fresh output filename")
    result = train(**a)
    write_report(result, output)
    print(json.dumps({k: result[k] for k in ("selected", "label_actions", "calibration_actions",
                                             "confirmation_score_group_lantern")}))


if __name__ == "__main__":
    main()
