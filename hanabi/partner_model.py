"""Infer Group vs literal partner style from conditional public action frequencies."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
from math import exp, isfinite, log
from pathlib import Path
from random import Random

from .arena import MAX_TURNS
from .bots import choose
from .game import COLORS, MAX_CLUES, RANKS, Game
from .group_policy import Mark, _chop, _meaning


FORMAT = "hanabi-partner-response-v1"
STYLES = ("group", "lantern")
ACTIONS = (
    "literal-play", "signalled-play", "other-play",
    "chop-discard", "painted-discard", "other-discard",
    "empty-hint", "save-hint", "color-play-hint", "rank-play-hint",
)


@dataclass
class PublicSlot:
    mark: Mark
    colors: set
    ranks: set

    @classmethod
    def fresh(cls):
        return cls(Mark(), set(COLORS), set(RANKS))


def _responses(history):
    """Yield the observed actor's action given its preceding public context.

    Outcomes are classified at decision time. A play's subsequent success,
    the card revealed, and future partner behavior do not enter its label.
    """
    hands = [[PublicSlot.fresh() for _ in range(5)] for _ in range(2)]
    heights = dict.fromkeys(COLORS, 0)
    draws = 40
    clues = MAX_CLUES
    previous = "opening"
    for event in history:
        actor, kind = event["player"], event["type"]
        hand, other = hands[actor], hands[1 - actor]
        literal = [all(rank == heights[color] + 1 for rank in s.ranks for color in s.colors)
                   for s in hand]
        signalled = []
        for s in hand:
            inferred = {(c, r) for c, r in (s.mark.play or ()) if c in s.colors and r in s.ranks}
            signalled.append(bool(inferred) and all(r == heights[c] + 1 for c, r in inferred))
        ready = "literal" if any(literal) else "signal" if any(signalled) else "none"
        tokens = "full" if clues == MAX_CLUES else "zero" if not clues else "available"
        phase = "end" if not draws else "normal"
        # Back off progressively for sparsely represented public histories.
        keys = (tokens, f"{tokens}/{ready}", f"{tokens}/{ready}/{previous}",
                f"{tokens}/{ready}/{previous}/{phase}")
        if kind == "hint":
            matched = event["matched"]
            outcome = "empty-hint"
            if matched:
                focus, interpretation = _meaning(event, matched, [s.mark for s in other], heights)
                outcome = "save-hint" if interpretation is None else f"{event['kind']}-play-hint"
                for i in matched:
                    other[i].mark.painted = True
                if interpretation is not None:
                    other[focus].mark.play = interpretation
            previous = outcome
            for i, slot in enumerate(other):
                field = slot.colors if event["kind"] == "color" else slot.ranks
                if i in matched:
                    field.intersection_update({event["value"]})
                else:
                    field.discard(event["value"])
            clues -= 1
        else:
            index = event["index"]
            if kind == "play":
                outcome = "literal-play" if literal[index] else "signalled-play" if signalled[index] else "other-play"
            else:
                chop = _chop([s.mark for s in hand])
                outcome = "painted-discard" if hand[index].mark.painted else "chop-discard" if index == chop else "other-discard"
            previous = kind
            hand.pop(index)
            if draws:
                draws -= 1
                hand.append(PublicSlot.fresh())
            if kind == "discard":
                clues = min(MAX_CLUES, clues + 1)
            elif event["success"]:
                c, r = event["card"]["color"], event["card"]["rank"]
                heights[c] = r
                if r == 5:
                    clues = min(MAX_CLUES, clues + 1)
        yield actor, keys, outcome


def _job(job):
    seed, start, stop, expert = job
    count = [Counter(), Counter()]
    actions = 0
    for index in range(start, stop):
        rng = Random(f"{FORMAT}/{seed}/{index}")
        deck = rng.getrandbits(63) | (1 << 63)
        observer = rng.randrange(2)
        observers = ("group", "lantern", "adaptive", "expert") if expert else ("group", "lantern", "adaptive")
        prober = rng.choice(observers)
        group_style = rng.choice(("expert", "group")) if expert else "group"
        # Same deck, observer style and seat against both labelled policies.
        for style, policy in enumerate((group_style, "lantern")):
            game = Game(deck, empty_clues=True)
            while not game.over:
                if game.turn >= MAX_TURNS:
                    raise RuntimeError("Partner model rollout exceeded arena turn limit")
                seat = game.current
                name = prober if seat == observer else policy
                view = game.view(seat)
                game.apply(expert.choose(view) if name == "expert" else choose(view, name))
            for actor, keys, outcome in _responses(game.view(observer)["history"]):
                if actor != observer:
                    for key in keys:
                        count[style][key, outcome] += 1
            actions += game.turn
    return count, actions


def _table(counts):
    # Independent symmetric class priors. Context rarity is never an input to the
    # odds. Smooth each conditional categorical distribution toward its parent.
    table = {}
    keys = sorted({key for counts_for_style in counts for key, _ in counts_for_style},
                  key=lambda key: (key.count("/"), key))
    probabilities = [{}, {}]
    for key in keys:
        parent = key.rpartition("/")[0]
        for style, counter in enumerate(counts):
            prior = probabilities[style].get(parent, dict.fromkeys(ACTIONS, 1 / len(ACTIONS)))
            total = sum(counter[key, action] for action in ACTIONS)
            probabilities[style][key] = {
                action: (counter[key, action] + 20 * prior[action]) / (total + 20)
                for action in ACTIONS
            }
        table[key] = {a: log(probabilities[0][key][a] / probabilities[1][key][a]) for a in ACTIONS}
    return table


def train(deals, seed, workers=1, *, group_expert=None, expert_margin=None):
    if deals < 1 or workers < 1:
        raise ValueError("deals and workers must be positive")
    from .clue_ranker import ClueRanker
    expert = ClueRanker.load(group_expert, margin=expert_margin) if group_expert else None
    jobs = [(seed, start, min(deals, start + 4), expert) for start in range(0, deals, 4)]
    counts = [Counter(), Counter()]
    actions = 0
    manager = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    with manager as pool:
        results = pool.map(_job, jobs) if pool is not None else map(_job, jobs)
        for observed, cost in results:
            for target, source in zip(counts, observed):
                target.update(source)
            actions += cost
    return {
        "format": FORMAT, "threshold": 0.45, "tempering": 0.60,
        "log_likelihood_ratios": _table(counts), "seed": seed,
        "matched_deals": deals, "games": deals * 2, "environment_actions": actions,
        "styles": STYLES, "empty_clues": True, "observer_styles": ["group", "lantern", "adaptive"] + (["expert"] if expert else []),
        "group_expert_sha256": hashlib.sha256(Path(group_expert).read_bytes()).hexdigest() if expert else None,
        "expert_margin": expert.margin if expert else None,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


@dataclass(frozen=True)
class PartnerModel:
    table: dict
    threshold: float
    tempering: float

    @classmethod
    def load(cls, path, *, threshold=None):
        with open(path) as source:
            model = json.load(source)
        table = model["log_likelihood_ratios"]
        threshold = model["threshold"] if threshold is None else threshold
        tempering = model["tempering"]
        if (model.get("format") != FORMAT or not 0 < threshold < 1 or not 0 < tempering <= 1
                or not table or any(set(row) != set(ACTIONS) or not all(map(isfinite, row.values()))
                                    for row in table.values())):
            raise ValueError("Invalid partner model checkpoint or threshold")
        return cls(table, threshold, tempering)

    def group_probability(self, view):
        log_odds = 0.0
        for actor, keys, outcome in _responses(view["history"]):
            if actor == view["seat"]:
                continue
            for key in reversed(keys):
                if key in self.table:
                    # Adjacent observations are correlated, especially repeated
                    # clues. Limit the confidence assigned to any single response.
                    evidence = self.table[key][outcome]
                    log_odds += self.tempering * max(-3.0, min(3.0, evidence))
                    break
        return 1 / (1 + exp(-max(-30.0, min(30.0, log_odds))))

    def choose(self, view):
        if view["lives"] < 3:
            return choose(view, "lantern")
        literal = choose(view, "lantern")
        conventional = choose(view, "group")
        if literal == conventional:
            return literal
        if self.group_probability(view) < self.threshold:
            return literal
        return conventional


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deals", required=True, type=int, help="matched decks, two games per deck")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--group-expert", type=Path, help="also sample this frozen ranker as a conventional partner")
    parser.add_argument("--expert-margin", type=float)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output filename")
    result = train(args.deals, args.seed, args.workers, group_expert=args.group_expert, expert_margin=args.expert_margin)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps({k: result[k] for k in ("matched_deals", "games", "environment_actions")}))


if __name__ == "__main__":
    main()
