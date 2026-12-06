"""Give a full-score search more time to complete stacks near the attainable ceiling."""

import argparse
from collections import Counter
import json
from pathlib import Path

from hanabi.evaluate import paired_lift, write_report
from hanabi import recurrent_search
from hanabi.recurrent_search import RecurrentSearch
from hanabi.response_saves import _ceilings


def eligible(view, regular_horizon, tempo_horizon):
    if not regular_horizon < view["remaining"] <= tempo_horizon:
        return False
    _, ceilings = _ceilings(view)
    missing = sum(ceilings.values()) - view["score"]
    return 1 <= missing <= 5


class GatedTempo:
    """Reconsider unchanged baseline moves in an extended, score-limited window."""

    def __init__(self, control, horizon=12):
        self.actor = control.actor
        self.control = control
        self.cost = Counter()
        self.control.cost = self.cost
        self.tempo = RecurrentSearch(
            control.actor,
            control.belief,
            dict(control.cfg, remaining=horizon),
            posterior=control.posterior,
        )
        self.tempo.cost = self.cost

    def search(self, view, natural, logits, state):
        selected = self.control.search(view, natural, logits, state)
        if selected != natural or not eligible(view, self.control.cfg["remaining"], self.tempo.cfg["remaining"]):
            return selected
        previous = self.cost["simulated_actions"]
        move = self.tempo.search(view, natural, logits, state)
        self.cost.update(
            tempo_queries=1,
            tempo_changes=int(move != natural),
            tempo_simulated_actions=self.cost["simulated_actions"] - previous,
        )
        return move


def _init(paths):
    released = RecurrentSearch.load(paths["released"])
    challenger = GatedTempo(RecurrentSearch.load(paths["tempo"]))
    recurrent_search._POLICIES = {"released": released, "tempo": challenger}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--deals", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.deals < 1 or args.workers < 1:
        parser.error("Use at least one matched deal and worker")
    recurrent_search._init = _init
    recurrent_search.compare(
        {"released": args.model, "tempo": args.model},
        args.output,
        args.seed,
        args.deals,
        args.workers,
        trace="tempo",
    )
    with args.output.open() as file:
        result = json.load(file)
    delta = [row["tempo"]["score"] - row["released"]["score"] for row in result["rows"]]
    report = dict(
        deals=args.deals,
        split=result["split"],
        seed=args.seed,
        reference=result["summary"]["released"],
        candidate=result["summary"]["tempo"],
        tape=result["replay"],
        paired_lift=paired_lift(delta, f"gated-tempo:{args.seed}"),
        outcomes=dict(sorted(Counter(delta).items())),
    )
    write_report(report, args.output.with_suffix(".summary.json"))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
