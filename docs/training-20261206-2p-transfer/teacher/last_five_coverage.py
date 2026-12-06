"""Extend early protection candidates to fives outside the usual discard slots."""

import argparse
from pathlib import Path

from hanabi import recurrent_search
from hanabi.accelerated import move_id, observation
from hanabi.recurrent_search import RecurrentSearch
from hanabi.response_recurrent import _chop_risks


_RELEASED_CANDIDATES = recurrent_search._early_candidates


class CoverFives(RecurrentSearch):
    """Keep the frozen outcome checks and offer more clues for endangered fives."""

    def candidates(self, view, natural, logits, encoded, q, *, expanded=False):
        old = _RELEASED_CANDIDATES(view, natural, logits, encoded, q, expanded=expanded)
        if not expanded or not view["clues"]:
            return old
        marked, losses, _ = _chop_risks(view, observation(view))
        first_three = [i for i in range(len(view["partner"])) if not marked[i]][:3]
        watch = [
            card for slot, card in enumerate(view["partner"])
            if losses[slot] and card["rank"] == 5 and slot not in first_three
        ]
        if natural["type"] == "hint":
            watch = [card for card in watch if card[natural["kind"]] != natural["value"]]
        if not watch:
            return old
        extra = [
            move for move in view["legal"]
            if move["type"] == "hint" and move != natural and move not in old
            and any(card[move["kind"]] == move["value"] for card in watch)
        ]
        if not extra:
            return old
        extra.sort(key=lambda move: (-logits[move_id(move)], move_id(move)))
        self.cost.update(coverage_queries=1, extra_clues=len(extra))
        return (old or [natural]) + extra

    def search(self, view, natural, logits, state):
        # Each evaluator worker runs one game at a time. Restore the shared
        # candidate function before evaluating the unmodified control.
        prior = recurrent_search._early_candidates
        recurrent_search._early_candidates = self.candidates
        try:
            return super().search(view, natural, logits, state)
        finally:
            recurrent_search._early_candidates = prior


def _init(paths):
    recurrent_search._POLICIES = {
        "released": RecurrentSearch.load(paths["released"]),
        "coverage": CoverFives.load(paths["coverage"]),
    }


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
        {"released": args.model, "coverage": args.model},
        args.output,
        args.seed,
        args.deals,
        args.workers,
        trace="coverage",
    )


if __name__ == "__main__":
    main()
