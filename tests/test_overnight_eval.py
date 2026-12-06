import argparse
from collections import Counter
import unittest

from hanabi.arena import play
from hanabi.overnight_eval import evaluate, parse_candidate


class OvernightEvaluationTests(unittest.TestCase):
    def test_shared_games_match_arena_and_pair_by_deal(self):
        report = evaluate([], ["literal", "random"], ["self", "literal", "random"], 3, 42,
                          "validation", empty_clues=False)
        orders = report["orders"]
        self.assertEqual(len(orders), 4)
        deltas = []
        for row in report["deals"]:
            scores = {}
            for order, result in zip(orders, row["games"]):
                score, end = play(row["deck_seed"], order, row["seat_seeds"])
                self.assertEqual((result["score"], result["end"]), (score, end))
                scores[order] = score
            two_seats = (scores["random", "literal"] + scores["literal", "random"]) / 2
            deltas.append(two_seats - scores["literal", "literal"])
        summary = report["summary"]["random"]["literal"]
        self.assertEqual(summary["games"], 6)
        self.assertEqual(summary["paired_lift"]["literal"]["mean"], sum(deltas) / 3)
        self.assertEqual(report["summary"]["literal"]["literal"]["games"], 3)
        candidate_actions = Counter()
        for row in report["deals"]:
            for order, game in zip(orders, row["games"]):
                if set(order) == {"literal", "random"}:
                    candidate_actions.update(game["actions"][order.index("random")])
        self.assertEqual(summary["candidate_action_counts"], dict(candidate_actions))

    def test_multiworker_output_is_deterministic_and_rules_match(self):
        args = ([], ["random"], ["self"], 3, 42, "test")
        report = evaluate(*args, workers=2)
        self.assertEqual(report, evaluate(*args))
        for row in report["deals"]:
            self.assertGreaterEqual(row["deck_seed"], 1 << 62)
            score, end = play(row["deck_seed"], ("random", "random"), row["seat_seeds"], empty_clues=True)
            self.assertEqual((row["games"][0]["score"], row["games"][0]["end"]), (score, end))

    def test_reject_ambiguous_names_and_methods(self):
        with self.assertRaises(ValueError):
            evaluate([], ["random", "random"], ["self"], 2, 42, "test")
        for invalid in ("x=y", "ranker@nan:n=path", "apprentice@0:n=path", "partner@1.1:n=path"):
            with self.assertRaises(argparse.ArgumentTypeError):
                parse_candidate(invalid)
        name, kind, path, margin = parse_candidate("ranker@0.5:clue=path")
        self.assertEqual((name, kind, str(path), margin), ("clue", "ranker", "path", .5))

    def test_partner_threshold_optional(self):
        _, kind, _, threshold = parse_candidate("partner:style=model")
        self.assertEqual(kind, "partner")
        self.assertIsNone(threshold)
        self.assertEqual(parse_candidate("partner@0.6:style=model")[-1], .6)

    def test_composite_and_search_configs(self):
        for name in ("endgame", "search", "distill", "late", "team", "advantage"):
            self.assertEqual(parse_candidate(f"{name}:{name}=checkpoint.json")[:2], (name, name))
