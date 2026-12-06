from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "response-clue research requires optional NumPy")
class ResponseClueTests(unittest.TestCase):
    def setUp(self):
        from hanabi.pragmatic_belief import PragmaticBelief
        from hanabi.clue_ranker import DIM, FORMAT as RANKER_FORMAT
        from hanabi.distill_ranker import DistilledPolicy, FEATURES
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.actor_path = Path(scratch.name, "actor.npz")
        self.belief_path = Path(scratch.name, "belief.npz")
        self.actor = DistilledPolicy(1)
        for weights in self.actor.weights.values():
            weights.fill(0)
        self.actor.weights["input"][FEATURES.index("rank_hint"), 0] = 1
        self.actor.weights["output"][0] = 1
        self.belief = PragmaticBelief({"format": RANKER_FORMAT, "weights": [0.] * DIM, "margin": .25})
        self.belief.w["output"][:] = np.linspace(-.5, .5, len(self.belief.w["output"]))
        self.actor.save(self.actor_path)
        self.belief.save(self.belief_path)

    def test_sampled_worlds_respect_capacity_and_every_clue(self):
        from hanabi.response_clues import _hand_worlds
        from hanabi.pragmatic_belief import encode
        from hanabi.group_policy import _public_copies
        from hanabi.endgame import _world
        from hanabi.game import Game
        for empty in (True, False):
            game = Game(8, empty_clues=empty)
            for _ in range(6):
                game.apply(self.actor.choose(game.view(game.current)))
            view = game.view(game.current)
            x, prior = encode(view)
            expected = Counter(_public_copies(view))
            expected.subtract((c["color"], c["rank"]) for c in view["partner"])
            for draws in _hand_worlds(view, self.belief.predict(x, prior), 4):
                self.assertEqual(Counter((c.color, c.rank) for c in draws), +expected)
                for card, knowledge in zip(draws, view["hand"]):
                    self.assertIn(card.color, knowledge["colors"])
                    self.assertIn(card.rank, knowledge["ranks"])
                self.assertEqual(_world(view, draws).view(game.current), view)

    def test_scores_depend_only_on_observing_seat_and_preserve_legality(self):
        from hanabi.response_clues import ResponseClues, DIM, _parent_moves, _vectors
        from hanabi.game import Game
        for empty in (True, False):
            game = Game(188, empty_clues=empty)
            while not game.over:
                view = game.view(game.current)
                natural, candidates = _parent_moves(self.actor, view)
                if candidates:
                    break
                game.apply(natural)
            self.assertTrue(candidates)
            other = deepcopy(game)
            own = other._hands[other.current][0]
            valid = next(j for j, c in enumerate(other._deck) if c != own.card and c.color in own.colors and c.rank in own.ranks)
            own.card, other._deck[valid] = other._deck[valid], own.card
            self.assertEqual(other.view(other.current), view)
            model = ResponseClues(self.actor, self.belief, np.zeros(DIM), mode="belief", worlds=2, margin=0.)
            with patch.object(Game, "training_hand", side_effect=AssertionError):
                self.assertEqual(model.choose(view), natural)
                self.assertEqual(model.choose(other.view(other.current)), natural)
                a = _vectors(view, candidates, natural, self.actor, self.belief, ("literal",), 1)
                b = _vectors(other.view(other.current), candidates, natural, self.actor, self.belief, ("literal",), 1)
            for (m, x, v), (mm, xx, vv) in zip(a["literal"], b["literal"]):
                np.testing.assert_array_equal(x, xx)
                self.assertEqual((m, v), (mm, vv))
                self.assertIn(m, view["legal"])

    def test_fit_composite_and_matched_training_domains(self):
        from hanabi.response_clues import collect, fit, ResponseClues, _training_deck
        from hanabi.evaluate import deal_seeds
        from hanabi.game import Game
        self.assertGreaterEqual(_training_deck(2, 0), 1 << 63)
        self.assertLess(deal_seeds("validation", 2, 0)[0], 1 << 62)
        with TemporaryDirectory() as d:
            data, model = Path(d, "data"), Path(d, "response.npz")
            report = collect(self.actor_path, self.belief_path, data, deals=1, seed=9, workers=1,
                             roots_per_deal=2, alternatives=2, worlds=1)
            self.assertLessEqual(report["alternatives"], 4)
            self.assertGreater(report["environment_actions"], 1)
            fit(data, self.actor_path, self.belief_path, model)
            with np.load(data / "examples.npz") as z:
                self.assertEqual(len(z["target"]), len(z["belief"]))
                self.assertEqual(z["literal"].shape, z["belief"].shape)
            for mode in ("literal", "belief"):
                result = ResponseClues.load(model, mode=mode)
                for empty in (False, True):
                    view = Game(1, empty_clues=empty).view(0)
                    self.assertIn(result.choose(view), view["legal"])

    def test_joint_sampler_matches_literal_and_likelihood_tilt(self):
        from hanabi.game import Game
        from hanabi.pragmatic_belief import CARDS, encode
        from hanabi.response_clues import _joint_worlds
        game = Game(19)
        view = game.view(0)
        _, p = encode(view)
        fives = np.array([r == 5 for _, r in CARDS])
        q = p.copy()
        q[0, fives] *= 5
        q[0] /= q[0].sum()
        for target in (p, q):
            # Only slot 0 has a likelihood adjustment, so its exact marginal is known.
            worlds = _joint_worlds(view, p, target, 512)
            observed = sum(w[0].rank == 5 for w in worlds) / len(worlds)
            self.assertAlmostEqual(observed, float(target[0, fives].sum()), delta=.06)
            self.assertTrue(all(len(w) == len(view["hand"]) + view["remaining"] for w in worlds))
            self.assertGreater(len({tuple(w[-4:]) for w in worlds}), 50)
            self.assertEqual(worlds[:2], _joint_worlds(view, p, target, 2))

    def test_search_reconstructs_only_public_information_and_respects_budget(self):
        from hanabi.game import Game
        from hanabi.response_clues import ResponseClues, ResponseSearch, DIM
        original = ResponseClues(self.actor, self.belief, np.zeros(DIM), mode="literal", worlds=1, margin=0.)
        model = ResponseSearch(original, {"worlds": 2, "actions": 2, "remaining": 40,
                                         "margin": .15, "stderr": .45, "allow_discard": True})
        g = Game(578)
        with patch.object(Game, "training_hand", side_effect=AssertionError):
            move = model.choose(g.view(0))
        self.assertIn(move, g.view(0)["legal"])
        self.assertEqual(g.turn, 0)
        self.assertLessEqual(model.cost["alternatives"], 1)
        self.assertGreater(model.cost["simulated_actions"], 0)

    def test_synthetic_rollout_ownership_preserves_terminal_results(self):
        from hanabi.game import Game
        from hanabi.endgame import _world
        from hanabi.response_clues import _rollout
        from hanabi.game import Card
        g = Game(210)
        for _ in range(8):
            g.apply(self.actor.choose(g.view(g.current)))
        v = g.view(g.current)
        cards = [Card(**c) for c in g.training_hand(g.current)] + g._deck
        for move in v["legal"][::3]:
            expected = _rollout(g, move, self.actor)
            fresh = _world(v, cards)
            self.assertEqual(expected, _rollout(fresh, move, self.actor, fresh_world=True))
            self.assertTrue(fresh.over)
        self.assertEqual(g.view(g.current), v)
