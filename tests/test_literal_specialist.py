import json
from pathlib import Path
import tempfile
import unittest

from hanabi.bots import choose
from hanabi.game import Game
from hanabi.literal_specialist import DIM, Features, LiteralSpecialist, _candidates, _finish, _sample

try:
    import numpy
except ImportError:
    numpy = None


class SpecialistTests(unittest.TestCase):
    def test_feature_shapes_safe_last_fuse_and_hidden_identity(self):
        game = Game(187, empty_clues=True)
        view = game.view(0)
        view["lives"] = 1
        base = choose(view, "lantern")
        first = _candidates(view, base)
        self.assertTrue(first)
        for move, vector in first:
            self.assertIn(move, view["legal"])
            self.assertEqual(len(vector), DIM)
            if move["type"] == "play":
                self.assertTrue(Features(view).one(move)[7])
        own = game._hands[0][0]
        own.card, game._deck[0] = game._deck[0], own.card
        changed = game.view(0)
        changed["lives"] = 1
        self.assertEqual(first, _candidates(changed, choose(changed, "lantern")))

    def test_stratified_budget_and_baseline_branch(self):
        from random import Random
        game, expected = Game(711, empty_clues=True), Game(711, empty_clues=True)
        view = game.view(0)
        base = choose(view, "lantern")
        candidates = _candidates(view, base)
        anchor = candidates[-1][0]
        sample = _sample(candidates, 3, Random(7), anchor)
        self.assertEqual(len(sample), min(3, len(candidates)))
        self.assertIn(anchor, [a for a, _ in sample])
        while not expected.over:
            expected.apply(choose(expected.view(expected.current), "lantern"))
        score, spent = _finish(game, base, 0, None)
        self.assertEqual((score, spent), (expected.score, expected.turn))
        self.assertEqual(game.turn, 0)

    def test_zero_weights_reproduce_anchor(self):
        model = LiteralSpecialist((0,) * DIM, 0)
        game = Game(211, empty_clues=True)
        while not game.over:
            view = game.view(game.current)
            move = model.choose(view)
            self.assertEqual(move, choose(view, "lantern"))
            game.apply(move)

    @unittest.skipIf(numpy is None, "NumPy required to fit specialist")
    def test_controlled_fit_reproducibility_and_model_modes(self):
        from hanabi.clue_ranker import DIM as rank_dim, FORMAT as rank_format
        from hanabi.literal_specialist import train
        from hanabi.partner_model import train as fit_classifier
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ranker = root / "rank.py.json"
            ranker.write_text(json.dumps({"format": rank_format, "weights": [0] * rank_dim, "margin": .25}))
            partner = root / "style.json"
            partner.write_text(json.dumps(fit_classifier(1, 775)))
            kwargs = dict(positions=5, seed=6, alternatives=2, ranker=ranker, partner_model=partner)
            fit = train(**kwargs)
            parallel = train(**kwargs, workers=2)
            self.assertEqual(fit, parallel)
            self.assertEqual(fit["positions"], 5)
            self.assertEqual(sum(fit["intervention_types"].values()), fit["counterfactuals"])
            self.assertLessEqual(fit["counterfactuals"], 10)
            self.assertEqual(fit["partner"], "lantern")
            out = root / "fit.json"
            out.write_text(json.dumps(fit))
            v = Game(189, empty_clues=True).view(0)
            for mode in ("literal", "mixed"):
                self.assertIn(LiteralSpecialist.load(out, mode=mode).choose(v), v["legal"])
            self.assertEqual(LiteralSpecialist.load(out, mode="literal", margin=1e6).choose(v), choose(v, "lantern"))


if __name__ == "__main__":
    unittest.main()
