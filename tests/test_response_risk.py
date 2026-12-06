import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires NumPy")
class RiskTests(unittest.TestCase):
    def test_visible_chance_is_counted_only_if_the_identity_was_critical(self):
        import numpy as np
        from hanabi.game import Game
        from hanabi.response_risk import opportunities, HISTORY
        from hanabi.pragmatic_belief import CARDS

        g = Game(3)
        v = g.view(0)
        clue = next(
            m
            for m in v["legal"]
            if m["type"] == "hint" and m["kind"] == "color" and v["partner"][0]["color"] != m["value"]
        )
        self.assertTrue((opportunities(v) == 0).all())
        g.apply(clue)
        e = opportunities(g.view(1))
        idx = HISTORY.index("chop_other_hint")
        self.assertAlmostEqual(float(e[0, CARDS.index(("red", 5)), idx]), np.log(2), places=6)
        self.assertEqual(float(e[0, CARDS.index(("red", 1)), idx]), 0)
        g.apply({"type": "discard", "index": 0})
        now = opportunities(g.view(1))
        self.assertTrue((now[-1] == 0).all())

    def test_zero_correction_and_literal_control_preserve_support(self):
        import numpy as np
        from types import SimpleNamespace
        from hanabi.game import Game
        from hanabi.pragmatic_belief import PragmaticBelief
        from hanabi.clue_ranker import DIM, FORMAT
        from hanabi.response_risk import features, RiskDiscard, NAMES, UNITS

        prior_model = PragmaticBelief(dict(format=FORMAT, weights=[0.0] * DIM, margin=0.25))
        parent = SimpleNamespace(actor=None, team=SimpleNamespace(late=SimpleNamespace(belief=prior_model)))
        w = dict(w=np.zeros((len(NAMES), UNITS)), b=np.zeros(UNITS), out=np.zeros(UNITS))
        v = Game(18).view(0)
        x, p, q = features(v, prior_model)
        self.assertEqual(x.shape, (5, 25, len(NAMES)))
        for mode in ("literal", "belief"):
            model = RiskDiscard(parent, w, "history", 0.2, mode)
            np.testing.assert_allclose(model.posterior(x, p, q), p if mode == "literal" else q, atol=1e-7)
