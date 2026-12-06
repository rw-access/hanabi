from types import SimpleNamespace
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires NumPy")
class ProtectiveTests(unittest.TestCase):
    def test_proposals_refer_to_visible_last_copies_and_honest_clues(self):
        from hanabi.distill_ranker import DistilledPolicy
        from hanabi.game import Game
        from hanabi.response_saves import _opportunities, _ceilings

        a = DistilledPolicy(18)
        for seed in range(60):
            g = Game(seed)
            v = g.view(0)
            ref = {"type": "play", "index": 0}
            options = _opportunities(v, ref, a)
            if options:
                break
        self.assertTrue(options)
        copies, ceil = _ceilings(v)
        for clue, _, protected in options:
            self.assertIn(clue, v["legal"])
            for i in protected:
                c = v["partner"][i]
                self.assertIn(i, (0, 1))
                self.assertEqual(c[clue["kind"]], clue["value"])
                self.assertEqual(copies[c["color"], c["rank"]], 1)
                self.assertLessEqual(c["rank"], ceil[c["color"]])
        self.assertFalse(_opportunities(v, options[0][0], a))

    def test_probe_uses_only_one_observation_and_rejects_low_advantage(self):
        import numpy as np
        from hanabi.distill_ranker import DistilledPolicy
        from hanabi.game import Game
        from hanabi.response_saves import ProtectiveResponse, _opportunities, DIM

        a = DistilledPolicy(18)
        for seed in range(60):
            g = Game(seed)
            v = g.view(0)
            ref = {"type": "play", "index": 0}
            options = _opportunities(v, ref, a)
            if options:
                break
        team = SimpleNamespace(actor=a, choose=lambda view: ref)
        value = SimpleNamespace(scores=lambda x: x[:, :, 0] * 5)
        m = ProtectiveResponse(team, value, np.zeros(DIM), dict(worlds=2, margin=0.3), "literal")
        m.fast = a
        with patch.object(Game, "training_hand", side_effect=AssertionError):
            rows = m.responses(v, ref, options, "literal")
            choice = m.choose(v)
        self.assertEqual(choice, ref)
        self.assertTrue(all(x.shape == (DIM,) and np.isfinite(x).all() for _, x in rows))
        self.assertEqual(v, g.view(0))

    def test_own_discard_comparisons_keep_legal_card_slots(self):
        from hanabi.distill_ranker import DistilledPolicy
        from hanabi.game import Game
        from hanabi.response_saves import _discard_options

        actor = DistilledPolicy(81)
        g = Game(56)
        g.apply(next(m for m in g.view(0)["legal"] if m["type"] == "hint"))
        v = g.view(1)
        for ref in (m for m in v["legal"] if m["type"] == "discard"):
            alternatives = _discard_options(v, ref, actor)
            if alternatives:
                break
        self.assertTrue(alternatives)
        self.assertTrue(
            all(m in v["legal"] and m != ref and m["type"] == "discard" for m, _, _ in alternatives)
        )
        self.assertEqual(_discard_options(v, {"type": "play", "index": 0}, actor), [])
