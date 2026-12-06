from copy import deepcopy
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires NumPy")
class ReceiverTests(unittest.TestCase):
    def test_sender_preclue_observation_recovery(self):
        from hanabi.game import Card, Game
        from hanabi.bots import choose
        from hanabi.endgame import _world
        from hanabi.response_receiver import _pre_clue

        for empty in (False, True):
            g = Game(4580511, empty_clues=empty)
            checked = 0
            while not g.over:
                sender = g.current
                seen = g.view(sender)
                m = choose(seen, policy="group")
                g.apply(m)
                if m["type"] != "hint" or g.over:
                    continue
                now = g.view(g.current)
                before = _pre_clue(now)
                cards = [Card(**c) for c in g.training_hand(g.current)] + g._deck
                self.assertEqual(_world(before, cards).view(sender), seen)
                checked += 1
            self.assertGreater(checked, 5)

    def test_inverse_is_public_deterministic_and_normalized(self):
        import numpy as np
        from hanabi.game import Game
        from hanabi.distill_ranker import DistilledPolicy
        from hanabi.pragmatic_belief import encode
        from hanabi.response_receiver import _inversion

        g = Game(48)
        g.apply(next(m for m in g.view(0)["legal"] if m["type"] == "hint"))
        v = g.view(1)
        actor = DistilledPolicy(1)
        _, prior = encode(v)
        with patch.object(Game, "training_hand", side_effect=AssertionError):
            q = _inversion(v, actor, prior, prior, 12, 0.1)
            np.testing.assert_allclose(q, _inversion(deepcopy(v), actor, prior, prior, 12, 0.1))
        self.assertTrue(np.all(q[prior == 0] == 0))
        np.testing.assert_allclose(q.sum(axis=1), 1)
        self.assertEqual(g.view(1), v)

    def test_combined_policy_prioritizes_a_real_search_override(self):
        from types import SimpleNamespace
        from hanabi.response_receiver import ResponseTeam
        from hanabi.game import Game

        g = Game(723)
        g.apply(next(m for m in g.view(0)["legal"] if m["type"] == "hint"))
        view = g.view(1)
        original, looked, answered = view["legal"][:3]

        def fixed(m):
            return SimpleNamespace(choose=lambda v: m)

        late = fixed(looked)
        late.actor = fixed(original)
        late.config = {"remaining": 40}
        model = ResponseTeam(late, fixed(answered))
        self.assertEqual(model.choose(view), looked)
        late.choose = lambda v: original
        self.assertEqual(model.choose(view), answered)
