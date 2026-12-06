import importlib.util
import unittest
from copy import deepcopy
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires NumPy")
class RecurrentProtectionTests(unittest.TestCase):
    def test_eligible_actions_and_features_are_public_and_legal(self):
        import numpy as np
        from hanabi.accelerated import observation
        from hanabi.bots import choose
        from hanabi.game import Game
        from hanabi.response_recurrent import DIM, _features, _options

        game = Game(4831901)
        checked = 0

        class IdentityBelief:
            def predict(self, x, prior):
                return prior

        with patch.object(Game, "training_hand", side_effect=AssertionError):
            while not game.over:
                view = game.view(game.current)
                obs = observation(view)
                ref = choose(view, policy="group")
                moves = _options(view, ref, obs)
                if moves:
                    rows = _features(deepcopy(view), ref, moves, obs, np.zeros(20), IdentityBelief())
                    self.assertTrue(all(m != ref and m in view["legal"] for m in moves))
                    self.assertEqual(rows["literal"].shape, (len(moves), DIM))
                    np.testing.assert_array_equal(rows["literal"], rows["belief"])
                    self.assertTrue(np.isfinite(rows["belief"]).all())
                    checked += 1
                game.apply(ref)
        self.assertGreater(checked, 3)

    def test_counterfactual_copies_each_seats_correct_state(self):
        from hanabi.bots import choose
        from hanabi.game import Game
        from hanabi.response_recurrent import _fork_score

        class Stateful:
            def step(self, view, state):
                # The training root already advanced its actor's memory for this turn.
                self_count = sum(e["player"] == view["seat"] for e in view["history"])
                if self_count != state:
                    raise AssertionError("Mismatched recurrent states")
                return choose(view, policy="group"), state + 1

        actor = Stateful()
        game = Game(919875)
        states = [0, 0]
        for _ in range(16):
            s = game.current
            action, states[s] = actor.step(game.view(s), states[s])
            game.apply(action)
        s = game.current
        action, states[s] = actor.step(game.view(s), states[s])
        before = game.view(s)
        score, cost = _fork_score(game, action, states, actor)
        self.assertEqual(before, game.view(s))
        game.apply(action)
        while not game.over:
            s = game.current
            move, states[s] = actor.step(game.view(s), states[s])
            game.apply(move)
        self.assertEqual((score, cost), (game.score, game.turn - 16))
