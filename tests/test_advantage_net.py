import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy"), "optional training dependency NumPy")
class AdvantageNetTests(unittest.TestCase):
    def test_zero_residual_matches_linear_incumbent_through_full_game(self):
        import numpy as np
        from hanabi.advantage_net import AdvantageNet, WIDTH, HIDDEN
        from hanabi.clue_ranker import ClueRanker, DIM
        from hanabi.game import Game

        prior = np.random.default_rng(410).normal(size=DIM).astype("f")
        weights = {"prior": prior, "w1": np.zeros((WIDTH, HIDDEN)), "b1": np.zeros(HIDDEN),
                   "w2": np.zeros((HIDDEN, HIDDEN)), "b2": np.zeros(HIDDEN),
                   "w3": np.zeros((HIDDEN, 1)), "b3": np.zeros(1)}
        neural = AdvantageNet(weights, 1, 0.1)
        linear = ClueRanker(tuple(prior.tolist()), 0.1)
        game = Game(1430, empty_clues=True)
        while not game.over:
            view = game.view(game.current)
            move = linear.choose(view)
            self.assertEqual(neural.choose(view), move)
            game.apply(move)
