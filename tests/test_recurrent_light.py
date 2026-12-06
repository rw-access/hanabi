import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires NumPy")
class PublicLightProtectionTests(unittest.TestCase):
    def test_public_features_match_before_and_after_hiding_simulations(self):
        from unittest.mock import patch
        import numpy as np
        from hanabi.accelerated import move_id, observation
        from hanabi.game import Game
        from hanabi.pragmatic_belief import encode
        from hanabi.recurrent_light import COLUMNS, basis
        from hanabi.recurrent_saves import STATIC, public_statistics

        game = Game(411)
        game.apply(next(a for a in game.view(0)["legal"] if a["type"] == "hint"))
        view = game.view(1)
        x, p = encode(view)
        ref = {"type": "discard", "index": 1}
        moves = [a for a in view["legal"] if a["type"] == "hint"][:3] + [{"type": "discard", "index": 2}]
        logits = np.arange(20, dtype=np.float32)
        with patch(
            "hanabi.recurrent_saves._probe", side_effect=AssertionError("Light policy attempted a rollout")
        ):
            first = public_statistics(view, ref, moves, observation(view), logits, x, p, 0.0)
            other = public_statistics(view, ref, moves, observation(view), logits, x, p, 0.7)
        np.testing.assert_array_equal(first[:, COLUMNS], other[:, COLUMNS])
        self.assertNotIn(STATIC.index("ess"), COLUMNS)
        expected = [(p * x[:, :, 4]).sum(1)[1]] * len(moves)
        np.testing.assert_allclose(first[:, STATIC.index("old_own_risk")], expected)
        for index, m in enumerate(moves):
            gap = max(0, logits[move_id(ref)] - logits[move_id(m)])
            self.assertAlmostEqual(
                float(first[index, STATIC.index("gap")]), float(np.log1p(gap) / 4), places=6
            )
        small = np.array([[0, 3], [1, 0]], dtype=np.float32)
        result = basis(small, np.zeros(2), np.ones(2), np.eye(2), np.zeros(2))
        np.testing.assert_allclose(result, [[1, 0, 3, 0, 3], [1, 1, 0, 1, 0]])
