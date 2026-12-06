import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires NumPy")
class RecurrentBeliefTests(unittest.TestCase):
    def test_models_respect_literal_support_and_use_only_public_inputs(self):
        import numpy as np
        from hanabi.accelerated import observation
        from hanabi.game import Game
        from hanabi.pragmatic_belief import encode
        from hanabi.recurrent_belief import LOCAL, RecurrentBelief, _inputs

        game = Game(742)
        game.apply(next(m for m in game.view(0)["legal"] if m["type"] == "hint"))
        v = game.view(1)
        obs = observation(v)
        x, p = encode(v)
        rng = np.random.default_rng(44)
        hidden = rng.uniform(size=8).astype("f")
        scores = rng.uniform(size=20).astype("f")
        local, ctx = _inputs(x, p, p, obs, hidden, scores)
        self.assertEqual(local.shape, (5, 25, len(LOCAL) + 1))
        w = dict(
            local1=rng.uniform(size=(local.shape[-1], 3)).astype("f") * 0.1,
            localbias=np.zeros(3),
            local2=np.zeros((3, 1)),
            ctx1=rng.uniform(size=(ctx.size, 4)).astype("f") * 0.1,
            ctxbias=np.zeros(4),
            ctx2=np.zeros((4, 125)),
            outbias=np.zeros(125),
        )
        with patch.object(Game, "training_hand", side_effect=AssertionError):
            q = RecurrentBelief(w).predict(x, p, p, obs, hidden, scores)
            np.testing.assert_allclose(q, p, atol=3e-7)
            w["outbias"][:] = rng.uniform(size=125)
            q = RecurrentBelief(w).predict(x, p, p, obs, hidden, scores)
            np.testing.assert_allclose(q.sum(axis=1), 1, atol=1e-7)
            self.assertTrue(np.all(q[p == 0] == 0))
