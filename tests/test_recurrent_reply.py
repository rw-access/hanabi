import importlib.util
import unittest
from unittest.mock import patch
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires NumPy")
class ReplyTests(unittest.TestCase):
    def test_public_features_and_known_partner_discard_cost(self):
        import numpy as np
        from hanabi.game import Game
        from hanabi.accelerated import observation
        from hanabi.recurrent_reply import _public_features, _outcomes, OUTCOMES, _rows, DIM
        from hanabi.response_saves import _ceilings

        base = SimpleNamespace(
            belief=SimpleNamespace(predict=lambda x, p: p),
            posterior=SimpleNamespace(predict=lambda x, p, f, o, h, logits: p),
        )
        game = Game(48)
        game.apply(next(a for a in game.view(0)["legal"] if a["type"] == "hint"))
        v = game.view(1)
        ref = next(a for a in v["legal"] if a["type"] == "discard")
        obs = observation(v)
        logits = np.arange(20, dtype=np.float32)
        with patch.object(Game, "training_hand", side_effect=AssertionError):
            ctx, cond, q, x, opts = _public_features(base, v, ref, np.zeros(8), obs, logits)
            self.assertEqual(opts[0], ref)
            self.assertTrue(all(a in v["legal"] for a in opts))
            j = next(i for i, m in enumerate(opts) if m["type"] == "hint")
            for i, c in enumerate(v["partner"]):
                probs = np.zeros((len(opts), 20))
                probs[:, i] = 1
                out = _outcomes(v, opts, cond, q, x, probs)
                copies, height = _ceilings(v)
                k = (c["color"], c["rank"])
                cost = (
                    height[k[0]] - k[1] + 1
                    if copies[k] == 1 and v["fireworks"][k[0]] < k[1] <= height[k[0]]
                    else 0
                )
                self.assertEqual(out[j, OUTCOMES.index("partner_loss")], cost)
                self.assertEqual(out[j, OUTCOMES.index("own_loss")], 0)
                self.assertEqual(_rows(v, ref, logits, opts, out).shape, (len(opts), DIM))

    def test_batched_conditioning_matches_one_proposal_at_a_time(self):
        import numpy as np
        from hanabi.recurrent_reply import ReplyPredictor

        rng = np.random.default_rng(36)

        def weights(*shape):
            return rng.normal(0, 0.1, shape).astype("f")

        w = dict(
            ctx=weights(7, 8),
            ctxbias=weights(8),
            cond=weights(4, 8),
            mixed=weights(8, 5),
            mixbias=weights(5),
            out=weights(5, 20),
            outbias=weights(20),
        )
        m = ReplyPredictor(w)
        ctx = weights(7)
        cond = weights(3, 4)
        probs = m.predict(ctx, cond)
        np.testing.assert_allclose(probs, np.concatenate([m.predict(ctx, c[None]) for c in cond]), atol=1e-7)
        np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-6)

    def test_public_legality_keeps_empty_clues_only_under_that_ruleset(self):
        import numpy as np
        from hanabi.game import Game
        from hanabi.pragmatic_belief import CARDS
        from hanabi.recurrent_reply import _public_reply_probs

        v = Game(7).view(0)
        candidate = next(m for m in v["legal"] if m["type"] == "hint")
        q = np.zeros((5, 25))
        q[:, CARDS.index(("red", 1))] = 1
        probability = np.ones(20) / 20
        strict = _public_reply_probs(v, candidate, q, probability)
        self.assertEqual(np.count_nonzero(strict[10:]), 2)
        empty = _public_reply_probs({**v, "empty_clues": True}, candidate, q, probability)
        self.assertEqual(np.count_nonzero(empty[10:]), 10)
        no_tokens = _public_reply_probs({**v, "clues": 1}, candidate, q, probability)
        self.assertEqual(np.count_nonzero(no_tokens[10:]), 0)
        full = _public_reply_probs({**v, "clues": 7}, {"type": "discard", "index": 0}, q, probability)
        self.assertFalse(full[:5].any())
