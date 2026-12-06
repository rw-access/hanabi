import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires NumPy")
class ValueTests(unittest.TestCase):
    def test_features_use_physical_counts_and_survive_color_rotation(self):
        import numpy as np
        from hanabi.game import COLORS, Game
        from hanabi.response_value import INPUTS, RANK, SUIT, latent_features

        g = Game(62133)
        v, w = g.view(0), g.view(1)
        x = latent_features(v, w)
        self.assertEqual(x.shape, (5, INPUTS))
        rank = x[:, len(SUIT) : len(SUIT) + 5 * len(RANK)].reshape(5, 5, len(RANK))
        self.assertAlmostEqual(float(rank[:, :, 3].sum() * 3), 40, places=4)
        self.assertEqual(rank[:, :, 4].sum(), 5)
        self.assertEqual(rank[:, :, 9].sum(), 5)
        order = dict(zip(COLORS, COLORS[1:] + COLORS[:1]))

        def rotate(o):
            if isinstance(o, dict):
                return {order.get(k, k): rotate(q) for k, q in o.items()}
            if isinstance(o, list):
                return [rotate(q) for q in o]
            return order.get(o, o)

        np.testing.assert_allclose(latent_features(rotate(v), rotate(w)), np.roll(x, 1, axis=0))

    def test_last_action_prices_the_last_fuse(self):
        import numpy as np
        from hanabi.game import Game
        from hanabi.response_value import _last
        from hanabi.pragmatic_belief import CARDS

        g = Game(5)
        v = g.view(0)
        v["fireworks"] = dict.fromkeys(v["fireworks"], 4)
        v.update(score=20, lives=1)
        p = np.zeros((5, 25))
        p[:, 0] = 1
        p[2, 0], p[2, CARDS.index(("red", 5))] = 0.1, 0.9
        self.assertNotEqual(_last(v, p)["type"], "play")
        v["lives"] = 2
        self.assertEqual(_last(v, p), {"type": "play", "index": 2})

    def test_planner_sees_only_sampled_latents(self):
        import numpy as np
        from hanabi.game import Game
        from hanabi.clue_ranker import DIM, FORMAT
        from hanabi.distill_ranker import DistilledPolicy
        from hanabi.pragmatic_belief import PragmaticBelief
        from hanabi.response_value import INPUTS, StackValue, ValueSearch

        sizes = {
            "e": (INPUTS, 64),
            "eb": (64,),
            "h": (128, 64),
            "hb": (64,),
            "v": (64, 1),
            "vb": (1,),
            "s": (64, 1),
            "sb": (1,),
        }
        value = StackValue({k: np.zeros(size, dtype="f") for k, size in sizes.items()})
        belief = PragmaticBelief({"format": FORMAT, "weights": [0.0] * DIM, "margin": 0.25})
        actor = DistilledPolicy(182)
        model = ValueSearch(
            actor,
            belief,
            value,
            dict(
                worlds=2,
                horizon=1,
                actions=2,
                remaining=40,
                margin=0.1,
                stderr=0.1,
                allow_play=True,
                exact_tail=0,
            ),
            "literal",
        )
        g = Game(57)
        v = g.view(0)
        with patch.object(Game, "training_hand", side_effect=AssertionError):
            a = model.choose(v)
        self.assertIn(a, v["legal"])
        self.assertEqual(v, g.view(0))
        self.assertLessEqual(model.cost["simulated_actions"], 4)
