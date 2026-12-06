from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from hanabi.clue_ranker import DIM, FORMAT as RANKER_FORMAT
    from hanabi.game import Game
    from hanabi.pragmatic_belief import BASE, EVENT, HISTORY, SPLITS, PragmaticBelief, deck_seed, encode
    from hanabi.train import hand_labels


@unittest.skipIf(np is None, "belief research requires optional NumPy")
class PragmaticBeliefTests(unittest.TestCase):
    def test_private_card_swap_changes_only_the_offline_label(self):
        g = Game(18, empty_clues=True)
        cfg = {"format": RANKER_FORMAT, "weights": [0.] * DIM, "margin": .25}
        policy = PragmaticBelief(cfg)
        policy.w["output"][:] = np.linspace(-1, 1, len(policy.w["output"]))
        # Reach an ordinary discard, so both the ranker and belief adjustment run.
        while not g.over:
            view = g.view(g.current)
            if policy.base.choose(view)["type"] == "discard":
                break
            g.apply(policy.base.choose(view))
        self.assertFalse(g.over)
        other = deepcopy(g)
        seat = other.current
        for slot in other._hands[seat]:
            k = next((i for i, c in enumerate(other._deck)
                      if c != slot.card and c.color in slot.colors and c.rank in slot.ranks), None)
            if k is not None:
                slot.card, other._deck[k] = other._deck[k], slot.card
                break
        self.assertNotEqual(hand_labels(g, seat), hand_labels(other, seat))
        self.assertEqual(view, other.view(seat))
        with patch.object(Game, "training_hand", side_effect=AssertionError):
            x, p = encode(view)
            xx, pp = encode(other.view(seat))
            np.testing.assert_array_equal(x, xx)
            np.testing.assert_array_equal(p, pp)
            pred = policy.predict(x, p)
            np.testing.assert_array_equal(pred, policy.predict(xx, pp))
            self.assertTrue((pred[p == 0] == 0).all())
            np.testing.assert_allclose(pred.sum(1), 1, atol=1e-6)
            self.assertEqual(policy.choose(view), policy.choose(other.view(seat)))

    def test_events_before_draw_do_not_describe_new_card(self):
        g = Game(7, empty_clues=True)
        g.apply({"type": "hint", "kind": "rank", "value": 1})
        original = g.view(1)["history"][0]["matched"]
        g.apply({"type": "discard", "index": 0})
        g.apply({"type": "hint", "kind": "color", "value": "red"})
        x, prior = encode(g.view(1))
        first = len(BASE) + (HISTORY - 3) * len(EVENT)
        self.assertFalse(x[-1, :, first:first + len(EVENT)].any())
        for i in range(4):
            survived = x[i, prior[i] > 0, first + EVENT.index("touched")]
            self.assertTrue(np.all(survived == (1 if i + 1 in original else -1)))

    def test_domains_and_portable_initial_prior(self):
        for split_id, name in enumerate(SPLITS):
            for i in range(4):
                self.assertEqual(deck_seed(name, 25, i) >> 61, 4 + split_id)
        m = PragmaticBelief({"format": RANKER_FORMAT, "weights": [0.] * DIM, "margin": 0, "flexible": True})
        x, p = encode(Game(8, empty_clues=True).view(0))
        np.testing.assert_allclose(m.predict(x, p), p, atol=1e-7)
        with TemporaryDirectory() as d:
            path = Path(d) / "belief.npz"
            m.save(path)
            restored = PragmaticBelief.load(path, literal=True)
            self.assertTrue(restored.base.flexible)
            np.testing.assert_array_equal(m.predict(x, p), restored.predict(x, p))
