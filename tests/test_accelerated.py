import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from hanabi.accelerated import AcceleratedPolicy, card_features, move_id, observation
    from hanabi.game import Game


@unittest.skipIf(np is None, "the recurrent checkpoint requires NumPy")
class AcceleratedTests(unittest.TestCase):
    def test_own_hidden_cards_and_deck_order_do_not_change_inputs_or_action(self):
        first = Game(76401, empty_clues=False)
        draw = first.initial_draw_order()
        replacement = next(i for i in range(10, 50) if draw[i] != draw[0])
        draw[0], draw[replacement] = draw[replacement], draw[0]
        other = Game.from_draw_order(draw, empty_clues=False)
        a, b = first.view(0), other.view(0)
        self.assertNotEqual(first.view(1)["partner"][0], other.view(1)["partner"][0])
        np.testing.assert_array_equal(observation(a), observation(b))
        net = AcceleratedPolicy.load(
            Path(__file__).resolve().parents[1] / "docs/training-20261205-evening/validation/models/initialized.npz"
        )
        move_a, memory_a = net.step(a, net.initial_state())
        move_b, memory_b = net.step(b, net.initial_state())
        self.assertIn(move_a, a["legal"])
        self.assertEqual(move_a, move_b)
        np.testing.assert_array_equal(memory_a, memory_b)

    def test_literal_clue_marks_follow_the_affected_slots(self):
        game = Game(41002, empty_clues=False)
        clue = next(m for m in game.view(0)["legal"] if m["type"] == "hint" and m["kind"] == "rank")
        game.apply(clue)
        view = game.view(1)
        obs = observation(view)
        self.assertEqual(obs.shape, (658,))
        flags = obs[308:483].reshape(5, 35)[:, 29 + clue["value"]]
        self.assertEqual(np.flatnonzero(flags).tolist(), view["history"][-1]["matched"])
        own, hints = card_features(obs[None])
        self.assertEqual(own.shape, (1, 5, 25))
        self.assertEqual(hints.shape, (1, 10, 25))
        self.assertTrue(np.isfinite(own).all())
        legal = [move_id(m) for m in view["legal"]]
        self.assertEqual(len(legal), len(set(legal)))


if __name__ == "__main__":
    unittest.main()
