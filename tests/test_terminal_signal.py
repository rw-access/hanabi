from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipIf

try:
    import numpy as np
except ImportError:
    np = None

from hanabi.bots import choose
from hanabi.game import Game


class _Actor:
    def initial_state(self):
        return 0

    def step(self, view, hidden):
        return choose(view, policy="group"), hidden + 1


@skipIf(np is None, "NumPy is required for finite signaling games")
class TerminalSignalTests(TestCase):
    def test_both_seats_reconstruct_same_filtered_support_and_legal_response(self):
        from hanabi.endgame import _world, possible_hands
        from hanabi.terminal_signal import _card_id, _common_state, _previous_view, final, penultimate

        actor = _Actor()
        reached = 0
        for seed in range(12):
            game = Game(seed)
            while not game.over and game.final_turns != 2:
                game.apply(choose(game.view(game.current), policy="group"))
            if game.over:
                continue
            view = game.view(game.current)
            natural = choose(view, policy="group")
            state = _common_state(view, actor)
            self.assertTrue(state[0])
            self.assertIn(tuple(_card_id(c) for c in view["partner"]), state[1])
            # Different hypothetical hidden orders preserving the acting view
            # cannot change any input to the common signaling game.
            hypothetical = possible_hands(view)[-1]
            same = _world(view, hypothetical).view(game.current)
            self.assertEqual(state, _common_state(same, actor))
            move = penultimate(view, natural, actor)
            self.assertIn(move, view["legal"])
            game.apply(move)
            if game.over:
                continue
            receiver = game.view(game.current)
            self.assertEqual(state, _common_state(_previous_view(receiver), actor))
            response = final(receiver, choose(receiver, policy="group"), actor)
            self.assertIn(response, receiver["legal"])
            game.apply(response)
            self.assertTrue(game.over)
            reached += 1
            if reached == 2:
                break
        self.assertEqual(reached, 2)

    def test_payoff_rows_include_immediate_fuse_perfect_and_signal_observations(self):
        from hanabi.terminal_signal import _rewards

        xs = np.array([[0, 24], [24, 0]])
        ys = np.array([[4, 24], [24, 4]])
        p, reveals, groups, values = _rewards(5, xs, ys, (4, 5, 5, 5, 5), 1)
        np.testing.assert_array_equal(p, [0.5, 0.5])
        self.assertEqual(reveals, [0, 24])
        self.assertTrue((values == 0).all())
        _, _, groups, values = _rewards(10, xs, ys, (4, 5, 5, 5, 5), 1)
        self.assertEqual(set(groups), {1, 2})
        np.testing.assert_array_equal(values[0, 0], [25, 0, 24])
        np.testing.assert_array_equal(values[0, 1], [0, 25, 24])

    def test_embedded_actor_and_toggle_round_trip(self):
        from hanabi.terminal_signal import SignalPolicy, build

        with TemporaryDirectory() as d:
            parent = Path(d, "parent.npz")
            w = np.arange(6, dtype=np.float32)
            np.savez(parent, **{"Dense_0/bias": w})
            for enabled in (False, True):
                p = Path(d, f"signal-{enabled}.npz")
                build(parent, p, enabled)
                model = SignalPolicy.load(p)
                self.assertIs(model.history, enabled)
                np.testing.assert_array_equal(model.actor.weights["Dense_0/bias"], w)
