from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

try:
    import numpy as np
except ImportError:
    np = None

from unittest import skipIf

from hanabi.game import Game
from hanabi.bots import choose as heuristic
from hanabi.endgame import _world, possible_hands


@skipIf(np is None, "NumPy is required for the trained actor adapter")
class TerminalDominanceTests(TestCase):
    def test_physical_dominance_for_each_world_and_frozen_final_action(self):
        from hanabi.terminal_dominance import choose, final_move

        reached = changes = 0
        for seed in range(25):
            game = Game(seed)
            while not game.over and game.final_turns != 2:
                game.apply(heuristic(game.view(game.current), policy="group"))
            if game.over:
                continue
            view = game.view(game.current)
            worlds = possible_hands(view)
            for natural in view["legal"]:
                candidate = choose(view, natural)
                if candidate == natural:
                    continue
                changes += 1
                for hand in worlds:
                    baseline = _world(view, hand)
                    baseline.apply(natural)
                    alternative = _world(view, hand)
                    alternative.apply(candidate)
                    original = [baseline.score]
                    if not baseline.over:
                        original = []
                        for move in baseline.view(baseline.current)["legal"]:
                            path = deepcopy(baseline)
                            path.apply(move)
                            original.append(path.score)
                    counterfactual = [alternative.score]
                    if not alternative.over:
                        counterfactual = []
                        final = alternative.view(alternative.current)
                        for move in final["legal"]:
                            path = deepcopy(alternative)
                            action = final_move(final, move)
                            path.apply(action)
                            counterfactual.append(path.score)
                    self.assertGreaterEqual(min(counterfactual), max(original))
                break
            reached += 1
            if changes >= 3:
                break
        self.assertGreater(reached, 0)
        self.assertGreater(changes, 0)

    def test_final_move_preserves_every_consistent_world_and_tie(self):
        from hanabi.terminal_dominance import choose

        game = Game(1)
        before = game.view(0)
        self.assertIs(choose(before, before["legal"][0]), before["legal"][0])
        while not game.over and game.final_turns != 1:
            game.apply(heuristic(game.view(game.current), policy="group"))
        self.assertFalse(game.over)
        view = game.view(game.current)
        for move in view["legal"]:
            selected = choose(view, move)
            for world in possible_hands(view):
                original, changed = _world(view, world), _world(view, world)
                original.apply(move)
                changed.apply(selected)
                self.assertGreaterEqual(changed.score, original.score)
                self.assertEqual(view, _world(view, world).view(game.current))

    def test_embedded_weight_round_trip(self):
        from hanabi.terminal_dominance import DominancePolicy, build

        with TemporaryDirectory() as d:
            base, output = Path(d, "base.npz"), Path(d, "output.npz")
            weight = np.arange(8, dtype=np.float32)
            np.savez(base, **{"Dense_0/bias": weight})
            with self.assertRaises(ValueError):
                DominancePolicy.load(base)
            build(base, output)
            actor = DominancePolicy.load(output)
            np.testing.assert_array_equal(weight, actor.actor.weights["Dense_0/bias"])
            np.testing.assert_array_equal(np.zeros(8), actor.initial_state())
            with self.assertRaises(FileExistsError):
                build(base, output)
