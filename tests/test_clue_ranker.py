import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hanabi.bots import choose
from hanabi.clue_ranker import ClueRanker, DIM, _alternatives, _examples, _finish, _solve, train
from hanabi.game import Game


class ClueRankerTests(unittest.TestCase):
    def test_matched_branch_baseline_and_training_seed(self):
        game = Game(43, empty_clues=True)
        direct = Game(43, empty_clues=True)
        while not direct.over:
            direct.apply(choose(direct.view(direct.current), "group"))
        score, actions = _finish(game, choose(game.view(0), "group"))
        self.assertEqual((score, actions), (direct.score, direct.turn))
        samples = _examples((91, 0, 4, True))
        self.assertEqual(samples, _examples((91, 0, 4, True)))
        self.assertEqual(samples[0], 4)
        for x, delta in samples[2]:
            self.assertEqual(len(x), DIM)
            self.assertLessEqual(abs(delta), 25)

    def test_zero_weights_preserve_group_and_all_model_moves_are_legal(self):
        for empty in (False, True):
            game = Game(79, empty_clues=empty)
            zero = ClueRanker((0,) * DIM)
            alternate = ClueRanker((1.0,) + (0,) * (DIM - 1), 0)
            changed = False
            while not game.over:
                view = game.view(game.current)
                move = choose(view, "group")
                self.assertEqual(zero.choose(view), move)
                other = alternate.choose(view)
                self.assertIn(other, view["legal"])
                if move["type"] == "play":
                    self.assertEqual(other, move)
                changed |= other != move
                game.apply(other)
            self.assertTrue(changed)

    def test_hidden_swap_preserves_candidate_features(self):
        game = Game(3, empty_clues=True)
        seat = game.current
        view = game.view(seat)
        natural = choose(view, "group")
        expected = _alternatives(view, natural)
        slot = game._hands[seat][0]
        slot.card, game._deck[0] = game._deck[0], slot.card
        other = game.view(seat)
        self.assertEqual(other, view)
        self.assertEqual(_alternatives(other, choose(other, "group")), expected)

    def test_fit_reload_and_worker_equivalence(self):
        model = train(8, 0, ridge=1.0)
        self.assertEqual(model, train(8, 0, workers=2, ridge=1.0))
        self.assertEqual(model["positions"], 8)
        self.assertGreater(model["alternative_rollouts"], 0)
        self.assertGreater(model["environment_actions"], model["alternative_rollouts"])
        with TemporaryDirectory() as temp:
            path = Path(temp, "ranker.json")
            path.write_text(json.dumps(model))
            ranker = ClueRanker.load(path, margin=0.75)
            self.assertEqual(ranker.margin, 0.75)
            self.assertEqual(ranker.weights, tuple(model["weights"]))
        solution = _solve([[4, 0], [1, 3]], [1, 2])
        self.assertAlmostEqual(solution[0], 1 / 11)
        self.assertAlmostEqual(solution[1], 7 / 11)


if __name__ == "__main__":
    unittest.main()
