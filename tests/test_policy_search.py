import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError:
    np = None

from hanabi.game import Game


@unittest.skipIf(np is None, "NumPy required for policy score search")
class SearchTests(unittest.TestCase):
    def test_discard_loss_uses_existing_suit_ceiling(self):
        from hanabi.policy_search import _discard_values
        view = Game(2402, empty_clues=True).view(0)
        view["fireworks"] = dict.fromkeys(view["fireworks"], 0)
        view["discard"] = [{"color": "red", "rank": r} for r in (1, 1, 3, 3)]
        view["partner"] = [{"color": "blue", "rank": 2}]
        # 50% remaining red 1, 50% blue 2, with red 3 permanently lost.
        view["beliefs"] = [{"possible": [0, 16], "probabilities": [.5, .5]}]
        self.assertEqual(_discard_values(view), [(1.0, .5)])

    def test_shared_prefix_matches_independent_games(self):
        from hanabi.action_student import ActionStudent
        from hanabi.group_policy import choose_group
        from hanabi.policy_search import DIM, TACTICAL, SearchPolicy, _one_game
        model = ActionStudent(418)
        vectors = np.stack([np.zeros(DIM), TACTICAL, np.zeros(DIM)])
        for fixed in (None, 0, 1):
            scores, turns, spent = _one_game(2784, vectors, model, fixed)
            for i, vector in enumerate(vectors):
                game = Game(2784, empty_clues=True)
                candidate = SearchPolicy(model, vector, "0" * 64)
                while not game.over:
                    view = game.view(game.current)
                    move = choose_group(view) if fixed == game.current else candidate.choose(view)
                    if i == 0 and fixed != game.current:
                        self.assertEqual(model.choose(view), move)
                    game.apply(move)
                self.assertEqual((scores[i], turns[i]), (game.score, game.turn))
            self.assertLess(spent, int(turns.sum()))

    def test_tiny_fit_checkpoint_and_held_back_confirmation(self):
        from hanabi.action_student import ActionStudent
        from hanabi.policy_search import SearchPolicy, _decks, train
        with TemporaryDirectory() as temp:
            base = Path(temp, "base.npz")
            ActionStudent(0).save(base)
            path = Path(temp, "search")
            report = train(base, path, 42, 2, 4, 2, confirm_deals=1)
            self.assertEqual(report["team_games"], 2 * (4 * 2 + 3))
            policy = SearchPolicy.load(path / "final.npz")
            self.assertEqual(policy.parent_hash, hashlib.sha256(base.read_bytes()).hexdigest())
            self.assertEqual(report["final_residual"], policy.residual.tolist())
            progress = [json.loads(row) for row in (path / "progress.jsonl").read_text().splitlines()]
            self.assertEqual(len(progress), 2)
            for generation in progress:
                saved = path / generation["checkpoint"]
                self.assertEqual(hashlib.sha256(saved.read_bytes()).hexdigest(), generation["sha256"])
                confirmed = generation["confirm_incumbent_baseline_challenger"]
                selected = ["incumbent", "baseline", "challenger"].index(generation["confirm_winner"])
                self.assertEqual(confirmed[selected], max(confirmed))
            search = set(_decks(42, 1, "search", 10))
            confirm = set(_decks(42, 1, "confirm", 10))
            self.assertTrue(search.isdisjoint(confirm | set(_decks(42, 2, "search", 10))))
            self.assertTrue(all(seed >= 1 << 63 for seed in search | confirm))

    def test_public_view_and_parallel_reproducibility(self):
        from hanabi.action_student import ActionStudent
        from hanabi.policy_search import decision_inputs, train
        with TemporaryDirectory() as temp:
            root = Path(temp)
            model = ActionStudent(37)
            model.save(root / "base.npz")
            game = Game(733, empty_clues=True)
            before = decision_inputs(model, game.view(0))
            slot = game._hands[0][0]
            slot.card, game._deck[0] = game._deck[0], slot.card
            after = decision_inputs(model, game.view(0))
            for a, b in zip(before, after):
                np.testing.assert_array_equal(a, b)
            one = train(root / "base.npz", root / "one", 40, 1, 4, 2)
            two = train(root / "base.npz", root / "two", 40, 1, 4, 2, workers=2)
            self.assertEqual(one, two)


if __name__ == "__main__":
    unittest.main()
