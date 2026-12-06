from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hanabi.bots import choose
from hanabi.game import Game
from hanabi.partner_model import ACTIONS, PartnerModel, _responses, _table, train


class PartnerModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fitted = train(4, 18)
        cls.model = PartnerModel(cls.fitted["log_likelihood_ratios"], 0.45, 0.60)

    def test_shared_deals_and_workers(self):
        self.assertEqual(self.fitted, train(4, 18, workers=2))
        self.assertEqual(self.fitted["games"], 8)
        self.assertGreater(self.fitted["environment_actions"], 100)
        with TemporaryDirectory() as out:
            path = Path(out, "model.json")
            path.write_text(json.dumps(self.fitted))
            loaded = PartnerModel.load(path)
            self.assertEqual(loaded, self.model)
            self.assertEqual(PartnerModel.load(path, threshold=0.7).threshold, 0.7)
            with self.assertRaises(ValueError):
                PartnerModel.load(path, threshold=-1)

    def test_only_partners_actions_contribute_evidence(self):
        game = Game(27, empty_clues=True)
        first = choose(game.view(0), "group")
        game.apply(first)
        own = game.view(0)
        # Only our own event in this seat's history, even though it has a clue meaning.
        self.assertEqual(self.model.group_probability(own), 0.5)
        observed = list(_responses(own["history"]))
        actor, keys, outcome = observed[0]
        table = {keys[-1]: dict.fromkeys(ACTIONS, 0.0)}
        table[keys[-1]][outcome] = 1.0
        classifier = PartnerModel(table, 0.5, 0.6)
        self.assertEqual(actor, 0)
        self.assertEqual(classifier.group_probability(own), 0.5)
        self.assertGreater(classifier.group_probability(game.view(1)), 0.5)

    def test_context_counts_alone_are_not_style_evidence(self):
        common = {("one", action): 3 for action in ACTIONS}
        frequent = {("one", action): 999 for action in ACTIONS}
        table = _table([Counter(common), Counter(frequent)])
        for v in table["one"].values():
            self.assertAlmostEqual(v, 0.0)

    def test_chooses_legal_actions_and_fuse_fallback(self):
        game = Game(481, empty_clues=True)
        while not game.over:
            view = game.view(game.current)
            move = self.model.choose(view)
            self.assertIn(move, view["legal"])
            view["lives"] = 2
            self.assertEqual(self.model.choose(view), choose(view, "lantern"))
            game.apply(move)

    def test_hidden_world_and_future_outcome_do_not_enter_action_evidence(self):
        game = Game(3, empty_clues=True)
        game.apply(choose(game.view(0), "group"))
        view = game.view(1)
        before = self.model.group_probability(view)
        slot = game._hands[1][0]
        slot.card, game._deck[0] = game._deck[0], slot.card
        self.assertEqual(self.model.group_probability(game.view(1)), before)
        play = {"type": "play", "player": 0, "index": 0, "success": True,
                "card": {"color": "red", "rank": 1}}
        miss = dict(play, success=False, card={"color": "red", "rank": 5})
        self.assertEqual(list(_responses([play])), list(_responses([miss])))


if __name__ == "__main__":
    unittest.main()
