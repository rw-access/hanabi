from functools import partial
import unittest

from hanabi.bots import choose
from hanabi.discard_policy import DiscardPolicy, FORMAT, discard_costs
from hanabi.evaluate import deal_seeds
from hanabi.game import Game
from hanabi.group_policy import _replay_marks


class DiscardPolicyTests(unittest.TestCase):
    @staticmethod
    def position(turn):
        game = Game(deal_seeds("validation", 151290, 0)[0], empty_clues=True)
        while game.turn < turn:
            game.apply(choose(game.view(game.current), "group"))
        return game

    def test_painted_dead_slot_replaces_unpainted_chop(self):
        game = self.position(45)
        v = game.view(game.current)
        marks = _replay_marks(v["history"])[v["seat"]]
        base = partial(choose, policy="group")
        self.assertEqual(base(v), {"type": "discard", "index": 3})
        self.assertFalse(marks[3].painted)
        self.assertTrue(marks[0].painted)
        self.assertEqual(discard_costs(v)[0], (True, 0))
        move = DiscardPolicy(base, risk_improvement=None).choose(v)
        self.assertIn(move, v["legal"])
        self.assertEqual(move, {"type": "discard", "index": 0})

    def test_risk_threshold_and_hidden_draw_swap(self):
        game = self.position(19)
        v = game.view(game.current)
        model = DiscardPolicy(partial(choose, policy="group"), dead_first=False)
        selected = model.choose(v)
        self.assertIn(selected, v["legal"])
        self.assertEqual(selected, {"type": "discard", "index": 4})
        costs = discard_costs(v)
        self.assertGreater(costs[0][1] - costs[4][1], .25)
        self.assertEqual(DiscardPolicy(model.base, False, .5).choose(v), model.base(v))
        slot = game._hands[game.current][4]
        other = next(i for i, card in enumerate(game._deck)
                     if card != slot.card and card.color in slot.colors and card.rank in slot.ranks)
        slot.card, game._deck[other] = game._deck[other], slot.card
        after = game.view(game.current)
        self.assertEqual(after, v)
        self.assertEqual(model.choose(after), selected)

    def test_non_discard_and_config_validation(self):
        game = self.position(0)
        v = game.view(game.current)
        config = {"format": FORMAT, "base": "group", "dead_first": True, "risk_improvement": .25}
        model = DiscardPolicy.from_config(config)
        self.assertEqual(model.choose(v), choose(v, "group"))
        for key, value in (("risk_improvement", -1), ("risk_improvement", float("nan")),
                           ("base", "unknown"), ("dead_first", "yes")):
            with self.assertRaises(ValueError):
                DiscardPolicy.from_config({**config, key: value})


if __name__ == "__main__":
    unittest.main()
