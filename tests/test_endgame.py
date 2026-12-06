from collections import Counter
from functools import partial
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

from hanabi.bots import choose
from hanabi.endgame import Endgame, FORMAT, _world, final_action, possible_hands
from hanabi.evaluate import write_report
from hanabi.game import COLORS, Game


class EndgameTests(unittest.TestCase):
    def final_view(self):
        g = Game(0, empty_clues=True)
        while g.final_turns is None and not g.over:
            g.apply(choose(g.view(g.current), "group"))
        self.assertFalse(g.over)
        return g.view(g.current)

    def test_worlds_match_laws_of_visible_game_and_exact_marginals(self):
        view = self.final_view()
        hands = possible_hands(view)
        self.assertTrue(1 <= len(hands) <= 120)
        self.assertEqual(len(set(hands)), len(hands))
        for hand in hands:
            game = _world(view, hand)
            self.assertEqual(game.view(game.current), view)
            game.apply(choose(view, "group"))
            if not game.over:
                game.apply(final_action(game.view(game.current)))
            self.assertTrue(game.over)
        for i, belief in enumerate(view["beliefs"]):
            freq = Counter(COLORS.index(h[i].color) * 5 + h[i].rank - 1 for h in hands)
            self.assertEqual(set(freq), set(belief["possible"]))
            for card, probability in zip(belief["possible"], belief["probabilities"]):
                self.assertAlmostEqual(freq[card] / len(hands), probability)

    def test_one_undealt_card_preserves_joint_constraints_and_draw(self):
        g = Game(25, empty_clues=True)
        while not g.over:
            v = g.view(g.current)
            if v["remaining"] == 1:
                break
            g.apply(choose(v, "group"))
        self.assertFalse(g.over)
        hands = possible_hands(v)
        self.assertTrue(1 <= len(hands) <= 720)
        base = partial(choose, policy="group")
        for hand in hands[:8]:
            world = _world(v, hand)
            self.assertEqual(v, world.view(v["seat"]))
            draw = next(a for a in v["legal"] if a["type"] == "discard")
            world.apply(draw)
            self.assertEqual(world.final_turns, 2)
            self.assertEqual(world.view(world.current)["partner"][-1]["color"], hand[-1].color)
            self.assertEqual(world.view(world.current)["partner"][-1]["rank"], hand[-1].rank)
        self.assertIn(Endgame(base, 2, last_draw=True).choose(v), v["legal"])

    def test_spare_fuse_changes_final_gamble(self):
        play = {"type": "play", "index": 0}
        discard = {"type": "discard", "index": 0}
        view = {"legal": [play, discard], "score": 20, "lives": 2,
                "fireworks": dict.fromkeys(COLORS, 4),
                "beliefs": [{"possible": [3, 4], "probabilities": [.1, .9]}]}
        self.assertEqual(final_action(view), play)
        view["lives"] = 1
        self.assertEqual(final_action(view), discard)
        view["beliefs"][0]["probabilities"] = [.02, .98]
        self.assertEqual(final_action(view), play)

    def test_search_is_reproducible_and_base_controls_early_game(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "cfg.json"
            write_report({"format": FORMAT, "base": "group", "worlds": 2, "partner_mode": "last-turn"}, path)
            model = Endgame.load(path)
        base = partial(choose, policy="group")
        first = Game(12, empty_clues=True).view(0)
        self.assertEqual(model.choose(first), base(first))
        view = self.final_view()
        action = model.choose(view)
        self.assertIn(action, view["legal"])
        self.assertEqual(action, model.choose(view))
