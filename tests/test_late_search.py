from collections import Counter
from functools import partial
from itertools import permutations
from random import Random
import unittest

from hanabi.beliefs import hand_beliefs
from hanabi.bots import choose
from hanabi.endgame import Endgame, _immediate_value, _play_probabilities, _world, final_action
from hanabi.game import Game
from hanabi.late_search import LateSearch, WorldSampler, _candidates, branch_value


class LateSearchTests(unittest.TestCase):
    @staticmethod
    def position(rem):
        game = Game(17, empty_clues=True)
        while len(game._deck) > rem:
            game.apply(choose(game.view(game.current), "group"))
        return game

    def test_exact_unranking_includes_physical_copy_multiplicities(self):
        g = self.position(2)
        v = g.view(g.current)
        sampler = WorldSampler(v)
        expected = Counter(p for p in permutations(sampler.cards)
                           if all(c.color in slot["colors"] and c.rank in slot["ranks"]
                                  for c, slot in zip(p, v["hand"])))
        produced = Counter(sampler.unrank(i) for i in range(sampler.total))
        self.assertEqual(produced, expected)
        self.assertEqual(sampler.sample(4, Random(4)), sampler.sample(4, Random(4)))
        for world in list(expected)[:3]:
            g = _world(v, world)
            self.assertEqual(v, g.view(g.current))
            g.apply(next(a for a in v["legal"] if a["type"] == "discard"))
            self.assertEqual(g.view(g.current)["partner"][-1]["color"], world[-1].color)
            self.assertEqual(g.view(g.current)["partner"][-1]["rank"], world[-1].rank)

    def test_control_variate_agrees_with_mean_actual_terminal_score(self):
        game = self.position(2)
        v = game.view(game.current)
        # A tiny exhaustively checkable posterior, including a slot with ambiguity.
        for slot, card in zip(v["hand"][1:], game.training_hand(game.current)[1:]):
            slot.update(colors=[card["color"]], ranks=[card["rank"]])
        v["beliefs"] = hand_beliefs(v)
        s = WorldSampler(v)
        self.assertLessEqual(s.total, 96)
        worlds = [s.unrank(i) for i in range(s.total)]
        root = next(a for a in v["legal"] if a["type"] == "play" and a["index"] == 0)
        base = partial(choose, policy="group")
        immediate = _immediate_value(v, root, _play_probabilities(v))
        for partner in ("self", "lantern"):
            raw = []
            adjusted = []
            for w in worlds:
                game = _world(v, w)
                game.apply(root)
                while not game.over:
                    seat = game.current
                    view = game.view(seat)
                    if partner != "self" and seat != v["seat"]:
                        action = choose(view, partner)
                    else:
                        action = final_action(view) if game.final_turns == 1 else base(view)
                    game.apply(action)
                raw.append(game.score)
                adjusted.append(branch_value(v, w, root, immediate, base, partner))
            self.assertAlmostEqual(sum(raw) / len(raw), sum(adjusted) / len(adjusted))

    def test_privacy_limits_and_early_fallback(self):
        base = Endgame(partial(choose, policy="group"), worlds=0)
        model = LateSearch(base, cards=4, worlds=2, actions=3)
        g = self.position(4)
        v = g.view(g.current)
        samples = WorldSampler(v).sample(3, Random(22))
        action = model.choose(v)
        self.assertIn(action, v["legal"])
        # Swap unobserved deck positions. Inference must still make the same choice.
        g._deck.reverse()
        other = g.view(g.current)
        self.assertEqual(v, other)
        self.assertEqual(samples, WorldSampler(other).sample(3, Random(22)))
        self.assertEqual(action, model.choose(other))
        moves = _candidates(v, base.choose(v), _play_probabilities(v), 3)
        self.assertLessEqual(len(moves), 3)
        self.assertEqual(moves[0], base.choose(v))
        early = Game(0, empty_clues=True).view(0)
        self.assertEqual(model.choose(early), base.choose(early))
        for config in ({"worlds": 33}, {"actions": 21}, {"stderr": -1}, {"cards": 9}):
            with self.assertRaises(ValueError):
                LateSearch(base, **config)

    def test_focus_conditioned_marginals_match_joint_assignments(self):
        game = self.position(2)
        view = game.view(game.current)
        for trust in (False, True):
            sampler = WorldSampler(view, trust)
            worlds = [sampler.unrank(i) for i in range(sampler.total)]
            for i, probability in enumerate(sampler.play_probabilities(view["fireworks"])):
                expected = sum(w[i].rank == view["fireworks"][w[i].color] + 1 for w in worlds) / len(worlds)
                self.assertAlmostEqual(probability, expected)
