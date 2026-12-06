from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from hanabi import protocol_value
from hanabi.endgame import _world
from hanabi.evaluate import write_report
from hanabi.game import Game
from hanabi.protocol import Code
from hanabi.protocol_terminal import _assignments, _score, configure


class TerminalPlannerTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        initial = Path(tmp.name, "prior.json")
        write_report(
            {
                "format": protocol_value.FORMAT,
                "features": protocol_value.FEATURES,
                "context": protocol_value.CONTEXT,
                "weights": [0.0] * protocol_value.DIM,
                "alternatives": 4,
                "margin": 0.15,
                "code": asdict(Code(single="rank", second="save")),
            },
            initial,
        )
        self.model = protocol_value.ProtocolValue.load(initial)
        data = configure(initial, "receiver", 0.01)
        out = Path(tmp.name, "search.json")
        write_report(data, out)
        self.planner = protocol_value.ProtocolValue.load(out)

    def test_grouped_response_matches_brute_force_and_no_hidden_order(self):
        observed = 0
        for s in range(4):
            g = Game(308 + s)
            while not g.over and g.final_turns != 2:
                v = g.view(g.current)
                a = self.model.choose(v)
                self.assertEqual(a, self.planner.choose(v))
                g.apply(a)
            if g.over:
                continue
            v = g.view(g.current)
            natural = self.model.choose(v)
            search = self.planner.terminal_planner
            worlds = _assignments(v, self.model, "receiver")
            self.assertAlmostEqual(sum(p for _, p in worlds), 1.0)
            rows = search.values(v, natural)
            self.assertLessEqual(len(rows), len(v["legal"]))
            for move, val in rows:
                expected = sum(p * _score(v, world, move, self.model) for world, p in worlds)
                self.assertAlmostEqual(val, expected)
                self.assertIn(move, v["legal"])
            self.assertIn(self.planner.choose(v), v["legal"])
            if len(worlds) > 1:
                alt = _world(v, worlds[-1][0])
                self.assertEqual(v, alt.view(g.current))
                self.assertEqual(search.values(v, natural), search.values(alt.view(g.current), natural))
                observed += 1
        self.assertGreater(observed, 0)

    def test_one_undealt_worlds_are_physical_and_sampling_only_uses_view(self):
        from hanabi.protocol_terminal import _finish, _limited_actions, _sample

        g = Game(1920)
        while not g.over and len(g._deck) != 1:
            g.apply(self.model.choose(g.view(g.current)))
        self.assertFalse(g.over)
        v = g.view(g.current)
        worlds = _assignments(v, self.model, "literal")
        self.assertLessEqual(len(worlds), 720)
        self.assertEqual(len(worlds[0][0]), len(v["hand"]) + 1)
        natural = self.model.choose(v)
        moves = _limited_actions(v, self.model, natural, worlds, 4)
        self.assertEqual(moves[0], natural)
        self.assertLessEqual(len(moves), 4)
        sample, _ = _sample(v, worlds, 4)
        self.assertAlmostEqual(sum(p for _, p in sample), 1.0)
        # Nothing about the real unrevealed draw can alter sampling.
        own = g._hands[g.current][0]
        own.card, g._deck[0] = g._deck[0], own.card
        self.assertEqual(v, g.view(g.current))
        self.assertEqual((sample, _), _sample(g.view(g.current), worlds, 4))
        for hand, p in sample:
            for move in moves:
                self.assertIn(_finish(v, hand, move, self.model), range(26))

    def test_two_remaining_literal_law_matches_exact_slot_marginals(self):
        from hanabi.beliefs import hand_beliefs
        from hanabi.protocol_retention import INDEX
        from hanabi.protocol_terminal import _sample

        game = Game(342)
        while not game.over and len(game._deck) != 2:
            game.apply(self.model.choose(game.view(game.current)))
        self.assertFalse(game.over)
        view = game.view(game.current)
        worlds = _assignments(view, self.model, "literal")
        self.assertLessEqual(len(worlds), 5040)
        for i, belief in enumerate(hand_beliefs(view)):
            for n, expected in zip(belief["possible"], belief["probabilities"]):
                actual = sum(p for w, p in worlds if INDEX[w[i].color, w[i].rank] == n)
                self.assertAlmostEqual(actual, expected)
        first = _sample(view, worlds, 8)
        game._deck.reverse()
        self.assertEqual(view, game.view(game.current))
        self.assertEqual(first, _sample(game.view(game.current), worlds, 8))

    def test_deeper_sample_matches_exact_weighted_hand_and_deck_law(self):
        from collections import Counter
        from itertools import permutations
        from random import Random
        from hanabi.protocol_terminal import PHYSICAL_CARDS, _draw_worlds

        hidden = [0, 0, 1, 2, 3, 3]
        factors = [{0: 1, 1: 3}, {0: 2, 2: 1}]
        expected = Counter()
        for ordering in permutations(hidden):
            mass = factors[0].get(ordering[0], 0) * factors[1].get(ordering[1], 0)
            expected[ordering[0], ordering[1], ordering[-1]] += mass
        total = sum(expected.values())
        samples = _draw_worlds(hidden, factors, 12000, Random(88))
        observed = Counter()
        for world, probability in samples:
            ids = [PHYSICAL_CARDS.index(card) for card in world]
            self.assertEqual(sorted(ids), sorted(hidden))
            observed[ids[0], ids[1], ids[-1]] += probability
        self.assertEqual(set(observed), {key for key, mass in expected.items() if mass})
        for key, probability in observed.items():
            self.assertAlmostEqual(probability, expected[key] / total, delta=0.014)
