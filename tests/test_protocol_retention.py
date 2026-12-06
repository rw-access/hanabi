from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
import importlib.util
from dataclasses import asdict

from hanabi import protocol_value
from hanabi.evaluate import write_report
from hanabi.game import Game
from hanabi.group_policy import _identity
from hanabi.protocol import Code, Protocol
from hanabi.protocol_retention import INDEX, Retention, _certified, _signalled, train


class ProtocolRetentionTests(TestCase):
    def test_player_view_and_honest_hard_constraints(self):
        code = Code(single="rank", second="save", touch_code=("color", "newest", "opposite", "cross", "hold"))
        policy = Protocol(code)
        model = Retention([4.0] * 16, 0.9)
        saved = certified = 0
        for seed in (18, 113):
            game = Game(seed)
            while not game.over:
                v = game.view(game.current)
                beliefs = _certified(v, code)
                evidence = _signalled(v, code)
                conditioned, checked = model.condition(v, code)
                self.assertEqual(evidence, checked)
                self.assertEqual(len(evidence), len(v["hand"]))
                self.assertNotIn("beliefs", v)
                for i, (card, b, learned) in enumerate(
                    zip(game.training_hand(game.current), beliefs, conditioned["beliefs"])
                ):
                    # Truth is accessible here only to check the inferred hard support.
                    self.assertIn(INDEX[_identity(card)], b["possible"])
                    self.assertEqual(b["possible"], learned["possible"])
                    self.assertAlmostEqual(sum(learned["probabilities"]), 1.0)
                    saved += evidence[i] is not None
                    certified += len(b["possible"]) < len(v["hand"][i]["colors"]) * len(v["hand"][i]["ranks"])
                if game._deck:
                    own = game._hands[game.current][0]
                    own.card, game._deck[0] = game._deck[0], own.card
                    self.assertEqual(model.condition(game.view(game.current), code), (conditioned, checked))
                    own.card, game._deck[0] = game._deck[0], own.card
                action = policy.choose(v)
                answer = model.play(conditioned, checked, action)
                self.assertIn(answer, v["legal"])
                self.assertEqual(model.play({**conditioned, "lives": 1}, checked, action), action)
                game.apply(action)
        self.assertGreater(saved, 10)
        self.assertGreater(certified, 10)

    @skipUnless(importlib.util.find_spec("numpy"), "NumPy required to calibrate")
    def test_training_reports_whole_deal_holdout(self):
        with TemporaryDirectory() as tmp:
            initial = Path(tmp, "initial.json")
            write_report(
                {
                    "format": protocol_value.FORMAT,
                    "features": protocol_value.FEATURES,
                    "context": protocol_value.CONTEXT,
                    "weights": [0.0] * protocol_value.DIM,
                    "margin": 0.15,
                    "alternatives": 4,
                    "code": asdict(Code(single="rank", second="save")),
                },
                initial,
            )
            data = train(initial, 20, 558, 1, False, 0.9, 1.0)
            stats = data["retention"]["training"]
            self.assertGreater(stats["fit_rows"], stats["holdout_rows"])
            self.assertGreater(stats["holdout_rows"], 0)
            self.assertFalse(stats["empty_clues"])
            out = Path(tmp, "self-contained.json")
            write_report(data, out)
            initial.unlink()
            policy = protocol_value.ProtocolValue.load(out)
            game = Game(114)
            while not game.over:
                view = game.view(game.current)
                move = policy.choose(view)
                self.assertIn(move, view["legal"])
                game.apply(move)
