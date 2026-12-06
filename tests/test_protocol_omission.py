from dataclasses import asdict
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from hanabi import protocol_value
from hanabi.evaluate import write_report
from hanabi.game import Game
from hanabi.protocol import Code, Protocol


@skipUnless(importlib.util.find_spec("numpy"), "NumPy needed for omission model")
class ProtocolOmissionTests(TestCase):
    def test_affordable_discard_is_public_slot_evidence(self):
        from hanabi.protocol_omission import _opportunities, encode

        g = Game(322)
        code = Code(single="rank", second="save")
        g.apply(next(m for m in g.view(0)["legal"] if m["type"] == "hint"))
        g.apply({"type": "discard", "index": 1})
        view = g.view(0)
        obs = _opportunities(view, code)
        self.assertTrue(all(row[0] is not None for row in obs))
        model = Protocol(code)
        first = encode(view, code)
        own = g._hands[0][2]
        own.card, g._deck[0] = g._deck[0], own.card
        second = encode(g.view(0), code)
        for a, b in zip(first, second):
            self.assertTrue((a == b).all())
        self.assertEqual(model.choose(view), model.choose(g.view(0)))

    def test_sampler_and_checkpoint_do_not_require_parent_at_runtime(self):
        from hanabi.protocol_omission import train

        with TemporaryDirectory() as tmp:
            parent = Path(tmp, "initial.json")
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
                parent,
            )
            result = train(parent, 12, 2, 441, 1, 2, 0.017, False)
            stats = result["retention"]["omission"]["training"]
            self.assertLessEqual(stats["fit_slots"], 11 * 2 * 5)
            self.assertLessEqual(stats["holdout_slots"], 2 * 5)
            self.assertGreater(stats["holdout_slots"], 0)
            self.assertTrue(0 <= stats["fitted"]["playable_brier"] <= 1)
            out = Path(tmp, "candidate.json")
            write_report(result, out)
            parent.unlink()
            model = protocol_value.ProtocolValue.load(out)
            game = Game(477)
            while not game.over:
                v = game.view(game.current)
                a = model.choose(v)
                self.assertIn(a, v["legal"])
                game.apply(a)
