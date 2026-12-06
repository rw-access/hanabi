import importlib.util
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from hanabi.evaluate import write_report
from hanabi.game import Game
from hanabi.protocol import Code, _decode, _honest_queue
from hanabi.protocol_saves import DIM, SaveOverride, _choices, _state, train
from hanabi import protocol_value
from hanabi.protocol_value import ProtocolValue


class ProtocolSavesTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name, "prior.json")
        write_report(
            {
                "format": protocol_value.FORMAT,
                "features": protocol_value.FEATURES,
                "context": protocol_value.CONTEXT,
                "weights": [0.0] * protocol_value.DIM,
                "alternatives": 4,
                "margin": 0.2,
                "code": asdict(Code(single="rank", second="save", rotate=True)),
            },
            self.source,
        )

    def test_options_use_only_view_and_keep_signals_honest(self):
        incumbent = ProtocolValue.load(self.source)
        base = incumbent.base
        zero = SaveOverride([0] * DIM, 0, 4, 0)
        for empty in (False, True):
            game = Game(315, empty_clues=empty)
            seen = 0
            while not game.over:
                view = game.view(game.current)
                natural = base.choose(view)
                prior = incumbent.choose(view)
                self.assertEqual(zero.choose(view, base, natural, prior), prior)
                s = _state(view, base)
                if s is not None and game._deck:
                    options = _choices(view, base, natural, prior, s, 4)
                    slot = game._hands[game.current][0]
                    slot.card, game._deck[0] = game._deck[0], slot.card
                    other = game.view(game.current)
                    self.assertEqual(view, other)
                    self.assertEqual(options, _choices(other, base, natural, prior, _state(other, base), 4))
                    slot.card, game._deck[0] = game._deck[0], slot.card
                    for move, x in options:
                        self.assertIn(move, view["legal"])
                        self.assertEqual(len(x), DIM)
                        self.assertNotEqual(move, prior)
                        if move["type"] == "hint":
                            hand = view["partner"]
                            hit = [i for i, c in enumerate(hand) if c[move["kind"]] == move["value"]]
                            if not empty:
                                self.assertTrue(hit)
                            meaning, slots = _decode(
                                base.code, move, hit, len(hand), view["turn"], view["fireworks"]
                            )
                            if meaning == "play":
                                self.assertTrue(_honest_queue(hand, slots, view["fireworks"]))
                            elif meaning == "save":
                                self.assertTrue(any(s[-1][i] and not s[0][i].keep for i in slots))
                        seen += 1
                game.apply(prior)
            self.assertGreater(seen, 10)

    @skipUnless(importlib.util.find_spec("numpy"), "NumPy required for fitting")
    def test_load_independently_and_count_holdout(self):
        out = train(self.source, 20, 673, 1, 2, 1, 1, False, 10, 0.12, 0.15)
        stats = out["save_override"]["training"]
        self.assertFalse(stats["empty_clues"])
        self.assertGreater(min(stats["fit_rows_ordinary_targeted"]), 0)
        self.assertGreater(sum(stats["holdout_rows_ordinary_targeted"]), 0)
        self.assertGreater(stats["environment_actions"], sum(stats["fit_rows_ordinary_targeted"]))
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "model.json")
            write_report(out, path)
            model = ProtocolValue.load(path)
            seen = set()
            game = Game(47)
            while not game.over:
                view = game.view(game.current)
                move = model.choose(view)
                self.assertIn(move, view["legal"])
                seen.add(move["type"])
                game.apply(move)
            self.assertIn("play", seen)
            out["save_override"]["columns"] = []
            path.write_text(json.dumps(out))
            with self.assertRaises(ValueError):
                ProtocolValue.load(path)
