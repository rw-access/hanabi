import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hanabi.clue_ranker import ClueRanker, DIM, FORMAT
from hanabi.game import Game
from hanabi.server import LocalTable


class ModelTableTests(unittest.TestCase):
    def test_trained_checkpoint_uses_same_seat_view_as_arena(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            path.write_text(json.dumps({"format": FORMAT, "weights": [0.0] * DIM, "margin": 0.25}))
            expected = ClueRanker.load(path)
            with LocalTable(0, model=f"ranker={path}") as server:
                self.assertIn(hashlib.sha256(path.read_bytes()).hexdigest(), server.teammate)
                game = Game(3, empty_clues=True)
                while not game.over:
                    view = game.view(game.current)
                    move = server.choose_move(view)
                    self.assertEqual(move, expected.choose(view))
                    game.apply(move)


class SharedCodeTableTests(unittest.TestCase):
    def test_checkpoint_families_and_rotating_slot_previews(self):
        from dataclasses import asdict
        from hanabi.protocol import Code, Protocol, FORMAT as code_format
        from hanabi.protocol_value import DIM, CONTEXT, FEATURES, FORMAT as value_format, ProtocolValue
        from hanabi.server import Session

        code = Code(single="rank", offset=2, rotate=True, second="save")
        cases = (
            ("protocol", Protocol, {"format": code_format, "selected": asdict(code)}),
            ("protocolvalue", ProtocolValue, {"format": value_format, "code": asdict(code),
             "weights": [0.0] * DIM, "features": FEATURES, "context": CONTEXT,
             "alternatives": 3, "margin": 0.0}),
        )
        with TemporaryDirectory() as tmp:
            for kind, loader, config in cases:
                with self.subTest(kind=kind):
                    path = Path(tmp) / f"{kind}.json"
                    path.write_text(json.dumps(config))
                    expected = loader.load(path)
                    with LocalTable(0, model=f"{kind}={path}") as table:
                        game = Game(37, empty_clues=True)
                        state = Session(game, "test", 0, describe_slots=table.describe_slots)
                        self.assertIn("slot_guide", state.public()["game"])
                        hint = {"type": "hint", "kind": "rank", "value": 1}
                        for turn in range(4):
                            view = game.view(game.current)
                            guide = table.describe_slots(view)
                            self.assertEqual(guide["previews"]["rank:1"], f"play card {3 + turn // 2}")
                            if turn:
                                self.assertEqual(guide["incoming"], f"play card {3 + (turn - 1) // 2}")
                            self.assertEqual(table.choose_move(view), expected.choose(view))
                            game.apply(hint)
                        self.assertEqual(table.teammate_display[0], "Slot partner")
                        self.assertIn("Preview a clue", table.teammate_display[1])
                    self.assertNotIn("slot_guide", Session(game, "test", 0).public()["game"])

    def test_empty_clue_and_reserved_discard_use_pre_move_positions(self):
        from hanabi.protocol import Code
        from hanabi.slot_guide import slot_guide

        game = Game(0, empty_clues=True)
        code = Code(second="pair", stride=-1, discard_signal=True)
        view = game.view(0)
        self.assertTrue(all(card["color"] != "yellow" for card in view["partner"]))
        previews = slot_guide(view, code=code)["previews"]
        self.assertEqual(previews["color:yellow"], "play card 2")
        self.assertEqual(previews["rank:1"], "play cards 1 and 5 in that order")
        game.apply({"type": "hint", "kind": "color", "value": "yellow"})
        view = game.view(1)
        self.assertEqual(slot_guide(view, code=code)["incoming"], "play card 2")
        self.assertEqual(slot_guide(view, code=code)["previews"]["discard:3"], "play card 4")
        game.apply({"type": "discard", "index": 3})
        self.assertEqual(slot_guide(game.view(0), code=code)["incoming"], "play card 4")
