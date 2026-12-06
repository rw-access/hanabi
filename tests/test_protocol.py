from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hanabi.evaluate import deal_seeds, write_report
from hanabi.game import COLORS, Game
from hanabi.protocol import (
    Code,
    Mark,
    Protocol,
    _advance,
    _decode,
    _discard_target,
    _history,
    _mark_play,
    _play_options,
    train,
)


class ProtocolTests(unittest.TestCase):
    def test_empty_color_clue_can_truthfully_signal_a_playable_slot(self):
        game = Game(0, empty_clues=True)
        hint = {"type": "hint", "kind": "color", "value": "yellow"}
        giver = game.view(0)
        self.assertTrue(all(c["color"] != "yellow" for c in giver["partner"]))
        self.assertEqual(giver["partner"][1]["rank"], 1)
        self.assertEqual(_decode(Code(), hint, (), 5, 0, giver["fireworks"]), ("play", (1,)))
        game.apply(hint)
        receiver = game.view(1)
        reply = Protocol(Code()).choose(receiver)
        self.assertEqual(reply, {"type": "play", "index": 1})
        self.assertIn(reply, receiver["legal"])
        game.apply(reply)
        self.assertEqual(game.score, 1)
        self.assertFalse(any(mark.play for mark in _history(game.view(0), Code())[1]))

    def test_queue_reveals_and_incompatible_or_stale_instructions(self):
        marks = [Mark(), Mark()]
        heights = dict.fromkeys(COLORS, 0)
        _mark_play(marks, (0, 1), heights, 3)
        self.assertFalse(marks[1].play)
        _advance(marks[0], {"type": "play", "success": True, "card": {"color": "red", "rank": 1}})
        after = {(c, 1 if c != "red" else 2) for c in COLORS}
        self.assertEqual(marks[1].play, after)
        self.assertEqual(_play_options([{("red", 2): 1}], [marks[1]], after), [0])
        self.assertEqual(_play_options([{("red", 1): 1}], [marks[1]], after), [])
        # A red 2 inference becomes stale if another player has already played red 2.
        self.assertEqual(_play_options([{("red", 2): 1, ("red", 4): 1}], [marks[1]], {("red", 3)}), [])
        # Overwriting a successor with a later clue invalidates the earlier link.
        _mark_play(marks, (1,), heights, 4)
        _advance(marks[0], {"type": "play", "success": True, "card": {"color": "red", "rank": 1}})
        self.assertNotIn(("red", 2), marks[1].play)

    def test_hidden_swap_and_legality(self):
        model = Protocol(Code(second="touch", rotate=True))
        for seed in (0, 1):
            game = Game(seed, empty_clues=True)
            before = game.view(0)
            answer = model.choose(before)
            own = game._hands[0][2]
            own.card, game._deck[1] = game._deck[1], own.card
            self.assertEqual(game.view(0), before)
            self.assertEqual(model.choose(game.view(0)), answer)
            while not game.over:
                view = game.view(game.current)
                action = model.choose(view)
                self.assertIn(action, view["legal"])
                game.apply(action)

    def test_reserved_discards_signal_only_when_target_actually_plays(self):
        code = Code(single="color", rotate=True, second="touch", urgent=2, hold=2, discard_signal=True)
        model = Protocol(code)
        observed = 0
        for index in range(3):
            game = Game(deal_seeds("validation", 674912, index)[0], empty_clues=True)
            while not game.over:
                view = game.view(game.current)
                action = model.choose(view)
                target = None
                if action["type"] == "discard":
                    marks = _history(view, code)[game.current]
                    slot = action["index"]
                    target = _discard_target(code, slot, marks, len(view["partner"]), game.turn)
                    if target is not None:
                        card = view["partner"][target]
                        self.assertEqual(card["rank"], view["fireworks"][card["color"]] + 1)
                        self.assertNotEqual(slot, next((i for i, m in enumerate(marks) if not m.keep), None))
                        self.assertFalse(marks[slot].keep)
                        observed += 1
                game.apply(action)
                if target is not None and not game.over:
                    after = game.view(game.current)
                    self.assertIn(
                        (card["color"], card["rank"]), _history(after, code)[game.current][target].play
                    )
        self.assertGreater(observed, 0)
        self.assertIsNone(_discard_target(Code(), 3, [Mark() for _ in range(5)], 5, 0))

    def test_training_keeps_group_and_fixed_code_control(self):
        report = train(53, 2, 2, 3, 2)
        self.assertEqual(report, train(53, 2, 2, 3, 1))
        self.assertEqual(report["finalist_indices"][0], 0)
        self.assertEqual(report["team_games"], 16)
        self.assertGreater(report["environment_actions"], report["team_games"])
        with TemporaryDirectory() as directory:
            path = Path(directory, "code.json")
            write_report(report, path)
            self.assertEqual(Protocol.load(path).code, Code(**report["selected"]))
