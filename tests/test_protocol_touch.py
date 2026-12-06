from dataclasses import replace
from unittest import TestCase

from hanabi.game import Game
from hanabi.protocol import Code, Protocol, _decode, _honest_queue
from hanabi.protocol_touch import _decks


class ProtocolTouchTests(TestCase):
    def test_decoder_uses_public_hits_and_guarantees_a_legal_hold(self):
        for guard in ("rank", "color"):
            for anchor in ("oldest", "newest"):
                code = Code(touch_code=(guard, anchor, "rank-queue", "cross", "hold"))
                model = Protocol(code)
                game = Game(72, empty_clues=False)
                while not game.over:
                    view = game.view(game.current)
                    holds = 0
                    for clue in [m for m in view["legal"] if m["type"] == "hint"]:
                        hits = tuple(
                            i for i, c in enumerate(view["partner"]) if c[clue["kind"]] == clue["value"]
                        )
                        meaning, slots = _decode(
                            code, clue, hits, len(view["partner"]), game.turn, game.fireworks
                        )
                        self.assertTrue(slots)
                        self.assertEqual(len(set(slots)), len(slots))
                        holds += meaning == "save"
                    if view["clues"]:
                        self.assertGreater(holds, 0)
                    answer = model.choose(view)
                    self.assertIn(answer, view["legal"])
                    if answer["type"] == "hint" and view["final_turns"] != 1:
                        hits = tuple(
                            i for i, c in enumerate(view["partner"]) if c[answer["kind"]] == answer["value"]
                        )
                        meaning, slots = _decode(
                            code, answer, hits, len(view["partner"]), game.turn, game.fireworks
                        )
                        if meaning == "play":
                            self.assertTrue(_honest_queue(view["partner"], slots, game.fireworks))
                    game.apply(answer)

    def test_training_seeds_partitioned_by_phase(self):
        a, b = (_decks(123, phase, 48) for phase in ("screen", "confirmation"))
        self.assertTrue(all(s >= 1 << 63 for s in a + b))
        self.assertTrue(set(a).isdisjoint(b))
        with self.assertRaises(ValueError):
            Protocol(replace(Code(), touch_code=("bad",)))
