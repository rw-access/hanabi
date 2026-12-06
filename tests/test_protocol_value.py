import importlib.util
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from hanabi.evaluate import write_report
from hanabi.game import Game
from hanabi.protocol import Code, FORMAT as CODE_FORMAT, Protocol, _decode, _honest_queue
from hanabi.protocol_value import (
    DIM,
    FORMAT,
    ProtocolValue,
    _examples,
    alternatives,
    train,
)


class ProtocolValueTests(TestCase):
    def test_frozen_base_and_candidate_information_boundary(self):
        base = Protocol(Code(second="touch", rotate=True))
        zero = ProtocolValue(base, [0] * DIM, 6, 0)
        cases = 0
        for seed in (0, 3):
            game = Game(seed, empty_clues=True)
            v = game.view(game.current)
            slot = game._hands[game.current][0]
            slot.card, game._deck[0] = game._deck[0], slot.card
            other = game.view(game.current)
            self.assertEqual(other, v)
            self.assertEqual(
                alternatives(v, base, base.choose(v), 6), alternatives(other, base, base.choose(other), 6)
            )
            while not game.over:
                v = game.view(game.current)
                natural = base.choose(v)
                self.assertEqual(natural, zero.choose(v))
                opts = alternatives(v, base, natural, 6)
                self.assertLessEqual(len(opts), 6)
                if v["final_turns"] == 1:
                    self.assertEqual(opts, [])
                for move, x in opts:
                    self.assertIn(move, v["legal"])
                    self.assertNotEqual(move, natural)
                    self.assertEqual(len(x), DIM)
                    if move["type"] == "hint":
                        hits = [i for i, c in enumerate(v["partner"]) if c[move["kind"]] == move["value"]]
                        meaning, slots = _decode(
                            base.code, move, hits, len(v["partner"]), v["turn"], v["fireworks"]
                        )
                        if meaning == "play":
                            self.assertTrue(_honest_queue(v["partner"], slots, v["fireworks"]))
                    if natural["type"] == "play":
                        self.assertNotEqual(move["type"], "discard")
                    cases += 1
                game.apply(natural)
        self.assertGreater(cases, 50)

    def test_root_target_matches_terminal_difference_on_identical_deck(self):
        base = Protocol(Code())
        for seed in range(3):
            index = 0
            _, work, _, rows = _examples(index, base=base, seed=seed, roots_per_deal=1, limit=2)
            if rows:
                break
        self.assertTrue(rows)
        rng = Random(f"{FORMAT}/{seed}/{index}")
        deck = rng.getrandbits(63) | (1 << 63)
        game = Game(deck, empty_clues=True)
        moves = []
        selected = 0
        while not game.over:
            if game.turn and rng.randrange(game.turn + 1) == 0:
                selected = game.turn
            move = base.choose(game.view(game.current))
            moves.append(move)
            game.apply(move)
        root = Game(deck, empty_clues=True)
        for move in moves[:selected]:
            root.apply(move)
        view = root.view(root.current)
        move, features = alternatives(view, base, base.choose(view), 2)[0]
        root.apply(move)
        while not root.over:
            root.apply(base.choose(root.view(root.current)))
        self.assertEqual(rows[0], (features, root.score - game.score))
        self.assertGreater(work, game.turn)

    @skipUnless(importlib.util.find_spec("numpy"), "NumPy needed only for ridge fit")
    def test_deal_holdout_and_independent_reload(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp, "parent.json")
            config = {"format": CODE_FORMAT, "selected": {"single": "rank", "second": "touch"}}
            write_report(config, source)
            out = train(source, 20, 4, 3, 2, 16, 0.15, 957)
            self.assertEqual((out["training_deals"], out["holdout_deals"]), (18, 2))
            self.assertGreater(out["holdout_rows"], 0)
            self.assertGreater(out["environment_actions"], out["training_rows"] + out["holdout_rows"])
            saved = Path(tmp, "value.json")
            write_report(out, saved)
            source.unlink()
            refit = train(saved, 10, 3, 2, 1, 16, 0.15, 958)
            self.assertEqual(refit["continuation"], "previous-value-policy")
            self.assertEqual(refit["code"], out["code"])
            m = ProtocolValue.load(saved, margin=0.2)
            self.assertEqual(m.base.code, Code(single="rank", second="touch"))
            self.assertEqual(m.margin, 0.2)
            view = Game(0, empty_clues=True).view(0)
            self.assertIn(m.choose(view), view["legal"])
