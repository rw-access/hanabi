import importlib.util
from unittest import TestCase, skipUnless
from hanabi.protocol import Code, _decode
from hanabi.game import COLORS


@skipUnless(importlib.util.find_spec("numpy"), "NumPy needed for probability tables")
class AddressTests(TestCase):
    def test_certain_hands_recover_each_legal_hint(self):
        import numpy as np
        from hanabi.protocol_address import CLUES, _coverage
        from hanabi.protocol_retention import INDEX

        code = Code(touch_code=("color", "newest", "opposite", "cross", "hold"))
        h = dict.fromkeys(COLORS, 0)
        cards = [("red", 1), ("red", 2), ("blue", 5), ("white", 2), ("blue", 1)]
        p = np.eye(25)[[INDEX[k] for k in cards]]
        strength, options = _coverage(code, 3, tuple(h.values()), p)
        for i, k in enumerate(cards):
            counts = [0, 0]
            for typ, value in CLUES:
                hits = tuple(j for j, card in enumerate(cards) if card[typ == "rank"] == value)
                if not hits:
                    continue
                meaning, slots = _decode(code, {"kind": typ, "value": value}, hits, len(cards), 3, h)
                if i in slots and (meaning == "save" or (meaning == "play" and len(slots) == 1)):
                    counts[meaning == "save"] += 1
            self.assertEqual(options[i, INDEX[k]].tolist(), counts)
            self.assertEqual(strength[i, INDEX[k]].tolist(), [float(x > 0) for x in counts])
