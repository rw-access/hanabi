import unittest
from collections import Counter

import numpy as np

from focus_policy import FocusGame, FocusTeacher, classify, focus_features, play_focus
from pilot import counts_and_status
from variant_game import COLOR_CLUE, DISCARD, RAINBOW, RANK_CLUE, RULES, Slot


def rainbow_bystander_game():
    # The giver sees red 1, blue 4, white 1, yellow 2, Rainbow 3 in seat 1.
    prefix = [2, 0, 5, 18, 12, 20, 16, 6, 23, 27, 10]
    copies = Counter(dict(enumerate(RAINBOW.copies)))
    copies.subtract(prefix)
    return FocusGame(RAINBOW, None, draw_order=[*prefix, *copies.elements()])


class FocusProtocolTests(unittest.TestCase):
    def test_new_rainbow_bystander_can_block_a_color_play_clue(self):
        game = rainbow_bystander_game()
        view = game.focus_view(0)
        rows, allowed, announced, rejected = focus_features(view, inspect=True)
        self.assertEqual(rows.shape[1], 28)
        self.assertIsNone(announced)
        self.assertIn(COLOR_CLUE, view.table.legal)
        self.assertIn(COLOR_CLUE, rejected)
        self.assertFalse(allowed[COLOR_CLUE])
        self.assertTrue(allowed[RANK_CLUE])  # Rank 1 touching the chop is a save.
        game.apply(RANK_CLUE)
        received = game.focus_view(1)
        _, possible_plays, _, _ = counts_and_status(received.table)
        self.assertEqual(classify(RAINBOW, received.incoming, possible_plays), ("save", 0))
        self.assertIsNone(focus_features(received)[2])

    def test_an_already_painted_rainbow_card_does_not_steal_focus(self):
        game = rainbow_bystander_game()
        game.apply(RANK_CLUE + 2)  # Paint the Rainbow 3.
        game.apply(DISCARD + 3)
        view = game.focus_view(0)
        self.assertTrue(view.partner_painted[3])
        self.assertTrue(focus_features(view)[1][COLOR_CLUE])
        game.apply(COLOR_CLUE)
        _, allowed, announced, _ = focus_features(game.focus_view(1))
        self.assertEqual(announced, 0)
        np.testing.assert_array_equal(np.flatnonzero(allowed), [0])
        game.apply(0)
        self.assertEqual(game.heights[0], 1)
        self.assertEqual(game.heights[5], 0)
        self.assertEqual(game.fuses, 3)
        self.assertFalse(game.painted[1][-1])

    def test_public_privacy_includes_the_latest_clue_and_inference(self):
        teacher = FocusTeacher(8)
        for rules in RULES.values():
            game = FocusGame(rules, 278263)
            checked = 0
            while game.end is None:
                seat = game.current
                view = game.focus_view(seat)
                rows, allowed, announced, rejected = focus_features(view)
                if view.incoming is not None:
                    for i, slot in enumerate(game.hands[seat]):
                        same_public_knowledge = (
                            (j, card) for j, card in enumerate(game.deck)
                            if slot.possible & (1 << card) and card != slot.card
                        )
                        replacement = next(same_public_knowledge, None)
                        if replacement is None:
                            continue
                        j, card = replacement
                        game.hands[seat][i] = Slot(card, slot.possible)
                        game.deck[j] = slot.card
                        after = game.focus_view(seat)
                        new_rows, new_allowed, new_announced, new_rejected = focus_features(after)
                        self.assertEqual(view, after)
                        np.testing.assert_array_equal(rows, new_rows)
                        np.testing.assert_array_equal(allowed, new_allowed)
                        self.assertEqual((announced, rejected), (new_announced, new_rejected))
                        game.deck[j] = card
                        game.hands[seat][i] = slot
                        checked += 1
                        break
                game.apply(teacher(rows, allowed))
            self.assertGreater(checked, 10)

    def test_honest_clues_are_playable_in_all_variants(self):
        teacher = FocusTeacher(8)
        for rules in RULES.values():
            signals = sum(play_focus(rules, seed, teacher)[2] for seed in range(6))
            self.assertGreater(signals, 50)


if __name__ == "__main__":
    unittest.main()
