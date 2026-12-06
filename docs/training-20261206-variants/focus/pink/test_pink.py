import unittest
from collections import Counter

import numpy as np

from focus_policy import FocusGame, focus_features
from pink_panel import PINK
from variant_game import COLOR_CLUE, DISCARD, RANK_CLUE, Slot, identities


def with_prefix(prefix):
    counts = Counter(dict(enumerate(PINK.copies)))
    counts.subtract(prefix)
    if min(counts.values()) < 0:
        raise AssertionError("Fixture uses more copies than the variant has")
    return FocusGame(PINK, None, draw_order=[*prefix, *counts.elements()])


def example(*, late_pink=False):
    giver = (3, 5, 11, 18, 21)
    receiver = (23, 0, 16, 26, 27) if late_pink else (27, 0, 16, 26, 23)
    start = [card for pair in zip(giver, receiver, strict=True) for card in pair]
    return with_prefix([*start, 10])


class PinkRulesTests(unittest.TestCase):
    def test_number_clues_touch_every_pink_rank_and_constrain_misses(self):
        game = example()
        self.assertIn(RANK_CLUE + 4, game.legal())  # Pink cards make 5 legal even with no physical 5.
        game.apply(RANK_CLUE)
        view = game.focus_view(1)
        self.assertEqual(view.incoming.touches, (0, 1, 3))
        self.assertEqual(tuple(identities(view.table.hand[0])), (0, 5, 10, 15, 20, 25, 26, 27, 28, 29))
        self.assertTrue(all(card < 25 for card in identities(view.table.hand[2])))
        game.apply(DISCARD + 4)
        game.apply(RANK_CLUE + 1)
        view = game.focus_view(1)
        self.assertEqual(tuple(identities(view.table.hand[0])), tuple(range(25, 30)))
        self.assertEqual(tuple(identities(view.table.hand[1])), (0, 5, 10, 15, 20))

    def test_pink_is_clueable_by_its_own_color(self):
        game = example()
        self.assertIn(COLOR_CLUE + 4, game.legal())  # Purple remains a distinct color.
        self.assertIn(COLOR_CLUE + 5, game.legal())
        game.apply(COLOR_CLUE + 5)
        view = game.focus_view(1)
        self.assertEqual(view.incoming.touches, (0, 3))
        self.assertEqual(tuple(identities(view.table.hand[0])), tuple(range(25, 30)))
        self.assertTrue(all(card < 25 for card in identities(view.table.hand[4])))

    def test_the_actual_rank_controls_play_and_perfect_score(self):
        game = example()
        game.apply(RANK_CLUE)
        game.apply(0)
        self.assertEqual(game.fuses, 2)
        self.assertEqual(game.heights[-1], 0)  # The clued Pink 3 cannot substitute for Pink 1.
        game = with_prefix(list(range(30)))
        for _ in range(29):
            game.apply(0)
        self.assertIsNone(game.end)
        self.assertEqual(game.score, 29)
        game.apply(0)
        self.assertEqual((game.end, game.score), ("perfect", 30))

    def test_newer_unplayable_pink_blocks_a_rank_play_signal(self):
        game = example(late_pink=True)
        view = game.focus_view(0)
        self.assertIn(RANK_CLUE, view.table.legal)
        _, allowed, _, rejected = focus_features(view, inspect=True)
        self.assertIn(RANK_CLUE, rejected)
        self.assertFalse(allowed[RANK_CLUE])

    def test_focus_rule_allows_a_play_signal_without_a_pink_rank_promise(self):
        game = with_prefix([2, 22, 11, 0, 17, 6, 21, 16, 5, 25])
        rank_four = RANK_CLUE + 3
        self.assertTrue(focus_features(game.focus_view(0))[1][rank_four])
        game.apply(rank_four)
        view = game.focus_view(1)
        self.assertEqual(view.incoming.touches, (4,))
        self.assertEqual(focus_features(view)[2], 4)
        game.apply(4)
        self.assertEqual(game.heights[-1], 1)  # Same agreed focus rule can signal the actual Pink 1.

    def test_own_card_swap_preserves_received_clue_and_focus_inputs(self):
        game = example()
        game.apply(RANK_CLUE + 4)
        before = game.focus_view(1)
        expected = focus_features(before)
        slot = game.hands[1][0]
        j = next(i for i, card in enumerate(game.deck) if slot.possible & (1 << card) and card != slot.card)
        replacement = game.deck[j]
        game.hands[1][0] = Slot(replacement, slot.possible)
        game.deck[j] = slot.card
        after = game.focus_view(1)
        actual = focus_features(after)
        self.assertEqual(before, after)
        np.testing.assert_array_equal(expected[0], actual[0])
        np.testing.assert_array_equal(expected[1], actual[1])
        self.assertEqual(expected[2:], actual[2:])


if __name__ == "__main__":
    unittest.main()
