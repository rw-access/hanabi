import unittest

import numpy as np

from focus_policy import focus_features
from pilot import FIELD
from receive_guard import last_fuse_decoder
from test_focus import rainbow_bystander_game
from variant_game import COLOR_CLUE, DISCARD, RANK_CLUE


class ReceiveGuardTests(unittest.TestCase):
    def test_ambiguous_conventional_play_is_vetoed_on_last_fuse(self):
        game = rainbow_bystander_game()
        game.fuses = 1
        game.apply(COLOR_CLUE)  # The literal partner can give this red clue.
        view = game.focus_view(1)
        raw, _, announced, _ = focus_features(view)
        self.assertEqual(announced, 4)
        self.assertLess(raw[announced, FIELD["playable"]], 1)
        guarded, allowed, accepted, _ = last_fuse_decoder(view)
        self.assertIsNone(accepted)
        self.assertFalse(allowed[announced])
        self.assertTrue(allowed.any())
        self.assertEqual(guarded[announced, FIELD["playable"]], raw[announced, FIELD["playable"]])

    def test_guard_keeps_literally_certain_plays_with_one_fuse(self):
        game = rainbow_bystander_game()
        game.apply(COLOR_CLUE)
        game.apply(DISCARD + 3)
        game.fuses = 1
        game.apply(RANK_CLUE)
        view = game.focus_view(1)
        rows, allowed, accepted, _ = last_fuse_decoder(view)
        self.assertEqual(accepted, 4)
        self.assertEqual(rows[accepted, FIELD["playable"]], 1)
        np.testing.assert_array_equal(np.flatnonzero(allowed), [accepted])

    def test_guard_leaves_other_fuse_counts_unchanged(self):
        game = rainbow_bystander_game()
        game.apply(COLOR_CLUE)
        view = game.focus_view(1)
        first = focus_features(view)
        guarded = last_fuse_decoder(view)
        np.testing.assert_array_equal(first[0], guarded[0])
        np.testing.assert_array_equal(first[1], guarded[1])
        self.assertEqual(first[2:], guarded[2:])


if __name__ == "__main__":
    unittest.main()
