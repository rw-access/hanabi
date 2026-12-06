import unittest
from collections import Counter
from random import Random

import numpy as np

from adaptive_receive import AdaptiveDecoder, before_clue, sample_hand, sampler_inputs
from focus_policy import FocusGame, FocusTeacher
from pilot import counts_and_status
from test_focus import rainbow_bystander_game
from variant_game import COLOR_CLUE, DISCARD, RAINBOW, RANK_CLUE, Slot


class AdaptiveReceiveTests(unittest.TestCase):
    def test_reconstruction_matches_the_original_clue_givers_observation(self):
        game = rainbow_bystander_game()
        original = game.focus_view(0)
        receiving_cards = [slot.card for slot in game.hands[1]]
        game.apply(COLOR_CLUE)
        reconstructed = before_clue(game.focus_view(1), receiving_cards)
        self.assertEqual(original, reconstructed)

    def test_reconstruction_preserves_the_final_turn_counter(self):
        game = FocusGame(RAINBOW, 3261)
        while game.deck:
            if DISCARD in game.legal():
                game.apply(DISCARD)
            else:
                game.apply(next(move for move in game.legal() if move >= RANK_CLUE))
        sender = game.current
        original = game.focus_view(sender)
        receiving_cards = [slot.card for slot in game.hands[1 - sender]]
        game.apply(next(move for move in game.legal() if move >= RANK_CLUE))
        reconstructed = before_clue(game.focus_view(1 - sender), receiving_cards)
        self.assertEqual(original, reconstructed)

    def test_sampled_hands_obey_observed_rainbow_touches_and_copy_counts(self):
        game = rainbow_bystander_game()
        game.apply(COLOR_CLUE)
        view = game.focus_view(1)
        counts, _, _, _ = counts_and_status(view.table)
        unseen, allowed = sampler_inputs(view.table, counts)
        rng = Random(24)
        for _ in range(16):
            cards = sample_hand(unseen, allowed, len(view.table.hand), rng)
            self.assertTrue(all(view.table.hand[i] & (1 << card) for i, card in enumerate(cards)))
            touches = tuple(i for i, card in enumerate(cards)
                            if RAINBOW.clue_masks[COLOR_CLUE - RANK_CLUE] & (1 << card))
            self.assertEqual(touches, view.incoming.touches)
            self.assertTrue(all(copies <= unseen[card] for card, copies in Counter(cards).items()))

    def test_private_card_swap_keeps_adaptation_and_action_features_identical(self):
        game = rainbow_bystander_game()
        game.apply(COLOR_CLUE)
        view = game.focus_view(1)
        first = AdaptiveDecoder(FocusTeacher(8), 481, 0.)
        expected = first(view)
        slot = game.hands[1][0]
        j = next(i for i, card in enumerate(game.deck) if slot.possible & (1 << card) and card != slot.card)
        replacement = game.deck[j]
        game.hands[1][0] = Slot(replacement, slot.possible)
        game.deck[j] = slot.card
        self.assertEqual(view, game.focus_view(1))
        second = AdaptiveDecoder(FocusTeacher(8), 481, 0.)
        actual = second(game.focus_view(1))
        np.testing.assert_array_equal(expected[0], actual[0])
        np.testing.assert_array_equal(expected[1], actual[1])
        self.assertEqual(expected[2:], actual[2:])
        self.assertEqual(first.log_odds, second.log_odds)
        self.assertEqual(first.probes, second.probes)


if __name__ == "__main__":
    unittest.main()
