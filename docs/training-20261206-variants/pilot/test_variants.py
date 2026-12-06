import random
import unittest
from collections import Counter

import numpy as np

from hanabi.beliefs import hand_beliefs
from hanabi.game import COLORS, RANKS, Game, IllegalMove
from pilot import action_features, own_weights, teacher
from variant_game import CLASSIC, COLOR_CLUE, DISCARD, RAINBOW, RANK_CLUE, RULES, SHORT_SIXTH
from variant_game import SIX_SUITS, Slot, VariantGame, as_wire_move, identities


def with_prefix(rules, prefix):
    leftovers = Counter(dict(enumerate(rules.copies)))
    leftovers.subtract(prefix)
    if min(leftovers.values()) < 0:
        raise AssertionError("Fixture asks for too many copies")
    return VariantGame(rules, None, draw_order=[*prefix, *leftovers.elements()])


def rainbow_fixture(rules):
    # Seat 1 holds sixth-suit 1, red 1, blue 2, sixth-suit 2, green 4.
    return with_prefix(rules, [3, 25, 5, 0, 23, 16, 10, 26, 2, 13])


def classic_mask(knowledge):
    return sum(1 << (COLORS.index(color) * len(RANKS) + rank - 1)
               for color in knowledge["colors"] for rank in knowledge["ranks"])


class VariantRulesTests(unittest.TestCase):
    def test_rainbow_color_matches_and_negative_clues(self):
        game = rainbow_fixture(RAINBOW)
        self.assertNotIn(COLOR_CLUE + 5, game.legal())
        self.assertIn(COLOR_CLUE + 4, game.legal())  # White touches only the Rainbow cards.
        self.assertNotIn(DISCARD, game.legal())
        for move in (COLOR_CLUE + 5, DISCARD, True):
            with self.assertRaises(IllegalMove):
                game.apply(move)
        self.assertEqual(game.turn, 0)
        game.apply(COLOR_CLUE)  # Red includes Rainbow.
        self.assertEqual(tuple(identities(game.view(1).hand[0])), (*range(5), *range(25, 30)))
        self.assertEqual(tuple(identities(game.view(1).hand[1])), (*range(5), *range(25, 30)))
        self.assertNotIn(25, identities(game.view(1).hand[2]))  # A miss excludes Rainbow.
        game.apply(DISCARD + 4)
        self.assertEqual(game.view(1).hand[-1], RAINBOW.all_cards)  # New draws inherit no clues.
        game.apply(COLOR_CLUE + 3)  # Positive blue after positive red identifies Rainbow.
        self.assertEqual(tuple(identities(game.view(1).hand[0])), tuple(range(25, 30)))
        self.assertEqual(tuple(identities(game.view(1).hand[1])), tuple(range(5)))
        self.assertEqual(tuple(identities(game.view(1).hand[2])), tuple(range(15, 20)))
        game.apply(0)  # The Rainbow 1 advances only the sixth stack.
        self.assertEqual(game.heights, [0, 0, 0, 0, 0, 1])

    def test_sixth_color_and_copy_counts_are_independent_switches(self):
        game = rainbow_fixture(SIX_SUITS)
        self.assertIn(COLOR_CLUE + 5, game.legal())
        self.assertNotIn(COLOR_CLUE + 4, game.legal())
        game.apply(COLOR_CLUE + 5)
        self.assertEqual(tuple(identities(game.view(1).hand[0])), tuple(range(25, 30)))
        self.assertNotIn(25, identities(game.view(1).hand[1]))
        self.assertEqual(SHORT_SIXTH.copies[-5:], (1, 1, 1, 1, 1))
        self.assertEqual(sum(SHORT_SIXTH.copies), 55)
        self.assertEqual(sum(SIX_SUITS.copies), 60)

    def test_rank_clue_keeps_its_literal_meaning_in_rainbow(self):
        game = rainbow_fixture(RAINBOW)
        game.apply(RANK_CLUE)
        self.assertEqual(tuple(identities(game.view(1).hand[0])), (0, 5, 10, 15, 20, 25))
        self.assertNotIn(25, identities(game.view(1).hand[2]))

    def test_six_stacks_end_at_thirty(self):
        for rules in (RAINBOW, SIX_SUITS, SHORT_SIXTH):
            game = with_prefix(rules, list(range(30)))
            for _ in range(25):
                game.apply(0)
            self.assertIsNone(game.end)
            for _ in range(5):
                game.apply(0)
            self.assertEqual(game.score, 30)
            self.assertEqual(game.heights, [5] * 6)
            self.assertEqual(game.end, "perfect")
            self.assertEqual(game.legal(), ())

    def test_final_draw_grants_exactly_one_more_turn_per_seat(self):
        for rules in RULES.values():
            game = VariantGame(rules, 241)
            while game.deck:
                move = DISCARD if DISCARD in game.legal() else next(i for i in game.legal() if i >= RANK_CLUE)
                game.apply(move)
            self.assertEqual(game.final_turns, 2)
            drawer = 1 - game.current
            for next_count in (1, 0):
                move = DISCARD if DISCARD in game.legal() else next(i for i in game.legal() if i >= RANK_CLUE)
                game.apply(move)
                self.assertEqual(game.final_turns, next_count)
            self.assertEqual(game.current, 1 - drawer)
            self.assertEqual(game.end, "deck")

    def test_classic_replays_match_native_public_state(self):
        for seed in range(32):
            game = VariantGame(CLASSIC, seed)
            original = Game(seed)
            rng = random.Random(seed + 539)
            while not original.over:
                active = game.current
                view = game.view(active)
                native_view = original.view(active)
                legal = [as_wire_move(CLASSIC, i) for i in view.legal]
                self.assertEqual(legal, native_view["legal"])
                self.assertEqual(view.heights, tuple(native_view["fireworks"].values()))
                self.assertEqual(view.clues, native_view["clues"])
                self.assertEqual(view.fuses, native_view["lives"])
                self.assertEqual(view.remaining, native_view["remaining"])
                self.assertEqual(view.final_turns, native_view["final_turns"])
                self.assertEqual(view.hand, tuple(map(classic_mask, native_view["hand"])))
                self.assertEqual(view.partner, tuple(
                    Slot(COLORS.index(card["color"]) * len(RANKS) + card["rank"] - 1,
                         classic_mask(card["knowledge"])) for card in native_view["partner"]))
                if seed < 8:
                    move = rng.choice(view.legal)
                else:
                    move = teacher(*action_features(view))
                game.apply(move)
                original.apply(as_wire_move(CLASSIC, move))
                self.assertEqual((game.score, game.end), (original.score, original.end))

    def test_own_belief_weights_match_classic_and_never_exclude_true_card(self):
        for rules in RULES.values():
            game = VariantGame(rules, 821)
            original = Game(821) if rules == CLASSIC else None
            while game.end is None:
                seat = game.current
                view = game.view(seat)
                counts = [n - lost - (i % len(RANKS) < view.heights[i // len(RANKS)])
                          for i, (n, lost) in enumerate(zip(rules.copies, view.discard))]
                weights = own_weights(view, counts)
                for slot, row in zip(game.hands[seat], weights):
                    self.assertGreater(row[slot.card], 0)
                if original is not None:
                    reference = hand_beliefs(original.view(seat))
                    for row, belief in zip(weights, reference):
                        known = np.flatnonzero(row).tolist()
                        self.assertEqual(known, belief["possible"])
                        self.assertEqual([row[i] / sum(row) for i in known], belief["probabilities"])
                move = teacher(*action_features(view))
                game.apply(move)
                if original is not None:
                    original.apply(as_wire_move(CLASSIC, move))

    def test_hidden_card_swap_preserves_observation_features_and_action(self):
        for rules in RULES.values():
            game = VariantGame(rules, 1741)
            checked = 0
            while game.end is None:
                active = game.current
                view = game.view(active)
                rows, mask = action_features(view)
                for i, slot in enumerate(game.hands[active]):
                    choice = next(((j, card) for j, card in enumerate(game.deck)
                                   if slot.possible & (1 << card) and card != slot.card), None)
                    if choice is None:
                        continue
                    j, replacement = choice
                    game.hands[active][i] = Slot(replacement, slot.possible)
                    game.deck[j] = slot.card
                    self.assertEqual(view, game.view(active))
                    new_rows, new_mask = action_features(game.view(active))
                    np.testing.assert_array_equal(rows, new_rows)
                    np.testing.assert_array_equal(mask, new_mask)
                    self.assertEqual(teacher(rows, mask), teacher(new_rows, new_mask))
                    game.deck[j] = replacement
                    game.hands[active][i] = slot
                    checked += 1
                    break
                game.apply(teacher(rows, mask))
            self.assertGreater(checked, 32)


if __name__ == "__main__":
    unittest.main()
