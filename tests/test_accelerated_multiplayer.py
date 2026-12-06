import importlib.util
import unittest

import numpy as np


HAS_RUNTIME = all(importlib.util.find_spec(name) for name in ("jax", "flax", "jaxmarl"))
if HAS_RUNTIME:
    import jax
    import jax.numpy as jnp
    from jaxmarl.environments.hanabi.hanabi import HanabiEnv

    from scripts.accelerated_hanabi import multiplayer


@unittest.skipUnless(HAS_RUNTIME, "Requires the optional JaxMARL training runtime")
class MultiplayerTests(unittest.TestCase):
    def test_shapes_and_highest_rank_clue_targets_the_last_seat(self):
        for players, hand_size, obs_size, action_size in ((3, 5, 956, 30), (4, 4, 1041, 38)):
            with self.subTest(players=players):
                env = HanabiEnv(num_agents=players)
                decks = multiplayer.seeded_decks(players, 2, 131)
                first_last_hand = (players - 1) * hand_size
                for deck in decks:
                    five = np.nonzero(deck[:, 1] == 4)[0][0]
                    deck[[five, first_last_hand]] = deck[[first_last_hand, five]]
                obs, state = jax.vmap(env.reset_from_deck_of_pairs)(decks)
                features = multiplayer.actor(env, obs, state)
                mask = multiplayer.legal_mask(env, state)
                self.assertEqual(features.shape, (2, obs_size))
                self.assertEqual(mask.shape, (2, action_size))
                self.assertEqual(mask.dtype, jnp.bool_)
                self.assertTrue(bool(mask[:, -1].all()))
                moves = jnp.full((2,), action_size - 1)
                actions = multiplayer.actions(env, state, moves)
                self.assertTrue(bool((actions[env.agents[0]] == moves).all()))
                for agent in env.agents[1:]:
                    self.assertTrue(bool((actions[agent] == action_size).all()))
                _, after, _, done, _ = multiplayer.advance(env, state, moves)
                self.assertFalse(bool(done["__all__"].any()))
                self.assertTrue(bool((after.ranks_revealed[:, players - 1, 0, 4] == 1).all()))
                self.assertFalse(bool(after.ranks_revealed[:, :players - 1, :, :].any()))

    def test_swapping_an_own_card_and_a_future_draw_preserves_actor_input(self):
        for players in (3, 4):
            with self.subTest(players=players):
                env = HanabiEnv(num_agents=players)
                deck = multiplayer.seeded_decks(players, 1, 931)[0]
                replacement = next(i for i in range(env.hand_size * players, len(deck)) if (deck[0] != deck[i]).any())
                alternate = deck.copy()
                alternate[[0, replacement]] = alternate[[replacement, 0]]
                obs, state = jax.vmap(env.reset_from_deck_of_pairs)(np.stack([deck, alternate]))
                view = multiplayer.actor(env, obs, state)
                np.testing.assert_array_equal(view[0], view[1])
                self.assertFalse(np.array_equal(obs[env.agents[1]][0], obs[env.agents[1]][1]))
                mask = multiplayer.legal_mask(env, state)
                np.testing.assert_array_equal(mask[0], mask[1])

    def test_deck_domains_and_required_card_counts(self):
        original = multiplayer.seeded_decks(3, 2, 131)
        np.testing.assert_array_equal(multiplayer.checked_decks(original), original)
        np.testing.assert_array_equal(multiplayer.seeded_decks(3, 2, 131), original)
        self.assertFalse(np.array_equal(multiplayer.seeded_decks(3, 2, 131, split="test"), original))
        self.assertFalse(np.array_equal(multiplayer.seeded_decks(4, 2, 131), original))
        bad = original.copy()
        different = next(i for i in range(1, 50) if (bad[0, i] != bad[0, 0]).any())
        bad[0, different] = bad[0, 0]
        with self.assertRaisesRegex(ValueError, "card copies"):
            multiplayer.checked_decks(bad)
