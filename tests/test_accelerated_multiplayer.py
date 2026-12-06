import importlib.util
import unittest

import numpy as np


HAS_RUNTIME = all(importlib.util.find_spec(name) for name in ("jax", "flax", "jaxmarl"))
if HAS_RUNTIME:
    import jax
    import jax.numpy as jnp
    from jaxmarl.environments.hanabi.hanabi import HanabiEnv

    from scripts.accelerated_hanabi import clue_alignment, multiplayer, sample_multiplayer_world, structured_multiplayer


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
                scores = jnp.arange(env.num_moves - 1, dtype=jnp.float32)
                guarded = jax.vmap(lambda row: clue_alignment.guard_clues(row, env, scores))(view)
                np.testing.assert_array_equal(guarded[0], guarded[1])
                np.testing.assert_array_equal(guarded[0, :2 * env.hand_size], scores[:2 * env.hand_size])
                self.assertTrue(bool((guarded <= scores).all()))
                history = structured_multiplayer.empty_history(env, 2, True, True, True)
                recorded, history = structured_multiplayer.view_with_history(env, obs, state, history)
                np.testing.assert_array_equal(recorded[0], recorded[1])
                np.testing.assert_array_equal(history[0, 0], history[1, 0])
                key = jax.random.key(159)
                sample = jax.jit(jax.vmap(lambda current: sample_multiplayer_world.sample_world(env, current, 0, key)))
                worlds, valid = sample(state)
                self.assertTrue(bool(valid.all()))
                np.testing.assert_array_equal(worlds.deck[0], worlds.deck[1])
                np.testing.assert_array_equal(worlds.player_hands[0], worlds.player_hands[1])
                remaining = worlds.deck.sum(axis=1) + worlds.player_hands.sum(axis=(1, 2))
                np.testing.assert_array_equal(remaining[0], np.tile(np.array([3, 2, 2, 2, 1]), (5, 1)))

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

    def test_intervening_clues_reach_the_original_recipient_in_order(self):
        for players in (3, 4):
            with self.subTest(players=players):
                env = HanabiEnv(num_agents=players, shuffle_player_order=False)
                deck = multiplayer.seeded_decks(players, 1, 995)
                obs, state = jax.vmap(env.reset_from_deck_of_pairs)(deck)
                history = structured_multiplayer.empty_history(env, 1, True)
                full_history = structured_multiplayer.empty_history(env, 1, True, include_own_event=True)
                start = env.hands_n_feats + env.board_n_feats + env.discards_n_feats
                end = start + env.last_action_n_feats
                events = []
                for seat in range(players):
                    _, history = structured_multiplayer.view_with_history(env, obs, state, history)
                    _, full_history = structured_multiplayer.view_with_history(env, obs, state, full_history)
                    legal = np.asarray(multiplayer.legal_mask(env, state)[0])
                    target = 1 if seat == 0 else players - seat
                    first_color = 2 * env.hand_size + (target - 1) * env.num_colors
                    clue = first_color + np.flatnonzero(legal[first_color:first_color + env.num_colors])[0]
                    obs, state, _, done, _ = multiplayer.advance(env, state, jnp.array([clue]))
                    self.assertFalse(bool(done["__all__"][0]))
                    events.append(obs[env.agents[0]][0, start:end])

                view, _ = structured_multiplayer.view_with_history(env, obs, state, history)
                np.testing.assert_array_equal(view[0, start:end], events[-1])
                np.testing.assert_array_equal(view[0, env.obs_size:], np.concatenate(events[1:-1]))
                for event in events[1:]:
                    self.assertTrue(bool(event[players + 4]))
                reset = structured_multiplayer.reset_history(history, jnp.array([True]))
                self.assertFalse(bool(reset.any()))

                full_view, _ = structured_multiplayer.view_with_history(env, obs, state, full_history)
                np.testing.assert_array_equal(full_view[0, env.obs_size:], np.concatenate(events[:-1]))
