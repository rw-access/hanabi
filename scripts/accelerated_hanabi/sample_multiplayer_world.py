"""Sample a simulator world using only what a physical Hanabi seat can know."""

import jax
import jax.numpy as jnp


def sample_world(env, state, acting_seat, key):
    """Return a plausible simulator state and a flag indicating success.

    Sample a uniform assignment of unseen physical copies to the acting
    hand, conditioned on its public clue supports, then permute the other
    unseen copies. The input deals' acting faces and draw order never enter
    the sampler. Keep the public state and all other hands unchanged.
    Discard failed worlds. They contain an empty acting hand and draw deck.
    """
    colors, ranks = env.num_colors, env.num_ranks
    identities = colors * ranks
    hand, deck_size = env.hand_size, env.deck_size
    card_shape = (colors, ranks)
    full = jnp.tile(jnp.asarray(env.num_cards_of_rank, dtype=jnp.int32), colors)
    physical = jnp.repeat(jnp.arange(identities), full, total_repeat_length=deck_size)
    earlier = jnp.cumsum(full) - full
    copy = jnp.arange(deck_size) - earlier[physical]
    others = (jnp.arange(env.num_agents) != acting_seat)[:, None, None, None]
    visible = jnp.where(others, state.player_hands, 0).sum(axis=(0, 1))
    spent = visible + state.fireworks + state.discard_pile.sum(axis=0)
    unseen = full - spent.reshape(identities).astype(jnp.int32)
    available = copy < unseen[physical]

    support = state.card_knowledge[acting_seat] > 0
    occupied = support.any(axis=1)
    slots = jnp.arange(hand)
    bits = 1 << slots
    all_slots = (bits * occupied).sum()
    subset = jnp.arange(1 << hand)
    includes = (subset[:, None] & bits) != 0
    without = subset[:, None] ^ bits
    eligible = support[:, physical].T & available[:, None]

    # For each prefix of physical copies, count assignments to each subset
    # of occupied slots. A copy can be skipped or fill one eligible slot.
    def count_assignments(previous, allowed):
        use = previous[without] * includes * allowed
        updated = previous + use.sum(axis=-1)
        return updated, updated

    initial = jnp.zeros(1 << hand, dtype=jnp.int32).at[0].set(1)
    final, prefixes = jax.lax.scan(count_assignments, initial, eligible)
    earlier_prefix = jnp.concatenate((initial[None], prefixes[:-1]), axis=0)
    hand_key, deck_key = jax.random.split(key)
    draw_keys = jax.random.split(hand_key, deck_size)

    # Walk the prefix table backward. Each choice is weighted by the
    # number of compatible assignments to the remaining slots and cards.
    def select_copy(carry, row):
        missing, selected = carry
        k, card, allowed, previous = row
        filled_here = previous[missing ^ bits] * ((missing & bits) != 0) * allowed
        counts = jnp.concatenate((previous[missing, None], filled_here))
        upper = counts.cumsum()
        draw = jax.random.randint(k, (), 0, jnp.maximum(1, upper[-1]))
        choice = jnp.argmax(upper > draw)
        slot = jnp.maximum(choice - 1, 0)
        used = choice > 0
        selected = selected.at[slot].set(jnp.where(used, card, selected[slot]))
        remain = missing ^ jnp.where(used, bits[slot], 0)
        return (remain, selected), used

    (unfilled, own), used = jax.lax.scan(
        select_copy, (all_slots, jnp.zeros(hand, dtype=physical.dtype)),
        (draw_keys, physical, eligible, earlier_prefix), reverse=True,
    )

    in_deck = available & ~used
    deck_length = deck_size - state.num_cards_dealt
    valid = (
        (final[all_slots] > 0) & (unfilled == 0) & (unseen >= 0).all()
        & (in_deck.sum() == deck_length) & (state.remaining_deck_size.sum() == deck_length)
    )
    shuffled = jax.random.permutation(deck_key, deck_size)
    draw_order = shuffled[jnp.nonzero(in_deck[shuffled], size=deck_size, fill_value=0)[0]]
    position = jnp.arange(deck_size) - state.num_cards_dealt
    deck_cards = physical[draw_order[position.clip(min=0)]]
    deck = jax.nn.one_hot(deck_cards, identities, dtype=state.deck.dtype)
    deck = (deck * (valid & (position >= 0))[:, None]).reshape((deck_size, *card_shape))
    hand_cards = jax.nn.one_hot(own, identities, dtype=state.player_hands.dtype)
    hand_cards = (hand_cards * (valid & occupied)[:, None]).reshape((hand, *card_shape))
    hands = state.player_hands.at[acting_seat].set(hand_cards)
    return state.replace(deck=deck, player_hands=hands), valid
