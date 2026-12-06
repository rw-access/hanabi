"""Deterministic partner controls for multiplayer Hanabi.

These variants share public card deductions and differ in how they spend
tokens, signal plays, and protect critical cards. Use their homogeneous scores
to qualify their strength before interpreting mixed-table scores.
"""

import jax.numpy as jnp

from evaluate_multiplayer import heuristic_logits


TRAINING_STYLES = ("literal", "priority", "token_saver", "color_focus")
HELD_OUT_STYLES = ("rank_focus", "protection_first")
STYLE_NAMES = TRAINING_STYLES + HELD_OUT_STYLES


def held_out_lineups(players):
    """Specify teammates clockwise after the measured seat, before rotation.

    Evaluate both homogeneous controls. Substitute a candidate and literal
    into the same measured seat on the same decks and rotate the complete
    ordered lineup through every seat. The mixed groups vary the action order
    relative to the candidate for the two held-out styles.
    """
    if players not in (3, 4):
        raise ValueError("Partner controls support three or four players")
    groups = [(name,) * (players - 1) for name in HELD_OUT_STYLES]
    middle = ("priority",) if players == 4 else ()
    groups.extend((first, *middle, second)
                  for first, second in (HELD_OUT_STYLES, HELD_OUT_STYLES[::-1]))
    return tuple(groups)


def _style_features(obs, env):
    players, hand = env.num_agents, env.hand_size
    cards = obs[:(players - 1) * hand * 25].reshape(players - 1, hand, 5, 5)
    stacks = env.hands_n_feats + env.deck_size - players * hand
    deck = obs[env.hands_n_feats:stacks].sum()
    heights = (obs[stacks:stacks + 25].reshape(5, 5) * jnp.arange(1, 6)).sum(axis=1)
    playable = jnp.arange(5) == heights[:, None]
    built = jnp.arange(5) < heights[:, None]
    tokens = obs[stacks + 25:stacks + 33].sum()
    fuses = obs[stacks + 33:stacks + 36].sum()
    discard_start = env.hands_n_feats + env.board_n_feats
    pile = obs[discard_start:discard_start + env.discards_n_feats].reshape(5, 10)
    discarded = jnp.stack([pile[:, start:end].sum(axis=1)
                           for start, end in ((0, 3), (3, 5), (5, 7), (7, 9), (9, 10))], axis=-1)
    remaining = jnp.maximum(jnp.array([3, 2, 2, 2, 1]) - discarded - built, 0)
    dead = built | (jnp.cumsum((remaining == 0) & ~built, axis=-1) > 0)
    critical = (remaining == 1) & ~dead
    knowledge = obs[-env.v0_belief_n_feats:].reshape(players, hand, 35)
    own = (knowledge[0, :, :25].reshape(hand, 5, 5) > 0) * jnp.maximum(remaining - cards.sum((0, 1)), 0)
    total = jnp.maximum(1, own.sum((-2, -1)))
    play_odds = (own * playable).sum((-2, -1)) / total
    dead_odds = (own * dead).sum((-2, -1)) / total
    critical_odds = (own * critical).sum((-2, -1)) / total

    touched = jnp.concatenate([cards.sum(-1), cards.sum(-2)], axis=-1).transpose(0, 2, 1) > 0
    ready = (cards * playable).sum((-2, -1)).astype(bool)
    last_copy = (cards * critical).sum((-2, -1)).astype(bool)
    present = cards.any(axis=(-2, -1))
    marked = knowledge[:, :, 25:].any(axis=-1)
    # Save an unmarked oldest slot before the recipient discards again.
    unmarked = present & ~marked[1:]
    chop = jnp.argmax(unmarked, axis=-1)
    chop_save = jnp.take_along_axis(touched & last_copy[:, None, :], chop[:, None, None], axis=-1)[..., 0]
    chop_save &= unmarked.any(axis=-1)[:, None]

    last_start = discard_start + env.discards_n_feats
    last = obs[last_start:last_start + env.last_action_n_feats]
    received = last[players + 4] > 0
    received_type = last[players + 2:players + 4] > 0
    hits = last[2 * players + 14:2 * players + 14 + hand] > 0
    return (deck, tokens, fuses, play_odds, dead_odds, critical_odds, touched, ready,
            chop_save, received & received_type, hits)


def _focus_play(play, play_odds, fuses, hits, received, *, newest):
    focus = hits.size - 1 - hits[::-1].argmax() if newest else hits.argmax()
    threshold = jnp.where(fuses >= 3, .45, .72)
    act = received & hits.any() & (fuses > 1) & (jnp.arange(hits.size) == focus) & (play_odds >= threshold)
    return jnp.where(act & (play_odds < 1), 4.8 + play_odds, play)


def style_logits(obs, env, style_index):
    """Rank all actions from one acting seat's observation and a JAX style index.

    Indices zero and one preserve the old literal and priority players. Apply
    the environment's legal-action mask after scoring, including empty slots.
    """
    hand = env.hand_size
    others = env.num_agents - 1
    literal = heuristic_logits(obs, env, priority=False)
    priority = heuristic_logits(obs, env, priority=True)
    discard = literal[:hand]
    play = literal[hand:2 * hand]
    hint = literal[2 * hand:].reshape(2, others, 5).transpose(1, 0, 2).reshape(others, 10)
    (deck, tokens, fuses, play_odds, dead_odds, critical_odds, touched, ready,
     chop_save, received, hits) = _style_features(obs, env)

    def combine(discards, plays, clues):
        return jnp.concatenate((discards, plays, clues[:, :5].ravel(), clues[:, 5:].ravel()))

    slots = jnp.arange(hand)
    newest = hand - 1 - jnp.argmax(touched[..., ::-1], axis=-1)
    oldest = touched.argmax(axis=-1)
    newest_ready = (ready[:, None, :] & (slots == newest[..., None])).any(axis=-1)
    oldest_ready = (ready[:, None, :] & (slots == oldest[..., None])).any(axis=-1)
    # An ambiguous clue is a play signal only in the style's preferred suit or rank channel.
    color_hints = hint.at[:, :5].add(jnp.where(newest_ready[:, :5], 3.5, -2.0))
    rank_hints = hint.at[:, 5:].add(jnp.where(oldest_ready[:, 5:], 3.5, -2.0))
    color_play = _focus_play(play, play_odds, fuses, hits, received[0], newest=True)
    rank_play = _focus_play(play, play_odds, fuses, hits, received[1], newest=False)
    older = (hand - 1 - slots) / max(hand - 1, 1)
    token_saver = combine(discard + 1.25 * dead_odds, play, hint - .9 * ((tokens <= 2) & (deck > 1)))
    color_focus = combine(discard, color_play, color_hints)
    rank_focus = combine(discard + .25 * older, rank_play, rank_hints)
    protection_play = jnp.where((fuses > 2) & (play_odds >= .88) & (play_odds < 1), 4.3 + play_odds, play)
    protection = combine(discard - 1.4 * critical_odds + .6 * dead_odds,
                         protection_play, hint + 2.6 * chop_save)
    return jnp.stack((literal, priority, token_saver, color_focus, rank_focus, protection))[style_index]
