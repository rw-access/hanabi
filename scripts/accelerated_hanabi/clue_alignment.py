"""Reduce ambiguous play signals for teammates who infer a clue focus."""

import jax.numpy as jnp


def clue_safety(obs, env):
    """Approximate recipient possibilities using only the clue giver's view.

    The giver and recipient share a view of the other hands. Unknown
    cards in the giver's hand remain possible instead of being read from
    simulator state. Clue masks identify risks under this approximation.
    """
    players, hand = env.num_agents, env.hand_size
    seen = obs[:(players - 1) * hand * 25].reshape(players - 1, hand, 5, 5)
    stacks = env.hands_n_feats + env.deck_size - players * hand
    ranks = jnp.arange(5)
    heights = (obs[stacks:stacks + 25].reshape(5, 5) * (ranks + 1)).sum(axis=1)
    playable = ranks == heights[:, None]
    built = ranks < heights[:, None]
    start = env.hands_n_feats + env.board_n_feats
    pile = obs[start:start + env.discards_n_feats].reshape(5, 10)
    discarded = jnp.stack([pile[:, a:b].sum(axis=1)
                           for a, b in ((0, 3), (3, 5), (5, 7), (7, 9), (9, 10))], axis=1)
    remaining = jnp.maximum(jnp.array([3, 2, 2, 2, 1]) - discarded - built, 0)
    dead = built | (jnp.cumsum((remaining == 0) & ~built, axis=1) > 0)
    critical = (remaining == 1) & ~dead

    support = obs[-env.v0_belief_n_feats:].reshape(players, hand, 35)[1:, :, :25]
    support = support.reshape(players - 1, hand, 5, 5) > 0
    visible_by_seat = seen.sum(axis=1)
    copies = jnp.maximum(remaining - visible_by_seat.sum(axis=0) + visible_by_seat, 0)
    prior = support * copies[:, None, :, :]
    color = jnp.broadcast_to(jnp.eye(5, dtype=bool)[:, :, None], (5, 5, 5))
    matches = jnp.concatenate([color, color.transpose(0, 2, 1)])
    touched = jnp.einsum("shcr,kcr->skh", seen, matches) > 0
    after = prior[:, None, :, :, :] * (matches[None, :, None] == touched[..., None, None])
    actual_plays = (seen * playable).any(axis=(-2, -1))
    plausibly_playable = (after * playable).any(axis=(-2, -1))
    # A positively touched nonplayable card can get interpreted as the play
    # focus. A card whose literal post-clue support already rules out a play
    # cannot become an ambiguous play under a consistent stricter support.
    false_signals = (touched & ~actual_plays[:, None, :] & plausibly_playable).sum(axis=-1)

    # SmartBot may read a rank clue to the next seat as a warning on its
    # expected discard. Estimate their discard from public card possibilities,
    # and penalize a warning when that card is visibly not critical.
    next_hand = prior[0]
    possible = next_hand > 0

    def certain(predicate):
        return possible.any(axis=(-2, -1)) & ~(possible & ~predicate).any(axis=(-2, -1))

    certain_play = certain(playable)
    certain_trash = certain(dead)
    certain_valuable = certain(critical)
    present = seen[0].any(axis=(-2, -1))
    available = present & ~certain_valuable
    expected_discard = available.any() & ~certain_play.any() & ~certain_trash.any()
    trash_odds = (next_hand * dead).sum(axis=(-2, -1)) / jnp.maximum(1, next_hand.sum(axis=(-2, -1)))
    chop = jnp.argmax(jnp.where(available, trash_odds - .001 * jnp.arange(hand), -1e9))
    warning = (
        expected_discard & touched[0, 5:, chop]
        & (after[0, 5:, chop] * critical).any(axis=(-2, -1))
        & ~(seen[0, chop] * critical).any()
    )
    warnings = jnp.zeros_like(false_signals, dtype=bool).at[0, 5:].set(warning)

    def flatten(values):
        return jnp.concatenate([values[:, :5].ravel(), values[:, 5:].ravel()])

    return flatten(false_signals), flatten(warnings)


def guard_clues(obs, env, scores):
    """Penalize misleading clues while retaining a legal fallback."""
    signals, warnings = clue_safety(obs, env)
    # Soft penalties keep a legal fallback available when clues are mandatory.
    clue_penalty = 10 * (signals > 0) + 2 * signals + 2.5 * warnings
    return scores.at[2 * env.hand_size:].add(-clue_penalty)
