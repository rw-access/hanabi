"""A public-information teacher for three- and four-player strict Hanabi.

Tune its additive move weights on training decks. Zero weights reproduce the
priority-clue heuristic. Callers apply the environment's legal-action mask.
"""

import jax
import jax.numpy as jnp

from evaluate_multiplayer import heuristic_logits


WEIGHT_NAMES = (
    "deduced_play", "discard_dead", "discard_point_loss", "discard_for_token",
    "play_unlock", "final_round_play", "clue_delayed_play", "clue_save",
    "clue_known_play", "clue_repeat", "clue_final_round", "clue_past_final_turn",
)
DEFAULT_WEIGHTS = (1., .7, 2.5, 1.1, .7, 1., 4., 2.2, .8, 1., 1.4, 25.)


def _probability(mass, predicate):
    return (mass * predicate).sum(axis=(-2, -1)) / jnp.maximum(1, mass.sum(axis=(-2, -1)))


def _deduct_copies(support, counts):
    """Exclude copies already committed to identified slots of this hand."""
    mass = support * counts
    for _ in range(2):
        possible = mass > 0
        fixed = possible & (possible.sum(axis=(-2, -1), keepdims=True) == 1)
        free = jnp.maximum(counts - fixed.sum(axis=-3, keepdims=True) + fixed, 0)
        mass = possible * free
    return mass


def tempo_logits(obs, env, weights=None):
    """Rank one acting seat's moves using its canonical JaxMARL observation."""
    weights = jnp.asarray(DEFAULT_WEIGHTS if weights is None else weights, dtype=jnp.float32)
    (deduced, dead_bonus, loss_cost, token_bonus, unlock_bonus, late_risk, delayed_bonus,
     save_bonus, known_cost, repeat_cost, final_bonus, missed_cost) = weights

    players, hand = env.num_agents, env.hand_size
    visible = obs[:(players - 1) * hand * 25].reshape(players - 1, hand, 5, 5)
    ranks = jnp.arange(5)
    stacks = env.hands_n_feats + env.deck_size - players * hand
    deck = obs[env.hands_n_feats:stacks].sum()
    height = (obs[stacks:stacks + 25].reshape(5, 5) * (ranks + 1)).sum(axis=1)
    playable = ranks == height[:, None]
    built = ranks < height[:, None]
    clues = obs[stacks + 25:stacks + 33].sum()
    fuses = obs[stacks + 33:stacks + 36].sum()
    start = env.hands_n_feats + env.board_n_feats
    pile = obs[start:start + env.discards_n_feats].reshape(5, 10)
    discarded = jnp.stack([pile[:, lo:hi].sum(axis=1)
                           for lo, hi in ((0, 3), (3, 5), (5, 7), (7, 9), (9, 10))], axis=1)
    remaining = jnp.maximum(jnp.array([3, 2, 2, 2, 1]) - discarded - built, 0)
    unreachable = jnp.cumsum((remaining == 0) & ~built, axis=1) > 0
    dead = built | unreachable
    critical = (remaining == 1) & ~dead
    first_hole = jnp.where(unreachable, ranks, 5).min(axis=1)
    loss = (first_hole[:, None] - ranks).clip(min=0) * critical
    knowledge = obs[-env.v0_belief_n_feats:].reshape(players, hand, 35)
    support = knowledge[:, :, :25].reshape(players, hand, 5, 5) > 0
    marked = knowledge[:, :, 25:].any(axis=2)
    by_seat = visible.sum(axis=1)
    seen = by_seat.sum(axis=0)
    present = visible.any(axis=(-2, -1))

    own_counts = jnp.maximum(remaining - seen, 0)
    own = _deduct_copies(support[0], own_counts)
    own_odds = _probability(own, playable)
    base_discard, base_play, base_hints = jnp.split(
        heuristic_logits(obs, env, priority=True), (hand, 2 * hand),
    )

    # In the final round, a missing slot proves that seat has already acted.
    # A full hand alone cannot establish that the seat has another turn.
    can_act = (deck > 0) | (jnp.cumsum(~present.all(axis=1)) == 0)
    future_visible = (visible * can_act[:, None, None, None]).sum(axis=(0, 1))
    opens_next = jnp.concatenate([future_visible[:, 1:] > 0, jnp.zeros((5, 1), dtype=bool)], axis=1)
    newly_certain = (own_odds == 1) & (base_play < 20)
    deduction = jnp.where(newly_certain, 20 + _probability(own, ranks == 4) - base_play, 0.)
    late_gamble = (deck == 0) & (fuses > 1) & (own_odds >= .45) & (own_odds < 1)
    play = base_play + deduced * deduction + unlock_bonus * _probability(own, playable & opens_next)
    play += late_risk * late_gamble * (5 + 4 * own_odds)
    # At eight tokens we cannot discard, even when no teammate has a turn
    # left. An unproductive clue then costs less than an uncertain final fuse.
    play = jnp.where(weights.any() & (fuses == 1) & (own_odds < 1), -1e6, play)

    safe_discard = _probability(own, dead)
    discard = base_discard + dead_bonus * (safe_discard == 1) - loss_cost * _probability(own, loss / 5)
    discard += token_bonus * (clues < 3) * (deck > 0) * safe_discard

    target_counts = jnp.maximum(remaining - seen + by_seat, 0)[:, None, :, :]
    prior = _deduct_copies(support[1:], target_counts)
    color = jnp.broadcast_to(jnp.eye(5, dtype=bool)[:, :, None], (5, 5, 5))
    matches = jnp.concatenate((color, color.transpose(0, 2, 1)), axis=0)
    hits = jnp.einsum("shcr,kcr->skh", visible, matches) > 0
    allowed = matches[None, :, None] == hits[..., None, None]
    posterior = _deduct_copies(
        support[1:, None] & allowed, target_counts[:, None],
    )

    def project(board, row):
        cards, possibilities, turn_remains = row
        ready = ranks == board[:, None]
        certain = (_probability(possibilities, ready) == 1) & (cards * ready).any(axis=(-2, -1))
        # Only predict literal certainty. No intermediate seat is assumed
        # to know the shared clue convention or the acting seat's hand.
        slot = jnp.argmax(certain * (1 + (cards * (ranks == 4)).sum(axis=(-2, -1))))
        increase = cards[slot].sum(axis=-1) * (turn_remains & certain.any())
        return board + increase, board

    _, future = jax.lax.scan(project, height, (visible, prior, can_act))
    future_ready = ranks == future[:, :, None]
    known_future = _probability(prior, future_ready[:, None]) == 1
    new_future = _probability(posterior, future_ready[:, None, None]) == 1
    actual_future = (visible * future_ready[:, None]).any(axis=(-2, -1))
    actual_now = (visible * playable).any(axis=(-2, -1))
    helps_play = new_future & ~known_future[:, None] & actual_future[:, None]
    delayed = (helps_play & ~actual_now[:, None]).any(axis=-1)
    new_now = (_probability(posterior, playable) == 1) & (_probability(prior, playable)[:, None] < 1)
    expired = (new_now & actual_now[:, None] & ~actual_future[:, None]).any(axis=-1)

    could_discard = _probability(prior, dead) * 3 - _probability(prior, critical) * 2.7
    could_discard += .2 * ~marked[1:] - .1 * jnp.arange(hand)
    presumed_discard = jax.nn.one_hot(jnp.argmax(jnp.where(present, could_discard, -1e9), axis=1), hand)
    saved_value = (visible * loss).sum(axis=(-2, -1)) / 5
    gains_knowledge = ((posterior > 0).sum(axis=(-2, -1)) < (prior > 0).sum(axis=(-2, -1))[:, None])
    threatened = saved_value * presumed_discard * ~marked[1:]
    save = (hits * gains_knowledge * threatened[:, None]).sum(axis=-1) * ~known_future.any(axis=1)[:, None]

    hints = base_hints.reshape(2, players - 1, 5).transpose(1, 0, 2).reshape(players - 1, 10)
    hints += delayed_bonus * delayed + save_bonus * save * (deck > 0)
    hints -= known_cost * known_future.any(axis=1)[:, None] * ~helps_play.any(axis=-1)
    hints -= 3 * known_cost * expired * ~helps_play.any(axis=-1)
    hints -= repeat_cost * ~gains_knowledge.any(axis=-1)
    hints += final_bonus * (deck == 0) * jnp.where(helps_play.any(axis=-1), 1., -1.)
    hints -= missed_cost * ~can_act[:, None]
    return jnp.concatenate((discard, play, hints[:, :5].ravel(), hints[:, 5:].ravel()))
