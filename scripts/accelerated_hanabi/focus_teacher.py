"""An experimental, explicit clue convention for strict multiplayer Hanabi.

A color clue asks the receiver to play the newest card it touches, using
the stack at clue time. A later successful play of that color cancels the
signal. Rank clues ordinarily save cards or convey literal knowledge. An
agreed variant reserves the lowest ranks for play clues as well. The oldest
unmarked card is the usual discard.

An unfamiliar teammate can give a color clue for a different reason. The
receiver follows an uncertain signal only with spare fuses and some literal
support. When another visible hand exposes an incompatible clue, the teacher
uses literal play information for the current turn. This avoids a third
strike by the receiver without making other players' interpretations
predictable. Callers still apply the legal mask.
"""

import jax
import jax.numpy as jnp

from evaluate_multiplayer import heuristic_logits
from tempo_teacher import _deduct_copies, _probability


FOCUS_WEIGHT_NAMES = (
    "signaled_play", "direct_color", "rank_save", "pending_cost",
    "repeat_cost", "discard_point_loss", "discard_dead", "discard_oldest",
    "distance_cost", "three_fuse_min_odds", "two_fuse_min_odds", "past_final_turn_cost",
)
DEFAULT_FOCUS_WEIGHTS = (14., 8., 9., 8.5, 1.5, 3., 1.5, .8, .28, .10, .40, 25.)
FOCUS_FIVE_WEIGHT_NAMES = (*FOCUS_WEIGHT_NAMES, "late_five_protection")
DEFAULT_FOCUS_FIVE_WEIGHTS = (*DEFAULT_FOCUS_WEIGHTS, 2.5)


def _pending_play_clues(view, env, *, next_turn=False, rank_plays=0):
    """Return a signal and newest touched slot by recipient-relative seat."""
    players, hand = env.num_agents, env.hand_size
    start = env.hands_n_feats + env.board_n_feats + env.discards_n_feats
    size = env.last_action_n_feats
    trailing = view[env.obs_size:]
    stride = size
    snapshot_stride = size + env.hands_n_feats + env.board_n_feats
    if trailing.size and trailing.size % snapshot_stride == 0:
        stride = snapshot_stride
    older = trailing.reshape(-1, stride)[:, :size]
    events = jnp.concatenate((older, view[None, start:start + size]), axis=0)
    actor = events[:, :players] > 0
    color_clue = events[:, players + 2] > 0
    recipient = events[:, players + 4:2 * players + 4] > 0
    color = events[:, 2 * players + 4:2 * players + 9] > 0
    play_clue = color_clue
    if rank_plays:
        rank_clue = events[:, players + 3] > 0
        play_clue |= rank_clue & events[:, 2 * players + 9:2 * players + 9 + rank_plays].any(axis=-1)
    touch_start = 2 * players + 14
    touched = events[:, touch_start:touch_start + hand] > 0
    card_start = touch_start + 2 * hand
    scored_color = events[:, card_start:card_start + 25].reshape(-1, 5, 5).any(axis=-1)
    scored_color &= events[:, -2:-1] > 0
    index = jnp.arange(len(events))
    later = index[:, None] < index[None, :]
    turned = (later.astype(jnp.int32) @ actor.astype(jnp.int32)) > 0
    expired_color = (color.astype(jnp.int32) @ scored_color.T.astype(jnp.int32)) > 0
    expired = (later & expired_color).any(axis=1)
    eligible = play_clue[:, None] & touched.any(axis=-1, keepdims=True) & recipient & ~turned
    latest = jnp.where(eligible, index[:, None], -1).max(axis=0)
    chosen = latest.clip(min=0)
    slots = jnp.where(touched[chosen], jnp.arange(hand), -1).max(axis=-1).clip(min=0)
    return (latest >= 0) & (next_turn | ~expired[chosen]), slots


def focus_logits(view, env, weights=None, *, next_turn=False, rank_plays=0):
    """Score one actor's view, optionally with its intervening action history."""
    values = jnp.asarray(DEFAULT_FOCUS_WEIGHTS if weights is None else weights, dtype=jnp.float32)
    five_protection = values[-1] if len(values) == len(FOCUS_FIVE_WEIGHT_NAMES) else 0.
    (signal_bonus, clue_bonus, save_bonus, pending_cost, repeat_cost, loss_cost, dead_bonus, chop_bonus,
     distance_cost, early_trust, late_trust, past_end_cost) = values[:len(FOCUS_WEIGHT_NAMES)]
    obs = view[:env.obs_size]
    players, hand = env.num_agents, env.hand_size
    visible = obs[:(players - 1) * hand * 25].reshape(players - 1, hand, 5, 5)
    ranks = jnp.arange(5)
    stacks = env.hands_n_feats + env.deck_size - players * hand
    deck = obs[env.hands_n_feats:stacks].sum()
    height = (obs[stacks:stacks + 25].reshape(5, 5) * (ranks + 1)).sum(axis=1)
    playable = ranks == height[:, None]
    built = ranks < height[:, None]
    fuses = obs[stacks + 33:stacks + 36].sum()
    start = env.hands_n_feats + env.board_n_feats
    pile = obs[start:start + env.discards_n_feats].reshape(5, 10)
    discarded = jnp.stack([pile[:, lo:hi].sum(axis=1)
                           for lo, hi in ((0, 3), (3, 5), (5, 7), (7, 9), (9, 10))], axis=1)
    remaining = jnp.maximum(jnp.array([3, 2, 2, 2, 1]) - discarded - built, 0)
    blocked = jnp.cumsum((remaining == 0) & ~built, axis=1) > 0
    dead = built | blocked
    critical = (remaining == 1) & ~dead
    late_five = critical & (ranks == 4) & (height[:, None] >= 3)
    ceiling = jnp.where(blocked, ranks, 5).min(axis=1)
    loss = (ceiling[:, None] - ranks).clip(min=0) * critical
    knowledge = obs[-env.v0_belief_n_feats:].reshape(players, hand, 35)
    support = knowledge[:, :, :25].reshape(players, hand, 5, 5) > 0
    marked = knowledge[:, :, 25:].any(axis=2)
    by_seat = visible.sum(axis=1)
    seen = by_seat.sum(axis=0)
    present = visible.any(axis=(-2, -1))
    reachable = (deck > 0) | (jnp.cumsum(~present.all(axis=1)) == 0)

    pending, slot = _pending_play_clues(view, env, next_turn=next_turn, rank_plays=rank_plays)
    own = _deduct_copies(support[0], jnp.maximum(remaining - seen, 0))
    odds = _probability(own, playable)
    trust = jnp.where(fuses > 2, early_trust, jnp.where(fuses > 1, late_trust, 1.))

    safe_discard = _probability(own, dead)
    own_chop = ~marked[0] & support[0].any(axis=(-2, -1))
    oldest = jnp.argmax(own_chop)
    discard = 1.2 + 3 * safe_discard - loss_cost * _probability(own, loss / 5) - odds
    discard += dead_bonus * (safe_discard == 1)
    discard += chop_bonus * own_chop.any() * (jnp.arange(hand) == oldest)
    discard -= .45 * five_protection * _probability(own, late_five)

    copies = jnp.maximum(remaining - seen + by_seat, 0)[:, None, :, :]
    prior = _deduct_copies(support[1:], copies)
    color = jnp.broadcast_to(jnp.eye(5, dtype=bool)[:, :, None], (5, 5, 5))
    matches = jnp.concatenate((color, color.transpose(0, 2, 1)), axis=0)
    hit = jnp.einsum("shcr,kcr->skh", visible, matches) > 0
    permits = matches[None, :, None] == hit[..., None, None]
    posterior = _deduct_copies(support[1:, None] & permits, copies[:, None])
    target_ready = jnp.broadcast_to(playable, (players - 1, 5, 5))
    if next_turn:
        def project(board, row):
            cards, possibilities, signaled, position, acts = row
            ready = ranks == board[:, None]
            supported = _probability(possibilities, ready)
            real = (cards * ready).any(axis=(-2, -1))
            certain = (supported == 1) & real
            fifth = (cards * (ranks == 4)).any(axis=(-2, -1))
            known = jnp.argmax(certain * (1 + fifth))
            chosen = jnp.where(certain.any(), known, position)
            expected = certain.any() | (signaled & real[position] & (supported[position] >= trust))
            advance = cards[chosen].sum(axis=-1) * (expected & acts)
            return board + advance, ready

        _, target_ready = jax.lax.scan(project, height, (visible, prior, pending[1:], slot[1:], reachable))
    before = _probability(prior, target_ready[:, None])
    after = _probability(posterior, target_ready[:, None, None])
    actual_ready = (visible * target_ready[:, None]).any(axis=(-2, -1))
    addressed = actual_ready[jnp.arange(players - 1), slot[1:]]
    incompatible = (pending[1:] & ~addressed).any()
    trust = jnp.where(incompatible, 1., trust)
    will_follow = pending[0] & (jnp.arange(hand) == slot[0]) & (odds >= trust)
    play = jnp.where(odds == 1, 20 + _probability(own, ranks == 4), -7 + odds)
    play += signal_bonus * will_follow * (odds < 1)
    play = jnp.where((fuses == 1) & (odds < 1), -1e6, play)
    known = (before == 1) & actual_ready
    announced = addressed & pending[1:] & ~incompatible
    expected = (known.any(axis=-1) | announced) & reachable

    # A target with a pending play needs no second prompt. Do not direct a
    # color at a farther target if a seat in between will play that rank.
    five = (visible * (ranks == 4)).any(axis=(-2, -1))
    planned_slot = jnp.where(known.any(axis=-1), jnp.argmax(known * (1 + five), axis=-1), slot[1:])
    planned = visible[jnp.arange(players - 1), planned_slot].sum(axis=-1) > 0
    claimed = jnp.cumsum(planned & expected[:, None], axis=0) - (planned & expected[:, None])
    newest = jnp.where(hit, jnp.arange(hand), -1).max(axis=-1)
    focus = newest.clip(min=0)[..., None]
    focus_ready = jnp.take_along_axis(actual_ready[:, None, :], focus, axis=-1)[..., 0]
    focus_odds = jnp.take_along_axis(after, focus, axis=-1)[..., 0]
    playable_color = (newest[:, :5] >= 0) & focus_ready[:, :5] & (focus_odds[:, :5] >= trust)
    if not next_turn:
        playable_color &= claimed == 0

    base = heuristic_logits(obs, env, priority=False)[2 * hand:]
    literal = base.reshape(2, players - 1, 5).transpose(1, 0, 2).reshape(players - 1, 10)
    known_gain = (after == 1) & (before[:, None] < 1) & actual_ready[:, None]
    more_specific = (posterior > 0).sum(axis=(-2, -1)) < (prior > 0).sum(axis=(-2, -1))[:, None]
    color_hints = literal[:, :5] + clue_bonus + focus_odds[:, :5]
    color_hints = jnp.where(playable_color, color_hints - pending_cost * expected[:, None], -1e5)

    chop = present & ~marked[1:]
    protected = (visible * (loss / 5 + .5 * critical)).sum(axis=(-2, -1))
    target_chop = jax.nn.one_hot(jnp.argmax(chop, axis=-1), hand) * chop
    prevents_loss = (hit[:, 5:] * target_chop[:, None] * protected[:, None]).sum(axis=-1)
    prevents_loss *= (~expected & (deck > 0))[:, None]
    rank_hints = literal[:, 5:] + save_bonus * prevents_loss
    five_at_risk = (visible * late_five).any(axis=(-2, -1))
    protects_five = (hit[:, 5:] * target_chop[:, None] * five_at_risk[:, None]).any(axis=-1)
    rank_hints += five_protection * protects_five * (~expected & (deck > 0))[:, None]
    rank_hints -= .5 * pending_cost * expected[:, None] * ~known_gain[:, 5:].any(axis=-1)
    rank_hints -= repeat_cost * ~more_specific[:, 5:].any(axis=-1) * (prevents_loss == 0)
    if rank_plays:
        channel = slice(5, 5 + rank_plays)
        rank_focus = jax.nn.one_hot(newest[:, channel], hand, dtype=visible.dtype)
        focus_suit = jnp.einsum("srh,shc->src", rank_focus, visible.sum(axis=-1)) > 0
        conflict = (focus_suit & (claimed > 0)[:, None, :]).any(axis=-1)
        playable_rank = focus_ready[:, channel] & (focus_odds[:, channel] >= trust) & ~conflict
        play_hints = literal[:, channel] + clue_bonus + focus_odds[:, channel] - pending_cost * expected[:, None]
        rank_hints = rank_hints.at[:, :rank_plays].set(jnp.where(playable_rank, play_hints, -1e5))
    hint_cost = past_end_cost * ~reachable + distance_cost * jnp.arange(players - 1)
    return jnp.concatenate((discard, play, (color_hints - hint_cost[:, None]).ravel(),
                            (rank_hints - hint_cost[:, None]).ravel()))
