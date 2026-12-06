"""Infer clue convention from visible moves and possible own hands."""

from dataclasses import replace
from math import log
from random import Random

from focus_policy import FocusView, classify, focus_features
from hanabi.beliefs import _marginal_weights
from hanabi.game import MAX_CLUES
from pilot import action_features, counts_and_status, own_weights, teacher, weighted
from variant_game import DISCARD, RANK_CLUE, Slot, identities


def sampler_inputs(table, counts):
    unseen = counts.copy()
    for slot in table.partner:
        unseen[slot.card] -= 1
    allowed = [0] * len(unseen)
    for slot, possible in enumerate(table.hand):
        for card in identities(possible):
            allowed[card] |= 1 << slot
    return unseen, allowed


def sample_hand(unknown, allowed_slots, size, rng):
    """Draw exact conditional samples without looking at any actual own card."""
    counts = unknown.copy()
    remaining = allowed_slots
    cards = []
    for slots in range(size, 0, -1):
        weights = _marginal_weights(tuple(counts), tuple(remaining), slots)[0]
        card = rng.choices(range(len(weights)), weights=weights, k=1)[0]
        cards.append(card)
        counts[card] -= 1
        remaining = [mask >> 1 for mask in remaining]
    return cards


def before_clue(view, hypothetical):
    """Reconstruct the clue giver's view for one hypothetical receiving hand."""
    table = view.table
    clue = view.incoming
    peer_size = len(table.partner)
    clues = table.clues + 1
    visible = tuple(Slot(card, prior) for card, prior in zip(hypothetical, clue.before, strict=True))
    actions = list(range(peer_size))
    if clues < MAX_CLUES:
        actions.extend(range(DISCARD, DISCARD + peer_size))
    actions.extend(RANK_CLUE + i for i, mask in enumerate(table.rules.clue_masks)
                   if any(mask & (1 << card) for card in hypothetical))
    previous = replace(
        table, hand=tuple(slot.possible for slot in table.partner), partner=visible, clues=clues,
        final_turns=table.final_turns + 1 if table.final_turns is not None else None,
        legal=tuple(actions),
    )
    return FocusView(previous, view.partner_painted, clue.painted, None)


def sure(view, slot, counts, playable):
    weights = own_weights(view.table, counts)[slot]
    return weighted(playable, weights) == sum(weights)


def strict_decoder(view):
    decoded = focus_features(view)
    slot = decoded[2]
    if slot is None:
        return decoded
    counts, playable, _, _ = counts_and_status(view.table)
    if sure(view, slot, counts, playable):
        return decoded
    return focus_features(replace(view, incoming=None))


class AdaptiveDecoder:
    """Compare two sender hypotheses using only a receiving seat's view."""

    def __init__(self, model, random_seed, trust_threshold, *, samples=4, max_clues=8):
        self.model = model
        self.rng = Random(random_seed)
        self.threshold = trust_threshold
        self.samples = samples
        self.max_clues = max_clues
        self.log_odds = -log(3)
        self.probes = 0
        self.trusted = 0
        self.vetoed = 0

    def observe(self, view, counts, playable, decoded_slot):
        clue = view.incoming
        if clue is None:
            return
        meaning, _ = classify(view.table.rules, clue, playable)
        if meaning == "play" and decoded_slot is None:
            # The post-clue literal hand rules out the supposed play entirely.
            self.log_odds = max(-8., self.log_odds - log(9))
            return
        if self.probes >= self.max_clues:
            return
        unknown, allowed = sampler_inputs(view.table, counts)
        consistent = literal = 0
        for _ in range(self.samples):
            hypothetical = sample_hand(unknown, allowed, len(view.table.hand), self.rng)
            sender = before_clue(view, hypothetical)
            rows, mask, _, _ = focus_features(sender)
            consistent += self.model(rows, mask) == clue.action
            literal += teacher(*action_features(sender.table)) == clue.action
        self.log_odds += log((consistent + .5) / (literal + .5))
        self.log_odds = min(8., max(-8., self.log_odds))
        self.probes += 1

    def __call__(self, view):
        decoded = focus_features(view)
        if view.incoming is None:
            return decoded
        slot = decoded[2]
        counts, playable, _, _ = counts_and_status(view.table)
        self.observe(view, counts, playable, slot)
        if slot is None or sure(view, slot, counts, playable):
            return decoded
        if view.table.fuses > 1 and self.log_odds >= self.threshold:
            self.trusted += 1
            return decoded
        self.vetoed += 1
        return focus_features(replace(view, incoming=None))
