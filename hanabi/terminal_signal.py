"""Coordinate the last two moves of strict two-seat self-play using public card counts.

At deck exhaustion each player sees the partner's hand and can deduce the multiset
in their own. Both players therefore know both multisets and all literal slot
constraints. A small cooperative signaling game chooses a penultimate action for
each possible receiver hand ordering and a final response to each observed signal.

The optional history filter replays earlier choices by the frozen recurrent actor.
At this point every earlier card is either publicly revealed or present in one of
the two hands. A hypothetical ordering and the public transcript suffice to replay
the actor's observation history. The actor never receives their own card faces.
"""

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np

from .accelerated import AcceleratedPolicy, COLORS, move_id
from .endgame import _world, possible_hands
from .game import Card, Game
from .terminal_dominance import final_move


FORMAT_KEY = "terminal_signal_format"
FORMAT = "hanabi-public-terminal-signal-v1"
HISTORY_KEY = "terminal_signal_history"
CARDS = tuple(Card(color, rank) for color in COLORS for rank in range(1, 6))


def _card_id(card):
    return 5 * COLORS.index(card["color"]) + card["rank"] - 1


def _wire(event):
    fields = ("type", "kind", "value") if event["type"] == "hint" else ("type", "index")
    return {field: event[field] for field in fields}


class _Transcript:
    def __init__(self, view):
        self.seat = view["seat"]
        self.empty_clues = view.get("empty_clues", False)
        tokens = [list(range(0, 10, 2)), list(range(1, 10, 2))]
        draw_order = [None] * 50
        next_token = 10
        exposed = []
        self.moves = []
        for event in view["history"]:
            exposed.append(tuple(tokens[self.seat]))
            self.moves.append(_wire(event))
            if event["type"] != "hint":
                hand = tokens[event["player"]]
                removed = hand.pop(event["index"])
                draw_order[removed] = Card(**event["card"])
                if next_token < 50:
                    hand.append(next_token)
                    next_token += 1
        self.own_tokens = tokens[self.seat]
        for i, card in zip(tokens[1 - self.seat], view["partner"]):
            draw_order[i] = Card(card["color"], card["rank"])
        self.order = draw_order
        # Current slots appear in original draw order. All earlier observations
        # depend on at most this prefix of a proposed present-day hand.
        self.prefix = [sum(i in self.own_tokens for i in row) for row in exposed]
        self.carries = {}

    def game(self, hand):
        order = self.order.copy()
        for i, card in zip(self.own_tokens, hand):
            order[i] = card
        return Game.from_draw_order([card.visible() for card in order], empty_clues=self.empty_clues)

    def consistent(self, hand, actor):
        game = self.game(hand)
        hidden = actor.initial_state()
        for t, recorded in enumerate(self.moves):
            if game.current != self.seat:
                key = t, hand[: self.prefix[t]]
                if key not in self.carries:
                    move, carry = actor.step(game.view(game.current), hidden)
                    self.carries[key] = carry if move == recorded else None
                hidden = self.carries[key]
                if hidden is None:
                    return False
            game.apply(recorded)
        return True


def _hand_support(cards, slots):
    allowed = [
        {i for i, card in enumerate(CARDS) if card.color in slot["colors"] and card.rank in slot["ranks"]}
        for slot in slots
    ]
    return tuple(
        hand
        for hand in sorted(set(permutations(cards)))
        if all(card in possible for card, possible in zip(hand, allowed))
    )


def _common_state(view, actor):
    hypothetical = possible_hands(view)[0]
    own = [CARDS.index(card) for card in hypothetical]
    partner = [_card_id(card) for card in view["partner"]]
    xs = _hand_support(own, view["hand"])
    ys = _hand_support(partner, [card["knowledge"] for card in view["partner"]])
    if actor is not None:
        # Observed actions of one seat depend on the other seat's current
        # ordering, removed public cards, and public history. The two history
        # filters consequently factor even though neither player sees both hands.
        def consistent(viewpoint, orderings):
            history = _Transcript(viewpoint)
            return tuple(row for row in orderings if history.consistent(tuple(CARDS[i] for i in row), actor))

        xs = consistent(view, xs)
        other = _world(view, hypothetical).view(1 - view["seat"])
        ys = consistent(other, ys)
    board = tuple(view["fireworks"][color] for color in COLORS)
    legal = tuple(sorted(move_id(move) for move in view["legal"]))
    return xs, ys, board, view["lives"], legal


def _rewards(action, xs, ys, board, lives):
    """Group roots by revealed card and receiver orderings by observed clue touches."""
    if action < 10:
        reveals, counts = np.unique(xs[:, action % 5], return_counts=True)
        probability = counts / len(xs)
    else:
        reveals, probability = [-1], np.ones(1)

    signatures = np.zeros(len(ys), dtype=int)
    if action >= 10:
        matched = ys // 5 == action - 10 if action < 15 else ys % 5 == action - 15
        signatures = (matched * (1 << np.arange(ys.shape[1]))).sum(1)
    groups = {int(value): np.flatnonzero(signatures == value) for value in np.unique(signatures)}

    matrices = []
    for card in reveals:
        height = np.array(board)
        left = lives
        if 5 <= action < 10:
            if height[card // 5] == card % 5:
                height[card // 5] += 1
            else:
                left -= 1
        score = int(height.sum())
        if left == 0 or score == 25:
            terminal = 0 if left == 0 else score
            payoff = np.full((len(ys), ys.shape[1] + 1), terminal, dtype=np.int8)
        else:
            playable = height[ys // 5] == ys % 5
            plays = np.where(playable, score + 1, score if left > 1 else 0)
            payoff = np.column_stack((plays, np.full(len(ys), score))).astype(np.int8)
        matrices.append(payoff)
    return probability, list(reveals), groups, np.array(matrices)


def _solve(state):
    """Alternate exact best responses for two fixed initial codes, with eight iterations each."""
    xs, ys, board, lives, actions = state
    xs = np.asarray(xs, dtype=np.int8)
    ys = np.asarray(ys, dtype=np.int8)
    slots = ys.shape[1]
    idx = np.arange(len(ys))
    rows = [_rewards(a, xs, ys, board, lives) for a in actions]

    def respond(mapping, shift):
        values = np.zeros((len(actions), len(ys)))
        decisions = []
        for i, (action, (probability, reveals, groups, payoff)) in enumerate(zip(actions, rows)):
            plan = np.empty((len(reveals), len(ys)), dtype=int)
            branch = np.arange(len(reveals))
            target = (action + shift) % slots
            for group in groups.values():
                active = group[mapping[group] == i] if mapping is not None else []
                if len(active):
                    totals = payoff[:, active].sum(axis=1)
                    choice = totals.argmax(axis=1)
                    choice = np.where(totals[:, -1] == totals[branch, choice], slots, choice)
                else:
                    totals = payoff[:, group].mean(axis=1)
                    useful = payoff[:, group, target].max(axis=1) > payoff[:, group, -1].max(axis=1)
                    choice = np.where(useful, target, totals.argmax(axis=1))
                plan[:, group] = choice[:, None]
            values[i] = probability @ payoff[branch[:, None], idx, plan]
            decisions.append(plan)
        return values, decisions

    best = -np.inf
    selected = None
    for shift in (0, 2):
        values, _ = respond(None, shift)
        mapping = values.argmax(axis=0)
        for _ in range(8):
            values, _ = respond(mapping, shift)
            new = values.argmax(axis=0)
            new = np.where(values[mapping, idx] >= values[new, idx] - 1e-8, mapping, new)
            if np.array_equal(mapping, new):
                break
            mapping = new
        values, decisions = respond(mapping, shift)
        score = float(values[mapping, idx].mean())
        if score > best + 1e-8:
            best = score
            selected = ys, mapping, decisions, rows, actions
    return selected


def penultimate(view, natural, actor):
    state = _common_state(view, actor)
    actual = tuple(_card_id(card) for card in view["partner"])
    if not state[0] or actual not in state[1]:
        return natural
    _, mapping, _, _, actions = _solve(state)
    selected = actions[mapping[state[1].index(actual)]]
    return next(move for move in view["legal"] if move_id(move) == selected)


def _previous_view(view):
    history = _Transcript(view)
    game = history.game(possible_hands(view)[0])
    for recorded in history.moves[:-1]:
        game.apply(recorded)
    return game.view(game.current)


def final(view, natural, actor):
    state = _common_state(_previous_view(view), actor)
    if not state[0] or not state[1]:
        return final_move(view, natural)
    ys, mapping, decisions, rows, actions = _solve(state)
    event = view["history"][-1]
    i = actions.index(move_id(event))
    signature = sum(1 << j for j in event.get("matched", ()))
    _, reveals, groups, _ = rows[i]
    cluster = groups.get(signature, ())
    active = [k for k in cluster if mapping[k] == i]
    if not active:
        return final_move(view, natural)
    reveal = _card_id(event["card"]) if "card" in event else -1
    if reveal not in reveals:
        return final_move(view, natural)
    slot = int(decisions[i][reveals.index(reveal), active[0]])
    if slot == ys.shape[1]:
        return next(move for move in view["legal"] if move["type"] != "play")
    return {"type": "play", "index": slot}


class SignalPolicy:
    def __init__(self, actor, history):
        self.actor = actor
        self.history = history

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as archive:
            if FORMAT_KEY not in archive or archive[FORMAT_KEY].item() != FORMAT:
                raise ValueError("Unknown terminal signaling checkpoint")
            history = archive[HISTORY_KEY].item()
            if type(history) is not bool:
                raise ValueError("Invalid terminal signaling history mode")
            weights = {k: archive[k] for k in archive.files if k not in (FORMAT_KEY, HISTORY_KEY)}
        return cls(AcceleratedPolicy(weights), history)

    def initial_state(self):
        return self.actor.initial_state()

    def step(self, view, previous):
        natural, hidden = self.actor.step(view, previous)
        actor = self.actor if self.history else None
        if not view["remaining"] and view["final_turns"] == 2:
            return penultimate(view, natural, actor), hidden
        if not view["remaining"] and view["final_turns"] == 1:
            return final(view, natural, actor), hidden
        return natural, hidden


def build(source, output, history):
    with np.load(Path(source), allow_pickle=False) as archive:
        if FORMAT_KEY in archive:
            raise ValueError("Expected a plain recurrent actor")
        weights = dict(archive)
    AcceleratedPolicy(weights)
    weights[FORMAT_KEY] = np.array(FORMAT)
    weights[HISTORY_KEY] = np.array(history)
    with Path(output).open("xb") as handle:
        np.savez_compressed(handle, **weights)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--history", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()
    build(args.initial, args.output, args.history)


if __name__ == "__main__":
    main()
