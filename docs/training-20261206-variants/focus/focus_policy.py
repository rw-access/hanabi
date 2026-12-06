"""Two-player focus convention for the offline variant pilot."""

from dataclasses import dataclass

import numpy as np

from hanabi.arena import MAX_TURNS
from pilot import FIELD, action_features, best, counts_and_status
from variant_game import COLOR_CLUE, DISCARD, HAND_SIZE, RANK_CLUE, VariantGame, View


@dataclass(frozen=True, slots=True)
class Clue:
    action: int
    touches: tuple[int, ...]
    before: tuple[int, ...]
    painted: tuple[bool, ...]


@dataclass(frozen=True, slots=True)
class FocusView:
    table: View
    own_painted: tuple[bool, ...]
    partner_painted: tuple[bool, ...]
    incoming: Clue | None


def chop(painted):
    return next((i for i, value in enumerate(painted) if not value), None)


def classify(rules, clue, playable):
    """Read an immediate play, a save, or information from a public clue."""
    oldest = chop(clue.painted)
    if clue.action < COLOR_CLUE and oldest in clue.touches:
        return "save", oldest
    fresh = [i for i in clue.touches if not clue.painted[i]]
    if not fresh:
        return "information", None
    focus = max(fresh)
    mask = rules.clue_masks[clue.action - RANK_CLUE]
    if clue.before[focus] & mask & playable:
        return "play", focus
    return "information", focus


class FocusGame(VariantGame):
    """Carry the public touches and prior note masks needed by the decoder."""

    def __init__(self, rules, seed, *, draw_order=None):
        super().__init__(rules, seed, draw_order=draw_order)
        self.painted = [[False] * HAND_SIZE for _ in range(2)]
        self.last_clue = None

    def focus_view(self, seat):
        return FocusView(self.view(seat), tuple(self.painted[seat]), tuple(self.painted[1 - seat]),
                         self.last_clue if self.current == seat else None)

    def apply(self, action):
        seat = self.current
        legal = self.legal()
        # The base engine owns move validation. Capture the public clue inputs
        # before mutating its recipient's hand notes.
        if type(action) is not int or action not in legal:
            return super().apply(action)
        receiver = 1 - seat
        if action >= RANK_CLUE:
            target = self.hands[receiver]
            mask = self.rules.clue_masks[action - RANK_CLUE]
            touches = tuple(i for i, slot in enumerate(target) if mask & (1 << slot.card))
            clue = Clue(action, touches, tuple(slot.possible for slot in target), tuple(self.painted[receiver]))
        else:
            clue = None
        super().apply(action)
        self.last_clue = clue
        if clue is not None:
            for i in clue.touches:
                self.painted[receiver][i] = True
        else:
            painted = self.painted[seat]
            painted.pop(action % HAND_SIZE)
            if len(self.hands[seat]) > len(painted):
                painted.append(False)


def focus_features(view, *, inspect=False):
    """Reuse the original 28-wide action rows, with public focus context."""
    table = view.table
    rows, allowed = action_features(table)
    _, playable, _, critical = counts_and_status(table)
    announced = None
    if view.incoming is not None:
        meaning, slot = classify(table.rules, view.incoming, playable)
        if meaning == "play" and rows[slot, FIELD["playable"]] > 0:
            announced = slot
            allowed[:] = False
            allowed[slot] = True

    # All supported variants have rank clues. A rank clue touching the oldest
    # unpainted card is a save, and when every card is painted any retouch is
    # information. At the full clue cap, a truthful clue always remains.
    old = chop(view.own_painted)
    partner_before = tuple(slot.possible for slot in table.partner)
    unsafe = []
    for action in table.legal:
        row = rows[action]
        if DISCARD <= action < RANK_CLUE:
            slot = action - DISCARD
            row[FIELD["fresh"]] = not view.own_painted[slot]
            if old is not None and slot != old and row[FIELD["dead"]] < 1:
                allowed[action] = False
            continue
        if action < RANK_CLUE or (not allowed[action] and not inspect):
            continue
        mask = table.rules.clue_masks[action - RANK_CLUE]
        touches = tuple(i for i, slot in enumerate(table.partner) if mask & (1 << slot.card))
        clue = Clue(action, touches, partner_before, view.partner_painted)
        meaning, focus = classify(table.rules, clue, playable)
        actual = 0 if focus is None else 1 << table.partner[focus].card
        if meaning == "play" and not playable & actual:
            unsafe.append(action)
            allowed[action] = False
        row[FIELD["prepare_play"]] = meaning == "play"
        row[FIELD["touch_critical"]] = meaning == "save" and bool(critical & actual)
        row[FIELD["changed_known_play"]] = sum(not clue.painted[i] for i in touches if i != focus)
    if not allowed.any():
        raise RuntimeError("The public focus guard removed every legal move")
    return rows, allowed, announced, tuple(unsafe)


@dataclass(frozen=True, slots=True)
class FocusTeacher:
    save_weight: float

    def __call__(self, rows, legal):
        def field(name):
            return rows[:, FIELD[name]]

        play = 10 * field("playable") + .55 * field("five") - .08 * field("position")
        discard = (1.65 + .65 * field("low_clues") + 3.75 * field("dead")
                   + 1.20 * field("visible_spare") - 3.0 * field("critical")
                   - 1.65 * field("playable") + .09 * field("fresh") - .08 * field("position"))
        actionable = (6.65 * field("prepare_play") + 5.0 * field("new_safe_play")) * (
            1 - .7 * field("partner_has_play")
        )
        saves = self.save_weight * field("touch_critical") * (1 - field("starting_final_round"))
        clue = (actionable + saves + .30 * field("information")
                - .70 * field("changed_known_play") -.14 * field("touches_unplayable")
                + .06 * field("color_clue"))
        clue *= 1 - field("final_move")
        score = (field("play") * play + field("discard") * discard
                 + (field("rank_clue") + field("color_clue")) * clue)
        return best(score, legal)


def play_focus(rules, seed, policy, examples=None):
    game = FocusGame(rules, seed)
    signaled_plays = 0
    while game.end is None:
        rows, allowed, announced, _ = focus_features(game.focus_view(game.current))
        action = policy(rows, allowed)
        if examples is not None and np.count_nonzero(allowed) > 1:
            examples.append((rows, allowed, action))
        fuses = game.fuses
        game.apply(action)
        if announced is not None:
            signaled_plays += 1
            if action != announced or game.fuses != fuses:
                raise AssertionError("Two copies disagreed on a play-now clue")
        if game.turn >= MAX_TURNS:
            raise RuntimeError("Game exceeded arena turn limit")
    return game.score, game.end, signaled_plays
