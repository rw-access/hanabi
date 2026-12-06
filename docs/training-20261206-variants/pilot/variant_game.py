"""A two-player offline variant simulator with an observation-only policy API."""

from dataclasses import dataclass
from random import Random

from hanabi.game import COLORS, COPIES, MAX_CLUES, RANKS, IllegalMove


HAND_SIZE = 5
PLAY = 0
DISCARD = HAND_SIZE
RANK_CLUE = 2 * HAND_SIZE
COLOR_CLUE = RANK_CLUE + len(RANKS)
ACTIONS = COLOR_CLUE + 6


def identities(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


@dataclass(frozen=True, slots=True)
class Rules:
    name: str
    suits: tuple[str, ...]
    copies: tuple[int, ...]
    clue_colors: tuple[str, ...]
    clue_masks: tuple[int, ...]

    @property
    def all_cards(self):
        return (1 << len(self.copies)) - 1

    @property
    def max_score(self):
        return len(self.copies)


def make_rules(name, sixth=None, *, wild=False, short=False):
    suits = (*COLORS, sixth) if sixth is not None else COLORS
    clue_colors = COLORS if wild else suits
    copies = tuple(1 if short and suit == sixth else COPIES[rank] for suit in suits for rank in RANKS)
    rank_masks = tuple(sum(1 << (s * len(RANKS) + r) for s in range(len(suits)))
                       for r in range(len(RANKS)))
    color_masks = tuple(sum(1 << (s * len(RANKS) + r) for s, suit in enumerate(suits)
                            if suit == color or (wild and suit == sixth) for r in range(len(RANKS)))
                        for color in clue_colors)
    return Rules(name, suits, copies, clue_colors, (*rank_masks, *color_masks))


CLASSIC = make_rules("classic")
SIX_SUITS = make_rules("six-suit", "teal")
RAINBOW = make_rules("rainbow", "rainbow", wild=True)
SHORT_SIXTH = make_rules("short-sixth", "black", short=True)
RULES = {rule.name: rule for rule in (CLASSIC, SIX_SUITS, RAINBOW, SHORT_SIXTH)}


def as_wire_move(rules, action):
    if action < DISCARD:
        return {"type": "play", "index": action}
    if action < RANK_CLUE:
        return {"type": "discard", "index": action - DISCARD}
    if action < COLOR_CLUE:
        return {"type": "hint", "kind": "rank", "value": RANKS[action - RANK_CLUE]}
    return {"type": "hint", "kind": "color", "value": rules.clue_colors[action - COLOR_CLUE]}


@dataclass(frozen=True, slots=True)
class Slot:
    card: int
    possible: int


@dataclass(frozen=True, slots=True)
class View:
    rules: Rules
    heights: tuple[int, ...]
    discard: tuple[int, ...]
    hand: tuple[int, ...]
    partner: tuple[Slot, ...]
    clues: int
    fuses: int
    remaining: int
    final_turns: int | None
    legal: tuple[int, ...]


class VariantGame:
    def __init__(self, rules, seed, *, draw_order=None):
        self.rules = rules
        cards = [card for card, copies in enumerate(rules.copies) for _ in range(copies)]
        if draw_order is None:
            Random(seed).shuffle(cards)
        else:
            order = list(draw_order)
            if sorted(order) != cards:
                raise ValueError("Draw order does not match the rules' cards")
            cards = order[::-1]
        self.deck = cards
        self.hands = [[], []]
        for _ in range(HAND_SIZE):
            for hand in self.hands:
                hand.append(self._draw())
        self.heights = [0] * len(rules.suits)
        self.discard = [0] * len(rules.copies)
        self.clues = MAX_CLUES
        self.fuses = 3
        self.current = 0
        self.turn = 0
        self.final_turns = None
        self.end = None

    def _draw(self):
        return Slot(self.deck.pop(), self.rules.all_cards)

    @property
    def score(self):
        return 0 if self.end == "fuse" else sum(self.heights)

    def legal(self):
        if self.end is not None:
            return ()
        hand_size = len(self.hands[self.current])
        plays = tuple(range(PLAY, PLAY + hand_size))
        discards = tuple(range(DISCARD, DISCARD + hand_size)) if self.clues < MAX_CLUES else ()
        if self.clues == 0:
            return (*plays, *discards)
        partner = self.hands[1 - self.current]
        clues = tuple(RANK_CLUE + i for i, mask in enumerate(self.rules.clue_masks)
                      if any(mask & (1 << slot.card) for slot in partner))
        return (*plays, *discards, *clues)

    def view(self, seat):
        if type(seat) is not int or seat not in (0, 1):
            raise ValueError("Seat must be 0 or 1")
        return View(self.rules, tuple(self.heights), tuple(self.discard),
                    tuple(slot.possible for slot in self.hands[seat]), tuple(self.hands[1 - seat]),
                    self.clues, self.fuses, len(self.deck), self.final_turns,
                    self.legal() if seat == self.current else ())

    def apply(self, action):
        if type(action) is not int or action not in self.legal():
            raise IllegalMove("That action is not legal now.")
        was_final = self.final_turns is not None
        if action >= RANK_CLUE:
            self.clues -= 1
            mask = self.rules.clue_masks[action - RANK_CLUE]
            partner = self.hands[1 - self.current]
            for i, slot in enumerate(partner):
                match = mask & (1 << slot.card)
                partner[i] = Slot(slot.card, slot.possible & (mask if match else ~mask))
        else:
            hand = self.hands[self.current]
            card = hand.pop(action % HAND_SIZE).card
            suit, rank_index = divmod(card, len(RANKS))
            if action >= DISCARD:
                self.clues += 1
                self.discard[card] += 1
            elif self.heights[suit] == rank_index:
                self.heights[suit] += 1
                if rank_index == len(RANKS) - 1:
                    self.clues = min(MAX_CLUES, self.clues + 1)
            else:
                self.fuses -= 1
                self.discard[card] += 1
            if self.fuses == 0:
                self.end = "fuse"
            elif self.score == self.rules.max_score:
                self.end = "perfect"
            elif self.deck:
                hand.append(self._draw())
                if not self.deck:
                    self.final_turns = 2
        if was_final:
            self.final_turns -= 1
            if self.final_turns == 0 and self.end is None:
                self.end = "deck"
        self.current = 1 - self.current
        self.turn += 1
