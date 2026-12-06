"""Train a compact, explicitly shared two-seat clue convention by official self-play score.

The interpreter, move types and features are designed rules. Matched deal scores
select the slot code, optional two-play signals, save timing, and discard bias.
The policy assumes its teammate speaks the same code.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from functools import partial
import hashlib
import json
from math import isfinite
from pathlib import Path
from random import Random

from .arena import MAX_TURNS
from .beliefs import hand_beliefs, identity_weights
from .bots import choose
from .endgame import final_action
from .evaluate import write_report
from .game import COLORS, RANKS, Game
from .group_policy import _identity, _narrow, _possibilities, _public_copies

FORMAT = "hanabi-slot-protocol-v1"
TOUCH_DIMENSIONS = (
    ("rank", "color"),
    ("oldest", "newest"),
    ("oldest", "newest", "opposite", "rank-queue", "color-queue"),
    ("hold", "cross"),
    ("hold", "play"),
)


@dataclass(frozen=True)
class Code:
    single: str = "color"
    offset: int = 0
    rotate: bool = False
    second: str = "pair"
    stride: int = 1
    urgent: float = 1.3
    hold: float = 1.0
    discard_bias: float = 0.35
    discard_signal: bool = False
    touch_code: tuple[str, ...] = ()

    def __post_init__(self):
        # JSON represents the immutable decoder specification as an array.
        object.__setattr__(self, "touch_code", tuple(self.touch_code))


@dataclass
class Mark:
    play: frozenset = field(default_factory=frozenset)
    keep: bool = False
    drop_turn: int = -2
    priority: int = 0
    sequence: int = -1
    next_slot: "Mark | None" = None
    expected: dict | None = None


def _decode(code, hint, touched, width, turn, heights):
    """Interpret one literal clue from both seats' common pre-action history."""
    n = (RANKS if hint["kind"] == "rank" else COLORS).index(hint["value"])
    slot = (n + code.offset + (turn // 2 if code.rotate else 0)) % width
    if code.touch_code and touched:
        # The receiver observes the hit indices and board before interpreting
        # the clue. Reserving the literal clue to an anchor always permits a
        # legal hold, even with a full information bank and an unplayable hand.
        guard_kind, guard_end, order, unavailable, five = code.touch_code
        anchor = 0 if guard_end == "oldest" else width - 1
        is_rank = hint["kind"] == "rank"
        live = hint["value"] in (h + 1 for h in heights.values()) if is_rank else heights[hint["value"]] < 5
        if (hint["kind"] == guard_kind and anchor in touched) or (
            is_rank and hint["value"] == 5 and (five == "hold" or not live)
        ):
            return "save", tuple(touched)
        if not live and unavailable == "hold":
            return "save", tuple(touched)
        if not live and unavailable == "cross":
            other = tuple(i for i in range(width) if i not in touched)
            if not other:
                return "save", tuple(touched)
            return "play", (other[(n + code.offset + turn // 2) % len(other)],)
        if (order == "rank-queue" and is_rank) or (order == "color-queue" and not is_rank):
            return "play", tuple(touched)
        focus_last = order == "newest" or (order == "opposite" and is_rank)
        return "play", (touched[-1 if focus_last else 0],)
    if hint["kind"] == code.single:
        return "play", (slot,)
    # A fifth secondary message always provides a harmless legal save/filler.
    # Empty clues can name a slot as freely as clues touching several cards.
    if n == 4:
        return "save", tuple(touched) or (slot,)
    if code.second == "pair":
        return "play", (slot, (slot + code.stride) % width) if width > 1 else (slot,)
    if code.second == "touch" and touched:
        if hint["kind"] != "rank" or hint["value"] in (h + 1 for h in heights.values()):
            return "play", tuple(touched)
        return "save", tuple(touched)
    if code.second == "save":
        return "save", (slot,)
    return "discard", (slot,)


def _mark_play(marks, slots, heights, turn):
    # The first play is certified against the clue-time board. A successor
    # waits for the preceding revealed card to specify its exact board.
    for order, i in enumerate(slots):
        mark = marks[i]
        mark.sequence = turn
        mark.next_slot = marks[slots[order + 1]] if order + 1 < len(slots) else None
        mark.expected = heights.copy() if order == 0 else None
        mark.play = frozenset((c, h + 1) for c, h in heights.items() if h < 5) if order == 0 else frozenset()
        mark.priority = order
        mark.keep = True


def _advance(mark, event):
    following = mark.next_slot
    if (
        following is None
        or following.sequence != mark.sequence
        or mark.expected is None
        or event["type"] != "play"
        or not event["success"]
    ):
        return
    color, rank = _identity(event["card"])
    if mark.expected[color] + 1 == rank:
        expected = mark.expected.copy()
        expected[color] = rank
        following.expected = expected
        following.play = frozenset((c, h + 1) for c, h in expected.items() if h < 5)
        following.priority = 0


def _discard_target(code, index, own_marks, receiver_width, turn):
    """Two publicly reserved non-chop slots issue a one-card play instruction.

    Slot zero and the oldest unprotected slot are always neutral discards.
    Sender and receiver decode against pre-discard positions.
    """
    if not code.discard_signal or index not in (1, 3):
        return None
    chop = next((i for i, mark in enumerate(own_marks) if not mark.keep), None)
    if index == chop:
        return None
    return (index + turn // 2 + code.offset) % receiver_width


def _history(view, code):
    hands = [[Mark() for _ in range(5)] for _ in range(2)]
    heights = dict.fromkeys(COLORS, 0)
    draws = 40
    for turn, event in enumerate(view["history"]):
        actor = event["player"]
        if event["type"] == "hint":
            other = hands[1 - actor]
            kind, slots = _decode(code, event, event["matched"], len(other), turn, heights)
            if kind == "play":
                _mark_play(other, slots, heights, turn)
            elif kind == "save":
                for i in slots:
                    other[i].keep = True
            else:
                other[slots[0]].drop_turn = turn + 1
        else:
            hand = hands[actor]
            if event["type"] == "discard" and code.discard_signal:
                partner_marks = hands[1 - actor]
                slot = _discard_target(code, event["index"], hand, len(partner_marks), turn)
                if slot is not None:
                    _mark_play(partner_marks, (slot,), heights, turn)
            _advance(hand.pop(event["index"]), event)
            if draws:
                hand.append(Mark())
                draws -= 1
            if event["type"] == "play" and event["success"]:
                c, r = _identity(event["card"])
                heights[c] = r
    return hands


def _ceilings(view, copies):
    return {
        c: next((r - 1 for r in range(h + 1, 6) if not copies[c, r]), 5) for c, h in view["fireworks"].items()
    }


def _play_options(weights, marks, playable):
    found = []
    for i, (w, mark) in enumerate(zip(weights, marks)):
        candidates = set(w)
        certain = candidates and candidates <= playable
        inferred = candidates & mark.play
        if certain or (inferred and inferred <= playable):
            found.append(i)
    return found


def _discard_values(weights, marks, view, code, copies, cap):
    values = []
    for i, (weights_i, mark) in enumerate(zip(weights, marks)):
        total = sum(weights_i.values()) or 1
        risk = dead = play = 0.0
        for (c, r), w in weights_i.items():
            if not view["fireworks"][c] < r <= cap[c]:
                dead += w
            else:
                play += w * (r == view["fireworks"][c] + 1)
                if copies[c, r] == 1:
                    risk += w * (cap[c] - r + 1)
        values.append(
            (
                dead / total
                - risk / total
                - 0.6 * play / total
                - code.hold * mark.keep * (1 - dead / total)
                + 2 * (mark.drop_turn == view["turn"])
                - code.discard_bias * i / 4
            )
        )
    return values


def _honest_queue(partner, slots, heights):
    future = heights.copy()
    for i in slots:
        c, r = _identity(partner[i])
        if future[c] + 1 != r:
            return False
        future[c] = r
    return True


class Protocol:
    def __init__(self, code):
        if (
            code.single not in ("rank", "color")
            or type(code.rotate) is not bool
            or type(code.discard_signal) is not bool
            or type(code.offset) is not int
            or not 0 <= code.offset < 5
            or code.second not in ("save", "discard", "pair", "touch")
            or code.stride not in (1, 2, -1, -2)
            or (code.touch_code and (
                len(code.touch_code) != len(TOUCH_DIMENSIONS)
                or any(value not in choices for value, choices in zip(code.touch_code, TOUCH_DIMENSIONS))
            ))
            or not all(isfinite(v) and v >= 0 for v in (code.urgent, code.hold, code.discard_bias))
        ):
            raise ValueError("Invalid shared signal parameters")
        self.code = code

    @classmethod
    def load(cls, path):
        with open(path) as f:
            config = json.load(f)
        if config["format"] != FORMAT:
            raise ValueError("Unknown protocol format")
        return cls(Code(**config["selected"]))

    def choose(self, view):
        code = self.code
        own_marks, partner_marks = _history(view, code)
        if view["seat"] == 1:
            own_marks, partner_marks = partner_marks, own_marks
        heights = view["fireworks"]
        playable = {(c, h + 1) for c, h in heights.items() if h < 5}
        copies = _public_copies(view)
        cap = _ceilings(view, copies)
        beliefs = view.get("beliefs") or hand_beliefs(view)
        own = [identity_weights(b) for b in beliefs]
        plays = _play_options(own, own_marks, playable)
        if plays:

            def play_priority(index):
                inferred = set(own[index]) & own_marks[index].play
                possibilities = inferred or set(own[index])
                definite_five = all(rank == 5 for _, rank in possibilities)
                return -own_marks[index].priority, definite_five, -index

            return {"type": "play", "index": max(plays, key=play_priority)}
        if view["final_turns"] == 1:
            return final_action(view)
        partner = view["partner"]
        # The giver cannot see the cards in its own hand. Use public copy
        # counts as a conservative approximation of receiver knowledge.
        their = [{k: copies[k] for k in _possibilities(card["knowledge"], copies)} for card in partner]
        partner_plays = _play_options(their, partner_marks, playable)
        predicted = _discard_values(their, partner_marks, view, code, copies, cap)
        chop = max(range(len(predicted)), key=predicted.__getitem__)
        chop_color, chop_rank = _identity(partner[chop])
        exposed = heights[chop_color] < chop_rank <= cap[chop_color] and copies[chop_color, chop_rank] == 1
        discards = [a for a in view["legal"] if a["type"] == "discard"]
        hints = [a for a in view["legal"] if a["type"] == "hint"]
        best, value = None, -float("inf")
        if discards:
            discard_scores = _discard_values(own, own_marks, view, code, copies, cap)
            if code.discard_signal:
                # Reserved slots cannot be discarded silently. Send a command
                # only for a visible playable recipient and an expendable own
                # slot with at most a quarter point of expected ceiling loss.
                neutral = []
                for discard in discards:
                    i = discard["index"]
                    target = _discard_target(code, i, own_marks, len(partner), view["turn"])
                    if target is None:
                        neutral.append(discard)
                        continue
                    if own_marks[i].keep or _identity(partner[target]) not in playable:
                        continue
                    loss = sum(
                        p * (cap[c] - r + 1)
                        for (c, r), p in own[i].items()
                        if heights[c] < r <= cap[c] and copies[c, r] == 1
                    )
                    if loss > 0.25:
                        continue
                    priority = (
                        1.65 * (target not in partner_plays)
                        + 0.15 * (view["clues"] <= 2)
                        + 0.15 * discard_scores[i]
                        - loss
                    )
                    if priority > value:
                        value, best = priority, discard
            else:
                neutral = discards
            discard = max(neutral, key=lambda move: discard_scores[move["index"]])
            priority = 0.28 + max(0, discard_scores[discard["index"]]) * 0.35 + (view["clues"] <= 1) * 0.3
            if priority > value:
                value, best = priority, discard
        for move in hints:
            hits = tuple(i for i, card in enumerate(partner) if card[move["kind"]] == move["value"])
            kind, slots = _decode(code, move, hits, len(partner), view["turn"], heights)
            if kind == "play":
                if not _honest_queue(partner, slots, heights):
                    continue
                add = sum(i not in partner_plays for i in slots)
                gain = 1.3 * bool(add and not partner_plays) + 0.8 * max(0, add - 1)
                gain += 0.14 * sum(partner[i]["rank"] == 5 for i in slots)
                gain += 0.12 * (chop in slots and exposed)
            elif kind == "discard":
                i = slots[0]
                c, r = _identity(partner[i])
                dead = not heights[c] < r <= cap[c]
                if not dead and copies[c, r] <= 1:
                    continue
                gain = -0.15
                if i != chop and not partner_plays:
                    gain = 0.35 * dead + code.urgent * exposed
            else:
                gain = -0.15
                if exposed and chop in slots and not partner_plays and not partner_marks[chop].keep:
                    gain = code.urgent * (1 + 0.22 * (cap[chop_color] - chop_rank))
            # Prefer informative literal clues among signals with the same effect.
            for i, w in enumerate(their):
                if w:
                    aft = _narrow(set(w), move, i in hits)
                    gain += 0.015 * (1 - len(aft) / len(w))
            if gain > value:
                best, value = move, gain
        if best is None:
            raise RuntimeError("Public protocol failed to find an honest legal response")
        return best


def _score(code, deck):
    game = Game(deck, empty_clues=True)
    policy = Protocol(code) if code is not None else None
    while not game.over and game.turn < MAX_TURNS:
        v = game.view(game.current)
        game.apply(policy.choose(v) if policy else choose(v, "group"))
    if not game.over:
        raise RuntimeError("Protocol training exceeded turn limit")
    return game.score, game.turn


def _block(deck, *, codes):
    return [_score(c, deck) for c in codes]


def _measure(pool, codes, n, stage, seed):
    rng = Random(f"{FORMAT}/{seed}/{stage}")
    decks = [rng.getrandbits(63) | (1 << 63) for _ in range(n)]
    run = partial(_block, codes=codes)
    rows = list(map(run, decks) if pool is None else pool.map(run, decks))
    scores = [sum(row[i][0] for row in rows) / n for i in range(len(codes))]
    return scores, sum(cost for row in rows for _, cost in row)


def train(seed, deals, confirm_deals, population, workers):
    if min(deals, confirm_deals, workers) < 1 or not 2 <= population <= 512:
        raise ValueError("Use positive budgets and 2..512 protocol variants")
    rng = Random(f"{FORMAT}/{seed}/codes")
    codes = [Code()]
    seen = set()
    while len(codes) < population:
        c = Code(
            single=rng.choice(("rank", "color")),
            offset=rng.randrange(5),
            rotate=rng.choice((False, True)),
            second=rng.choice(("save", "discard", "pair", "touch")),
            stride=rng.choice((1, 2, -1, -2)),
            urgent=rng.choice((0.75, 1.3, 2.0, 3.0)),
            hold=rng.choice((0.5, 1.0, 2.0)),
            discard_bias=rng.choice((0.05, 0.35, 0.7)),
        )
        # Stride only has meaning in a pair code; collapse equivalent aliases.
        if c.second != "pair":
            c = replace(c, stride=1)
        if c not in seen and c != codes[0]:
            codes.append(c)
            seen.add(c)
    with ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        selection, selection_steps = _measure(pool, [None, *codes], deals, "selection", seed)
        ranked = sorted(range(len(codes)), key=lambda i: -selection[i + 1])
        finalists = [0] + [i for i in ranked if i != 0][:3]
        confirmation, confirmation_steps = _measure(
            pool, [None, *[codes[i] for i in finalists]], confirm_deals, "confirmation", seed
        )
    winner = max(range(len(finalists)), key=lambda k: confirmation[k + 1])
    return {
        "format": FORMAT,
        "selected": asdict(codes[finalists[winner]]),
        "seed": seed,
        "population": population,
        "deals": deals,
        "confirm_deals": confirm_deals,
        "selection_codes": [asdict(c) for c in codes],
        "selection_group": selection[0],
        "selection_scores": selection[1:],
        "finalist_indices": finalists,
        "confirmation_group": confirmation[0],
        "confirmation_scores": confirmation[1:],
        "environment_actions": selection_steps + confirmation_steps,
        "team_games": len(selection) * deals + len(confirmation) * confirm_deals,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, help="Required for score training")
    p.add_argument(
        "--signal-from", type=Path, help="Enable the experimental discard channel on an existing code"
    )
    p.add_argument("--deals", type=int, default=32)
    p.add_argument("--confirm-deals", type=int, default=64)
    p.add_argument("--population", type=int, default=32)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    try:
        if a.signal_from is not None:
            parent = Protocol.load(a.signal_from)
            selected = replace(parent.code, discard_signal=True)
            result = {
                "format": FORMAT,
                "selected": asdict(selected),
                "parent_sha256": hashlib.sha256(a.signal_from.read_bytes()).hexdigest(),
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            }
            write_report(result, a.output)
            print(json.dumps(result))
            return
        if a.seed is None:
            p.error("--seed is required for training")
        result = train(a.seed, a.deals, a.confirm_deals, a.population, a.workers)
        write_report(result, a.output)
    except (ValueError, OSError) as e:
        p.error(str(e))
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "selected",
                    "confirmation_group",
                    "confirmation_scores",
                    "environment_actions",
                    "team_games",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
