"""Estimate whether alternative legal clues could have signalled a hypothetical card."""

from functools import lru_cache
import numpy as np

from .game import COLORS, COPIES, MAX_CLUES, RANKS
from .group_policy import _identity, _public_copies
from .protocol import _ceilings, _decode
from .protocol_retention import CARDS, INDEX

FORMAT = "hanabi-slot-address-v1"
EVENTS = ("affordable_discard", "other_play_signal", "other_hold_signal")
EVENT_FEATURES = (
    "play_strength",
    "play_options",
    "save_strength",
    "save_options",
    "oldest_save",
    "scarce_play",
    "certain_play",
    "certain_save",
)
BASE = (
    "playable",
    "critical",
    "five",
    "nearby",
    "visible_duplicate",
    "visible_next",
    "playable_visible_next",
    "critical_visible_next",
    "known_suit_five",
)
FEATURES = BASE + tuple(f"{e}_{f}" for e in EVENTS for f in EVENT_FEATURES)
CLUES = tuple((kind, value) for kind, values in (("rank", RANKS), ("color", COLORS)) for value in values)
MATCH = np.asarray(
    [[r == value if kind == "rank" else c == value for c, r in CARDS] for kind, value in CLUES]
)


@lru_cache(maxsize=256)
def _masks(code, width, turn, heights, empty_clues):
    # The tables depend exclusively on common game facts. Reusing a table
    # does not carry an observation or an adaptation from one game to another.
    board = dict(zip(COLORS, heights))
    masks = np.asarray([[bool(n & (1 << i)) for i in range(width)] for n in range(1 << width)])
    focus = np.zeros((len(CLUES), len(masks), width, 2))
    for h, (kind, value) in enumerate(CLUES):
        start = 0 if empty_clues else 1
        for m, mask in enumerate(masks[start:], start):
            hits = tuple(np.nonzero(mask)[0].tolist())
            meaning, slots = _decode(code, {"kind": kind, "value": value}, hits, width, turn, board)
            if meaning == "save" or (meaning == "play" and len(slots) == 1):
                focus[h, m, list(slots), int(meaning == "save")] = 1
    return masks, focus


def _coverage(code, turn, heights, prior, empty_clues=False):
    """Independent slot marginals approximate the distribution of positive clue hits."""
    width = len(prior)
    mask, focus = _masks(code, width, turn, heights, empty_clues)
    hit = np.clip(MATCH @ prior.T, 0.0, 1.0)
    mass = np.where(mask[None, :, :], hit[:, None, :], 1 - hit[:, None, :]).prod(axis=2)
    cond = []
    for touch in (False, True):
        which = mask if touch else ~mask
        # Condition on a hypothetical slot identity's known match status.
        weights = mass[:, :, None] * which[None, :, :]
        denom = weights.sum(axis=1)
        prob = np.einsum("hmi,hmip->hip", weights, focus) / np.maximum(denom[:, :, None], 1e-12)
        cond.append(prob)
    prob = np.where(MATCH[:, None, :, None], cond[1][:, :, None, :], cond[0][:, :, None, :])
    return prob.max(axis=0), prob.sum(axis=0)


def _history(view, code):
    tokens = list(range(5))
    next_token = 5
    draws = 40
    clues = MAX_CLUES
    last = {k: [None] * len(EVENTS) for k in tokens}
    revealed = {}
    heights = dict.fromkeys(COLORS, 0)
    copies = {k: COPIES[k[1]] for k in CARDS}
    for turn, event in enumerate(view["history"]):
        own = event["player"] == view["seat"]
        kind = event["type"]
        typ = None
        excluded = ()
        if not own:
            if kind == "discard" and clues:
                typ = 0
            elif kind == "hint":
                message, excluded = _decode(code, event, event["matched"], len(tokens), turn, heights)
                typ = 1 if message == "play" else 2
        if typ is not None:
            live = frozenset(INDEX[c, h + 1] for c, h in heights.items() if h < 5)
            cap = _ceilings({"fireworks": heights}, copies)
            critical = frozenset(
                INDEX[k] for k in CARDS if heights[k[0]] < k[1] <= cap[k[0]] and copies[k] == 1
            )
            frame = turn, tuple(heights.values()), tuple(tokens), live, critical, clues <= 2
            for i, t in enumerate(tokens):
                if i not in excluded:
                    last[t][typ] = i, frame
        if kind == "hint":
            clues -= 1
        else:
            card = _identity(event["card"])
            copies[card] -= 1
            if own:
                old = tokens.pop(event["index"])
                revealed[old] = INDEX[card]
                if draws:
                    tokens.append(next_token)
                    last[next_token] = [None] * len(EVENTS)
                    next_token += 1
            draws = max(0, draws - 1)
            if kind == "discard":
                clues += 1
            elif event["success"]:
                heights[card[0]] = card[1]
                if card[1] == 5:
                    clues = min(MAX_CLUES, clues + 1)
    return tokens, last, revealed


def encode(view, code):
    beliefs = view["beliefs"]
    n = len(beliefs)
    prior = np.zeros((n, 25), np.float32)
    for i, b in enumerate(beliefs):
        prior[i, b["possible"]] = b["probabilities"]
    x = np.zeros((n, 25, len(FEATURES)), np.float16)
    tokens, last, revealed = _history(view, code)
    eye = np.eye(25, dtype=np.float32)
    post = {**dict(zip(tokens, prior)), **{t: eye[card] for t, card in revealed.items()}}
    cache = {}
    heights = view["fireworks"]
    copies = _public_copies(view)
    cap = _ceilings(view, copies)
    visible = {_identity(c) for c in view["partner"]}
    for i, t in enumerate(tokens):
        for card in beliefs[i]["possible"]:
            c, r = CARDS[card]
            play = r == heights[c] + 1
            crit = heights[c] < r <= cap[c] and copies[c, r] == 1
            successor = (c, r + 1) in visible
            x[i, card, : len(BASE)] = (
                play,
                crit,
                r == 5,
                r == heights[c] + 2,
                (c, r) in visible,
                successor,
                play and successor,
                crit and successor,
                r == 5 and len(view["hand"][i]["colors"]) == 1,
            )
        for j, item in enumerate(last[t]):
            if item is None:
                continue
            pos, frame = item
            turn, h, old, live, critical, scarce = frame
            if turn not in cache:
                cache[turn] = _coverage(
                    code, turn, h, np.asarray([post[token] for token in old]), view.get("empty_clues", False)
                )
            strength, options = cache[turn]
            at = len(BASE) + j * len(EVENT_FEATURES)
            for card in beliefs[i]["possible"]:
                p, s = strength[pos, card]
                wp, wl = card in live, card in critical
                x[i, card, at : at + len(EVENT_FEATURES)] = (
                    p * wp,
                    options[pos, card, 0] * wp / 3,
                    s * wl,
                    options[pos, card, 1] * wl / 3,
                    s * wl * (pos == 0),
                    p * wp * scarce,
                    wp and p > 0.99,
                    wl and s > 0.99,
                )
    return x, prior
