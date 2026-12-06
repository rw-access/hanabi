"""Hosted solo partners and their last-fuse play preferences."""

from functools import lru_cache
from hashlib import sha256
from io import BytesIO

from .beliefs import hand_beliefs
from .bots import choose
from .game import COLORS


@lru_cache(maxsize=1)
def _policy():
    from base64 import b85decode

    from .hosted_weights import CHECKPOINT
    from .team_curriculum import CurriculumPolicy

    return CurriculumPolicy.load(BytesIO(b85decode(CHECKPOINT)))


def choose_hosted(view, style):
    move = _policy().choose(view)
    if style == "casual" and view["lives"] == 1 and move["type"] == "play":
        beliefs = view.get("beliefs") or hand_beliefs(view)
        possible = beliefs[move["index"]]["possible"]
        if not all(card % 5 + 1 == view["fireworks"][COLORS[card // 5]] + 1 for card in possible):
            return choose(view, "lantern")
    return move


_recurrent_policy = None


def install_recurrent(data):
    from .accelerated import AcceleratedPolicy

    if sha256(data).hexdigest() != recurrent_revision():
        raise ValueError("Unexpected Hanabi model version.")
    global _recurrent_policy
    _recurrent_policy = AcceleratedPolicy.from_browser_export(data)


def recurrent_ready():
    return _recurrent_policy is not None


def recurrent_revision():
    from .hosted_weights import RECURRENT_REVISION

    return RECURRENT_REVISION


def _recurrent_legal(view, style):
    legal = view["legal"]
    touching = [
        move for move in legal
        if move["type"] != "hint" or any(card[move["kind"]] == move["value"] for card in view["partner"])
    ]
    if style != "casual" or view["lives"] != 1:
        return touching
    beliefs = view.get("beliefs") or hand_beliefs(view)
    certain = {
        slot for slot, belief in enumerate(beliefs)
        if belief["possible"] and all(
            view["fireworks"][COLORS[card // 5]] == card % 5 for card in belief["possible"]
        )
    }
    preferred = [move for move in touching if move["type"] != "play" or move["index"] in certain]
    return preferred or [move for move in legal if move["type"] != "play"] or touching


def choose_recurrent(view, style, carry):
    import numpy as np

    policy = _recurrent_policy
    if policy is None:
        raise RuntimeError("The hosted recurrent model has not been loaded.")
    previous = policy.initial_state() if carry is None else np.asarray(carry, dtype=np.float32)
    move, hidden = policy.step({**view, "legal": _recurrent_legal(view, style)}, previous)
    return move, hidden.tolist()
