"""The deployed mixed-partner model and its last-fuse play preference."""

from functools import lru_cache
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
