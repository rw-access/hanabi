"""NumPy inference for the recurrent policy trained on strict two-seat Hanabi."""
from pathlib import Path

import numpy as np

COLORS = ("red", "yellow", "green", "white", "blue")
COPIES = (3, 2, 2, 2, 1)
OFFSETS = (0, 3, 5, 7, 9)

BROWSER_MAGIC = b"HANABI01"
# Flax kernels in the order used by the browser weight file.
BROWSER_LAYERS = (
    ("Dense_0", 1033, 128, True),
    ("GRUCell_0/ir", 128, 128, True),
    ("GRUCell_0/hr", 128, 128, False),
    ("GRUCell_0/iz", 128, 128, True),
    ("GRUCell_0/hz", 128, 128, False),
    ("GRUCell_0/in", 128, 128, True),
    ("GRUCell_0/hn", 128, 128, True),
    ("Dense_1", 256, 128, True),
    ("Dense_2", 128, 20, True),
    ("Dense_3", 34, 48, True),
    ("Dense_4", 128, 48, True),
    ("Dense_5", 48, 1, True),
)


def card_features(obs, xp=np):
    """Summaries for five own slots and ten legal clue values, using only the actor's observation."""
    b = obs.shape[0]
    other = obs[:, :125].reshape(b, 5, 5, 5)
    fireworks = obs[:, 167:192].reshape(b, 5, 5)
    height = (fireworks * xp.arange(1, 6)).sum(axis=-1)
    rank = xp.arange(5)[None, None, :]
    playable = rank == height[:, :, None]
    obsolete = rank < height[:, :, None]
    knowledge = obs[:, -350:].reshape(b, 2, 5, 35)
    probs = knowledge[..., :25].reshape(b, 2, 5, 5, 5)
    # Correct the actor's own card marginal for copies visible in the partner hand.
    rank_counts = xp.array([3, 2, 2, 2, 1])
    discards = obs[:, 203:253].reshape(b, 5, 10)
    cumulative = xp.pad(xp.cumsum(discards, axis=-1), ((0, 0), (0, 0), (1, 0)))
    discarded = xp.diff(cumulative[:, :, xp.array([0, 3, 5, 7, 9, 10])], axis=-1)
    remaining = xp.maximum(rank_counts - discarded - obsolete, 0)
    unseen = xp.maximum(remaining - other.sum(axis=1), 0)
    own = (probs[:, 0] > 0) * unseen[:, None]
    own = own / xp.maximum(own.sum(axis=(2, 3), keepdims=True), 1)
    def marginal(p, property_):
        return (p * property_[:, None]).sum(axis=(2, 3))
    own_features = xp.stack([marginal(own, playable), marginal(own, obsolete),
                              marginal(own, (remaining == 1) & ~obsolete),
                              own.sum(axis=2)[:, :, -1], (own > 0).sum(axis=(2, 3)) / 25], axis=-1)
    own_features = xp.concatenate([own_features, own.sum(axis=2), own.sum(axis=3), knowledge[:, 0, :, 25:]], axis=-1)
    match = xp.concatenate([other.sum(axis=3), other.sum(axis=2)], axis=-1).swapaxes(1, 2)
    other_playable = marginal(other, playable)
    other_critical = marginal(other, (remaining == 1) & ~obsolete)
    apparent_playable = marginal(probs[:, 1], playable)
    clue_features = xp.concatenate([match, match * other_playable[:, None], match * other_critical[:, None],
                                    match * apparent_playable[:, None], match * marginal(other, obsolete)[:, None]], axis=-1)
    return own_features, clue_features


def move_id(move):
    kind = move["type"]
    if kind == "discard":
        return move["index"]
    if kind == "play":
        return 5 + move["index"]
    if move["kind"] == "color":
        return 10 + COLORS.index(move["value"])
    return 14 + move["value"]


def public_marks(history):
    """Track positive clues separately from deductions made by excluding other values."""
    slots = [[set() for _ in range(5)] for _ in range(2)]
    remaining, clues = 40, 8
    last_token_gained = False
    for move in history:
        actor = move["player"]
        last_token_gained = False
        if move["type"] == "hint":
            index = COLORS.index(move["value"]) if move["kind"] == "color" else 4 + move["value"]
            for i in move["matched"]:
                slots[1 - actor][i].add(index)
            clues -= 1
        else:
            slots[actor].pop(move["index"])
            if remaining:
                slots[actor].append(set())
                remaining -= 1
            if move["type"] == "discard":
                clues += 1
            elif move["success"] and move["card"]["rank"] == 5:
                last_token_gained = clues < 8
                clues = min(8, clues + 1)
    return slots, last_token_gained


def observation(view):
    """Encode the actor's legal view in canonical two-player feature order."""
    obs = np.zeros(658, dtype=np.float32)
    partner = obs[:125].reshape(5, 5, 5)
    for i, card in enumerate(view["partner"]):
        partner[i, COLORS.index(card["color"]), card["rank"] - 1] = 1
    obs[125:127] = (len(view["hand"]) < 5, len(view["partner"]) < 5)
    obs[127:127 + view["remaining"]] = 1
    remaining = np.tile(np.asarray(COPIES), (5, 1))
    for i, color in enumerate(COLORS):
        height = view["fireworks"][color]
        if height:
            obs[167 + i * 5 + height - 1] = 1
            remaining[i, :height] -= 1
    obs[192:192 + view["clues"]] = 1
    obs[200:200 + view["lives"]] = 1
    discarded = np.zeros((5, 5), dtype=np.int32)
    for card in view["discard"]:
        color, rank = COLORS.index(card["color"]), card["rank"] - 1
        obs[203 + 10 * color + OFFSETS[rank] + discarded[color, rank]] = 1
        discarded[color, rank] += 1
    remaining -= discarded
    marks, gained = public_marks(view["history"])
    seat = view["seat"]
    if view["history"]:
        move = view["history"][-1]
        last = obs[253:308]
        actor = (move["player"] - seat) % 2
        last[actor] = 1
        if move["type"] == "hint":
            color = move["kind"] == "color"
            last[4 if color else 5] = 1
            last[6 + 1 - actor] = 1
            index = 8 + COLORS.index(move["value"]) if color else 12 + move["value"]
            last[index] = 1
            for i in move["matched"]:
                last[18 + i] = 1
        else:
            last[2 if move["type"] == "play" else 3] = 1
            last[23 + move["index"]] = 1
            card = move["card"]
            last[28 + 5 * COLORS.index(card["color"]) + card["rank"] - 1] = 1
            last[53:55] = (move.get("success", False), gained)
    belief = obs[308:].reshape(2, 5, 35)
    hands = [view["hand"], [c["knowledge"] for c in view["partner"]]]
    for relative, hand in enumerate(hands):
        for i, known in enumerate(hand):
            weights = belief[relative, i, :25].reshape(5, 5)
            allowed = np.ix_([COLORS.index(c) for c in known["colors"]], np.asarray(known["ranks"]) - 1)
            weights[allowed] = remaining[allowed]
            weights /= weights.sum()
            for hint in marks[(seat + relative) % 2][i]:
                belief[relative, i, 25 + hint] = 1
    return obs


class AcceleratedPolicy:
    def __init__(self, weights):
        self.weights = weights
        self.width = weights["Dense_0/bias"].size
        groups = np.repeat(np.eye(4), 5, axis=0)
        self.move_types = np.concatenate([groups, np.tile(np.eye(5), (4, 1))], axis=-1).astype(np.float32)

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as checkpoint:
            return cls(dict(checkpoint))

    @classmethod
    def from_browser_export(cls, data):
        count = sum(inputs * outputs + (outputs if bias else 0)
                    for _, inputs, outputs, bias in BROWSER_LAYERS)
        if not data.startswith(BROWSER_MAGIC) or len(data) != len(BROWSER_MAGIC) + 4 * count:
            raise ValueError("Invalid Hanabi model weights.")
        values = np.frombuffer(data, dtype="<f4", offset=len(BROWSER_MAGIC))
        if not np.isfinite(values).all():
            raise ValueError("Invalid Hanabi model weights.")
        weights = {}
        offset = 0
        for layer, inputs, outputs, bias in BROWSER_LAYERS:
            end = offset + inputs * outputs
            weights[layer + "/kernel"] = values[offset:end].reshape(inputs, outputs)
            offset = end
            if bias:
                weights[layer + "/bias"] = values[offset:offset + outputs]
                offset += outputs
        return cls(weights)

    def initial_state(self):
        return np.zeros(self.width, dtype=np.float32)

    def linear(self, x, name):
        y = x @ self.weights[name + "/kernel"]
        bias = self.weights.get(name + "/bias")
        return y if bias is None else y + bias

    def predict(self, obs, previous):
        own, clues = card_features(obs[None])
        own, clues = own[0].astype(np.float32), clues[0].astype(np.float32)
        x = np.maximum(self.linear(np.concatenate([obs, own.ravel(), clues.ravel()]), "Dense_0"), 0)
        def gate(name):
            inputs = self.linear(x, "GRUCell_0/i" + name)
            recurrent = self.linear(previous, "GRUCell_0/h" + name)
            return 1 / (1 + np.exp(-np.clip(inputs + recurrent, -80, 80)))
        reset, keep = gate("r"), gate("z")
        proposal = np.tanh(self.linear(x, "GRUCell_0/in") + reset * self.linear(previous, "GRUCell_0/hn"))
        hidden = keep * previous + (1 - keep) * proposal
        context = np.maximum(self.linear(np.concatenate([x, hidden]), "Dense_1"), 0)
        rows = np.concatenate([np.concatenate([own, own, clues]), self.move_types], axis=-1)
        per_action = np.maximum(self.linear(rows, "Dense_3") + self.linear(context, "Dense_4"), 0)
        logits = self.linear(context, "Dense_2") + self.linear(per_action, "Dense_5")[:, 0]
        return logits, hidden

    def step(self, view, previous):
        logits, hidden = self.predict(observation(view), previous)
        legal = sorted(view["legal"], key=move_id)
        return max(legal, key=lambda move: logits[move_id(move)]), hidden
