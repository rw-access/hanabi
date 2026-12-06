"""Fit and evaluate one action-conditioned policy across two-player variants."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from hanabi.arena import MAX_TURNS
from hanabi.beliefs import _marginal_weights
from hanabi.evaluate import deal_seeds, paired_lift
from hanabi.game import MAX_CLUES, RANKS

from variant_game import ACTIONS, CLASSIC, COLOR_CLUE, DISCARD, HAND_SIZE, RAINBOW, RANK_CLUE
from variant_game import RULES, VariantGame, identities


FEATURES = (
    "play", "discard", "rank_clue", "color_clue", "position", "playable", "five",
    "dead", "visible_spare", "critical", "fresh", "new_safe_play", "prepare_play",
    "touch_critical", "information", "changed_known_play", "touches_playable",
    "touches_unplayable", "hand_fraction_touched", "scope_fraction", "clues_left",
    "low_clues", "fuses_left", "deck_fraction", "starting_final_round",
    "final_move", "partner_has_play", "score_fraction",
)
FIELD = {name: i for i, name in enumerate(FEATURES)}
WIDTH = 32


def weighted(mask, weights):
    return sum(weights[i] for i in identities(mask))


def to_mask(bits):
    return sum(1 << i for i in bits)


def counts_and_status(view):
    counts = [n - lost for n, lost in zip(view.rules.copies, view.discard)]
    playable = dead = critical = 0
    for suit, height in enumerate(view.heights):
        blocked = False
        for rank_index in range(len(RANKS)):
            card = suit * len(RANKS) + rank_index
            bit = 1 << card
            if rank_index < height:
                counts[card] -= 1
                dead |= bit
            elif blocked or counts[card] == 0:
                blocked = True
                dead |= bit
            else:
                if rank_index == height:
                    playable |= bit
                if counts[card] == 1:
                    critical |= bit
    return counts, playable, dead, critical


def own_weights(view, counts):
    unseen = counts.copy()
    allowed_slots = [0] * len(counts)
    for slot in view.partner:
        unseen[slot.card] -= 1
    for i, possible in enumerate(view.hand):
        for card in identities(possible):
            allowed_slots[card] |= 1 << i
    return _marginal_weights(tuple(unseen), tuple(allowed_slots), len(view.hand))


def action_features(view):
    """Only public information and the active observation enter the model."""
    counts, playable, dead, critical = counts_and_status(view)
    partner_cards = to_mask({s.card for s in view.partner})
    available = to_mask(i for i, n in enumerate(counts) if n)
    fives = to_mask(range(len(RANKS) - 1, len(counts), len(RANKS)))
    beliefs = own_weights(view, counts)
    prior_masks = [s.possible & available for s in view.partner]
    prior_play = [weighted(mask & playable, counts) / weighted(mask, counts) for mask in prior_masks]
    partner_ready = any(p == 1 for p in prior_play)
    rows = np.zeros((ACTIONS, len(FEATURES)), dtype=np.float32)
    eligible = np.zeros(ACTIONS, dtype=bool)
    # A known play may take priority. Reserve uncertain plays for the last round
    # with a spare fuse. The learned weights choose among the remaining moves.
    known_plays = []
    risky_plays = []
    for action in view.legal:
        row = rows[action]
        row[FIELD["clues_left"]:] = (
            view.clues / MAX_CLUES, view.clues <= 1, view.fuses / 3,
            view.remaining / (sum(view.rules.copies) - 2 * HAND_SIZE),
            view.final_turns == 2, view.final_turns == 1, partner_ready,
            sum(view.heights) / view.rules.max_score,
        )
        if action < RANK_CLUE:
            slot = action % HAND_SIZE
            weights = beliefs[slot]
            total = sum(weights)
            chance = weighted(playable, weights) / total
            five = weighted(fives, weights) / total
            row[FIELD["position"]] = slot / (HAND_SIZE - 1)
            row[FIELD["playable"]] = chance
            row[FIELD["five"]] = five
            if action < DISCARD:
                row[FIELD["play"]] = 1
                if chance == 1:
                    known_plays.append(action)
                elif (
                    chance > 0 and view.fuses > 1 and
                    (view.final_turns == 1 or (view.final_turns == 2 and (chance >= .5 or partner_ready)))
                ):
                    risky_plays.append(action)
            else:
                row[FIELD["discard"]] = 1
                row[FIELD["dead"]] = weighted(dead, weights) / total
                row[FIELD["visible_spare"]] = weighted(partner_cards & ~critical & ~dead, weights) / total
                row[FIELD["critical"]] = weighted(critical, weights) / total
                row[FIELD["fresh"]] = view.hand[slot] == view.rules.all_cards
            continue
        mask = view.rules.clue_masks[action - RANK_CLUE]
        row[FIELD["rank_clue" if action < COLOR_CLUE else "color_clue"]] = 1
        row[FIELD["scope_fraction"]] = mask.bit_count() / view.rules.max_score
        for slot, old, old_play in zip(view.partner, prior_masks, prior_play):
            card_bit = 1 << slot.card
            hit = bool(mask & card_bit)
            row[FIELD["hand_fraction_touched"]] += hit / len(view.partner)
            if hit:
                row[FIELD["touches_playable" if card_bit & playable else "touches_unplayable"]] += 1
            new = old & (mask if hit else ~mask)
            if new == old:
                continue
            new_play = weighted(new & playable, counts) / weighted(new, counts)
            if old_play < 1 and new_play == 1:
                row[FIELD["new_safe_play"]] += 1
            elif card_bit & playable and new_play > old_play:
                row[FIELD["prepare_play"]] += (new_play - old_play) * (.7 if partner_ready else 1)
            elif hit and card_bit & critical:
                row[FIELD["touch_critical"]] += 1
            row[FIELD["information"]] += 1 - new.bit_count() / old.bit_count()
            row[FIELD["changed_known_play"]] += old_play == 1

    alternatives = [i for i in view.legal if i >= DISCARD]
    selected = known_plays or risky_plays or alternatives or view.legal
    eligible[list(selected)] = True
    return rows, eligible


def teacher_scores(rows):
    def get(name):
        return rows[:, FIELD[name]]

    play = 10 * get("playable") + .6 * get("five") - .08 * get("position")
    discard = (1.4 + .75 * get("low_clues") + 3.15 * get("dead") + 2 * get("visible_spare")
               - 2.75 * get("critical") - 1.5 * get("playable") + .4 * get("fresh")
               - .08 * get("position"))
    clue = (7 * get("new_safe_play") + 4 * get("prepare_play") + .85 * get("touch_critical")
            + .3 * get("information") - .2 * get("changed_known_play"))
    return (get("play") * play + get("discard") * discard
            + (get("rank_clue") + get("color_clue")) * clue * (1 - get("final_move")))


def best(scores, legal):
    return int(np.argmax(np.where(legal, scores, -np.inf)))


def teacher(rows, legal):
    return best(teacher_scores(rows), legal)


def play_game(rules, seed, policies, examples=None):
    game = VariantGame(rules, seed)
    while game.end is None:
        rows, legal = action_features(game.view(game.current))
        action = policies[game.current](rows, legal)
        if examples is not None and np.count_nonzero(legal) > 1:
            examples.append((rows, legal, action))
        game.apply(action)
        if game.turn >= MAX_TURNS:
            raise RuntimeError("Game exceeded arena turn limit")
    return game.score, game.end


def collect(rules, seed, deals):
    examples = []
    for i in range(deals):
        play_game(rules, seed + i, (teacher, teacher), examples)
    return tuple(np.stack(column) for column in zip(*examples))


def combine(data, count, rng):
    rows = []
    for columns in data:
        indices = rng.choice(len(columns[0]), size=count, replace=False)
        rows.append(tuple(col[indices] for col in columns))
    return tuple(np.concatenate(column) for column in zip(*rows))


class Policy:
    """The same tiny scorer runs against both action masks and all variants."""

    def __init__(self, layers):
        self.layers = layers

    def scores(self, rows):
        weights, bias, out = self.layers
        return np.tanh(rows @ weights + bias) @ out

    def __call__(self, rows, legal):
        return best(self.scores(rows), legal)

    @property
    def parameters(self):
        return sum(layer.size for layer in self.layers)

    def save(self, path):
        weights, bias, out = self.layers
        np.savez_compressed(path, weights=weights, bias=bias, out=out)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as state:
            return cls([state["weights"], state["bias"], state["out"]])


def fit(data, *, seed, epochs):
    rows, legal, actions = data
    rng = np.random.default_rng(seed)
    weights = rng.normal(0, .12, (len(FEATURES), WIDTH)).astype(np.float32)
    bias = np.zeros(WIDTH, dtype=np.float32)
    out = rng.normal(0, .12, WIDTH).astype(np.float32)
    moments = [(np.zeros_like(p), np.zeros_like(p)) for p in (weights, bias, out)]
    policy = Policy([weights, bias, out])
    step = 0
    batch_size = 128
    for _ in range(epochs):
        indices = rng.permutation(len(rows))
        for start in range(0, len(indices), batch_size):
            pick = indices[start:start + batch_size]
            x = rows[pick]
            h = np.tanh(x @ weights + bias)
            logits = h @ out
            logits[~legal[pick]] = -np.inf
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            p[np.arange(len(pick)), actions[pick]] -= 1
            p /= len(pick)
            g = p[:, :, None] * out[None, None, :] * (1 - h ** 2)
            grads = (x.reshape(-1, len(FEATURES)).T @ g.reshape(-1, WIDTH),
                     g.sum(axis=(0, 1)), h.reshape(-1, WIDTH).T @ p.ravel())
            step += 1
            for parameter, grad, (m, v) in zip(policy.layers, grads, moments):
                m[:] = .9 * m + .1 * grad
                v[:] = .999 * v + .001 * grad ** 2
                parameter -= (.004 * (m / (1 - .9 ** step))
                              / (np.sqrt(v / (1 - .999 ** step)) + 1.e-8))
    return policy


def measure(variant, policies, *, deals, seed):
    decks = [deal_seeds("test", seed, i)[0] for i in range(deals)]
    scores = {}
    result = {}
    for name, team in policies.items():
        games = [play_game(variant, deck, team) for deck in decks]
        scores[name] = [score for score, _ in games]
        result[name] = {
            "mean": sum(scores[name]) / deals,
            "perfect": scores[name].count(variant.max_score),
            "fuse_outs": sum(end == "fuse" for _, end in games),
            "scores": scores[name],
        }
        print(variant.name, name, {k: v for k, v in result[name].items() if k != "scores"}, flush=True)
    for name, score in scores.items():
        result[name]["vs_teacher"] = paired_lift([a - b for a, b in zip(score, scores["teacher"])], seed)
        result[name]["shared_minus_candidate"] = paired_lift(
            [a - b for a, b in zip(scores["shared"], score)], seed,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-deals", type=int, default=256)
    parser.add_argument("--rows", type=int, default=8192, help="Equal decision budget per candidate")
    parser.add_argument("--deals", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()
    if args.rows < 2 or args.rows % 2:
        raise ValueError("Decision budget must be even")
    args.output.mkdir(parents=True, exist_ok=False)
    train_seeds = [13_130_000_000_000_000_000, 13_140_000_000_000_000_000]
    classic, rainbow = (collect(rules, seed, args.train_deals)
                        for rules, seed in zip((CLASSIC, RAINBOW), train_seeds, strict=True))
    panels = {
        "shared": combine((classic, rainbow), args.rows // 2, np.random.default_rng(2244)),
        "classic_only": combine((classic,), args.rows, np.random.default_rng(2244)),
        "rainbow_only": combine((rainbow,), args.rows, np.random.default_rng(2244)),
    }
    candidates = {}
    for name, data in panels.items():
        path = args.output / f"{name}.npz"
        fit(data, seed=2243, epochs=args.epochs).save(path)
        candidates[name] = Policy.load(path)
    teams = {name: (policy, policy) for name, policy in {"teacher": teacher, **candidates}.items()}
    test_seed = 8614437
    scorecard = {
        "train": {
            "decision_rows_per_model": args.rows, "teacher_deals_per_variant": args.train_deals,
            "seed_starts": train_seeds, "model_seed": 2243, "sampling_seed": 2244, "epochs": args.epochs,
        },
        "test": {"seed": test_seed, "deals_per_team_per_variant": args.deals},
        "features": list(FEATURES),
        "max_actions": ACTIONS,
        "artifacts": {
            name: {
                "parameters": policy.parameters,
                "float32_bytes": sum(layer.nbytes for layer in policy.layers),
                "checkpoint_bytes": (args.output / f"{name}.npz").stat().st_size,
                "checkpoint_sha256": hashlib.sha256((args.output / f"{name}.npz").read_bytes()).hexdigest(),
            } for name, policy in candidates.items()
        },
        "variants": {},
    }
    for name, variant in RULES.items():
        scorecard["variants"][name] = {
            "maximum": variant.max_score, "teams": measure(variant, teams, deals=args.deals, seed=test_seed),
        }
        (args.output / "scorecard.json").write_text(json.dumps(scorecard, indent=2) + "\n")


if __name__ == "__main__":
    main()
