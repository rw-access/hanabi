"""Learn terminal returns for alternative clues using a frozen partner's predicted response."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
import hashlib
import io
import json
from pathlib import Path
from random import Random

import numpy as np

from .arena import MAX_TURNS
from .beliefs import hand_beliefs
from .distill_ranker import DistilledPolicy, FEATURES as ACTOR_FEATURES, features
from .endgame import _world
from .evaluate import deal_seeds, paired_lift, write_report
from .game import Card, Game
from .group_policy import _identity, _public_copies
from .learner import action_id
from .pragmatic_belief import CARDS, PragmaticBelief, encode


FORMAT = "hanabi-clue-response-v1"
STATIC = (
    "rank_hint",
    "save_focus",
    "play_focus_matches",
    "signal_excluded",
    "focus_last",
    "focus_five",
    "bystanders",
    "safe_after",
    "new_safe_after",
    "setup",
    "new_dead_paint",
    "info",
)
RESPONSE = (
    "play",
    "correct_play",
    "completes_five",
    "partner_holds_successor",
    "own_successor",
    "discard",
    "discards_playable",
    "discard_ceiling_loss",
    "hint",
    "hint_sets_up_own_play",
)
NAMES = ("parent_logit_gap",) + STATIC + RESPONSE
CONTEXT = ("always", "clues_low", "late")
DIM = 1 + len(NAMES) * len(CONTEXT)
STATIC_INDICES = [ACTOR_FEATURES.index(s) for s in STATIC]
INDICES = {s: i for i, s in enumerate(ACTOR_FEATURES)}
CARD_INDEX = {card: i for i, card in enumerate(CARDS)}


def _training_deck(seed, i):
    digest = hashlib.sha256(f"{FORMAT}/train/{seed}/{i}".encode()).digest()
    return int.from_bytes(digest[:8], "big") | (1 << 63)


def _parent_moves(actor, view):
    x, mask = features(view, actor.anchor)
    score = actor.scores(x)
    best = int(np.argmax(np.where(mask, score, -np.inf)))
    natural = next(m for m in view["legal"] if action_id(m) == best)
    if natural["type"] != "hint" or view["final_turns"] == 1:
        return natural, []
    candidates = []
    for move in view["legal"]:
        if move["type"] != "hint":
            continue
        i = action_id(move)
        row = x[i]
        honest = any(
            row[INDICES[name]] for name in ("empty", "save_focus", "play_focus_matches", "signal_excluded")
        )
        if move != natural and (
            not honest or not (row[INDICES["play_focus_matches"]] or row[INDICES["info"]])
        ):
            continue
        candidates.append((move, np.r_[np.log1p(max(0.0, score[best] - score[i])), row[STATIC_INDICES]]))
    return natural, candidates if len(candidates) > 1 else []


def _hand_worlds(view, probabilities, num_worlds):
    """Draw physically possible complete hands from approximate slot marginals.

    A weighted random ordering per slot, without replacement, includes
    backtracking if an early slot would leave a later slot impossible. Both
    predictors receive the same random uniforms. This is a sampler over
    feasible hands, not an exact joint posterior.
    """
    copies = _public_copies(view)
    for card in view["partner"]:
        copies[_identity(card)] -= 1
    counts = np.array([copies[c] for c in CARDS])
    size = len(view["hand"])
    order = np.argsort(np.count_nonzero(probabilities, axis=1), kind="stable")
    rng = np.random.default_rng([93811, view["turn"], view["seat"]])
    worlds = []
    for _ in range(num_worlds):
        remaining = counts.copy()
        hand = [None] * size
        keys = -np.log(np.maximum(1e-15, rng.random((size, 25))))

        def assign(depth):
            if depth == size:
                return True
            i = order[depth]
            available = np.flatnonzero((probabilities[i] > 0) & (remaining > 0))
            weights = probabilities[i, available] * remaining[available] / counts[available]
            for card in available[np.argsort(keys[i, available] / weights, kind="stable")]:
                remaining[card] -= 1
                hand[i] = Card(*CARDS[card])
                if assign(depth + 1):
                    return True
                remaining[card] += 1
            return False

        if not assign(0):
            raise ValueError("No complete hand satisfies these public clues")
        # Only clue interventions are simulated. Remaining order is unused:
        # giving a clue draws zero cards, but the recipient sees the deck size.
        deck = [Card(*c) for c, n in zip(CARDS, remaining) for _ in range(n)]
        worlds.append(hand + deck)
    return worlds


def _probe(view, move, sampled, actor):
    copies = _public_copies(view)
    heights = view["fireworks"]
    ceiling = {c: next((r - 1 for r in range(h + 1, 6) if not copies[c, r]), 5) for c, h in heights.items()}
    out = np.zeros(len(RESPONSE))
    types = Counter()
    for cards in sampled:
        g = _world(view, cards)
        g.apply(move)
        next_view = g.view(g.current)
        reply = actor.choose(next_view)
        types[action_id(reply)] += 1
        kind = reply["type"]
        if kind in ("play", "discard"):
            i = reply["index"]
            color, rank = _identity(view["partner"][i])
            playable = rank == heights[color] + 1
            if kind == "play":
                out[:5] += (
                    1,
                    playable,
                    playable and rank == 5,
                    playable and any(_identity(c) == (color, rank + 1) for c in view["partner"]),
                    playable and Card(color, rank + 1) in cards[: len(view["hand"])],
                )
            else:
                lost = (
                    ceiling[color] - rank + 1
                    if heights[color] < rank <= ceiling[color] and copies[color, rank] == 1
                    else 0
                )
                out[5:8] += (1, playable, lost)
        else:
            out[8] += 1
            out[9] += any(
                getattr(c, reply["kind"]) == reply["value"] and c.rank == heights[c.color] + 1
                for c in cards[: len(view["hand"])]
            )
    return out / len(sampled), types


def _vectors(view, candidates, natural, actor, belief, modes, worlds):
    encoded, prior = encode(view)
    all_vectors = {}
    for mode in modes:
        q = belief.predict(encoded, prior) if mode == "belief" else prior
        sampled = _hand_worlds(view, q, worlds)
        absolute = []
        for move, static in candidates:
            reply_state, votes = _probe(view, move, sampled, actor)
            absolute.append((move, np.r_[static, reply_state], votes))
        ref = next(x for move, x, _ in absolute if move == natural)
        context = (True, view["clues"] <= 2, view["remaining"] <= 8)
        all_vectors[mode] = [
            (move, np.r_[1.0, *[(x - ref) * active for active in context]], votes)
            for move, x, votes in absolute
            if move != natural
        ]
    return all_vectors


class ResponseClues:
    def __init__(self, actor, belief, weights, *, mode, worlds, margin):
        self.actor, self.belief, self.weights = actor, belief, np.asarray(weights, dtype=float)
        self.mode, self.worlds, self.margin = mode, worlds, margin
        if (
            self.weights.shape != (DIM,)
            or not np.isfinite(self.weights).all()
            or mode not in ("belief", "literal")
            or not 1 <= worlds <= 32
            or not np.isfinite(margin)
            or margin < 0
        ):
            raise ValueError("Invalid clue response model")

    @classmethod
    def load(cls, path, *, margin=None, mode=None):
        with np.load(path, allow_pickle=False) as data:
            if data["format"].item() != FORMAT or tuple(data["features"]) != NAMES:
                raise ValueError("Wrong clue response checkpoint")
            actor = DistilledPolicy.load(io.BytesIO(data["actor"].tobytes()))
            belief = PragmaticBelief.load(io.BytesIO(data["belief"].tobytes()))
            m = mode or str(data["mode"].item())
            return cls(
                actor,
                belief,
                data["weights_" + m],
                mode=m,
                worlds=int(data["worlds"]),
                margin=float(data["margin"]) if margin is None else margin,
            )

    def choose(self, view):
        natural, options = _parent_moves(self.actor, view)
        if not options:
            return natural
        rows = _vectors(view, options, natural, self.actor, self.belief, (self.mode,), self.worlds)[self.mode]
        best, best_val = natural, self.margin
        for move, x, _ in rows:
            gain = float(x @ self.weights)
            if gain > best_val:
                best, best_val = move, gain
        return best


def _rollout(root, move, actor, *, fresh_world=False, final_policy=None):
    # The caller may transfer ownership of a synthetic world to this branch.
    start = root.turn
    game = root if fresh_world else deepcopy(root)
    game.apply(move)
    first = None
    while not game.over:
        if game.turn >= MAX_TURNS:
            raise RuntimeError("Continuation exceeded turn budget")
        view = game.view(game.current)
        if "beliefs" not in view:
            view["beliefs"] = hand_beliefs(view)
        reply = (
            final_policy(view)
            if final_policy is not None and view["final_turns"] == 1
            else actor.choose(view)
        )
        if first is None:
            first = action_id(reply)
        game.apply(reply)
    return game.score, game.turn - start, first


def _collect(i, *, state, seed, roots_per_deal, alternatives, worlds, empty_clues):
    actor, belief = state
    g = Game(_training_deck(seed, i), empty_clues=empty_clues)
    rng = Random(f"{FORMAT}/positions/{seed}/{i}")
    roots = []
    seen = 0
    while not g.over:
        if g.turn >= MAX_TURNS:
            raise RuntimeError("Collection exceeded turn budget")
        v = g.view(g.current)
        move, opts = _parent_moves(actor, v)
        if opts:
            seen += 1
            slot = len(roots) if len(roots) < roots_per_deal else rng.randrange(seen)
            if slot < roots_per_deal:
                other = [o for o in opts if o[0] != move]
                chosen = [next(o for o in opts if o[0] == move)] + rng.sample(
                    other, min(alternatives, len(other))
                )
                entry = deepcopy(g), move, chosen
                if slot < len(roots):
                    roots[slot] = entry
                else:
                    roots.append(entry)
        g.apply(move)
    cost = g.turn
    rows = []
    for root, ref, choices in roots:
        v = root.view(root.current)
        data = _vectors(v, choices, ref, actor, belief, ("belief", "literal"), worlds)
        for (move, x, votes), (mirror, literal, lvotes) in zip(data["belief"], data["literal"]):
            assert move == mirror
            score, steps, response = _rollout(root, move, actor)
            cost += steps
            rows.append((x, literal, score - g.score, votes[response] / worlds, lvotes[response] / worlds))
    return rows, cost, len(roots), seen


SEARCH_FORMAT = "hanabi-response-search-v1"


def _joint_worlds(view, prior, corrected, n):
    """Sample complete deals proportional to a product of per-slot likelihood corrections.

    For literal beliefs every feasible physical deal has equal weight. The
    learned version multiplies by q_i(card) / p_i(card) on each assigned slot.
    A suffix dynamic program sums the assignments of the remaining hand slots.
    """
    copies = _public_copies(view)
    for c in view["partner"]:
        copies[_identity(c)] -= 1
    pool = [j for j, card in enumerate(CARDS) for _ in range(copies[card])]
    width = len(view["hand"])
    if len(pool) != width + view["remaining"]:
        raise ValueError("Invalid public deck multiplicities")
    factor = np.divide(corrected, prior, out=np.zeros_like(prior, dtype=np.float64), where=prior > 0)
    masks = np.arange(1 << width)
    filled = [masks[(masks & (1 << i)) > 0] for i in range(width)]
    z = np.zeros((len(pool) + 1, len(masks)))
    z[-1, 0] = 1
    for j in reversed(range(len(pool))):
        z[j] = z[j + 1]
        for i, with_slot in enumerate(filled):
            z[j, with_slot] += factor[i, pool[j]] * z[j + 1, with_slot ^ (1 << i)]
    if z[0, -1] <= 0 or not np.isfinite(z[0, -1]):
        raise ValueError("No feasible weighted hand")
    tape = repr((view["turn"], view["seat"], tuple(_identity(c) for c in view["partner"]))).encode()
    seed = int.from_bytes(hashlib.sha256(tape).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(n):
        uniforms = rng.random(len(pool))
        draw_keys = rng.random(len(pool))
        assignment = [-1] * width
        mask = (1 << width) - 1
        used = set()
        for j, ident in enumerate(pool):
            if not mask:
                break
            threshold = uniforms[j] * z[j, mask]
            mass = z[j + 1, mask]
            if threshold < mass:
                continue
            available = mask
            while available:
                bit = available & -available
                i = bit.bit_length() - 1
                mass += factor[i, ident] * z[j + 1, mask ^ bit]
                if threshold < mass:
                    assignment[i] = ident
                    mask ^= bit
                    used.add(j)
                    break
                available ^= bit
        if mask:
            raise RuntimeError("Conditional hand sampler lost mass")
        draws = [pool[j] for j in np.argsort(draw_keys, kind="stable") if j not in used]
        result.append([Card(*CARDS[j]) for j in assignment + draws])
    return result


def _search_clues(view, actor, allow_discard, allow_play=False):
    x, mask = features(view, actor.anchor)
    score = actor.scores(x)
    legal = view["legal"]
    best = int(np.argmax(np.where(mask, score, -np.inf)))
    natural = next(m for m in legal if action_id(m) == best)
    if (natural["type"] == "play" and not allow_play) or (natural["type"] == "discard" and not allow_discard):
        return natural, []
    hints = []
    for m in legal:
        if m["type"] != "hint" or m == natural:
            continue
        i = action_id(m)
        row = x[i]
        informative = row[INDICES["info"]] or row[INDICES["play_focus_matches"]]
        honest = any(
            row[INDICES[k]] for k in ("empty", "save_focus", "play_focus_matches", "signal_excluded")
        )
        if honest and informative:
            hints.append((float(score[i]), m))
    hints.sort(key=lambda entry: entry[0], reverse=True)
    return natural, [m for _, m in hints]


class ResponseSearch:
    """Choose among plausible legal clues using matched synthetic terminal returns."""

    def __init__(self, original, config):
        self.fitted = original
        self.actor, self.belief = original.actor, original.belief
        self.world_belief = self.belief
        self.mode, self.margin = original.mode, config["margin"]
        self.config = config
        self.cost = Counter()
        if (
            not 0 <= config["remaining"] <= 40
            or not 1 <= config["worlds"] <= 64
            or not 2 <= config["actions"] <= 12
            or not np.isfinite(self.margin)
            or self.margin < 0
            or not np.isfinite(config["stderr"])
            or config["stderr"] < 0
        ):
            raise ValueError("Invalid search budgets or threshold")

    @classmethod
    def load(cls, path, *, mode=None, margin=None):
        with np.load(path, allow_pickle=False) as z:
            if z["format"].item() != SEARCH_FORMAT:
                raise ValueError("Unsupported search model format")
            m = ResponseClues.load(io.BytesIO(z["response"].tobytes()), mode=mode)
            config = json.loads(str(z["config"].item()))
            if margin is not None:
                config["margin"] = margin
        return cls(m, config)

    def final_action(self, view):
        from .response_value import _last

        if self.mode == "belief" and hasattr(self.world_belief, "marginals"):
            return _last(view, self.world_belief.marginals(view))
        encoded, prior = encode(view)
        q = self.belief.predict(encoded, prior) if self.mode == "belief" else prior
        return _last(view, q)

    def choose(self, view):
        cfg = self.config
        general = cfg.get("general_actions", False)
        optimized_final = cfg.get("final_play", False)
        if view["final_turns"] == 1:
            return self.final_action(view) if optimized_final else self.actor.choose(view)
        if view["remaining"] > cfg["remaining"] or (not view["clues"] and not general):
            return self.actor.choose(view)
        natural, hints = _search_clues(view, self.actor, cfg["allow_discard"])
        if (not general and not hints) or natural["type"] == "play":
            return natural
        if natural["type"] == "hint" and len(hints) >= cfg["actions"]:
            ref, options = _parent_moves(self.actor, view)
            if options:
                contrasts = _vectors(
                    view, options, ref, self.actor, self.belief, (self.mode,), self.fitted.worlds
                )[self.mode]
                values = {action_id(m): float(x @ self.fitted.weights) for m, x, _ in contrasts}
                hints.sort(key=lambda m: values.get(action_id(m), -float("inf")), reverse=True)
        encoded, prior = encode(view)
        posterior = self.world_belief.predict(encoded, prior) if self.mode == "belief" else prior
        options = hints
        if general:
            q = (
                self.world_belief.marginals(view)
                if self.mode == "belief" and hasattr(self.world_belief, "marginals")
                else posterior
            )
            # A sampled hint may be worth less than a safe play or conserving a scarce copy.
            cards = []
            playability = (q * encoded[:, :, 2]).sum(1)
            i = int(np.argmax(playability))
            minimum = 0.999999 if view["lives"] == 1 else (0.32 if view["remaining"] <= 3 else 0.65)
            option = {"type": "play", "index": i}
            if playability[i] >= minimum and option != natural:
                cards.append(option)
            if natural["type"] == "discard":
                cost = (q * encoded[:, :, 4]).sum(1)
                dead = (q * encoded[:, :, 3]).sum(1)
                original = natural["index"]
                i = int(np.argmin(cost - 0.20 * dead))
                if i != original and (cost[original] - cost[i] > 0.04 or dead[i] - dead[original] > 0.10):
                    cards.append({"type": "discard", "index": i})
            options = hints[:1] + cards + hints[1:]
        if not options:
            return natural
        moves = [natural] + options[: cfg["actions"] - 1]
        worlds = _joint_worlds(view, prior, posterior, cfg["worlds"])
        scores = np.empty((len(worlds), len(moves)))
        cost = 0
        for i, cards in enumerate(worlds):
            for j, m in enumerate(moves):
                scores[i, j], consumed, _ = _rollout(
                    _world(view, cards),
                    m,
                    self.actor,
                    fresh_world=True,
                    final_policy=self.final_action if optimized_final else None,
                )
                cost += consumed
        d = scores - scores[:, :1]
        lower = d.mean(axis=0)
        if len(worlds) > 1:
            lower -= cfg["stderr"] * d.std(axis=0, ddof=1) / np.sqrt(len(worlds))
        winner = int(np.argmax(lower))
        self.cost.update(roots=1, simulated_actions=cost, alternatives=len(moves) - 1)
        return moves[winner] if lower[winner] > self.margin else natural


def package_search(
    response,
    output,
    *,
    worlds,
    actions,
    remaining,
    margin,
    stderr,
    allow_discard,
    general_actions=False,
    final_play=False,
):
    cfg = dict(
        worlds=worlds,
        actions=actions,
        remaining=remaining,
        margin=margin,
        stderr=stderr,
        allow_discard=allow_discard,
    )
    if general_actions:
        cfg["general_actions"] = True
    if final_play:
        cfg["final_play"] = True
    ResponseSearch(ResponseClues.load(response), cfg)
    with Path(output).open("xb") as f:
        np.savez_compressed(
            f,
            format=SEARCH_FORMAT,
            config=json.dumps(cfg),
            response=np.frombuffer(Path(response).read_bytes(), dtype=np.uint8),
        )
    return cfg


def _load_parents(actor, belief):
    return DistilledPolicy.load(actor), PragmaticBelief.load(belief)


def collect(
    actor,
    belief,
    output,
    *,
    deals,
    seed,
    workers,
    roots_per_deal=5,
    alternatives=3,
    worlds=2,
    empty_clues=False,
):
    if min(deals, workers, roots_per_deal, alternatives, worlds) < 1:
        raise ValueError("Budgets must be positive")
    state = _load_parents(actor, belief)
    task = partial(
        _collect,
        state=state,
        seed=seed,
        roots_per_deal=roots_per_deal,
        alternatives=alternatives,
        worlds=worlds,
        empty_clues=empty_clues,
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    parts = []
    costs = Counter()
    manager = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    with manager as pool:
        for i, (rows, actions, roots, opportunities) in enumerate(
            map(task, range(deals)) if pool is None else pool.map(task, range(deals), chunksize=2)
        ):
            parts.extend(rows)
            costs.update(
                deals=1,
                environment_actions=actions,
                positions=roots,
                alternatives=len(rows),
                available_positions=opportunities,
            )
            if (i + 1) % 32 == 0:
                print(json.dumps(costs), flush=True)
    if not parts:
        raise ValueError("No clue choices in training data")
    x, literal, y, b_reply, l_reply = map(np.asarray, zip(*parts))
    with (output / "examples.npz").open("xb") as f:
        np.savez_compressed(
            f,
            belief=x.astype("f"),
            literal=literal.astype("f"),
            target=y,
            belief_reply=b_reply,
            literal_reply=l_reply,
        )
    config = {
        **costs,
        "seed": seed,
        "strict_clues": not empty_clues,
        "worlds": worlds,
        "roots_per_deal": roots_per_deal,
        "max_alternatives": alternatives,
        "actor_sha256": _hash(actor),
        "belief_sha256": _hash(belief),
        "reply_match_fraction_belief": float(b_reply.mean()),
        "reply_match_fraction_literal": float(l_reply.mean()),
        "source_sha256": _hash(__file__),
    }
    write_report(config, output / "data.json")
    return config


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit(data_dir, actor, belief, output, *, ridge=16.0, margin=0.25):
    data_dir = Path(data_dir)
    config = json.loads((data_dir / "data.json").read_text())
    if (
        _hash(actor) != config["actor_sha256"]
        or _hash(belief) != config["belief_sha256"]
        or not np.isfinite(ridge)
        or ridge <= 0
        or not np.isfinite(margin)
        or margin < 0
    ):
        raise ValueError("Parent hash mismatch or invalid fit parameter")
    weights = {}
    with np.load(data_dir / "examples.npz", allow_pickle=False) as data:
        y = data["target"]
        for mode in ("belief", "literal"):
            x = data[mode].astype(float)
            weights["weights_" + mode] = np.linalg.solve(x.T @ x + ridge * np.eye(DIM), x.T @ y)
    with Path(output).open("xb") as f:
        np.savez_compressed(
            f,
            format=FORMAT,
            features=NAMES,
            worlds=config["worlds"],
            mode="belief",
            actor=np.frombuffer(Path(actor).read_bytes(), np.uint8),
            margin=margin,
            ridge=ridge,
            belief=np.frombuffer(Path(belief).read_bytes(), np.uint8),
            **weights,
        )


def _evaluate(i, *, state, seed, mixed, empty_clues):
    deck, _ = deal_seeds("validation", seed, i)
    actor, candidate, control = state
    output = {}
    for model in (candidate, control):
        if isinstance(model, ResponseSearch):
            model.cost.clear()
    for label, seq in (
        ("original", (actor, actor)),
        ("belief", (candidate, candidate)),
        ("literal", (control, control)),
    ):
        orders = [seq]
        if mixed and label != "original":
            orders.extend(((seq[0], actor), (actor, seq[1])))
        results = []
        for team in orders:
            g = Game(deck, empty_clues=empty_clues)
            overrides = 0
            while not g.over:
                if g.turn >= MAX_TURNS:
                    raise RuntimeError("Evaluation exceeded turn budget")
                v = g.view(g.current)
                move = team[g.current].choose(v)
                if team[g.current] is not actor:
                    overrides += move != actor.choose(v)
                g.apply(move)
            results.append((g.score, g.end, overrides, g.turn))
        output[label] = results
    if isinstance(candidate, ResponseSearch):
        output["search_cost"] = {m.mode: dict(m.cost) for m in (candidate, control)}
    return output


def validate(model, output, *, deals, seed, workers, margin=None, mixed=False, empty_clues=False):
    with np.load(model, allow_pickle=False) as z:
        cls = ResponseSearch if z["format"].item() == SEARCH_FORMAT else ResponseClues
    candidate, control = [cls.load(model, margin=margin, mode=m) for m in ("belief", "literal")]
    task = partial(
        _evaluate,
        state=(candidate.actor, candidate, control),
        seed=seed,
        mixed=mixed,
        empty_clues=empty_clues,
    )
    manager = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    with manager as pool:
        rows = list(map(task, range(deals)) if pool is None else pool.map(task, range(deals), chunksize=2))
    summary = {}
    for key in ("original", "belief", "literal"):
        x = [r[key][0][0] for r in rows]
        reference = [r["original"][0][0] for r in rows]
        summary[key] = {
            "score": float(np.mean(x)),
            "perfect": sum(v == 25 for v in x),
            "fuse": sum(r[key][0][1] == "fuse" for r in rows),
            "overrides": sum(r[key][0][2] for r in rows),
            "vs_original": paired_lift([a - b for a, b in zip(x, reference)], f"clue-response-{seed}"),
        }
        if mixed and key != "original":
            pair = [np.mean([q[0] for q in r[key][1:]]) for r in rows]
            summary[key]["mixed_score"] = float(np.mean(pair))
            summary[key]["mixed_vs_original"] = paired_lift(
                [a - b for a, b in zip(pair, reference)], f"clue-response-{seed}"
            )
    result = {
        "split": "validation",
        "deals": deals,
        "seed": seed,
        "empty_clues": empty_clues,
        "margin": candidate.margin,
        "model_sha256": _hash(model),
        "source_sha256": _hash(__file__),
        "summary": summary,
        "belief_vs_control": paired_lift(
            [r["belief"][0][0] - r["literal"][0][0] for r in rows], f"clue-response-{seed}"
        ),
        "rows": rows,
    }
    if cls is ResponseSearch:
        result["search_cost"] = {}
        for mode in ("literal", "belief"):
            cost = Counter()
            for row in rows:
                cost.update(row["search_cost"][mode])
            result["search_cost"][mode] = dict(cost)
    write_report(result, output)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="command", required=True)
    c = modes.add_parser("collect")
    c.add_argument("--deals", type=int, required=True)
    c.add_argument("--roots-per-deal", type=int, default=5)
    c.add_argument("--alternatives", type=int, default=3)
    c.add_argument("--worlds", type=int, default=2)
    f = modes.add_parser("fit")
    f.add_argument("--data-dir", type=Path, required=True)
    f.add_argument("--ridge", type=float, default=16)
    f.add_argument("--margin", type=float, default=0.25)
    for parser in (c, f):
        for name in ("actor", "belief"):
            parser.add_argument("--" + name, type=Path, required=True)
    s = modes.add_parser("search")
    s.add_argument("--response", required=True, type=Path)
    s.add_argument("--worlds", required=True, type=int)
    s.add_argument("--actions", type=int, default=3)
    s.add_argument("--remaining", type=int, default=8)
    s.add_argument("--margin", type=float, default=0.20)
    s.add_argument("--stderr", type=float, default=0.5)
    s.add_argument("--allow-discard", action="store_true")
    s.add_argument("--general-actions", action="store_true")
    s.add_argument("--final-play", action="store_true")
    v = modes.add_parser("validate")
    v.add_argument("--deals", type=int, required=True)
    v.add_argument("--model", type=Path, required=True)
    v.add_argument("--margin", type=float)
    v.add_argument("--mixed", action="store_true")
    for parser in (c, v):
        parser.add_argument("--seed", type=int, required=True)
        parser.add_argument("--workers", type=int, default=1)
        parser.add_argument("--empty-clues", action="store_true")
    for parser in (c, v, f, s):
        parser.add_argument("--output", type=Path, required=True)
    args = vars(p.parse_args())
    print(
        json.dumps(
            {"collect": collect, "fit": fit, "validate": validate, "search": package_search}[
                args.pop("command")
            ](**args)
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
