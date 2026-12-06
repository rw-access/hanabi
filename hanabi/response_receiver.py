"""Learn how to answer a clue by replaying its sender's choice on feasible hands."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
import io
import json
from pathlib import Path
from random import Random

import numpy as np

from .arena import MAX_TURNS
from .distill_ranker import DistilledPolicy, features
from .endgame import _world
from .evaluate import deal_seeds, paired_lift, write_report
from .game import COLORS, RANKS, Game
from .learner import action_id
from .pragmatic_belief import CARDS, PragmaticBelief, encode
from .response_clues import CARD_INDEX, INDICES, _hash, _joint_worlds, _rollout, _training_deck


FORMAT = "hanabi-clue-receiver-v1"
MODES = ("literal", "prior", "inverse")
IDENTITY = ("playable", "dead", "ceiling_loss", "playable_five", "successor_visible")
CONTEXT = ("always", "one_life", "late", "last", "no_tokens")
BASE = (
    "bias",
    "parent_gap",
    "play",
    "discard",
    "original_play",
    "original_discard",
    "new_touched",
    "reference_touched",
    "known_play",
    "reference_known_play",
    "slot_age",
)
BLOCK = BASE + tuple(
    k + "_" + f for k in ("play", "discard", "reference_play", "reference_discard") for f in IDENTITY
)
DIM = len(BLOCK) * len(CONTEXT)


def _pre_clue(view):
    """Recover the clue giver's public board just before their turn.

    Prior knowledge for the receiving hand is found by replaying public
    exclusions and slot removals. The clue changed no card or stack.
    """
    history = view["history"]
    if not history or history[-1]["type"] != "hint" or history[-1]["player"] == view["seat"]:
        raise ValueError("Expected a clue directed at this seat")

    def fresh():
        return {"colors": list(COLORS), "ranks": list(RANKS)}

    hand = [fresh() for _ in range(5)]
    remaining = 40
    for e in history[:-1]:
        if e["type"] == "hint":
            if e["player"] == view["seat"]:
                continue
            k = "colors" if e["kind"] == "color" else "ranks"
            for i, slot in enumerate(hand):
                slot[k] = [v for v in slot[k] if (v == e["value"]) == (i in e["matched"])]
        else:
            if e["player"] == view["seat"]:
                hand.pop(e["index"])
                if remaining:
                    hand.append(fresh())
            remaining = max(0, remaining - 1)
    before = {
        **view,
        "legal": [],
        "hand": hand,
        "clues": view["clues"] + 1,
        "current": 1 - view["seat"],
        "turn": view["turn"] - 1,
        "history": history[:-1],
        "final_turns": None if view["final_turns"] is None else view["final_turns"] + 1,
    }
    before.pop("beliefs", None)
    return before


def _inversion(view, actor, prior, corrected, worlds, temperature):
    """Update slot odds by how likely this sender was to choose the observed clue.

    Particle updates estimate a likelihood ratio relative to their proposal.
    Four prior pseudo-observations regularize rare cards and preserve support.
    """
    before = _pre_clue(view)
    observed = action_id(view["history"][-1])
    draws = _joint_worlds(view, prior, corrected, worlds)
    weights = []
    cards = []
    for draw in draws:
        sender = _world(before, draw).view(before["current"])
        x, legal = features(sender, actor.anchor)
        scores = actor.scores(x)
        if not legal[observed]:
            raise ValueError("The observed clue must be legal in every compatible hand")
        delta = (scores - scores[legal].max()) / temperature
        p = np.exp(delta[legal])
        # The stochastic component allows for differences in a sender's behavior.
        weights.append(0.02 + 0.98 * np.exp(delta[observed]) / p.sum())
        cards.append([CARD_INDEX[(c.color, c.rank)] for c in draw[: len(prior)]])
    weights = np.asarray(weights, dtype=float)
    weights /= weights.sum()
    slots = np.arange(len(prior))
    base = 4 * corrected.astype(float)
    updated = base.copy()
    for row, weight in zip(cards, weights):
        base[slots, row] += 1
        updated[slots, row] += weight * worlds
    odds = np.divide(updated, base, out=np.ones_like(base), where=base > 0)
    result = corrected * odds
    result /= result.sum(axis=1, keepdims=True)
    return result


def _attributed(view, encoded):
    # Encoded identity fields are gated by literal possibility per slot.
    attributes = np.zeros((*encoded.shape[:2], len(IDENTITY)))
    attributes[:, :, :3] = encoded[:, :, 2:5]
    attributes[:, :, 3] = attributes[:, :, 0] * np.array([r == 5 for _, r in CARDS])
    visible = {(c["color"], c["rank"]) for c in view["partner"]}
    attributes[:, :, 4] = attributes[:, :, 0] * np.array([(c, r + 1) in visible for c, r in CARDS])
    return attributes


def _natural(actor, view):
    x, mask = features(view, actor.anchor)
    score = actor.scores(x)
    best = int(np.argmax(np.where(mask, score, -np.inf)))
    return next(m for m in view["legal"] if action_id(m) == best), x, score


def _candidates(view, ref, x, score, prior, attrs, alternatives):
    # Use literal probabilities for the candidate set shared by all ablations.
    ap = np.sum(attrs[:, :, 0] * prior, axis=1)
    ranked = []
    for m in view["legal"]:
        if m == ref or m["type"] == "hint":
            continue
        i = m["index"]
        if m["type"] == "play":
            # A literal-safe alternative remains eligible even on the last fuse.
            if (ap[i] < 0.15 and not x[action_id(m), INDICES["known_play"]]) or (
                view["lives"] == 1 and (prior[i] @ attrs[i, :, 0]) < 0.99999
            ):
                continue
            preference = min(1.0, ap[i]) - 0.3 * x[action_id(m), INDICES["known_play"]]
        elif ref["type"] == "discard":
            preference = 0.3 + np.dot(prior[i], attrs[i, :, 1] - attrs[i, :, 2] / 5.0)
        else:
            continue
        ranked.append((float(preference), float(score[action_id(m)]), m))
    ranked.sort(key=lambda e: e[:2], reverse=True)
    return [m for _, _, m in ranked[:alternatives]]


def _row(view, move, ref, x, score, attributes):
    idx, original = action_id(move), action_id(ref)
    touched = view["history"][-1]["matched"]
    k, kr = move["type"], ref["type"]
    ri = ref.get("index")
    base = [
        1.0,
        np.log1p(max(0.0, score[original] - score[idx])) / 5,
        k == "play",
        k == "discard",
        kr == "play",
        kr == "discard",
        move["index"] in touched,
        ri in touched,
        x[idx, INDICES["known_play"]],
        x[original, INDICES["known_play"]],
        move["index"] / 4,
    ]
    zeros = np.zeros(len(IDENTITY))
    options = (
        attributes[move["index"]] if k == "play" else zeros,
        attributes[move["index"]] if k == "discard" else zeros,
        attributes[ri] if kr == "play" else zeros,
        attributes[ri] if kr == "discard" else zeros,
    )
    feat = np.concatenate((base, *options))
    context = (
        1,
        view["lives"] == 1,
        view["remaining"] <= 10,
        view["final_turns"] is not None,
        not view["clues"],
    )
    return np.concatenate([v * feat for v in context])


class Receiver:
    def __init__(self, actor, belief, weights, config, mode):
        self.actor, self.belief, self.mode, self.config = actor, belief, mode, config
        self.weights = np.asarray(weights, dtype=float)
        self.margin = config["margin"]
        if (
            self.weights.shape != (DIM,)
            or not np.isfinite(self.weights).all()
            or mode not in MODES
            or not 1 <= config["alternatives"] <= 10
            or not 1 <= config["worlds"] <= 128
            or not np.isfinite(config["temperature"])
            or config["temperature"] <= 0
            or not np.isfinite(self.margin)
            or self.margin < 0
        ):
            raise ValueError("Invalid receiver model")

    @classmethod
    def load(cls, path, mode="inverse", margin=None):
        with np.load(path, allow_pickle=False) as z:
            if z["format"].item() != FORMAT or tuple(z["features"]) != BLOCK:
                raise ValueError("Wrong clue receiver format")
            cfg = json.loads(str(z["config"].item()))
            if margin is not None:
                cfg["margin"] = margin
            return cls(
                DistilledPolicy.load(io.BytesIO(z["actor"].tobytes())),
                PragmaticBelief.load(io.BytesIO(z["belief"].tobytes())),
                z[mode],
                cfg,
                mode,
            )

    def positions(self, view):
        ref, x, score = _natural(self.actor, view)
        if not view["history"] or view["history"][-1]["type"] != "hint":
            return ref, None
        encoded, prior = encode(view)
        corrected = self.belief.predict(encoded, prior) if self.mode != "literal" else prior
        attrs = _attributed(view, encoded)
        # Every alternative and response feature is available from the acting seat.
        options = _candidates(view, ref, x, score, prior, attrs, self.config["alternatives"])
        return ref, (options, x, score, prior, corrected, attrs) if options else None

    def contrasts(self, view, ref, state, mode):
        moves, x, score, prior, corrected, attrs = state
        q = {"prior": corrected, "literal": prior}.get(mode)
        if q is None:
            q = _inversion(
                view, self.actor, prior, corrected, self.config["worlds"], self.config["temperature"]
            )
        expected = np.einsum("ij,ijk->ik", q, attrs)
        return [(m, _row(view, m, ref, x, score, expected)) for m in moves], q

    def choose(self, view):
        ref, state = self.positions(view)
        if not state:
            return ref
        rows, _ = self.contrasts(view, ref, state, self.mode)
        top = self.margin
        choice = ref
        for m, row in rows:
            gain = row @ self.weights
            if gain > top:
                choice, top = m, gain
        return choice


def _collect(i, *, model, cfg, seed):
    g = Game(_training_deck(seed, i))
    rng = Random(f"{FORMAT}/{seed}/{i}")
    root = []
    seen = 0
    while not g.over:
        if g.turn >= MAX_TURNS:
            raise RuntimeError("Collection exceeded turn budget")
        v = g.view(g.current)
        move, state = model.positions(v)
        if state:
            seen += 1
            n = len(root) if len(root) < cfg["roots"] else rng.randrange(seen)
            if n < cfg["roots"]:
                entry = deepcopy(g), move, state
                if n < len(root):
                    root[n] = entry
                else:
                    root.append(entry)
        g.apply(move)
    rows, targets, scores = [], [], []
    actions = g.turn
    for gg, move, state in root:
        v = gg.view(gg.current)
        contrasts, probabilities = zip(*(model.contrasts(v, move, state, mode) for mode in MODES))
        # Private labels are consumed only after the decision inputs have been fixed.
        actual = np.array([CARD_INDEX[(c["color"], c["rank"])] for c in gg.training_hand(gg.current)])
        scores.append(
            [float(-np.log(np.maximum(1e-12, p[np.arange(len(p)), actual])).mean()) for p in probabilities]
        )
        for choices in zip(*contrasts):
            option = choices[0][0]
            assert all(m == option for m, _ in choices)
            y, cost, _ = _rollout(gg, option, model.actor)
            actions += cost
            rows.append([row for _, row in choices])
            targets.append(y - g.score)
    return rows, targets, scores, actions


def train(
    actor, belief, output, *, deals, seed, roots, alternatives, worlds, temperature, margin, ridge, workers
):
    cfg = dict(roots=roots, alternatives=alternatives, worlds=worlds, temperature=temperature, margin=margin)
    if min(deals, workers, roots, ridge) <= 0:
        raise ValueError("Expected positive budgets and regularization")
    model = Receiver(DistilledPolicy.load(actor), PragmaticBelief.load(belief), np.zeros(DIM), cfg, "inverse")
    task = partial(_collect, model=model, cfg=cfg, seed=seed)
    chunks, labels, metrics = [], [], []
    cost = 0
    manager = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    with manager as pool:
        for i, (rows, y, crossentropy, actions) in enumerate(
            map(task, range(deals)) if pool is None else pool.map(task, range(deals), chunksize=2)
        ):
            chunks.extend(rows)
            labels.extend(y)
            metrics.extend(crossentropy)
            cost += actions
            if (i + 1) % 64 == 0:
                print(
                    json.dumps(dict(deals=i + 1, positions=len(metrics), targets=len(labels), actions=cost)),
                    flush=True,
                )
    if not labels:
        raise ValueError("No eligible responses")
    x, y = np.asarray(chunks), np.asarray(labels)
    weights = {}
    for j, mode in enumerate(MODES):
        z = x[:, j, :]
        weights[mode] = np.linalg.solve(z.T @ z + ridge * np.eye(DIM), z.T @ y)
    with Path(output).open("xb") as f:
        np.savez_compressed(
            f,
            format=FORMAT,
            features=BLOCK,
            config=json.dumps(cfg),
            **weights,
            actor=np.frombuffer(Path(actor).read_bytes(), np.uint8),
            belief=np.frombuffer(Path(belief).read_bytes(), np.uint8),
        )
    report = dict(
        deals=deals,
        seed=seed,
        ridge=ridge,
        config=cfg,
        positions=len(metrics),
        targets=len(y),
        actions=cost,
        nll_by_mode=dict(zip(MODES, np.mean(metrics, axis=0))),
        source_sha256=_hash(__file__),
        actor_sha256=_hash(actor),
        belief_sha256=_hash(belief),
        model_sha256=_hash(output),
    )
    write_report(report, Path(output).with_suffix(".json"))
    return report


def _eval(i, *, models, seed, mixed):
    deck, _ = deal_seeds("validation", seed, i)
    actor = models[MODES[0]].actor
    rows = {}
    for label, candidate in (("original", actor), *models.items()):
        rows[label] = []
        teams = [(candidate, candidate)]
        if mixed and candidate is not actor:
            teams += [(candidate, actor), (actor, candidate)]
        for team in teams:
            g = Game(deck)
            changed = 0
            while not g.over:
                if g.turn >= MAX_TURNS:
                    raise RuntimeError("Evaluation exceeded turn budget")
                v = g.view(g.current)
                m = team[g.current].choose(v)
                if team[g.current] is not actor:
                    changed += m != actor.choose(v)
                g.apply(m)
            rows[label].append([g.score, g.end, changed])
    return rows


def validate(model, output, *, deals, seed, workers, margin=None, mixed=False):
    if min(deals, workers) <= 0:
        raise ValueError("Expected positive budgets")
    models = {mode: Receiver.load(model, mode, margin) for mode in MODES}
    task = partial(_eval, models=models, seed=seed, mixed=mixed)
    manager = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    with manager as pool:
        rows = list(map(task, range(deals)) if pool is None else pool.map(task, range(deals), chunksize=2))
    summary = {}
    for label in ("original", *MODES):
        scores = np.array([r[label][0][0] for r in rows])
        original = np.array([r["original"][0][0] for r in rows])
        result = dict(
            score=float(scores.mean()),
            perfect=int((scores == 25).sum()),
            fuse=sum(r[label][0][1] == "fuse" for r in rows),
            overrides=sum(r[label][0][2] for r in rows),
            vs_original=paired_lift(scores - original, str(seed)),
        )
        if mixed and label != "original":
            result["mixed_vs_original"] = paired_lift(
                [np.mean([r[label][k][0] for k in (1, 2)]) - r["original"][0][0] for r in rows], str(seed)
            )
        summary[label] = result
    report = dict(
        split="validation",
        deals=deals,
        seed=seed,
        margin=models["inverse"].margin,
        mixed=mixed,
        summary=summary,
        inverse_vs_prior=paired_lift([r["inverse"][0][0] - r["prior"][0][0] for r in rows], str(seed)),
        rows=rows,
        model_sha256=_hash(model),
        source_sha256=_hash(__file__),
    )
    write_report(report, output)
    return summary


TEAM_FORMAT = "hanabi-combined-clue-response-v1"


class ResponseTeam:
    """Use the trained sender and receiver decisions together with bounded clue search."""

    def __init__(self, late, receiver, value=None, early_clues=True, final_play=True, prefer_trained=False):
        self.late = late
        self.receiver = receiver
        self.actor = late.actor
        self.value = value
        self.early_clues = early_clues
        self.final_play = final_play
        self.final_belief = None
        self.prefer_trained = prefer_trained

    @classmethod
    def load(cls, path, *, mode="belief"):
        from .response_clues import ResponseSearch
        from .response_value import ValueSearch

        if mode not in ("belief", "literal"):
            raise ValueError("Choose belief or literal")
        with np.load(path, allow_pickle=False) as z:
            if z["format"].item() != TEAM_FORMAT:
                raise ValueError("Wrong combined response format")
            late = ResponseSearch.load(io.BytesIO(z["late"].tobytes()), mode=mode)
            receiver = Receiver.load(
                io.BytesIO(z["receiver"].tobytes()), mode="prior" if mode == "belief" else "literal"
            )
            value = ValueSearch.load(io.BytesIO(z["value"].tobytes()), mode=mode) if "value" in z else None
            return cls(
                late,
                receiver,
                value,
                bool(z["early_clues"].item()),
                bool(z["final_play"].item()),
                bool(z["prefer_trained"].item()) if "prefer_trained" in z else False,
            )

    def choose(self, view):
        from .response_value import _last

        original = self.actor.choose(view)
        if self.final_play and view["final_turns"] == 1:
            if self.final_belief is not None:
                return _last(view, self.final_belief.marginals(view))
            encoded, prior = encode(view)
            q = self.late.belief.predict(encoded, prior) if self.late.mode == "belief" else prior
            return _last(view, q)
        if view["remaining"] <= self.late.config["remaining"]:
            alternative = self.late.choose(view)
        elif self.value is not None and view["remaining"] <= self.value.cfg["remaining"]:
            if self.prefer_trained:
                if self.early_clues and original["type"] == "hint":
                    trained = self.late.fitted.choose(view)
                    if trained != original:
                        return trained
                if view["history"] and view["history"][-1]["type"] == "hint":
                    trained = self.receiver.choose(view)
                    if trained != original:
                        return trained
            alternative = self.value.choose(view)
        elif self.early_clues and original["type"] == "hint":
            alternative = self.late.fitted.choose(view)
        else:
            alternative = original
        if alternative != original:
            return alternative
        if view["history"] and view["history"][-1]["type"] == "hint":
            return self.receiver.choose(view)
        return original


def compose(output, late, receiver, value=None, early_clues=True, final_play=True, prefer_trained=False):
    with np.load(late, allow_pickle=False) as search:
        with np.load(io.BytesIO(search["response"].tobytes()), allow_pickle=False) as source:
            actor = source["actor"].tobytes()
            belief = source["belief"].tobytes()
    parents = dict(late=late, receiver=receiver)
    if value is not None:
        parents["value"] = value
    for path in (receiver, value):
        if path is None:
            continue
        with np.load(path, allow_pickle=False) as z:
            if actor != z["actor"].tobytes() or belief != z["belief"].tobytes():
                raise ValueError("Policies must have the same frozen original actor and belief")
    with Path(output).open("xb") as f:
        np.savez_compressed(
            f,
            format=TEAM_FORMAT,
            early_clues=early_clues,
            final_play=final_play,
            **({"prefer_trained": True} if prefer_trained else {}),
            **{k: np.frombuffer(Path(v).read_bytes(), np.uint8) for k, v in parents.items()},
        )
    return {
        "model_sha256": _hash(output),
        "early_clues": early_clues,
        "final_play": final_play,
        "prefer_trained": prefer_trained,
        "parents": {k: _hash(v) for k, v in parents.items()},
    }


def _contest(i, *, policies, actor, seed, trace=None):
    deck, _ = deal_seeds("validation", seed, i)
    row = {"index": i, "deck": deck}
    for name, policy in (("original", actor), *policies.items()):
        searches = [policy]
        seen = set()
        counters = []
        # Wrappers retain diagnostic counters for their own probes and nested late search.
        while searches:
            model = searches.pop()
            if model is None or id(model) in seen:
                continue
            seen.add(id(model))
            if hasattr(model, "cost"):
                counters.append(model.cost)
            if isinstance(model, ResponseTeam):
                searches.extend((model.late, model.value))
            elif hasattr(model, "team"):
                searches.append(model.team)
            elif hasattr(model, "parent"):
                searches.append(model.parent)
            elif hasattr(model, "partner") and hasattr(model, "own"):
                searches.extend((model.partner, model.own))
        for counter in counters:
            counter.clear()
        g = Game(deck)
        tape = None
        if name == trace:
            from .accelerated import COLORS as REPLAY_COLORS, move_id

            draw = g.initial_draw_order()
            order = draw[:10:2] + draw[1:10:2] + draw[10:]
            tape = dict(
                deck=[(REPLAY_COLORS.index(c["color"]), c["rank"] - 1) for c in order],
                moves=[],
                masks=[],
                scores=[],
            )
        changed = 0
        while not g.over:
            if g.turn >= MAX_TURNS:
                raise RuntimeError("Qualification exceeded turn limit")
            v = g.view(g.current)
            m = policy.choose(v)
            if policy is not actor:
                changed += m != actor.choose(v)
            if tape is not None:
                tape["moves"].append(move_id(m))
                tape["masks"].append(sum(1 << move_id(a) for a in v["legal"]))
            g.apply(m)
            if tape is not None:
                tape["scores"].append(g.score)
        if tape is not None:
            row["_trace"] = tape
        cost = Counter()
        for counter in counters:
            cost.update(counter)
        row[name] = dict(score=g.score, end=g.end, overrides=changed, turns=g.turn, search_cost=dict(cost))
    return row


def compare(output, candidate, deals, seed, workers, literal=False, shard_size=0, trace=None):
    from .response_clues import SEARCH_FORMAT, ResponseSearch
    from .response_value import FORMAT as VALUE_FORMAT, ValueSearch

    from .joint_response import TEAM_FORMAT as JOINT_FORMAT, JointResponse
    from .response_risk import FORMAT as RISK_FORMAT, RiskDiscard
    from .response_saves import FORMAT as SAVE_FORMAT, STACK_FORMAT, ProtectiveResponse, CombinedProtection

    policies, hashes = {}, {}
    for raw in candidate:
        name, path = raw.split("=", 1)
        if not name or name in ("index", "deck", "original", "_trace") or name in policies:
            raise ValueError("Give each candidate a unique label")
        with np.load(path, allow_pickle=False) as z:
            cls = {
                TEAM_FORMAT: ResponseTeam,
                SEARCH_FORMAT: ResponseSearch,
                VALUE_FORMAT: ValueSearch,
                JOINT_FORMAT: JointResponse,
                SAVE_FORMAT: ProtectiveResponse,
                STACK_FORMAT: CombinedProtection,
                RISK_FORMAT: RiskDiscard,
            }[str(z["format"].item())]
        for mode in ("belief", "literal") if literal else ("belief",):
            key = name if mode == "belief" else name + "-literal"
            policies[key] = cls.load(path, mode=mode)
            hashes[key] = _hash(path)
    if min(deals, workers) < 1 or not policies:
        raise ValueError("Expected candidates and positive budgets")
    actor = next(iter(policies.values())).actor
    if trace is not None and trace not in (*policies, "original"):
        raise ValueError("Trace must name a participating policy")
    task = partial(_contest, policies=policies, actor=actor, seed=seed, trace=trace)
    manager = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    if shard_size < 0:
        raise ValueError("Invalid qualification shard size")
    dependencies = [
        "response_receiver.py",
        "response_clues.py",
        "response_value.py",
        "joint_response.py",
        "response_saves.py",
        "response_risk.py",
    ]
    if trace is not None:
        dependencies.append("accelerated.py")
    sources = {name: _hash(Path(__file__).with_name(name)) for name in dependencies}
    parts_dir = Path(output).with_suffix(".parts") if shard_size else None
    if parts_dir:
        parts_dir.mkdir(exist_ok=True, parents=True)
    rows = []
    with manager as pool:
        for start in range(0, deals, shard_size or deals):
            stop = min(deals, start + (shard_size or deals))
            path = parts_dir / f"{start:06}-{stop:06}.json" if parts_dir else None
            if path and path.exists():
                record = json.loads(path.read_text())
                if (
                    record["models"] != hashes
                    or record["seed"] != seed
                    or record.get("trace") != trace
                    or record.get("sources") != sources
                    or len(record["rows"]) != stop - start
                ):
                    raise ValueError("Qualification shard belongs to a different run")
                batch = record["rows"]
            else:
                indices = range(start, stop)
                batch = list(map(task, indices) if pool is None else pool.map(task, indices, chunksize=2))
                if path:
                    write_report(
                        dict(models=hashes, seed=seed, trace=trace, sources=sources, rows=batch), path
                    )
            rows.extend(batch)
            if path:
                print(json.dumps(dict(completed=len(rows), deals=deals)), flush=True)
    summary = {}
    for name in ("original", *policies):
        score = [r[name]["score"] for r in rows]
        result = dict(
            score=sum(score) / deals,
            perfect=sum(s == 25 for s in score),
            fuse=sum(r[name]["end"] == "fuse" for r in rows),
            overrides=sum(r[name]["overrides"] for r in rows),
            vs_original=paired_lift([s - r["original"]["score"] for s, r in zip(score, rows)], str(seed)),
        )
        if name + "-literal" in policies:
            result["vs_literal"] = paired_lift(
                [s - r[name + "-literal"]["score"] for s, r in zip(score, rows)], str(seed)
            )
        search_cost = Counter()
        for row in rows:
            search_cost.update(row[name]["search_cost"])
        if search_cost:
            result["search_cost"] = dict(search_cost)
        summary[name] = result
    trace_receipt = {}
    if trace is not None:
        tapes = [r.pop("_trace") for r in rows]
        lengths = np.array([len(t["moves"]) for t in tapes], np.int32)
        shape = (len(tapes), int(lengths.max()))
        moves = np.full(shape, 20, np.uint8)
        masks = np.zeros(shape, np.uint32)
        scores = np.zeros(shape, np.int8)
        for i, (t, n) in enumerate(zip(tapes, lengths)):
            moves[i, :n], masks[i, :n], scores[i, :n] = t["moves"], t["masks"], t["scores"]
        trace_path = Path(output).with_suffix(".trace.npz")
        with trace_path.open("wb") as f:
            np.savez_compressed(
                f,
                decks=np.array([t["deck"] for t in tapes], np.int8),
                moves=moves,
                masks=masks,
                scores=scores,
                lengths=lengths,
            )
        trace_receipt = dict(policy=trace, sha256=_hash(trace_path), moves=int(lengths.sum()))
    write_report(
        dict(
            split="validation",
            deals=deals,
            seed=seed,
            strict_clues=True,
            model_sha256=hashes,
            replay=trace_receipt,
            source_sha256=sources,
            summary=summary,
            rows=rows,
        ),
        output,
    )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("compose")
    comp = commands.add_parser("compare")
    for name in ("output", "late", "receiver", "value"):
        pack.add_argument("--" + name, type=Path, required=name != "value")
    pack.add_argument("--prefer-trained", action="store_true")
    pack.add_argument("--early-clues", action=argparse.BooleanOptionalAction, default=True)
    pack.add_argument("--final-play", action=argparse.BooleanOptionalAction, default=True)
    comp.add_argument("--candidate", action="append", required=True)
    comp.add_argument("--literal", action="store_true")
    comp.add_argument("--shard-size", type=int, default=0)
    comp.add_argument("--trace")
    comp.add_argument("--output", type=Path, required=True)
    comp.add_argument("--workers", type=int, default=1)
    comp.add_argument("--deals", type=int, required=True)
    comp.add_argument("--seed", type=int, required=True)
    t = commands.add_parser("train")
    v = commands.add_parser("validate")
    for parser in (t, v):
        parser.add_argument("--output", required=True, type=Path)
        parser.add_argument("--deals", required=True, type=int)
        parser.add_argument("--seed", required=True, type=int)
        parser.add_argument("--workers", type=int, default=1)
        parser.add_argument("--margin", type=float, default=0.25 if parser is t else None)
    for name in ("actor", "belief"):
        t.add_argument("--" + name, required=True, type=Path)
    t.add_argument("--roots", type=int, default=8)
    t.add_argument("--alternatives", type=int, default=3)
    t.add_argument("--worlds", type=int, default=12)
    t.add_argument("--temperature", type=float, default=3.0)
    t.add_argument("--ridge", type=float, default=32.0)
    v.add_argument("--model", required=True, type=Path)
    v.add_argument("--mixed", action="store_true")
    args = vars(p.parse_args())
    print(
        json.dumps(
            {"train": train, "validate": validate, "compose": compose, "compare": compare}[
                args.pop("command")
            ](**args)
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
