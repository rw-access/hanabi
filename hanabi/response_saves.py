"""Learn when an early clue prevents a partner discarding a last useful copy."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
import io
import json
import hashlib
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from random import Random

import numpy as np

from .arena import MAX_TURNS
from .distill_ranker import features
from .endgame import _world
from .evaluate import write_report
from .game import Game
from .group_policy import _chop, _identity, _public_copies, _replay_marks
from .learner import action_id
from .pragmatic_belief import encode
from .response_clues import INDICES, _hash, _joint_worlds, _rollout, _training_deck
from .response_receiver import ResponseTeam
from .response_value import ValueSearch, latent_features

FORMAT = "hanabi-protective-response-v1"
STACK_FORMAT = "hanabi-combined-protection-v1"
PROBE = (
    "ceiling_drop",
    "immediate_score",
    "fuse_loss",
    "tokens",
    "partner_play",
    "partner_discard",
    "partner_clue",
    "partner_discard_ceiling_loss",
    "other_ceiling_loss",
    "remaining_value",
)
STATIC = (
    "bias",
    "original_play",
    "rank",
    "save_focus",
    "play_focus",
    "painted",
    "info",
    "protected_height",
    "protects_chop",
    "other_touches",
    "tokens",
    "deck",
    "parent_gap",
)
BLOCK = STATIC + tuple("original_" + s for s in PROBE) + tuple("change_" + s for s in PROBE)
DISCARD_STATIC = (
    "bias",
    "original_chop",
    "alternative_chop",
    "original_painted",
    "alternative_painted",
    "slot_age_change",
    "original_loss",
    "change_loss",
    "change_dead",
    "change_playable",
    "change_spare",
    "late_stage",
    "parent_gap",
)
DISCARD_BLOCK = DISCARD_STATIC + BLOCK[len(STATIC) :]
CONTEXT = ("always", "original_discard", "few_tokens", "late")
DIM = len(BLOCK) * len(CONTEXT)


def _ceilings(view):
    copies = _public_copies(view)
    ceiling = {
        c: next((r - 1 for r in range(h + 1, 6) if not copies[c, r]), 5) for c, h in view["fireworks"].items()
    }
    return copies, ceiling


def _opportunities(view, ref, actor):
    if ref["type"] == "hint" or not view["clues"] or view["remaining"] < 8:
        return []
    marks = _replay_marks(view["history"])[1 - view["seat"]]
    chop = _chop(marks)
    if chop is None:
        return []
    copies, ceil = _ceilings(view)
    risk = {}
    # Consider the first two available discard slots. The older one is the conventional chop.
    unpainted = [i for i, m in enumerate(marks) if not m.painted][:2]
    for i in unpainted:
        c, r = _identity(view["partner"][i])
        if copies[c, r] == 1 and view["fireworks"][c] < r <= ceil[c]:
            risk[i] = ceil[c] - r + 1
    if not risk:
        return []
    x, mask = features(view, actor.anchor)
    logits = actor.scores(x)
    out = []
    for m in view["legal"]:
        if m["type"] != "hint":
            continue
        idx = action_id(m)
        row = x[idx]
        touched = [i for i, c in enumerate(view["partner"]) if c[m["kind"]] == m["value"]]
        protected = [i for i in touched if i in risk]
        if not protected or not any(
            row[INDICES[n]] for n in ("save_focus", "play_focus_matches", "signal_excluded")
        ):
            continue
        static = np.array(
            [
                1,
                ref["type"] == "play",
                m["kind"] == "rank",
                row[INDICES["save_focus"]],
                row[INDICES["play_focus_matches"]],
                row[INDICES["painted_touches"]],
                row[INDICES["info"]],
                sum(risk[i] for i in protected),
                chop in protected,
                len(touched) - len(protected),
                view["clues"] / 8,
                view["remaining"] / 40,
                np.log1p(max(0.0, logits[mask].max() - logits[idx])) / 5,
            ]
        )
        out.append((m, static, protected))
    return out


def _discard_options(view, ref, actor):
    if ref["type"] != "discard" or view["final_turns"] is not None:
        return []
    x, _ = features(view, actor.anchor)
    scores = actor.scores(x)
    baseline = x[action_id(ref)]
    if baseline[INDICES["certain_dead"]] or baseline[INDICES["discard_cost"]] < 0.015:
        return []
    options = []
    for move in view["legal"]:
        if move["type"] != "discard" or move == ref:
            continue
        row = x[action_id(move)]
        if row[INDICES["known_play"]] or (row[INDICES["painted"]] and row[INDICES["prob_dead"]] < 0.45):
            continue
        static = np.array(
            [
                1.0,
                baseline[INDICES["chop"]],
                row[INDICES["chop"]],
                baseline[INDICES["painted"]],
                row[INDICES["painted"]],
                (move["index"] - ref["index"]) / 4,
                0,
                0,
                0,
                0,
                0,
                view["remaining"] / 40,
                np.log1p(max(0.0, scores[action_id(ref)] - scores[action_id(move)])) / 5,
            ]
        )
        options.append((move, static, ()))
    return options


class FastTeam:
    """Use the frozen response decisions up to the final move throughout a training continuation."""

    def __init__(self, team):
        self.team = team

    def choose(self, view):
        if view["final_turns"] == 1:
            return self.team.late.final_action(view)
        baseline = self.team.actor.choose(view)
        if baseline["type"] == "hint":
            alternative = self.team.late.fitted.choose(view)
            if alternative != baseline:
                return alternative
        if view["history"] and view["history"][-1]["type"] == "hint":
            return self.team.receiver.choose(view)
        return baseline


class ProtectiveResponse:
    def __init__(self, team, value, weights, config, mode, ensemble=None):
        self.team, self.actor, self.value = team, team.actor, value
        self.fast = FastTeam(team)
        self.decision = config.get("decision", "partner")
        self.mode, self.weights, self.config = mode, np.asarray(weights), config
        if (
            self.weights.shape != (DIM,)
            or not np.isfinite(self.weights).all()
            or self.decision not in ("partner", "discard")
            or mode not in ("belief", "literal")
            or not 1 <= config["worlds"] <= 64
            or not np.isfinite(config["margin"])
            or config["margin"] < 0
        ):
            raise ValueError("Invalid early protection model")
        self.ensemble = None if ensemble is None else np.asarray(ensemble)
        if self.ensemble is not None and (
            self.ensemble.ndim != 2 or self.ensemble.shape[1] != DIM or not np.isfinite(self.ensemble).all()
        ):
            raise ValueError("Invalid protection ensemble")
        self.cost = Counter()

    @classmethod
    def load(cls, path, *, mode="belief", margin=None):
        with np.load(path, allow_pickle=False) as z:
            cfg = json.loads(str(z["config"].item()))
            schema = DISCARD_BLOCK if cfg.get("decision") == "discard" else BLOCK
            if z["format"].item() != FORMAT or tuple(z["features"]) != schema:
                raise ValueError("Wrong protective response format")
            team = ResponseTeam.load(io.BytesIO(z["team"].tobytes()), mode=mode)
            value = ValueSearch.load(io.BytesIO(z["value"].tobytes()), mode=mode).value
            limits = cfg.get("limits", {}).get(mode, {})
            cfg.update(limits)
            if margin is not None:
                cfg["margin"] = margin
            return cls(
                team, value, z[mode], cfg, mode, z["ensemble_" + mode] if "ensemble_" + mode in z else None
            )

    def _states(self, view, ref, options, worlds):
        initial_copies, initial_ceil = _ceilings(view)
        root_cap = sum(initial_ceil.values())
        outputs = []
        for move, static, protected in [(ref, None, None), *options]:
            stats = np.zeros((len(worlds), len(PROBE)))
            leaves = []
            for i, cards in enumerate(worlds):
                g = _world(view, cards)
                g.apply(move)
                hit = None
                reply_type = None
                if not g.over:
                    reply = self.fast.choose(g.view(g.current))
                    reply_type = reply["type"]
                    if reply_type == "discard":
                        hit = reply["index"]
                    g.apply(reply)
                own = g.view(g.current)
                copies, ceil = _ceilings(own)
                lost = 0
                if hit is not None:
                    c, r = _identity(view["partner"][hit])
                    if (
                        initial_copies[c, r] == 1
                        and view["fireworks"][c] < r <= initial_ceil[c]
                        and not copies[c, r]
                    ):
                        lost = initial_ceil[c] - r + 1
                stats[i, :9] = [
                    root_cap - sum(ceil.values()),
                    g.score - view["score"],
                    view["lives"] - g.lives,
                    g.clues / 8,
                    reply_type == "play",
                    reply_type == "discard",
                    reply_type == "hint",
                    lost,
                    max(0, root_cap - sum(ceil.values()) - lost),
                ]
                if g.over:
                    stats[i, -1] = g.score
                else:
                    leaves.append((i, latent_features(own, g.view(1 - g.current))))
            if leaves:
                prediction = self.value.scores(np.stack([z for _, z in leaves])).sum(-1)
                for (i, _), v in zip(leaves, prediction):
                    stats[i, -1] = v
            outputs.append(stats.mean(0))
        reference = outputs[0].copy()
        # Center the absolute value field, keeping value differences in scoreboard points.
        reference[-1] -= view["score"]
        condition = options[0][1][6] >= 0.25 if self.decision == "discard" else ref["type"] == "discard"
        ctx = (1, condition, view["clues"] <= 2, view["remaining"] <= 20)
        self.cost.update(roots=1, probes=len(worlds) * len(outputs))
        return [
            (m, np.concatenate([active * np.r_[static, reference, forecast - outputs[0]] for active in ctx]))
            for (m, static, _), forecast in zip(options, outputs[1:])
        ]

    def options(self, view, ref):
        return (_discard_options if self.decision == "discard" else _opportunities)(view, ref, self.actor)

    def responses(self, view, ref, options, mode):
        x, p = encode(view)
        q = self.team.late.belief.predict(x, p) if mode == "belief" else p
        if self.decision == "discard":
            visible = {_identity(c) for c in view["partner"]}
            from .pragmatic_belief import CARDS

            spare = np.array([c in visible for c in CARDS])
            loss = (q * x[:, :, 4]).sum(1)
            dead = (q * x[:, :, 3]).sum(1)
            playable = (q * x[:, :, 2]).sum(1)
            spare_chance = q @ spare
            base = ref["index"]
            adjusted = []
            for m, static, _ in options:
                a = static.copy()
                idx = m["index"]
                a[6:11] = (
                    loss[base],
                    loss[idx] - loss[base],
                    dead[idx] - dead[base],
                    playable[idx] - playable[base],
                    spare_chance[idx] - spare_chance[base],
                )
                adjusted.append((m, a, ()))
            options = adjusted
        worlds = _joint_worlds(view, p, q, self.config["worlds"])
        return self._states(view, ref, options, worlds)

    def choose(self, view):
        return self.choose_from(view, self.team.choose(view))

    def choose_from(self, view, ref):
        options = self.options(view, ref)
        if not options:
            return ref
        rows = self.responses(view, ref, options, self.mode)
        x = np.stack([row for _, row in rows])
        values = x @ self.weights
        if self.ensemble is not None:
            values -= self.config["uncertainty"] * (x @ self.ensemble.T).std(axis=1)
            name = (
                "change_other_ceiling_loss"
                if self.decision == "discard"
                else "change_partner_discard_ceiling_loss"
            )
            prevented = -x[:, BLOCK.index(name)]
            values = np.where(prevented >= self.config["minimum_prevented"], values, -np.inf)
        i = int(np.argmax(values))
        return rows[i][0] if values[i] > self.config["margin"] else ref


def _collect(i, *, model, control, seed, roots, alternatives):
    rng = Random(f"{FORMAT}/roots/{seed}/{i}")
    g = Game(_training_deck(seed, i))
    seen = 0
    kept = []
    while not g.over:
        if g.turn >= MAX_TURNS:
            raise RuntimeError("Protection collection exceeded turn budget")
        v = g.view(g.current)
        ref = model.fast.choose(v)
        options = model.options(v, ref)
        if options:
            seen += 1
            n = len(kept) if len(kept) < roots else rng.randrange(seen)
            if n < roots:
                entry = deepcopy(g), ref, rng.sample(options, min(len(options), alternatives))
                if n < len(kept):
                    kept[n] = entry
                else:
                    kept.append(entry)
        g.apply(ref)
    rows = []
    cost = g.turn
    for root, ref, options in kept:
        v = root.view(root.current)
        both = [m.responses(v, ref, options, m.mode) for m in (model, control)]
        for (m, x), (other, p) in zip(*both):
            assert m == other
            final, consumed, _ = _rollout(root, m, model.fast)
            cost += consumed
            rows.append((x, p, final - g.score))
    return rows, len(kept), seen, cost


def train(
    output,
    team,
    value,
    *,
    seed,
    deals,
    workers,
    worlds,
    roots,
    alternatives,
    margin,
    ridge,
    decision="partner",
):
    if min(deals, workers, worlds, roots, alternatives, ridge) <= 0:
        raise ValueError("Expected positive budgets and ridge")
    cfg = dict(worlds=worlds, margin=margin)
    if decision != "partner":
        cfg["decision"] = decision
    base = ResponseTeam.load(team)
    stack = ValueSearch.load(value).value
    m = ProtectiveResponse(base, stack, np.zeros(DIM), cfg, "belief")
    control = ProtectiveResponse(
        ResponseTeam.load(team, mode="literal"), stack, np.zeros(DIM), cfg, "literal"
    )
    task = partial(_collect, model=m, control=control, seed=seed, roots=roots, alternatives=alternatives)
    manager = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    shards = output.with_suffix(".shards")
    shards.mkdir(exist_ok=True, parents=True)
    signature = json.dumps(
        dict(
            seed=seed,
            decision=decision,
            roots=roots,
            worlds=worlds,
            alternatives=alternatives,
            team_sha256=_hash(team),
            value_sha256=_hash(value),
            source_sha256=_hash(__file__),
        ),
        sort_keys=True,
    )
    parts = []
    cost = Counter()
    with manager as pool:
        for start in range(0, deals, 32):
            stop = min(start + 32, deals)
            path = shards / f"{start:06}-{stop:06}.npz"
            if not path.exists():
                totals = Counter()
                examples = []
                indices = range(start, stop)
                for rows, n, seen, steps in (
                    map(task, indices) if pool is None else pool.map(task, indices, chunksize=2)
                ):
                    examples.extend(rows)
                    totals.update(deals=1, roots=n, opportunities=seen, targets=len(rows), actions=steps)
                if examples:
                    x, p, y = map(np.asarray, zip(*examples))
                else:
                    x = p = np.empty((0, DIM), dtype=float)
                    y = np.zeros(0)
                with NamedTemporaryFile(dir=shards, delete=False) as tmp:
                    np.savez_compressed(
                        tmp, x=x, p=p, y=y, signature=signature, cost=json.dumps(dict(totals))
                    )
                Path(tmp.name).replace(path)
            with np.load(path, allow_pickle=False) as shard:
                if shard["signature"].item() != signature:
                    raise ValueError("Protection shard belongs to a different run")
                parts.append(tuple(shard[k] for k in ("x", "p", "y")))
                cost.update(json.loads(shard["cost"].item()))
            print(json.dumps(dict(cost)), flush=True)
    x, p, y = [np.concatenate(cols) for cols in zip(*parts)]
    if not len(y):
        raise ValueError("No qualifying early protection decisions")
    weights = {}
    for label, z in (("belief", x), ("literal", p)):
        weights[label] = np.linalg.solve(z.T @ z + ridge * np.eye(DIM), z.T @ y)
    with Path(output).open("xb") as f:
        np.savez_compressed(
            f,
            format=FORMAT,
            features=DISCARD_BLOCK if decision == "discard" else BLOCK,
            config=json.dumps(cfg),
            **weights,
            team=np.frombuffer(Path(team).read_bytes(), np.uint8),
            value=np.frombuffer(Path(value).read_bytes(), np.uint8),
        )
    report = dict(
        seed=seed,
        deals=deals,
        worlds=worlds,
        roots=roots,
        alternatives=alternatives,
        ridge=ridge,
        margin=margin,
        cost=dict(cost),
        team_sha256=_hash(team),
        value_sha256=_hash(value),
        source_sha256=_hash(__file__),
        model_sha256=_hash(output),
    )
    write_report(report, Path(output).with_suffix(".json"))
    return report


def refit(model, shards, output, *, seed, bootstraps=12, ridge=40):
    """Select override thresholds using held-out blocks from the original training deals."""
    if bootstraps < 2 or ridge <= 0:
        raise ValueError("Expected multiple bootstrap fits and positive regularization")
    with np.load(model, allow_pickle=False) as z:
        checkpoint = {k: z[k] for k in z}
    cfg = json.loads(str(checkpoint["config"].item()))
    targets = []
    observations = {m: [] for m in ("belief", "literal")}
    source = None
    for path in sorted(Path(shards).glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            sig = json.loads(str(z["signature"].item()))
            if (
                sig["team_sha256"] != hashlib.sha256(checkpoint["team"].tobytes()).hexdigest()
                or sig["value_sha256"] != hashlib.sha256(checkpoint["value"].tobytes()).hexdigest()
                or sig["worlds"] != cfg["worlds"]
                or source not in (None, sig["source_sha256"])
            ):
                raise ValueError("Protection calibration uses unrelated training shards")
            source = sig["source_sha256"]
            if not len(z["y"]):
                continue
            targets.append(z["y"])
            for mode, k in (("belief", "x"), ("literal", "p")):
                observations[mode].append(z[k])
    if len(targets) < 10:
        raise ValueError("Train on at least ten independent blocks before calibration")
    rng = np.random.default_rng(seed)
    cfg["limits"] = {}
    tuning = {}
    harm = (
        "change_other_ceiling_loss"
        if cfg.get("decision") == "discard"
        else "change_partner_discard_ceiling_loss"
    )
    for mode, x in observations.items():
        # Shards group complete deals. Bootstrap sums of sufficient statistics.
        xx = np.array([z.T @ z for z in x])
        xy = np.array([z.T @ y for z, y in zip(x, targets)])
        identity = ridge * np.eye(DIM)

        def fitted(ids):
            return np.linalg.solve(xx[ids].sum(0) + identity, xy[ids].sum(0))

        def ensemble(ids):
            return np.array([fitted(rng.choice(ids, len(ids), replace=True)) for _ in range(bootstraps)])

        ids = np.arange(len(x))
        held = []
        for fold in range(5):
            fit_ids = ids[ids % 5 != fold]
            w = fitted(fit_ids)
            bags = ensemble(fit_ids)
            for idx in ids[ids % 5 == fold]:
                held.append(
                    (
                        x[idx] @ w,
                        (x[idx] @ bags.T).std(1),
                        -x[idx][:, BLOCK.index(harm)],
                        targets[idx],
                    )
                )
        trials = []
        for margin in (0.1, 0.3, 0.5):
            for uncertainty in (0.0, 0.75):
                for minimum in (0.0, 0.15, 0.5):
                    gains = [
                        np.mean(y * ((gain - uncertainty * error > margin) & (prevented >= minimum)))
                        for gain, error, prevented, y in held
                    ]
                    value = float(np.mean(gains) - np.std(gains, ddof=1) / np.sqrt(len(gains)))
                    trials.append(
                        dict(
                            value=value,
                            mean=float(np.mean(gains)),
                            margin=margin,
                            uncertainty=uncertainty,
                            minimum_prevented=minimum,
                        )
                    )
        best = max(trials, key=lambda t: t["value"])
        cfg["limits"][mode] = {k: best[k] for k in ("margin", "uncertainty", "minimum_prevented")}
        tuning[mode] = best
        checkpoint[mode] = fitted(ids)
        checkpoint["ensemble_" + mode] = ensemble(ids)
    checkpoint["config"] = json.dumps(cfg)
    with Path(output).open("xb") as f:
        np.savez_compressed(f, **checkpoint)
    report = dict(
        seed=seed,
        bootstraps=bootstraps,
        ridge=ridge,
        training_blocks=len(targets),
        objective="held-out terminal gain per candidate with abstention, minus one standard error across blocks",
        tuning=tuning,
        initial_sha256=_hash(model),
        model_sha256=_hash(output),
        source_sha256=_hash(__file__),
    )
    write_report(report, Path(output).with_suffix(".json"))
    return report


class CombinedProtection:
    def __init__(self, partner, own):
        self.partner, self.own = partner, own
        self.actor = partner.actor

    @classmethod
    def load(cls, path, *, mode="belief"):
        with np.load(path, allow_pickle=False) as z:
            if z["format"].item() != STACK_FORMAT:
                raise ValueError("Wrong combined protection format")
            return cls(
                *(ProtectiveResponse.load(io.BytesIO(z[k].tobytes()), mode=mode) for k in ("partner", "own"))
            )

    def choose(self, view):
        ref = self.partner.team.choose(view)
        saved = self.partner.choose_from(view, ref)
        return self.own.choose_from(view, ref) if saved == ref else saved


def combine(output, partner, own):
    raw = {}
    bases = []
    for name, path, decision in (("partner", partner, "partner"), ("own", own, "discard")):
        data = Path(path).read_bytes()
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            if (
                z["format"].item() != FORMAT
                or json.loads(str(z["config"].item())).get("decision", "partner") != decision
            ):
                raise ValueError("Provide one partner-clue model and one own-discard model")
            bases.append(z["team"].tobytes())
        raw[name] = np.frombuffer(data, np.uint8)
    if bases[0] != bases[1]:
        raise ValueError("Protection models must share the same underlying team")
    with Path(output).open("xb") as f:
        np.savez_compressed(f, format=STACK_FORMAT, **raw)
    return dict(partner_sha256=_hash(partner), own_sha256=_hash(own), model_sha256=_hash(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] == ["combine"]:
        for name in ("own", "partner", "output"):
            parser.add_argument("--" + name, required=True, type=Path)
        print(json.dumps(combine(**vars(parser.parse_args(sys.argv[2:])))), flush=True)
        return
    if sys.argv[1:2] == ["refit"]:
        for name in ("model", "shards", "output"):
            parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--seed", type=int, required=True)
        parser.add_argument("--bootstraps", type=int, default=12)
        parser.add_argument("--ridge", type=float, default=40)
        print(json.dumps(refit(**vars(parser.parse_args(sys.argv[2:])))), flush=True)
        return
    for name in ("output", "team", "value"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("seed", "deals"):
        parser.add_argument("--" + name, required=True, type=int)
    for name, k in (("workers", 1), ("worlds", 3), ("roots", 4), ("alternatives", 2)):
        parser.add_argument("--" + name, type=int, default=k)
    parser.add_argument("--decision", choices=("partner", "discard"), default="partner")
    parser.add_argument("--margin", type=float, default=0.4)
    parser.add_argument("--ridge", type=float, default=32)
    print(json.dumps(train(**vars(parser.parse_args()))), flush=True)


if __name__ == "__main__":
    main()
