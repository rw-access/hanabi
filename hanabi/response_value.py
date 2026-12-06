"""Learn expected terminal stacks to evaluate early clue choices in sampled worlds."""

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
from tempfile import NamedTemporaryFile

import numpy as np

from .arena import MAX_TURNS
from .distill_ranker import DistilledPolicy, features
from .endgame import _world
from .evaluate import deal_seeds, paired_lift, write_report
from .game import COLORS, RANKS, Game
from .group_policy import _chop, _identity, _known_play, _possibilities, _public_copies, _replay_marks
from .learner import action_id
from .pragmatic_belief import PragmaticBelief, encode, CARDS
from .response_clues import INDICES, _hash, _joint_worlds, _training_deck


FORMAT = "hanabi-clue-value-v1"
SUIT = ("height", "ceiling", "gap")
RANK = (
    "needed",
    "next",
    "copies",
    "in_deck",
    "own",
    "own_painted",
    "own_signal",
    "own_chop",
    "own_position",
    "other",
    "other_painted",
    "other_signal",
    "other_chop",
    "other_position",
)
GLOBAL = (
    "tokens",
    "out_of_tokens",
    "low_tokens",
    "spare_fuses",
    "one_fuse",
    "two_fuses",
    "deck",
    "half_deck",
    "last_five",
    "penultimate",
    "last",
    "score",
    "attainable",
)
INPUTS = len(SUIT) + len(RANK) * 5 + len(GLOBAL)


def latent_features(current, partner):
    """Encode the paired views of a sampled simulation or an offline training state."""
    heights = current["fireworks"]
    copies = _public_copies(current)
    ceiling = {c: next((r - 1 for r in range(heights[c] + 1, 6) if not copies[c, r]), 5) for c in COLORS}
    rank = np.zeros((5, 5, len(RANK)), dtype=np.float32)
    for j, c in enumerate(COLORS):
        for r in RANKS:
            rank[j, r - 1, :4] = (
                heights[c] < r <= ceiling[c],
                r == heights[c] + 1,
                copies[c, r] / 3,
                copies[c, r] / 3,
            )
    marks = _replay_marks(current["history"])
    playable = {(c, h + 1) for c, h in heights.items() if h < 5}
    for turn, (seat, hand) in enumerate(
        ((current["seat"], partner["partner"]), (partner["seat"], current["partner"]))
    ):
        chop = _chop(marks[seat])
        for i, (card, mark) in enumerate(zip(hand, marks[seat])):
            c, r = _identity(card)
            x = rank[COLORS.index(c), r - 1]
            x[3] -= 1 / 3
            idx = 4 + turn * 5
            x[idx] += 1
            x[idx + 1] = max(x[idx + 1], mark.painted)
            known = _known_play(_possibilities(card["knowledge"], copies), mark, playable)
            x[idx + 2] = max(x[idx + 2], known)
            x[idx + 3] = max(x[idx + 3], i == chop)
            x[idx + 4] = max(x[idx + 4], (5 - i) / 5)
    h = np.array([heights[c] for c in COLORS], dtype=np.float32)
    upper = np.array([ceiling[c] for c in COLORS], dtype=np.float32)
    gap = upper - h
    clues, lives, deck = current["clues"], current["lives"], current["remaining"]
    common = (
        clues / 8,
        not clues,
        clues <= 2,
        (lives - 1) / 2,
        lives == 1,
        lives == 2,
        deck / 40,
        deck <= 20,
        deck <= 5,
        current["final_turns"] == 2,
        current["final_turns"] == 1,
        h.sum() / 25,
        upper.sum() / 25,
    )
    return np.concatenate(
        (
            np.column_stack((h, upper, gap)) / 5,
            rank.reshape(5, -1),
            np.broadcast_to(common, (5, len(common))),
        ),
        axis=1,
    ).astype("f")


def _choices(view, actor, alternatives, can_replace_play=False):
    x, legal = features(view, actor.anchor)
    s = actor.scores(x)
    best = int(np.argmax(np.where(legal, s, -np.inf)))
    original = next(m for m in view["legal"] if action_id(m) == best)
    if original["type"] == "play" and not can_replace_play:
        return original, []
    hints, discards, plays = [], [], []
    for m in view["legal"]:
        if m == original:
            continue
        i = action_id(m)
        row = x[i]
        if m["type"] == "hint":
            honest = any(
                row[INDICES[k]] for k in ("empty", "save_focus", "play_focus_matches", "signal_excluded")
            )
            if honest and (row[INDICES["info"]] or row[INDICES["play_focus_matches"]]):
                hints.append((float(s[i]), m))
        elif m["type"] == "discard" and original["type"] == "discard":
            discards.append((row[INDICES["prob_dead"]] - row[INDICES["discard_cost"]] + 0.02 * s[i], m))
        elif m["type"] == "play":
            p = row[INDICES["prob_play"]]
            minimum = 0.999999 if view["lives"] == 1 else (0.3 if view["remaining"] <= 3 else 0.68)
            if p >= minimum:
                plays.append((float(p + 0.001 * s[i]), m))
    for options in (hints, discards, plays):
        options.sort(key=lambda pair: pair[0], reverse=True)
    head = [lst[0][1] for lst in (hints, discards, plays) if lst]
    tail = [m for _, m in hints[1:]] + [m for _, m in discards[1:]] + [m for _, m in plays[1:]]
    return original, (head + tail)[:alternatives]


def _trajectory(job, *, actor, seed, stride):
    heldout, i = job
    g = Game(_training_deck(seed + int(heldout), i))
    rng = Random(f"{FORMAT}/{seed}/{i}/{heldout}")
    trigger = rng.randrange(46) if rng.random() < 0.35 else None
    offset = rng.randrange(stride)
    rows = []
    intervened = False
    while not g.over:
        if g.turn >= MAX_TURNS:
            raise RuntimeError("Value trajectory exceeded turn budget")
        view = g.view(g.current)
        if trigger is not None and g.turn >= trigger and not intervened:
            natural, possible = _choices(view, actor, 8, can_replace_play=False)
            if possible:
                g.apply(rng.choice(possible))
                intervened = True
                continue
            move = natural
        else:
            move = actor.choose(view)
        if (trigger is None or intervened) and g.turn % stride == offset:
            rows.append(latent_features(view, g.view(1 - g.current)))
        g.apply(move)
    stack = [g.fireworks[c] if g.end != "fuse" else 0 for c in COLORS]
    return heldout, rows, stack, g.turn, intervened


def collect(output, actor, *, deals, heldout, seed, stride, workers):
    if min(deals, heldout, stride, workers) < 1:
        raise ValueError("Expected positive budgets")
    model = DistilledPolicy.load(actor)
    f = partial(_trajectory, actor=model, seed=seed, stride=stride)
    jobs = [(split, i) for split, n in ((False, deals), (True, heldout)) for i in range(n)]
    states, targets = ([], []), ([], [])
    costs = Counter()
    manager = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    with manager as pool:
        for i, (h, rows, score, turns, varied) in enumerate(
            map(f, jobs) if pool is None else pool.map(f, jobs, chunksize=6)
        ):
            states[h].extend(rows)
            targets[h].extend([score] * len(rows))
            costs.update(trajectories=1, actions=turns, positions=len(rows), interventions=int(varied))
            if (i + 1) % 256 == 0:
                print(json.dumps(costs), flush=True)
    with Path(output).open("xb") as out:
        np.savez_compressed(
            out,
            x=np.asarray(states[0], np.float16),
            y=np.asarray(targets[0], np.uint8),
            valid_x=np.asarray(states[1], np.float16),
            valid_y=np.asarray(targets[1], np.uint8),
            actor_sha256=_hash(actor),
        )
    report = dict(
        deals=deals,
        heldout=heldout,
        seed=seed,
        stride=stride,
        **costs,
        actor_sha256=_hash(actor),
        source_sha256=_hash(__file__),
        data_sha256=_hash(output),
    )
    write_report(report, Path(output).with_suffix(".json"))
    return report


class StackValue:
    """Color-equivariant learned estimate of terminal suit heights."""

    def __init__(self, weights):
        self.weights = weights
        sizes = {
            "e": (INPUTS, 64),
            "eb": (64,),
            "h": (128, 64),
            "hb": (64,),
            "v": (64, 1),
            "vb": (1,),
            "s": (64, 1),
            "sb": (1,),
        }
        if any(weights[k].shape != shape or not np.isfinite(weights[k]).all() for k, shape in sizes.items()):
            raise ValueError("Invalid stack value weights")

    def scores(self, x):
        w = self.weights
        local = np.maximum(0, x @ w["e"] + w["eb"])
        context = np.broadcast_to(local.mean(axis=-2, keepdims=True), local.shape)
        combined = np.concatenate((local, context), axis=-1)
        hidden = np.maximum(0, combined @ w["h"] + w["hb"])
        logits = (hidden @ w["v"] + w["vb"])[..., 0]
        conditional = 5 * x[..., 0] + 5 * x[..., 2] / (1 + np.exp(-np.clip(logits, -40, 40)))
        survival_logit = hidden.mean(axis=-2) @ w["s"] + w["sb"]
        survival = 1 / (1 + np.exp(-np.clip(survival_logit, -40, 40)))
        return conditional * survival


def _torch_value(device, seed, initial=None):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = nn.ModuleDict(
        dict(e=nn.Linear(INPUTS, 64), h=nn.Linear(128, 64), v=nn.Linear(64, 1), s=nn.Linear(64, 1))
    ).to(device)
    nn.init.constant_(net["s"].bias, 5.0)
    if initial is not None:
        with torch.no_grad():
            for name, layer in net.items():
                layer.weight.copy_(torch.as_tensor(initial[name].T, device=device))
                layer.bias.copy_(torch.as_tensor(initial[name + "b"], device=device))

    def scores(x):
        local = net["e"](x).relu()
        pooled = local.mean(-2, keepdim=True).expand_as(local)
        hidden = net["h"](torch.cat((local, pooled), -1)).relu()
        conditional = 5 * x[..., 0] + 5 * x[..., 2] * net["v"](hidden).squeeze(-1).sigmoid()
        return conditional * net["s"](hidden.mean(-2)).sigmoid()

    return net, scores


def _export(net):
    return {
        name + suffix: param.detach().cpu().numpy().copy()
        for name, layer in net.items()
        for suffix, param in (("", layer.weight.T), ("b", layer.bias))
    }


def fit(output, data, actor, belief, *, epochs, batch, seed, device, rate):
    import torch

    if min(epochs, batch, rate) <= 0:
        raise ValueError("Expected positive optimizer settings")
    net, scores = _torch_value(device, seed)
    with np.load(data, allow_pickle=False) as z:
        if z["actor_sha256"].item() != _hash(actor):
            raise ValueError("Value data used a different original actor")
        x, y, vx, vy = [
            torch.as_tensor(z[n], device=device, dtype=torch.float32)
            for n in ("x", "y", "valid_x", "valid_y")
        ]
    opt = torch.optim.AdamW(net.parameters(), lr=rate)
    best, weights, reference = np.inf, None, None
    history = []
    for epoch in range(epochs):
        for ids in torch.randperm(len(x), device=device).split(batch):
            delta = scores(x[ids]) - y[ids]
            loss = delta.square().mean() + 0.2 * delta.sum(1).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            d = torch.cat([scores(a) for a in vx.split(batch)]) - vy
            rmse = float(d.sum(1).square().mean().sqrt().cpu())
            history.append(rmse)
            if rmse < best:
                best = rmse
                reference = scores(vx[:64]).cpu().numpy()
                weights = _export(net)
    exported = StackValue(weights).scores(vx[:64].cpu().numpy())
    np.testing.assert_allclose(exported, reference, rtol=1e-4, atol=1e-4)
    with Path(output).open("xb") as f:
        np.savez_compressed(
            f,
            format=FORMAT,
            **weights,
            actor=np.frombuffer(Path(actor).read_bytes(), np.uint8),
            belief=np.frombuffer(Path(belief).read_bytes(), np.uint8),
        )
    report = dict(
        epochs=epochs,
        seed=seed,
        selected_epoch=int(np.argmin(history)) + 1,
        validation_rmse=history,
        export_max_abs_error=float(np.abs(exported - reference).max()),
        batch=batch,
        learning_rate=rate,
        device=device,
        data_sha256=_hash(data),
        model_sha256=_hash(output),
        actor_sha256=_hash(actor),
        belief_sha256=_hash(belief),
        source_sha256=_hash(__file__),
    )
    write_report(report, Path(output).with_suffix(".json"))
    return report


def _last(view, posterior):
    heights = view["fireworks"]
    p = posterior @ np.array([r == heights[c] + 1 for c, r in CARDS])
    best = int(np.argmax(p))
    neutral = next((m for m in view["legal"] if m["type"] != "play"), None)
    gain = p[best] - ((1 - p[best]) * view["score"] if view["lives"] == 1 else 0)
    if neutral is None or gain > 0:
        return {"type": "play", "index": best}
    return neutral


class ValueSearch:
    def __init__(self, actor, belief, value, cfg, mode):
        self.actor, self.belief, self.value, self.cfg, self.mode = actor, belief, value, cfg, mode
        self.world_belief = None
        self.cost = Counter()
        if (
            mode not in ("literal", "belief")
            or not 1 <= cfg["worlds"] <= 64
            or not 1 <= cfg["horizon"] <= 20
            or not 2 <= cfg["actions"] <= 12
            or not 0 <= cfg["remaining"] <= 40
            or not np.isfinite(cfg["margin"])
            or cfg["margin"] < 0
            or not 0 <= cfg["exact_tail"] <= 40
            or not np.isfinite(cfg["stderr"])
            or cfg["stderr"] < 0
        ):
            raise ValueError("Invalid search settings")

    @classmethod
    def load(cls, path, *, mode="belief", **overrides):
        with np.load(path, allow_pickle=False) as z:
            if z["format"].item() != FORMAT:
                raise ValueError("Wrong stack value checkpoint")
            cfg = (
                json.loads(str(z["config"].item()))
                if "config" in z
                else dict(
                    worlds=4,
                    horizon=3,
                    actions=4,
                    remaining=20,
                    margin=0.12,
                    stderr=0.4,
                    allow_play=False,
                    exact_tail=0,
                )
            )
            cfg.update(overrides)
            return cls(
                DistilledPolicy.load(io.BytesIO(z["actor"].tobytes())),
                PragmaticBelief.load(io.BytesIO(z["belief"].tobytes())),
                StackValue({k: z[k] for k in ("e", "eb", "h", "hb", "v", "vb", "s", "sb")}),
                cfg,
                mode,
            )

    def _posterior(self, view):
        encoded, p = encode(view)
        model = self.world_belief if self.world_belief is not None else self.belief
        return p, (model.predict(encoded, p) if self.mode == "belief" else p)

    def _final(self, view):
        q = self.world_belief.marginals(view) if self.world_belief is not None else self._posterior(view)[1]
        return _last(view, q)

    def choose(self, view):
        cfg = self.cfg
        if view["remaining"] > cfg["remaining"]:
            return self.actor.choose(view)
        if view["final_turns"] == 1:
            return self._final(view)
        natural, options = _choices(view, self.actor, cfg["actions"] - 1, can_replace_play=cfg["allow_play"])
        if not options:
            return natural
        prior, q = self._posterior(view)
        worlds = _joint_worlds(view, prior, q, cfg["worlds"])
        moves = [natural, *options]
        values = np.zeros((len(worlds), len(moves)))
        leaves, indices = [], []
        simulated = 0
        for i, cards in enumerate(worlds):
            for j, m in enumerate(moves):
                game = _world(view, cards)
                # Game.apply only appends to its private history and mutates fresh slots.
                game.apply(m)
                steps = 1
                while not game.over and (
                    steps < cfg["horizon"] or (cfg["exact_tail"] and len(game._deck) <= cfg["exact_tail"])
                ):
                    own = game.view(game.current)
                    if own["final_turns"] == 1:
                        action = self._final(own)
                    else:
                        action = self.actor.choose(own)
                    game.apply(action)
                    steps += 1
                    if steps >= MAX_TURNS:
                        raise RuntimeError("Search exceeded turn budget")
                simulated += steps
                if game.over:
                    values[i, j] = game.score
                else:
                    mover = game.current
                    indices.append((i, j))
                    leaves.append(latent_features(game.view(mover), game.view(1 - mover)))
        if leaves:
            v = self.value.scores(np.array(leaves)).sum(-1)
            for idx, estimate in zip(indices, v):
                values[idx] = estimate
        d = values - values[:, :1]
        lower = d.mean(0)
        if len(worlds) > 1:
            lower -= cfg["stderr"] * d.std(0, ddof=1) / np.sqrt(len(worlds))
        winner = int(np.argmax(lower))
        self.cost.update(roots=1, simulated_actions=simulated, value_leaves=len(leaves))
        return moves[winner] if lower[winner] > cfg["margin"] else natural


def configure(model, output, **cfg):
    ValueSearch.load(model, **cfg)
    with np.load(model, allow_pickle=False) as z, Path(output).open("xb") as f:
        weights = {k: z[k] for k in z if k != "config"}
        np.savez_compressed(f, config=json.dumps(cfg), **weights)
    return cfg


def _test_game(i, *, model, seed):
    deck, _ = deal_seeds("validation", seed, i)
    actor = model["belief"].actor
    results = {}
    for label, policy in (("original", actor), *model.items()):
        g = Game(deck)
        changed = 0
        if label != "original":
            policy.cost.clear()
        while not g.over:
            if g.turn >= MAX_TURNS:
                raise RuntimeError("Evaluation exceeded turn budget")
            v = g.view(g.current)
            a = policy.choose(v)
            if label != "original":
                changed += a != actor.choose(v)
            g.apply(a)
        results[label] = dict(
            score=g.score, end=g.end, changed=changed, cost={} if label == "original" else dict(policy.cost)
        )
    return results


def validate(model, output, *, seed, deals, workers):
    if min(deals, workers) < 1:
        raise ValueError("Expected positive budgets")
    state = {m: ValueSearch.load(model, mode=m) for m in ("belief", "literal")}
    task = partial(_test_game, model=state, seed=seed)
    manager = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    with manager as pool:
        rows = list(map(task, range(deals)) if pool is None else pool.map(task, range(deals), chunksize=2))
    summary = {}
    for m in ("original", "belief", "literal"):
        costs = Counter()
        for r in rows:
            costs.update(r[m]["cost"])
        summary[m] = dict(
            score=sum(r[m]["score"] for r in rows) / deals,
            perfect=sum(r[m]["score"] == 25 for r in rows),
            fuse=sum(r[m]["end"] == "fuse" for r in rows),
            changed=sum(r[m]["changed"] for r in rows),
            cost=dict(costs),
            vs_original=paired_lift([r[m]["score"] - r["original"]["score"] for r in rows], str(seed)),
        )
    report = dict(
        split="validation",
        seed=seed,
        deals=deals,
        summary=summary,
        rows=rows,
        model_sha256=_hash(model),
        source_sha256=_hash(__file__),
        config=state["belief"].cfg,
        belief_vs_literal=paired_lift(
            [r["belief"]["score"] - r["literal"]["score"] for r in rows], str(seed)
        ),
    )
    write_report(report, output)
    return summary


def _leaf_branch(root, move, actor, horizon):
    game = deepcopy(root)
    game.apply(move)
    consumed = 1
    while consumed < horizon and not game.over:
        game.apply(actor.choose(game.view(game.current)))
        consumed += 1
    terminal = game.over
    v = game.view(game.current)
    representation = latent_features(v, game.view(1 - game.current))
    while not game.over:
        if game.turn >= MAX_TURNS:
            raise RuntimeError("Paired continuation exceeded turn budget")
        game.apply(actor.choose(game.view(game.current)))
        consumed += 1
    heights = [game.fireworks[c] if game.end != "fuse" else 0 for c in COLORS]
    return representation, terminal, heights, consumed


def _paired_deal(i, *, actor, seed, roots, horizon, remaining, alternatives):
    g = Game(_training_deck(seed, i))
    rng = Random(f"{FORMAT}/relative/{seed}/{i}")
    selected = []
    seen = 0
    while not g.over:
        if g.turn >= MAX_TURNS:
            raise RuntimeError("Paired collection exceeded turn budget")
        v = g.view(g.current)
        if 3 <= v["remaining"] <= remaining:
            ref, moves = _choices(v, actor, 6)
        else:
            ref, moves = actor.choose(v), []
        if moves:
            seen += 1
            n = len(selected) if len(selected) < roots else rng.randrange(seen)
            if n < roots:
                options = rng.sample(moves, min(len(moves), alternatives))
                entry = (deepcopy(g), ref, options)
                if n < len(selected):
                    selected[n] = entry
                else:
                    selected.append(entry)
        g.apply(ref)
    output = []
    cost = g.turn
    for root, ref, moves in selected:
        a, t, y, steps = _leaf_branch(root, ref, actor, horizon)
        cost += steps
        for m in moves:
            z, u, yy, steps = _leaf_branch(root, m, actor, horizon)
            cost += steps
            output.append(((a, z), (t, u), (y, yy)))
    return output, cost


def pairs(output, actor, *, deals, heldout, seed, workers, roots, horizon, remaining, alternatives):
    if min(deals, heldout, workers, roots, horizon, remaining, alternatives) < 1:
        raise ValueError("Expected positive paired budgets")
    model = DistilledPolicy.load(actor)
    saved = {}
    costs = Counter()
    manager = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    with manager as pool:
        for split, count, deck in (("train", deals, seed), ("valid", heldout, seed + 1)):
            task = partial(
                _paired_deal,
                actor=model,
                seed=deck,
                roots=roots,
                horizon=horizon,
                remaining=remaining,
                alternatives=alternatives,
            )
            shards = Path(output).with_suffix(".shards")
            shards.mkdir(parents=True, exist_ok=True)
            signature = json.dumps(
                dict(
                    seed=deck,
                    roots=roots,
                    horizon=horizon,
                    remaining=remaining,
                    alternatives=alternatives,
                    actor=_hash(actor),
                    source=_hash(__file__),
                ),
                sort_keys=True,
            )
            parts = []
            for start in range(0, count, 64):
                stop = min(count, start + 64)
                shard = shards / f"{split}-{start:06}-{stop:06}.npz"
                if not shard.exists():
                    items = []
                    local = Counter()
                    indices = range(start, stop)
                    for rows, actions in (
                        map(task, indices) if pool is None else pool.map(task, indices, chunksize=2)
                    ):
                        items.extend(rows)
                        local.update(deals=1, actions=actions, pairs=len(rows))
                    if items:
                        x, t, y = zip(*items)
                    else:
                        x = np.zeros((0, 2, 5, INPUTS))
                        t = np.zeros((0, 2))
                        y = np.zeros((0, 2, 5))
                    with NamedTemporaryFile(dir=shards, delete=False) as tmp:
                        np.savez_compressed(
                            tmp,
                            x=np.asarray(x, np.float16),
                            terminal=np.asarray(t, bool),
                            y=np.asarray(y, np.uint8),
                            cost=json.dumps(dict(local)),
                            signature=signature,
                        )
                    Path(tmp.name).replace(shard)
                with np.load(shard, allow_pickle=False) as z:
                    if z["signature"].item() != signature:
                        raise ValueError("Paired leaf shard belongs to a different run")
                    costs.update(json.loads(z["cost"].item()))
                    parts.append(tuple(z[k] for k in ("x", "terminal", "y")))
                print(json.dumps(dict(costs)), flush=True)
            for name, tensors in zip(("x", "terminal", "y"), zip(*parts)):
                saved[split + "_" + name] = np.concatenate(tensors)
            if not len(saved[split + "_x"]):
                raise ValueError("No paired continuation choices")
    with Path(output).open("xb") as f:
        np.savez_compressed(f, actor_sha256=_hash(actor), **saved)
    report = dict(
        deals=deals,
        heldout=heldout,
        seed=seed,
        roots=roots,
        horizon=horizon,
        remaining=remaining,
        alternatives=alternatives,
        cost=dict(costs),
        actor_sha256=_hash(actor),
        source_sha256=_hash(__file__),
        data_sha256=_hash(output),
    )
    write_report(report, Path(output).with_suffix(".json"))
    return report


def refine(output, model, data, *, seed, epochs, batch, rate, device):
    import torch

    if min(epochs, batch, rate) <= 0:
        raise ValueError("Expected positive refinement settings")
    original = ValueSearch.load(model)
    net, scores = _torch_value(device, seed, original.value.weights)
    with np.load(model, allow_pickle=False) as z:
        actor, belief = z["actor"], z["belief"]
    import hashlib

    with np.load(data, allow_pickle=False) as z:
        if z["actor_sha256"].item() != hashlib.sha256(actor.tobytes()).hexdigest():
            raise ValueError("Original policy and paired trajectories disagree")
        train, valid = [
            [
                torch.as_tensor(z[split + "_" + k], dtype=torch.bool if k == "terminal" else torch.float32)
                for k in ("x", "terminal", "y")
            ]
            for split in ("train", "valid")
        ]

    def errors(dataset, ids):
        x, terminal, y = [a[ids].to(device) for a in dataset]
        forecast = torch.where(terminal[:, :, None], y, scores(x))
        absolute = forecast - y
        relative = absolute[:, 1] - absolute[:, 0]
        return absolute, relative

    def measurement():
        with torch.no_grad():
            rel = torch.cat([errors(valid, g)[1] for g in torch.arange(len(valid[0])).split(batch)])
            return float(rel.sum(-1).square().mean().sqrt().cpu())

    history = [measurement()]
    best = history[0]
    weights = original.value.weights
    opt = torch.optim.AdamW(net.parameters(), lr=rate)
    for epoch in range(epochs):
        for ids in torch.randperm(len(train[0])).split(batch):
            absolute, relative = errors(train, ids)
            loss = (
                relative.sum(-1).square().mean()
                + relative.square().mean()
                + 0.15 * absolute.sum(-1).square().mean()
                + 0.15 * absolute.square().mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        result = measurement()
        history.append(result)
        if result < best:
            best = result
            weights = _export(net)
        print(json.dumps(dict(epoch=epoch + 1, validation_paired_rmse=result)), flush=True)
    StackValue(weights)
    with Path(output).open("xb") as f:
        np.savez_compressed(f, format=FORMAT, actor=actor, belief=belief, **weights)
    report = dict(
        seed=seed,
        epochs=epochs,
        batch=batch,
        rate=rate,
        selected_epoch=int(np.argmin(history)),
        validation_paired_rmse=history,
        initial_sha256=_hash(model),
        data_sha256=_hash(data),
        source_sha256=_hash(__file__),
        model_sha256=_hash(output),
    )
    write_report(report, Path(output).with_suffix(".json"))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c, f, s, v = (sub.add_parser(n) for n in ("collect", "fit", "configure", "validate"))
    paired = sub.add_parser("pairs")
    refined = sub.add_parser("refine")
    for name in ("deals", "seed"):
        paired.add_argument("--" + name, type=int, required=True)
    for name, default in (
        ("heldout", 128),
        ("roots", 5),
        ("workers", 1),
        ("horizon", 3),
        ("remaining", 28),
        ("alternatives", 2),
    ):
        paired.add_argument("--" + name, type=int, default=default)
    for name in ("actor", "output"):
        paired.add_argument("--" + name, type=Path, required=True)
    for name in ("model", "data", "output"):
        refined.add_argument("--" + name, type=Path, required=True)
    refined.add_argument("--seed", type=int, required=True)
    refined.add_argument("--epochs", type=int, default=12)
    refined.add_argument("--batch", type=int, default=256)
    refined.add_argument("--rate", type=float, default=0.0005)
    refined.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for parser in (c, f, s, v):
        parser.add_argument("--output", type=Path, required=True)
    for parser in (c, f):
        parser.add_argument("--actor", type=Path, required=True)
    for parser in (s, v):
        parser.add_argument("--model", type=Path, required=True)
    for parser in (c, v):
        parser.add_argument("--workers", type=int, default=1)
        parser.add_argument("--deals", type=int, required=True)
    for parser in (c, f, v):
        parser.add_argument("--seed", type=int, required=True)
    c.add_argument("--stride", type=int, default=3)
    c.add_argument("--heldout", type=int, default=192)
    f.add_argument("--data", type=Path, required=True)
    f.add_argument("--belief", type=Path, required=True)
    f.add_argument("--epochs", type=int, default=25)
    f.add_argument("--batch", type=int, default=256)
    f.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    f.add_argument("--rate", type=float, default=0.002)
    s.add_argument("--worlds", type=int, default=4)
    s.add_argument("--horizon", type=int, default=4)
    s.add_argument("--actions", type=int, default=4)
    s.add_argument("--remaining", type=int, default=20)
    s.add_argument("--margin", type=float, default=0.12)
    s.add_argument("--stderr", type=float, default=0.4)
    s.add_argument("--allow-play", action="store_true")
    s.add_argument("--exact-tail", type=int, default=2)
    args = vars(p.parse_args())
    print(
        json.dumps(
            {
                "collect": collect,
                "fit": fit,
                "configure": configure,
                "validate": validate,
                "pairs": pairs,
                "refine": refine,
            }[args.pop("command")](**args)
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
