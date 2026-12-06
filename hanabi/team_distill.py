"""Distill a mixed-partner Hanabi teacher into a portable public-view move scorer."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from contextlib import nullcontext
import hashlib
import io
import json
from pathlib import Path
from random import Random

import numpy as np

from .arena import MAX_TURNS
from .beliefs import identity_weights
from .bots import _belief, _hint_update, _probability, choose
from .distill_ranker import DistilledPolicy
from .evaluate import deal_seeds, paired_lift, write_report
from .game import COLORS, RANKS, Game
from .group_policy import _public_copies
from .learner import ACTIONS, action_id
from .literal_specialist import DIM, FEATURES as MOVE_FEATURES, Features, LiteralSpecialist, _candidates
from .partner_model import PartnerModel
from .pragmatic_belief import BASE as BELIEF_FIELDS, PragmaticBelief, encode as belief_features


FORMAT = "hanabi-team-distill-v1"
PARTNERS = ("group", "lantern", "adaptive", "specialist")
SUITE = ("self", "group", "lantern", "spark")
BASE = ("play", "discard", "hint", "slot", "play_chance", "five_chance", "dead_chance",
        "visible_spare_chance", "last_chance", "fresh", "low_tokens", "new_play", "preparation",
        "critical_touch", "information", "already_known")
HIDDEN = 32
ROUTE_CONTEXT = ("always", "group_probability", "default_conventional", "low_tokens", "under_ten",
                 "lost_fuse", "countdown")
ROUTE_WIDTH = 9 + len(ROUTE_CONTEXT) * (len(MOVE_FEATURES) + 1)
PLAY_FEATURES = (
    "literal_play", "pragmatic_play", "correction", "literal_failure_cost", "pragmatic_failure_cost",
    "five_play", "touched", "newest_touched", "oldest_touched", "chop", "signal", "signal_play",
    "slot_order", "hand_entropy", "rank_hint", "hint_five", "hint_one", "touch_count", "empty_hint",
    "clues", "one_token", "fuses", "deck", "final", "last", "team_score", "group_probability",
    "natural_clue", "natural_discard", "partner_safe_play", "new_safe_partner_play", "critical_protection",
    "natural_dead_discard", "natural_discard_loss", "best_literal_play", "best_pragmatic_play",
)
PLAY_UNITS = 48
ROUTE_UNITS = 48


def base_features(view):
    """Evaluate public action attributes. Hidden identities and partner names never enter."""
    public = _public_copies(view)
    partner = view["partner"]
    visible = Counter((c["color"], c["rank"]) for c in partner)
    unknown = {c: n - visible[c] for c, n in public.items()}
    own = ([identity_weights(s) for s in view["beliefs"]] if "beliefs" in view else
           [_belief(s, unknown) for s in view["hand"]])
    heights = view["fireworks"]
    playable = {(c, h + 1) for c, h in heights.items() if h < 5}
    dead = {(c, r) for c, r in public if r <= heights[c] or
            any(public[c, v] == 0 for v in range(heights[c] + 1, r))}
    critical = {card for card, n in public.items() if n == 1 and card not in dead}
    duplicate = {card for card in visible if public[card] > 1 and card not in dead}
    old = [_belief(c["knowledge"], public) for c in partner]
    old_prob = [_probability(b, playable.__contains__) for b in old]
    ready = any(p == 1 for p in old_prob)
    x = np.zeros((ACTIONS, len(BASE)), dtype=np.float32)
    legal = np.zeros(ACTIONS, dtype=bool)
    # Separate the proposal's safe-play and endgame eligibility from learning
    # preferences among plays, discards and clues. The final expert can override
    # this proposal with a risky play if the public rollout features support it.
    eligible = []
    for a in view["legal"]:
        i = action_id(a)
        legal[i] = True
        if a["type"] != "hint":
            slot = a["index"]
            b = own[slot]
            chance = _probability(b, playable.__contains__)
            five = _probability(b, lambda c: c[1] == 5)
            if a["type"] == "play":
                x[i, :6] = (1, 0, 0, slot / 4, chance, five)
                if chance == 1 or (view["lives"] > 1 and chance > 0 and
                                  (view["final_turns"] == 1 or
                                   (view["final_turns"] == 2 and (chance >= .5 or ready)))):
                    eligible.append((i, chance, five))
            else:
                k = view["hand"][slot]
                x[i, 1] = 1
                x[i, 4] = chance
                x[i, 6:11] = (_probability(b, dead.__contains__), _probability(b, duplicate.__contains__),
                              _probability(b, critical.__contains__), len(k["colors"]) == 5 and len(k["ranks"]) == 5,
                              view["clues"] <= 1)
            continue
        if view["final_turns"] == 1:
            continue
        x[i, 2] = 1
        for c, previous, p in zip(partner, old, old_prob):
            hit = c[a["kind"]] == a["value"]
            after = _belief(_hint_update(c["knowledge"], a, hit), public)
            if after == previous or not after:
                continue
            q = _probability(after, playable.__contains__)
            ident = c["color"], c["rank"]
            if p < 1 and q == 1:
                x[i, 11] += 1
            elif ident in playable and q > p:
                x[i, 12] += (q - p) * (.7 if ready else 1)
            elif hit and ident in critical:
                x[i, 13] += .7 if ready else 1
            x[i, 14] += 1 - len(after) / len(previous)
            x[i, 15] += p == 1
    if eligible:
        # This ties exactly as the proposal does for physically identical odds.
        maximum = max((p, five) for _, p, five in eligible)
        legal[:] = False
        legal[[i for i, p, five in eligible if (p, five) == maximum]] = True
    elif legal[5:].any():
        legal[:5] = False
    return x, legal


def _turn_rows(view, base):
    choices = _candidates(view, base)
    if not choices:
        return [], np.empty((0, DIM), dtype=np.float64)
    return [a for a, _ in choices], np.array([x for _, x in choices], dtype=np.float64)


def _bytes(path):
    return Path(path).read_bytes()


def _hash(path):
    return hashlib.sha256(_bytes(path)).hexdigest()


class TeamStudent:
    """Two move scorers routed by public action likelihoods; uses NumPy only in play."""
    def __init__(self, conventional_bytes, style, w, margin, gate, recover=2.0, *, routing=None, route_margin=.5):
        self.conventional_bytes = conventional_bytes
        self.conventional = DistilledPolicy.load(io.BytesIO(conventional_bytes))
        self.style = style
        self.classifier = PartnerModel(style["table"], .5, style["tempering"])
        self.w, self.margin, self.gate, self.recover = w, margin, gate, recover
        self.routing, self.route_margin = routing, route_margin
        self.route_net = None
        self.belief_bytes, self.belief, self.play_w, self.play_margin = None, None, None, .5

    def literal_move(self, view):
        x, legal = base_features(view)
        logits = x @ self.w["linear"] + np.tanh(x @ self.w["input"] + self.w["bias"]) @ self.w["output"]
        i = int(np.argmax(np.where(legal, logits, -np.inf)))
        base = next(a for a in view["legal"] if action_id(a) == i)
        moves, z = _turn_rows(view, base)
        if len(moves):
            returns = z @ self.w["gain"]
            j = int(np.argmax(returns))
            if returns[j] > self.margin:
                return moves[j]
        return base

    def base_move(self, view):
        threshold = self.gate if view["lives"] == 3 else self.recover
        prob = self.classifier.group_probability(view) if threshold <= 1 or self.routing is not None else 0.
        group = prob >= threshold
        if self.routing is None:
            return self.conventional.choose(view) if group else self.literal_move(view)
        conventional, literal = self.conventional.choose(view), self.literal_move(view)
        if conventional == literal:
            return literal
        z, can_switch = _route_view(view, conventional, literal, prob, group)
        select_conventional = self.route_decision(z, can_switch, group)
        return conventional if select_conventional else literal

    def route_decision(self, z, can_switch, group):
        if self.routing is None or not can_switch:
            return group
        advantage = float(z @ self.routing)
        if self.route_net is not None:
            w = self.route_net
            normalized = (z - w["mean"]) / w["scale"]
            advantage += float(np.tanh(normalized @ w["input"] + w["bias"]) @ w["out"] + w["outbias"][0])
        return advantage >= -self.route_margin if group else advantage > self.route_margin

    def choose(self, view):
        return self.adjust_play(view, self.base_move(view))

    def adjust_play(self, view, move):
        if self.play_w is None:
            return move
        ids, rows = _play_inputs(view, move, self.belief, self.classifier)
        if ids:
            w = self.play_w
            h = np.tanh(((rows-w["mean"]) / w["scale"]) @ w["input"] + w["bias"])
            values = h @ w["out"] + w["outbias"]
            i = int(np.argmax(values[:, 0]))
            if values[i, 0] > self.play_margin:
                return {"type":"play", "index":ids[i]}
        return move

    def save(self, path):
        with Path(path).open("xb") as f:
            route = {"routing": self.routing, "route_margin": self.route_margin} if self.routing is not None else {}
            if self.route_net is not None:
                route.update({"route_nn_" + k:v for k,v in self.route_net.items()})
            if self.play_w is not None:
                route.update({"play_" + k:v for k,v in self.play_w.items()})
                route.update(play_margin=self.play_margin, play_features=PLAY_FEATURES,
                             belief=np.frombuffer(self.belief_bytes,np.uint8))
            np.savez_compressed(f, format=FORMAT, columns=BASE, prior=np.frombuffer(self.conventional_bytes, np.uint8),
                                style=json.dumps(self.style), margin=self.margin, gate=self.gate, recover=self.recover,
                                **self.w, **route)

    @classmethod
    def load(cls, path, *, gate=None, recover=None, route_margin=None, play_margin=None):
        with np.load(path, allow_pickle=False) as d:
            if str(d["format"].item()) != FORMAT or tuple(d["columns"]) != BASE:
                raise ValueError("Wrong team student checkpoint")
            shapes = {"linear": (len(BASE),), "input": (len(BASE), HIDDEN), "bias": (HIDDEN,),
                      "output": (HIDDEN,), "gain": (DIM,)}
            w = {k:d[k] for k in shapes}
            if any(v.shape != shapes[k] or not np.isfinite(v).all() for k, v in w.items()):
                raise ValueError("Invalid learned move scorer")
            routing = d["routing"] if "routing" in d else None
            if routing is not None and (routing.shape != (ROUTE_WIDTH,) or not np.isfinite(routing).all()):
                raise ValueError("Invalid public routing coefficients")
            threshold = float(d["route_margin"]) if "route_margin" in d else .5
            result = cls(d["prior"].tobytes(), json.loads(str(d["style"].item())), w, float(d["margin"]),
                       float(d["gate"]) if gate is None else gate,
                       float(d["recover"]) if recover is None else recover, routing=routing,
                       route_margin=threshold if route_margin is None else route_margin)
            if "route_nn_mean" in d:
                shapes = {"mean":(ROUTE_WIDTH,), "scale":(ROUTE_WIDTH,), "input":(ROUTE_WIDTH,ROUTE_UNITS),
                          "bias":(ROUTE_UNITS,), "out":(ROUTE_UNITS,), "outbias":(1,)}
                result.route_net = {k:d["route_nn_" + k] for k in shapes}
                if (routing is None or (result.route_net["scale"] <= 0).any() or
                        any(v.shape != shapes[k] or not np.isfinite(v).all() for k,v in result.route_net.items())):
                    raise ValueError("Invalid public routing network")
            if "belief" in d:
                if tuple(d["play_features"]) != PLAY_FEATURES:
                    raise ValueError("Unknown pragmatic-play features")
                shapes = {"mean":(len(PLAY_FEATURES),),"scale":(len(PLAY_FEATURES),),
                          "input":(len(PLAY_FEATURES),PLAY_UNITS),"bias":(PLAY_UNITS,),
                          "out":(PLAY_UNITS,2),"outbias":(2,)}
                result.play_w = {k:d["play_"+k] for k in shapes}
                if any(v.shape != shapes[k] or not np.isfinite(v).all() for k,v in result.play_w.items()):
                    raise ValueError("Invalid pragmatic-play network")
                if (result.play_w["scale"] <= 0).any():
                    raise ValueError("Invalid pragmatic-play scale")
                result.belief_bytes = d["belief"].tobytes()
                result.belief = PragmaticBelief.load(io.BytesIO(result.belief_bytes))
                result.play_margin = float(d["play_margin"]) if play_margin is None else play_margin
            return result


def _game_job(job):
    path, seed, index, heldout = job
    teacher = LiteralSpecialist.load(path, mode="mixed")
    name = PARTNERS[index % len(PARTNERS)]
    # Blocks balance partner and actor seat under both rule sets (2:1 touch-required).
    empty = index // 8 % 3 == 2
    actor = index // len(PARTNERS) % 2
    low = Random(f"{FORMAT}/{seed}/{index}").getrandbits(61)
    deck = (1 << 63) | (int(heldout) << 62) | low
    g = Game(deck, empty_clues=empty)
    rows, masks, labels, zz, yy = [], [], [], [], []
    while not g.over and g.turn < MAX_TURNS:
        v = g.view(g.current)
        if g.current == actor:
            base = choose(v, "lantern")
            x, mask = base_features(v)
            label = action_id(base)
            if not mask[label]:
                raise ValueError("Public candidate mask excluded teacher proposal")
            rows.append(x)
            masks.append(mask)
            labels.append(label)
            alternatives, z = _turn_rows(v, base)
            gains = z @ np.asarray(teacher.weights)
            zz.append(z)
            yy.append(gains)
            group = v["lives"] == 3 and teacher.classifier.group_probability(v) >= teacher.group_threshold
            if group:
                move = teacher.ranker.choose(v)
            elif len(alternatives) and gains.max() > teacher.margin:
                move = alternatives[int(np.argmax(gains))]
            else:
                move = base
        else:
            move = teacher.choose(v) if name == "specialist" else choose(v, name)
        g.apply(move)
    if not g.over:
        raise RuntimeError("Distillation trajectory exceeded turn limit")
    z = np.concatenate(zz)
    y = np.concatenate(yy)
    return (np.stack(rows), np.stack(masks), np.array(labels, np.int64), z.T @ z, z.T @ y,
            len(y), g.turn, name, empty, g.score)


def _collect(data, teacher, seed, deals, workers, heldout):
    jobs = [(str(teacher), seed, i, heldout) for i in range(deals)]
    A, b = np.zeros((DIM, DIM)), np.zeros(DIM)
    labels = moves = points = 0
    profiles = Counter()
    rule_turns = Counter()
    rows, masks, ys = [], [], []
    with (ProcessPoolExecutor(workers) if workers > 1 else nullcontext()) as pool:
        for x, m, y, gram, rhs, n, turns, name, empty, score in (map(_game_job, jobs) if pool is None else pool.map(_game_job, jobs)):
            A += gram
            b += rhs
            rows.append(x)
            masks.append(m)
            ys.append(y)
            labels += n
            moves += turns
            points += score
            profiles[name] += 1
            rule_turns["empty_clues" if empty else "touch_required"] += turns
    with data.open("xb") as f:
        np.savez_compressed(f, x=np.concatenate(rows), mask=np.concatenate(masks), y=np.concatenate(ys), A=A, b=b)
    return {"deals":deals,"actions":moves,"seat_labels":sum(map(len, ys)),"alternative_values":labels,
            "mean_teacher_score":points / deals,"partner_deals":dict(profiles),"rule_actions":dict(rule_turns),
            "sha256":_hash(data)}


def collect(teacher, conventional, seed, output, *, deals=1024, heldout=96, workers=3):
    if not (1 <= workers <= 3) or min(deals, heldout) < 1:
        raise ValueError("Use positive deal budgets and 1..3 workers")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    report = {"format":FORMAT,"seed":seed,"teacher_sha256":_hash(teacher),"conventional_sha256":_hash(conventional),
              "source_sha256":_hash(__file__)}
    for name, count in (("train", deals), ("heldout", heldout)):
        report[name] = _collect(out / (name + ".npz"), teacher, seed, count, workers, name == "heldout")
        print(json.dumps({name:report[name]}), flush=True)
    write_report(report, out / "collection.json")


def fit(data, teacher, conventional, seed, output, *, device="cuda", epochs=12, batch_size=256, rate=.01):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    folder, out = Path(data), Path(output)
    report = json.loads((folder / "collection.json").read_text())
    if report["teacher_sha256"] != _hash(teacher) or report["conventional_sha256"] != _hash(conventional):
        raise ValueError("Wrong model provenance for dataset")
    out.mkdir(parents=True, exist_ok=False)
    arrays = []
    for name in ("train", "heldout"):
        path = folder / (name + ".npz")
        if _hash(path) != report[name]["sha256"]:
            raise ValueError("Collection hash mismatch")
        with np.load(path, allow_pickle=False) as d:
            arrays.append([torch.as_tensor(d[k], device=device) for k in ("x","mask","y","A","b")])
    x, m, y, gram, rhs = arrays[0]
    vx, vm, vy, vgram, vrhs = arrays[1]
    # Soft teacher labels are observed expected-score differences. Fit them
    # from sufficient statistics, without importing the teacher coefficients.
    gain = torch.linalg.solve(gram + 1e-5 * torch.eye(DIM, device=device, dtype=gram.dtype), rhs)
    params = {
        "linear":torch.zeros(len(BASE), device=device),
        "input":torch.randn(len(BASE),HIDDEN, device=device) * .15,
        "bias":torch.zeros(HIDDEN, device=device),
        "output":torch.zeros(HIDDEN, device=device),
    }
    for t in params.values():
        t.requires_grad_()
    opt = torch.optim.Adam(params.values(), lr=rate)
    def logits(xx, mask):
        scores = xx @ params["linear"] + torch.tanh(xx @ params["input"] + params["bias"]) @ params["output"]
        return scores.masked_fill(~mask, -torch.inf)
    history = []
    best = -1
    updates = 0
    for epoch in range(epochs):
        order = torch.randperm(len(y), device=device)
        for ix in order.split(batch_size):
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(logits(x[ix], m[ix]), y[ix]).backward()
            opt.step()
            updates += 1
        with torch.no_grad():
            accuracy = sum(int((logits(vx[sl], vm[sl]).argmax(1) == vy[sl]).sum()) for sl in
                           torch.arange(len(vy),device=device).split(batch_size)) / len(vy)
        history.append(accuracy)
        if accuracy > best:
            best = accuracy
            w = {k:val.detach().cpu().numpy().copy() for k,val in params.items()}
            w["gain"] = gain.cpu().numpy()
    source = LiteralSpecialist.load(teacher, mode="mixed")
    style = {"table":source.classifier.table,"tempering":source.classifier.tempering}
    model = TeamStudent(_bytes(conventional), style, w, source.margin, source.group_threshold)
    model.save(out / "final.npz")
    info = {"format":FORMAT,"device":device,"seed":seed,"epochs":epochs,"updates":updates,"rate":rate,
            "collection_sha256":_hash(folder/"collection.json"),"checkpoint_sha256":_hash(out/"final.npz"),
            "holdout_base_accuracy":history,"source_sha256":_hash(__file__)}
    write_report(info, out/"training.json")
    print(json.dumps(info))


def _paired(job):
    student_path, teacher_path, seed, index, empty, gate, recover, route_margin, play_margin = job
    student = TeamStudent.load(student_path, gate=gate, recover=recover, route_margin=route_margin, play_margin=play_margin)
    teacher = LiteralSpecialist.load(teacher_path, mode="mixed")
    deck, _ = deal_seeds("validation",seed,index)
    result = {}
    for who, model in (("teacher",teacher),("student",student)):
        for partner in SUITE:
            for seat in ((0,) if partner == "self" else (0,1)):
                g = Game(deck,empty_clues=empty)
                while not g.over and g.turn < MAX_TURNS:
                    v = g.view(g.current)
                    g.apply(model.choose(v) if partner=="self" or g.current==seat else choose(v,partner))
                if not g.over:
                    raise RuntimeError("Validation exceeded turn limit")
                result[f"{who}/{partner}/{seat}"] = [g.score,g.end,g.turn]
    return result


def evaluate(model, teacher, seed, output, *, deals=128, workers=3, empty_clues=False, gate=None, recover=None, route_margin=None, play_margin=None):
    if not 1 <= workers <= 3 or deals <= 0:
        raise ValueError("Use 1..3 workers and positive deal count")
    jobs=[(str(model),str(teacher),seed,i,empty_clues,gate,recover,route_margin,play_margin) for i in range(deals)]
    with (ProcessPoolExecutor(workers) if workers>1 else nullcontext()) as pool:
        rows=list(map(_paired,jobs) if pool is None else pool.map(_paired,jobs))
    summary={}
    for p in SUITE:
        records={}
        for who in ("teacher","student"):
            runs=[[v for key,v in row.items() if key.startswith(f"{who}/{p}/")] for row in rows]
            means=[sum(v[0] for v in group)/len(group) for group in runs]
            records[who]=means
            flat=[v for group in runs for v in group]
            summary.setdefault(p,{})[who]={"games":len(flat),"mean_score":sum(means)/deals,
                                           "fuse_outs":sum(v[1]=="fuse" for v in flat),
                                           "perfect":sum(v[0]==25 for v in flat)}
        summary[p]["paired_student_lift"]=paired_lift([a-b for a,b in zip(records["student"],records["teacher"])],
                                                     f"team-distill/{seed}/{p}")
    result={"format":FORMAT,"split":"validation","seed":seed,"deals":deals,"empty_clues":empty_clues,"gate":gate,
            "recover":recover,"route_margin":route_margin,"play_margin":play_margin,"model_sha256":_hash(model),"teacher_sha256":_hash(teacher),"source_sha256":_hash(__file__),
            "actions":sum(v[2] for row in rows for v in row.values()),"summary":summary,"rows":rows}
    write_report(result,output)
    print(json.dumps(summary), flush=True)



def _route_view(view, conventional, literal, probability, use_group):
    calc = Features(view)
    a, b = np.asarray(calc.one(conventional)), np.asarray(calc.one(literal))
    # Retain known last-fuse safety when considering a change of controller.
    alt = b if use_group else a
    normal = a if use_group else b
    can_switch = not(view["lives"] == 1 and alt[0] and not alt[7] and not(normal[0] and not normal[7]))
    context = (1, probability, use_group, view["clues"] <= 2, view["remaining"] <= 10,
               view["lives"] < 3, view["final_turns"] is not None)
    kinds = {"play":0, "discard":1, "hint":2}
    pair = np.zeros(9)
    pair[3 * kinds[conventional["type"]] + kinds[literal["type"]]] = 1.
    z = np.concatenate((pair, np.outer(context, np.r_[1., a-b]).ravel()))
    return z, can_switch


def _route_job(job):
    filename, teacher_path, seed, index, roots_per_deal = job
    actor = TeamStudent.load(filename)
    teacher = LiteralSpecialist.load(teacher_path, mode="mixed")
    styles = ("group", "lantern", "adaptive", "specialist", "self")
    name = styles[index % len(styles)]
    seat = index // len(styles) % 2
    empty = index // (2 * len(styles)) % 3 == 2
    rng = Random(f"{FORMAT}/paired-routing/{seed}/{index}")
    deck = rng.getrandbits(62) | (1 << 63)
    partner = (teacher.choose if name == "specialist" else actor.choose if name == "self" else
               lambda v: choose(v, name))
    g = Game(deck, empty_clues=empty)
    roots = []
    eligible = 0
    while not g.over and g.turn < MAX_TURNS:
        view = g.view(g.current)
        if g.current != seat:
            action = partner(view)
        else:
            probability = actor.classifier.group_probability(view)
            group = probability >= (actor.gate if view["lives"] == 3 else actor.recover)
            conventional = actor.conventional.choose(view)
            literal = actor.literal_move(view)
            different = conventional != literal
            if different:
                z, permitted = _route_view(view, conventional, literal, probability, group)
                use_conventional = actor.route_decision(z, permitted, group)
            else:
                use_conventional = group
            natural = conventional if use_conventional else literal
            action = actor.adjust_play(view, natural)
            # The first router was trained with reservoir sampling before its last-fuse filter.
            # Keep that sampling distribution for reproducing the initial, un-routed checkpoint.
            if different and action == natural and (permitted or actor.routing is None):
                eligible += 1
                j = len(roots) if len(roots) < roots_per_deal else rng.randrange(eligible)
                if j < roots_per_deal:
                    other = literal if use_conventional else conventional
                    record = (deepcopy(g), z, other, use_conventional, permitted)
                    if j == len(roots):
                        roots.append(record)
                    else:
                        roots[j] = record
        g.apply(action)
    if not g.over:
        raise RuntimeError("Routing trajectory exceeded arena turn limit")
    actions = g.turn
    rows = []
    for branch, z, alternative, usual_group, permitted in roots:
        if not permitted:
            continue
        start = branch.turn
        branch.apply(alternative)
        while not branch.over and branch.turn < MAX_TURNS:
            view = branch.view(branch.current)
            branch.apply(actor.choose(view) if branch.current == seat else partner(view))
        if not branch.over:
            raise RuntimeError("Routing counterfactual exceeded arena turn limit")
        actions += branch.turn - start
        delta = (g.score - branch.score) if usual_group else (branch.score - g.score)
        rows.append((z, delta))
    return rows, actions, g.score, name, empty


def route_collect(model, teacher, seed, output, *, deals=2048, roots_per_deal=3, workers=3, first_deal=0):
    if first_deal < 0 or not 1 <= workers <= 3 or min(deals, roots_per_deal) < 1:
        raise ValueError("Use positive budgets and 1..3 workers")
    out = Path(output)
    out.mkdir(exist_ok=False, parents=True)
    x, y, deal_ids = [], [], []
    moves = Counter()
    sampled = Counter()
    points = 0
    jobs = [(str(model), str(teacher), seed, i, roots_per_deal) for i in range(first_deal,first_deal+deals)]
    with (ProcessPoolExecutor(workers) if workers > 1 else nullcontext()) as pool:
        stream = map(_route_job, jobs) if pool is None else pool.map(_route_job, jobs)
        for i, (rows, cost, score, name, empty) in enumerate(stream,start=first_deal):
            moves["empty_clues" if empty else "touch_required"] += cost
            sampled[name] += len(rows)
            points += score
            for z, target in rows:
                x.append(z)
                y.append(target)
                deal_ids.append(i)
    with (out / "examples.npz").open("xb") as f:
        np.savez_compressed(f, x=np.stack(x).astype("f"), y=np.array(y,dtype="f"), deal=deal_ids)
    report = {"format":FORMAT,"kind":"paired-routing-deviations","deals":deals,"seed":seed,
              "roots_per_deal":roots_per_deal,"root_count":len(y),"nonzero_returns":sum(v!=0 for v in y),
              "simulator_transitions":sum(moves.values()),"rule_transitions":dict(moves),
              "partner_roots":dict(sampled),"mean_collection_score":points/deals,
              "model_sha256":_hash(model),"teacher_sha256":_hash(teacher),"source_sha256":_hash(__file__),
              "data_sha256":_hash(out/"examples.npz")}
    if first_deal:
        report["first_deal"] = first_deal
    write_report(report,out/"collection.json")
    print(json.dumps(report), flush=True)




def route_collect_sharded(model, teacher, seed, output, *, deals=2048, roots_per_deal=3, workers=3,
                          shard_size=256):
    """Commit independent deal ranges atomically and resume an interrupted run."""
    from tempfile import TemporaryDirectory
    if min(deals, shard_size, roots_per_deal) < 1 or not 1 <= workers <= 3:
        raise ValueError("Invalid sharded routing budget")
    out = Path(output)
    parts = out / "shards"
    parts.mkdir(parents=True, exist_ok=True)
    plan = {"deals": deals, "shard_size": shard_size, "roots_per_deal": roots_per_deal, "seed": seed,
            "model_sha256": _hash(model), "teacher_sha256": _hash(teacher), "source_sha256": _hash(__file__)}
    plan_file = out / "plan.json"
    if plan_file.exists():
        if json.loads(plan_file.read_text()) != plan:
            raise ValueError("Existing sharded dataset uses a different training plan")
    else:
        write_report(plan, plan_file)
    report_file = out / "collection.json"
    if report_file.exists():
        if _hash(out/"examples.npz") != json.loads(report_file.read_text())["data_sha256"]:
            raise ValueError("Invalid completed routing data")
        return
    receipts, scores = [], 0.
    features, returns, identifiers = [], [], []
    counts, styles = Counter(), Counter()
    for first in range(0, deals, shard_size):
        count = min(shard_size, deals-first)
        part = parts / f"{first:08d}"
        if not part.exists():
            with TemporaryDirectory(dir=parts, prefix=".incomplete-") as tmp:
                staging = Path(tmp) / "part"
                route_collect(model, teacher, seed, staging, deals=count, roots_per_deal=roots_per_deal,
                              workers=workers, first_deal=first)
                staging.rename(part)
        receipt_file = part / "collection.json"
        receipt = json.loads(receipt_file.read_text())
        keys = ("seed", "model_sha256", "teacher_sha256", "source_sha256", "roots_per_deal")
        if (receipt.get("first_deal", 0) != first or receipt["deals"] != count
                or any(receipt[key] != plan[key] for key in keys)
                or _hash(part/"examples.npz") != receipt["data_sha256"]):
            raise ValueError(f"Invalid routing shard at deal {first}")
        with np.load(part / "examples.npz", allow_pickle=False) as d:
            features.append(d["x"])
            returns.append(d["y"])
            identifiers.append(d["deal"])
        scores += receipt["mean_collection_score"] * count
        counts.update(receipt["rule_transitions"])
        styles.update(receipt["partner_roots"])
        receipts.append(_hash(receipt_file))
    y = np.concatenate(returns)
    with TemporaryDirectory(dir=out, prefix=".merge-") as tmp:
        merged = Path(tmp) / "examples.npz"
        with merged.open("xb") as f:
            np.savez_compressed(f, x=np.concatenate(features), y=y, deal=np.concatenate(identifiers))
        merged.replace(out / "examples.npz")
    result = {"format": FORMAT, "kind": "paired-routing-deviations", "deals": deals, "seed": seed,
              "roots_per_deal": roots_per_deal, "root_count": len(y), "nonzero_returns": int((y != 0).sum()),
              "simulator_transitions": sum(counts.values()), "rule_transitions": dict(counts),
              "partner_roots": dict(styles), "mean_collection_score": scores/deals,
              "model_sha256": plan["model_sha256"], "teacher_sha256": plan["teacher_sha256"],
              "source_sha256": plan["source_sha256"], "data_sha256": _hash(out / "examples.npz"),
              "shard_receipts_sha256": receipts}
    write_report(result, report_file)
    print(json.dumps(result), flush=True)


def route_fit(model, data, output, *, ridge=32., route_margin=.5, device="cuda"):
    import torch
    folder, out = Path(data), Path(output)
    provenance = json.loads((folder/"collection.json").read_text())
    if _hash(model) != provenance["model_sha256"] or _hash(folder/"examples.npz") != provenance["data_sha256"]:
        raise ValueError("Wrong source for routing fit")
    if not np.isfinite(ridge) or ridge <= 0 or not np.isfinite(route_margin) or route_margin < 0:
        raise ValueError("Invalid routing regularization or margin")
    with np.load(folder/"examples.npz", allow_pickle=False) as d:
        x, y = (torch.as_tensor(d[k],device=device,dtype=torch.float64) for k in ("x","y"))
        held = torch.as_tensor(d["deal"] % 11 == 10, device=device)
    if not held.any() or held.all():
        raise ValueError("Need both fitting and held-out deals")
    xt, yt = x[~held], y[~held]
    weights = torch.linalg.solve(xt.T@xt + torch.eye(ROUTE_WIDTH,device=device,dtype=xt.dtype)*ridge,xt.T@yt)
    estimate = x[held]@weights
    out.mkdir(parents=True,exist_ok=False)
    student = TeamStudent.load(model)
    student.routing = weights.cpu().numpy()
    student.route_margin = route_margin
    student.save(out/"final.npz")
    report = {"format":FORMAT,"kind":"paired-routing-fit","device":device,"ridge":ridge,"route_margin":route_margin,
              "fit_roots":len(yt),"heldout_roots":len(estimate),"heldout_mse":float(((estimate-y[held])**2).mean()),
              "heldout_zero_mse":float((y[held]**2).mean()),"source_sha256":_hash(__file__),
              "collection_sha256":_hash(folder/"collection.json"),"model_sha256":_hash(out/"final.npz")}
    write_report(report,out/"training.json")
    print(json.dumps(report))



def route_refit(model, data, output, seed, *, ridge=48., epochs=18, route_margin=.35, device="cuda"):
    """Anchor a small nonlinear continuation-value model to a ridge fit on new on-policy roots."""
    import torch
    torch.manual_seed(seed)
    folder, out = Path(data), Path(output)
    receipt = json.loads((folder/"collection.json").read_text())
    if receipt["data_sha256"] != _hash(folder/"examples.npz") or receipt["model_sha256"] != _hash(model):
        raise ValueError("Routing refit provenance mismatch")
    if min(epochs,ridge) <= 0 or route_margin < 0:
        raise ValueError("Use positive regularization and epochs, and a nonnegative routing margin")
    with np.load(folder/"examples.npz",allow_pickle=False) as d:
        x, y = [torch.as_tensor(d[k],device=device) for k in ("x","y")]
        held = torch.as_tensor(d["deal"] % 11 == 10,device=device)
    if not held.any() or held.all():
        raise ValueError("Need training and held-out roots")
    xt, yt = x[~held].double(), y[~held].double()
    linear = torch.linalg.solve(xt.T@xt + ridge*torch.eye(ROUTE_WIDTH,device=device,dtype=xt.dtype), xt.T@yt)
    base = x @ linear.float()
    mean, scale = x[~held].mean(0), x[~held].std(0).clamp_min(.10)
    # Default style is the intercept of the third context block created by _route_view.
    default_group = x[held,9 + 2*(len(MOVE_FEATURES)+1)].bool()
    def diagnostics(pred):
        change = torch.where(default_group, pred < -route_margin, pred > route_margin)
        gain = torch.where(default_group, -y[held], y[held])
        return {"mse":float((pred-y[held]).square().mean()),"changed":int(change.sum()),
                "mean_paired_return_per_root":float((gain * change).mean())}
    history = [diagnostics(base[held])]
    z = (x-mean) / scale
    net = torch.nn.Sequential(torch.nn.Linear(ROUTE_WIDTH,ROUTE_UNITS),torch.nn.Tanh(),
                              torch.nn.Linear(ROUTE_UNITS,1)).to(device)
    torch.nn.init.zeros_(net[2].weight)
    torch.nn.init.zeros_(net[2].bias)
    optim = torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.04)
    obs, residual = z[~held], (y-base)[~held]
    best_epoch, chosen = 0, None
    for epoch in range(epochs):
        for ix in torch.randperm(len(obs),device=device).split(512):
            pred = net(obs[ix]).flatten()
            loss = torch.nn.functional.mse_loss(pred,residual[ix]) + .07*pred.square().mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        with torch.no_grad():
            history.append(diagnostics(base[held] + net(z[held]).flatten()))
        if history[-1]["mse"] < history[best_epoch]["mse"]:
            best_epoch = epoch+1
            chosen = {k:v.detach().cpu().numpy().copy() for k,v in {
                "input":net[0].weight.T,"bias":net[0].bias,"out":net[2].weight.flatten(),
                "outbias":net[2].bias,"mean":mean,"scale":scale}.items()}
    student = TeamStudent.load(model)
    student.routing, student.route_margin = linear.cpu().numpy(), route_margin
    student.route_net = chosen
    out.mkdir(parents=True,exist_ok=False)
    student.save(out/"final.npz")
    report = {"format":FORMAT,"kind":"on-policy-router-refit","device":device,"seed":seed,
              "route_margin":route_margin,"ridge":ridge,"epochs":epochs,"fit_roots":len(yt),
              "heldout_roots":int(held.sum()),"updates":epochs*((len(yt)+511)//512),
              "selected_epoch":best_epoch,"validation":history,"zero_mse":float(y[held].square().mean()),
              "source_sha256":_hash(__file__),"collection_sha256":_hash(folder/"collection.json"),
              "model_sha256":_hash(out/"final.npz")}
    write_report(report,out/"training.json")
    print(json.dumps(report))


def _play_inputs(view, natural, belief, classifier):
    history = view["history"]
    if (natural["type"] == "play" or view["lives"] <= 1 or not history or
            history[-1]["type"] != "hint" or history[-1]["player"] == view["seat"]):
        return [], None
    clue = history[-1]
    x, prior = belief_features(view)
    pred = belief.predict(x, prior)
    playable = x[:, :, BELIEF_FIELDS.index("playable")]
    cost = x[:, :, BELIEF_FIELDS.index("ceiling_loss")] * (1-playable)
    lp = (prior * playable).sum(axis=1)
    gp = (pred * playable).sum(axis=1)
    touched = clue["matched"]
    ids = [i for i in range(len(lp)) if max(lp[i], gp[i]) >= (.15 if i in touched else .45)]
    if not ids:
        return [], None
    f = Features(view).one(natural)
    gprob = classifier.group_probability(view)
    known = x[:, :, BELIEF_FIELDS.index("matches_play_signal")]
    common = (
        clue["kind"]=="rank", clue["kind"]=="rank" and clue["value"]==5,
        clue["kind"]=="rank" and clue["value"]==1, len(touched)/5, not touched,
        view["clues"]/8, view["clues"]<=1, view["lives"]/3, view["remaining"]/40,
        view["final_turns"] is not None, view["final_turns"]==1, view["score"]/25, gprob,
        natural["type"]=="hint", natural["type"]=="discard", f[21], f[20], f[27], f[12], f[15], lp.max(), gp.max(),
    )
    rows = []
    for i in ids:
        voted = prior[i] * known[i]
        rows.append((
            lp[i], gp[i], gp[i]-lp[i], prior[i]@cost[i], pred[i]@cost[i],
            pred[i, 4::5] @ playable[i,4::5], i in touched, bool(touched) and i==max(touched),
            bool(touched) and i==min(touched), x[i,:,BELIEF_FIELDS.index("chop")].max(),
            x[i,:,BELIEF_FIELDS.index("has_play_signal")].max(), (voted@playable[i]) / max(voted.sum(),1e-7),
            i/4, x[i,:,BELIEF_FIELDS.index("entropy")].max(), *common))
    return ids, np.asarray(rows,dtype=np.float32)


def _play_job(job):
    filename, teacher_path, belief_path, seed, index, roots_per_deal, max_cards = job
    actor = TeamStudent.load(filename)
    if actor.play_w is not None:
        raise ValueError("Play head requires a frozen pre-play policy")
    belief = PragmaticBelief.load(belief_path)
    teacher = LiteralSpecialist.load(teacher_path, mode="mixed")
    styles = ("group","lantern","adaptive","specialist","self")
    name = styles[index % len(styles)]
    seat = index // len(styles) % 2
    empty = index // (len(styles)*2) % 3 == 2
    rng = Random(f"{FORMAT}/play-root/{seed}/{index}")
    deck = rng.getrandbits(62) | (1 << 63)
    partner = (teacher.choose if name=="specialist" else actor.choose if name=="self" else
               lambda v: choose(v,name))
    g = Game(deck,empty_clues=empty)
    roots = []
    opportunities = 0
    while not g.over and g.turn < MAX_TURNS:
        v = g.view(g.current)
        if g.current != seat:
            action = partner(v)
        else:
            action = actor.choose(v)
            ids, x = _play_inputs(v, action, belief, actor.classifier)
            if ids:
                opportunities += 1
                k = len(roots) if len(roots) < roots_per_deal else rng.randrange(opportunities)
                if k < roots_per_deal:
                    # Explore the highest-belief action and a random additional slot.
                    best = int(np.argmax(x[:,1]))
                    others = [i for i in range(len(ids)) if i != best]
                    slots = [best] + rng.sample(others, min(max_cards-1,len(others)))
                    record = (deepcopy(g), [(ids[i], x[i]) for i in slots])
                    if k == len(roots):
                        roots.append(record)
                    else:
                        roots[k] = record
        g.apply(action)
    cost = g.turn
    values = []
    for world, candidates in roots:
        for idx, features in candidates:
            branch = deepcopy(world)
            t = branch.turn
            branch.apply({"type":"play","index":idx})
            # Whether the play worked is now a public outcome, and only a training label.
            success = branch.view(branch.current)["history"][-1]["success"]
            while not branch.over and branch.turn < MAX_TURNS:
                v = branch.view(branch.current)
                branch.apply(actor.choose(v) if branch.current==seat else partner(v))
            if not branch.over:
                raise RuntimeError("Pragmatic play rollout exceeded turn limit")
            cost += branch.turn - t
            values.append((features, branch.score-g.score, int(success)))
    if not g.over:
        raise RuntimeError("Pragmatic play trajectory exceeded turn limit")
    return values,cost,len(roots),opportunities,name,empty


def play_collect(model, teacher, belief, seed, output, *, deals=4096, roots_per_deal=3, max_cards=2, workers=3):
    if not 1<=workers<=3 or min(deals, roots_per_deal, max_cards)<1:
        raise ValueError("Use positive play budgets and 1..3 workers")
    out = Path(output)
    out.mkdir(parents=True,exist_ok=False)
    jobs = [(str(model),str(teacher),str(belief),seed,i,roots_per_deal,max_cards) for i in range(deals)]
    x, ret, outcome, deal = [], [], [], []
    counts, bypartner = Counter(), Counter()
    eligible = roots = 0
    with (ProcessPoolExecutor(workers) if workers>1 else nullcontext()) as pool:
        results = map(_play_job,jobs) if pool is None else pool.map(_play_job,jobs)
        for i,(rows,cost,n,op,name,empty) in enumerate(results):
            counts["empty_clues" if empty else "touch_required"] += cost
            bypartner[name] += len(rows)
            eligible += op
            roots += n
            for features,y,worked in rows:
                x.append(features)
                ret.append(y)
                outcome.append(worked)
                deal.append(i)
    with (out/"examples.npz").open("xb") as f:
        np.savez_compressed(f,x=np.stack(x),y=np.asarray(ret,dtype="f"),
                            success=np.asarray(outcome,dtype="f"),deal=deal)
    result = {"format":FORMAT,"kind":"post-clue-play","seed":seed,"deals":deals,"roots":roots,
              "opportunities":eligible,"alternative_plays":len(x),"successes":sum(outcome),
              "positive_rollouts":sum(y>0 for y in ret),"simulator_transitions":sum(counts.values()),
              "rule_transitions":dict(counts),"partner_rollouts":dict(bypartner),"model_sha256":_hash(model),
              "teacher_sha256":_hash(teacher),"belief_sha256":_hash(belief),"data_sha256":_hash(out/"examples.npz"),
              "source_sha256":_hash(__file__)}
    write_report(result,out/"collection.json")
    print(json.dumps(result))


def play_fit(model, belief, data, output, seed, *, epochs=25, play_margin=.4, device="cuda"):
    import torch
    torch.manual_seed(seed)
    folder, out = Path(data), Path(output)
    receipt = json.loads((folder/"collection.json").read_text())
    if (receipt["data_sha256"]!=_hash(folder/"examples.npz") or receipt["model_sha256"]!=_hash(model)
            or receipt["belief_sha256"]!=_hash(belief)):
        raise ValueError("Play dataset, model or belief mismatch")
    with np.load(folder/"examples.npz",allow_pickle=False) as d:
        x,y,success = [torch.as_tensor(d[k],device=device) for k in ("x","y","success")]
        held = torch.as_tensor(d["deal"]%11==10,device=device)
    train = ~held
    mean, scale = x[train].mean(0), x[train].std(0).clamp_min(.05)
    x = ((x-mean)/scale)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1],PLAY_UNITS),torch.nn.Tanh(),torch.nn.Linear(PLAY_UNITS,2)).to(device)
    optim = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    obs, target, binary = x[train], y[train], success[train]
    best = float("inf")
    history = []
    for epoch in range(epochs):
        for ix in torch.randperm(len(obs),device=device).split(256):
            pred = net(obs[ix])
            loss = (pred[:,0]-target[ix]).square().mean()
            loss += .75 * torch.nn.functional.binary_cross_entropy_with_logits(pred[:,1],binary[ix])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        with torch.no_grad():
            val = net(x[held])
            mse = float((val[:,0]-y[held]).square().mean())
            brier = float((val[:,1].sigmoid()-success[held]).square().mean())
        history.append({"mse":mse,"play_brier":brier})
        if mse < best:
            best = mse
            weights = {k:v.detach().cpu().numpy().copy() for k,v in {
                "input":net[0].weight.T,"bias":net[0].bias,"out":net[2].weight.T,"outbias":net[2].bias,
                "mean":mean,"scale":scale}.items()}
    student = TeamStudent.load(model)
    student.play_w, student.play_margin = weights, play_margin
    student.belief_bytes = _bytes(belief)
    student.belief = PragmaticBelief.load(io.BytesIO(student.belief_bytes))
    out.mkdir(parents=True,exist_ok=False)
    student.save(out/"final.npz")
    result={"format":FORMAT,"kind":"post-clue-play-fit","seed":seed,"epochs":epochs,"device":device,
            "updates":epochs*((int(train.sum())+255)//256),"train_examples":int(train.sum()),
            "heldout_examples":int(held.sum()),"zero_mse":float(y[held].square().mean()),
            "selected_epoch":1+min(range(epochs),key=lambda i:history[i]["mse"]),"validation":history,
            "collection_sha256":_hash(folder/"collection.json"),"source_sha256":_hash(__file__),
            "model_sha256":_hash(out/"final.npz")}
    write_report(result,out/"training.json")
    print(json.dumps(result))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    c=sub.add_parser("collect")
    c.add_argument("--deals",type=int,default=1024)
    c.add_argument("--heldout",type=int,default=96)
    f=sub.add_parser("fit")
    f.add_argument("--data",type=Path,required=True)
    f.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    f.add_argument("--epochs",type=int,default=12)
    f.add_argument("--batch-size",type=int,default=256)
    f.add_argument("--rate",type=float,default=.01)
    e=sub.add_parser("evaluate")
    e.add_argument("--model",type=Path,required=True)
    e.add_argument("--deals",type=int,default=128)
    e.add_argument("--empty-clues",action="store_true")
    e.add_argument("--gate",type=float)
    e.add_argument("--recover",type=float)
    e.add_argument("--route-margin",type=float)
    e.add_argument("--play-margin",type=float)
    pc=sub.add_parser("play-collect")
    pc.add_argument("--model",type=Path,required=True)
    pc.add_argument("--belief",type=Path,required=True)
    pc.add_argument("--deals",type=int,default=4096)
    pc.add_argument("--roots-per-deal",type=int,default=3)
    pc.add_argument("--max-cards",type=int,default=2)
    pf=sub.add_parser("play-fit")
    pf.add_argument("--model",type=Path,required=True)
    pf.add_argument("--belief",type=Path,required=True)
    pf.add_argument("--data",type=Path,required=True)
    pf.add_argument("--seed",type=int,required=True)
    pf.add_argument("--epochs",type=int,default=25)
    pf.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    pf.add_argument("--play-margin",type=float,default=.4)
    pf.add_argument("--output",type=Path,required=True)
    rc=sub.add_parser("route-collect")
    rc.add_argument("--model",type=Path,required=True)
    rc.add_argument("--deals",type=int,default=2048)
    rc.add_argument("--roots-per-deal",type=int,default=3)
    rs=sub.add_parser("route-shards")
    rs.add_argument("--model",type=Path,required=True)
    rs.add_argument("--deals",type=int,default=2048)
    rs.add_argument("--roots-per-deal",type=int,default=3)
    rs.add_argument("--shard-size",type=int,default=256)
    rf=sub.add_parser("route-fit")
    rf.add_argument("--model",type=Path,required=True)
    rf.add_argument("--data",type=Path,required=True)
    rf.add_argument("--ridge",type=float,default=32)
    rf.add_argument("--route-margin",type=float,default=.5)
    rf.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    rf.add_argument("--output",type=Path,required=True)
    rr=sub.add_parser("route-refit")
    rr.add_argument("--model",type=Path,required=True)
    rr.add_argument("--data",type=Path,required=True)
    rr.add_argument("--ridge",type=float,default=48)
    rr.add_argument("--seed",type=int,required=True)
    rr.add_argument("--epochs",type=int,default=18)
    rr.add_argument("--route-margin",type=float,default=.35)
    rr.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    rr.add_argument("--output",type=Path,required=True)
    for cmd in (c,e,rc,pc,rs):
        cmd.add_argument("--workers",type=int,default=3)
    for cmd in (c,f):
        cmd.add_argument("--conventional",type=Path,required=True)
    for cmd in (c,f,e,rc,pc,rs):
        cmd.add_argument("--teacher",type=Path,required=True)
        cmd.add_argument("--seed",type=int,required=True)
        cmd.add_argument("--output",type=Path,required=True)
    args=vars(p.parse_args())
    {"collect":collect,"fit":fit,"evaluate":evaluate,"route-collect":route_collect,"route-shards":route_collect_sharded,"route-fit":route_fit,"route-refit":route_refit,"play-collect":play_collect,"play-fit":play_fit}[args.pop("cmd")](**args)


if __name__=="__main__":
    main()
