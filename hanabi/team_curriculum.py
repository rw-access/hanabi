"""Fit a mixed-partner action improvement on difficult synthetic Lantern and Spark games."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np

from .arena import MAX_TURNS
from .bots import choose
from .evaluate import deal_seeds, paired_lift, write_report
from .game import Game
from .literal_specialist import Features, FEATURES as MOVE_FIELDS
from .team_distill import TeamStudent

FORMAT = "hanabi-mixed-curriculum-v1"
STYLES = ("lantern",) * 4 + ("spark",) * 4 + ("group", "self")
TYPES = ("play", "discard", "hint")
RESPONSE = (
    "known_play", "privately_certain_play", "best_legal_play_odds", "best_bad_play_odds",
    "certain_five", "best_slot_playable", "best_slot_odds", "best_slot_five",
    "ready_successor", "certain_successor", "partially_known_successor", "own_successor",
)
CONTEXT = (
    "clues", "lives", "deck", "score", "group_style_probability", "empty_clues", "received_hint",
    "recent_rank_hint", "late_game", "countdown", "one_clue", "spare_fuse_lost",
)
ATTRIBUTES = MOVE_FIELDS + RESPONSE
COLUMNS = (tuple("natural_" + k for k in ATTRIBUTES) + tuple("difference_" + k for k in ATTRIBUTES) +
           CONTEXT + ("frozen_literal_gain",))
WIDTH = 64


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _eligible(view, natural, confidence):
    return (natural["type"] != "play" and len(view["history"]) >= 3 and
            view["final_turns"] != 1 and confidence < .72)


def _response(calc, move):
    """Estimate what a visible partner card communicates under its public clue constraints."""
    view = calc.view
    heights = view["fireworks"]
    opts = calc.old
    if move["type"] == "hint":
        key = int(move["kind"] == "rank")
        opts = [tuple(c for c in choices if (c[key] == move["value"]) == (actual[key] == move["value"]))
                for actual, choices in zip(calc.partner, opts)]
    probs = [calc.metrics(choices) for choices in opts]
    true = [actual in calc.playable for actual in calc.partner]
    best = max(range(len(probs)), key=lambda i: (probs[i][0], calc.partner[i][1] == 5, -i))
    out = np.zeros(len(RESPONSE))
    for i, ((color, rank), (p, certain, private)) in enumerate(zip(calc.partner, probs)):
        if not true[i]:
            out[3] = max(out[3], p)
            continue
        out[0] = max(out[0], certain)
        out[1] = max(out[1], private)
        out[2] = max(out[2], p)
        out[4] = max(out[4], (rank == 5) * private)
        ready = max(private, p**3)
        if rank < 5:
            successor = color, rank + 1
            own = max((slot.get(successor, 0.) for slot in calc.own), default=0.)
            out[11] = max(out[11], ready * own)
            for j, actual in enumerate(calc.partner):
                if i == j or actual != successor:
                    continue
                out[8] = max(out[8], ready)
                after = [r == (rank + 1 if c == color else heights[c] + 1) for c, r in opts[j]]
                weights = [calc.receiver_copies[c] for c in opts[j]]
                out[9] = max(out[9], ready * all(after))
                out[10] = max(out[10], ready * sum(w for w, hit in zip(weights,after) if hit)/sum(weights))
    out[5:8] = (true[best], probs[best][0], int(true[best] and calc.partner[best][1] == 5))
    return out


def alternatives(view, natural, parent, confidence):
    """Build a small public menu with learned literal value and visible two-card progress."""
    if not _eligible(view, natural, confidence):
        return [], None
    calc = Features(view)
    baseline = np.asarray(calc.one(natural))
    reference = np.r_[baseline, _response(calc, natural)]
    late = view["remaining"] <= 10
    countdown = view["final_turns"] is not None
    last = view["history"][-1]
    context = (view["clues"]/8, view["lives"]/3, view["remaining"]/40, view["score"]/25,
               confidence, bool(view.get("empty_clues")), last["type"] == "hint",
               last.get("kind") == "rank", late, countdown, view["clues"] <= 1, view["lives"] < 3)
    old_context = (1, view["clues"] <= 2, view["lives"] < 3, late, countdown)
    rows = []
    for move in view["legal"]:
        if move == natural:
            continue
        f = np.asarray(calc.one(move))
        typ = move["type"]
        if typ == "play" and (f[5] < .70 or (view["lives"] == 1 and not f[7])):
            continue
        if typ == "hint" and not f[25]:
            continue
        a = np.r_[f, _response(calc, move)]
        pair = TYPES.index(natural["type"]) * 3 + TYPES.index(typ)
        old = np.r_[1, np.arange(9) == pair, np.outer(old_context, f-baseline).ravel()]
        gain = float(old @ parent.w["gain"])
        x = np.r_[reference, a-reference, context, gain].astype("f")
        # Choose mutually useful alternatives before evaluating the learned return.
        if typ == "hint":
            reply = a[len(MOVE_FIELDS):]
            tactical = (2*reply[0] + reply[1] + reply[2] - reply[3] + .7*reply[4] +
                        .85*reply[9] + .55*reply[10] + .25*reply[11] + .2*f[27] + .03*f[25])
        elif typ == "discard":
            tactical = 2*f[12] + f[14] - 2*f[15] - f[16]
        else:
            tactical = f[5] - .3*f[11]
        rows.append((move, x, gain, tactical))
    chosen = []
    def add(row):
        if row is not None and all(row[0] != existing[0] for existing in chosen):
            chosen.append(row)
    # Different families expose departures even when the frozen literal model dislikes them.
    ranked = sorted(rows, key=lambda r:r[2], reverse=True)
    for row in ranked[:2]:
        add(row)
    for kind, n in (("hint",2),("discard",1),("play",1)):
        family = sorted((r for r in rows if r[0]["type"]==kind), key=lambda r:r[3], reverse=True)
        for row in family[:n]:
            add(row)
    return [r[0] for r in chosen], np.stack([r[1] for r in chosen]) if chosen else None


class CurriculumPolicy:
    def __init__(self, parent_bytes, params, margin):
        self.parent_bytes = parent_bytes
        self.parent = TeamStudent.load(io.BytesIO(parent_bytes))
        self.params = params
        self.margin = margin

    def choose(self, view):
        natural = self.parent.choose(view)
        confidence = self.parent.classifier.group_probability(view)
        moves, x = alternatives(view, natural, self.parent, confidence)
        if not moves:
            return natural
        w = self.params
        z = (x - w["mean"]) / w["scale"]
        values = z @ w["linear"] + w["intercept"][0] + np.tanh(z @ w["input"] + w["bias"]) @ w["out"]
        i = int(np.argmax(values))
        return moves[i] if values[i] > self.margin else natural

    def save(self, path):
        with Path(path).open("xb") as f:
            np.savez_compressed(f, format=FORMAT, fields=COLUMNS, parent=np.frombuffer(self.parent_bytes,np.uint8),
                                margin=self.margin, **self.params)

    @classmethod
    def load(cls, path):
        with np.load(path,allow_pickle=False) as d:
            if str(d["format"].item()) != FORMAT or tuple(d["fields"]) != COLUMNS:
                raise ValueError("Wrong mixed curriculum format")
            n = len(COLUMNS)
            shapes = {"mean":(n,), "scale":(n,), "linear":(n,), "intercept":(1,),
                      "input":(n,WIDTH), "bias":(WIDTH,), "out":(WIDTH,)}
            w = {k:d[k] for k in shapes}
            if (any(a.shape != shapes[k] or not np.isfinite(a).all() for k,a in w.items())
                    or (w["scale"] <= 0).any() or not np.isfinite(float(d["margin"]))):
                raise ValueError("Invalid mixed curriculum parameters")
            return cls(d["parent"].tobytes(),w,float(d["margin"]))


@lru_cache(maxsize=1)
def _parent(path):
    return TeamStudent.load(path)


def _continuation(game, parent, name, seat):
    while not game.over and game.turn < MAX_TURNS:
        v = game.view(game.current)
        game.apply(parent.choose(v) if game.current == seat or name=="self" else choose(v,name))
    if not game.over:
        raise RuntimeError("Trajectory exceeded turn limit")
    return game.score


def _job(job):
    filename, seed, i, trials = job
    parent = _parent(filename)
    name = STYLES[i % len(STYLES)]
    seat = (i//len(STYLES))%2
    empty = i//(2*len(STYLES))%3 == 2
    rng = Random(f"{FORMAT}/{seed}/{i}")
    deck = rng.getrandbits(62) | (1 << 63)
    cost = 0
    difficult = False
    if name in ("lantern", "spark"):
        # A separate, opposite-seat trajectory selects difficult deals without seeing
        # either branch return at the training decision.
        probe = Game(deck, empty_clues=empty)
        difficult = _continuation(probe, parent, name, 1-seat) <= 17
        cost += probe.turn
    limit = 5 if difficult else 2
    g = Game(deck,empty_clues=empty)
    roots, eligible = [], 0
    while not g.over and g.turn < MAX_TURNS:
        v = g.view(g.current)
        if g.current == seat or name == "self":
            move = parent.choose(v)
        else:
            move = choose(v,name)
        if g.current == seat and move["type"] != "play":
            probability = parent.classifier.group_probability(v)
            if _eligible(v, move, probability):
                eligible += 1
                k = len(roots) if len(roots)<limit else rng.randrange(eligible)
                if k < limit:
                    root = (deepcopy(g),move,probability)
                    if k == len(roots):
                        roots.append(root)
                    else:
                        roots[k] = root
        g.apply(move)
    if not g.over:
        raise RuntimeError("Base trajectory exceeded turn limit")
    cost += g.turn
    rows = []
    for rid, (root, original, confidence) in enumerate(roots):
        actions, x = alternatives(root.view(seat), original, parent, confidence)
        if not actions:
            continue
        # The menu is small; sample without replacement to retain support for every action.
        for j in rng.sample(range(len(actions)),min(trials,len(actions))):
            branch = deepcopy(root)
            branch.apply(actions[j])
            score = _continuation(branch,parent,name,seat)
            cost += branch.turn-root.turn
            rows.append((x[j],score-g.score,rid))
    return rows, cost, name, difficult, empty, len(roots)


def collect(parent, output, seed, *, deals=7200, trials=3, workers=3, shard_size=120):
    if min(deals,trials,shard_size)<1 or not 1<=workers<=3:
        raise ValueError("Invalid curriculum collection budget")
    out = Path(output)
    parts = out / "shards"
    parts.mkdir(parents=True,exist_ok=True)
    plan = {"format":FORMAT,"deals":deals,"seed":seed,"trials":trials,"shard_size":shard_size,
            "source_sha256":digest(__file__),"parent_sha256":digest(parent)}
    manifest = out / "plan.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != plan:
            raise ValueError("Curriculum collection plan mismatch")
    else:
        write_report(plan,manifest)
    report_file = out / "collection.json"
    if report_file.exists():
        if digest(out/"examples.npz") != json.loads(report_file.read_text())["data_sha256"]:
            raise ValueError("Completed dataset hash mismatch")
        return
    keys = ("x","y","deal","root","hard","style")
    matrix = {k:[] for k in keys}
    counters = {}
    hashes = []
    for first in range(0,deals,shard_size):
        count = min(shard_size,deals-first)
        folder = parts / f"{first:08}"
        if not folder.exists():
            columns = {k:[] for k in keys}
            counts = {k:Counter() for k in ("rule_transitions","partner_deals","difficult_deals","partner_roots","partner_labels")}
            jobs = [(str(parent),seed,i,trials) for i in range(first,first+count)]
            with (ProcessPoolExecutor(workers) if workers>1 else nullcontext()) as pool:
                stream = map(_job,jobs) if pool is None else pool.map(_job,jobs)
                for i,(rows,cost,name,hard,empty,nroots) in enumerate(stream,start=first):
                    counts["rule_transitions"]["empty_clues" if empty else "touch_required"] += cost
                    counts["partner_deals"][name] += 1
                    counts["difficult_deals"][name] += int(hard)
                    counts["partner_roots"][name] += nroots
                    counts["partner_labels"][name] += len(rows)
                    for x,y,rid in rows:
                        for k,v in zip(keys,(x,y,i,i*5+rid,hard,name)):
                            columns[k].append(v)
            with TemporaryDirectory(dir=parts,prefix=".incomplete-") as tmp:
                staged = Path(tmp)/"part"
                staged.mkdir()
                values = {k:np.asarray(v) for k,v in columns.items()}
                values["x"] = np.asarray(columns["x"],dtype="f").reshape(-1,len(COLUMNS))
                values["y"] = np.asarray(columns["y"],dtype="f")
                with (staged/"examples.npz").open("xb") as f:
                    np.savez_compressed(f,**values)
                rec = {"first":first,"count":count,"counts":counts,"sha256":digest(staged/"examples.npz")}
                write_report(rec,staged/"receipt.json")
                staged.rename(folder)
        rec = json.loads((folder/"receipt.json").read_text())
        if rec["first"] != first or rec["count"] != count or rec["sha256"] != digest(folder/"examples.npz"):
            raise ValueError("Corrupt curriculum shard")
        with np.load(folder/"examples.npz",allow_pickle=False) as d:
            for k in keys:
                matrix[k].append(d[k])
        for k,c in rec["counts"].items():
            counters.setdefault(k,Counter()).update(c)
        hashes.append(digest(folder/"receipt.json"))
        print(json.dumps({"complete_deals":first+count,"deals":deals}),flush=True)
    with TemporaryDirectory(dir=out,prefix=".merge-") as tmp:
        path = Path(tmp)/"examples.npz"
        with path.open("xb") as f:
            np.savez_compressed(f,**{k:np.concatenate(v) for k,v in matrix.items()})
        path.replace(out/"examples.npz")
    report = {**plan,**counters,"simulator_transitions":sum(counters["rule_transitions"].values()),
              "labels":sum(counters["partner_labels"].values()),"data_sha256":digest(out/"examples.npz"),
              "shards_sha256":hashes}
    write_report(report,report_file)
    print(json.dumps(report),flush=True)


def fit(parent, data, output, seed, *, epochs=24, ridge=96., margin=.9, device="cuda"):
    import torch
    torch.manual_seed(seed)
    if epochs<1 or ridge<=0 or margin<0:
        raise ValueError("Invalid curriculum fitting parameters")
    folder, out = Path(data), Path(output)
    report = json.loads((folder/"collection.json").read_text())
    if digest(folder/"examples.npz")!=report["data_sha256"] or digest(parent)!=report["parent_sha256"]:
        raise ValueError("Curriculum fit source mismatch")
    with np.load(folder/"examples.npz",allow_pickle=False) as d:
        x,y = [torch.as_tensor(d[k],device=device) for k in ("x","y")]
        held = torch.as_tensor(d["deal"]%11==10,device=device)
        hard = torch.as_tensor(d["hard"],device=device)
        rid = d["root"][d["deal"]%11==10]
    if not held.any() or held.all():
        raise ValueError("Training needs disjoint fitting and validation deals")
    mean,scale = x[~held].mean(0),x[~held].std(0).clamp_min(.10)
    z = (x-mean)/scale
    # Difficult deals already contribute more roots. Slightly upweight their labels.
    weights = 1. + .3*hard[~held].float()
    design = torch.cat((z,torch.ones((len(z),1),device=device)),dim=1).double()
    design_train, sample_weight = design[~held], weights.double()
    w = torch.linalg.solve(design_train.T @ (design_train*sample_weight[:,None]) +
                           ridge*torch.eye(design.shape[1],device=device,dtype=torch.double),
                           design_train.T @ (y[~held].double()*sample_weight)).float()
    base = design.float()@w
    net = torch.nn.Sequential(torch.nn.Linear(len(COLUMNS),WIDTH), torch.nn.Tanh(),
                              torch.nn.Linear(WIDTH,1,bias=False)).to(device)
    torch.nn.init.zeros_(net[2].weight)
    optim = torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.025)
    obs,target = z[~held],(y-base)[~held]
    vy = y[held]
    def diagnostics(pred):
        p,v = pred.detach().cpu().numpy(),vy.detach().cpu().numpy()
        starts = np.r_[0,np.flatnonzero(np.diff(rid))+1]
        stops = np.r_[starts[1:],len(rid)]
        best = np.asarray([a+np.argmax(p[a:b]) for a,b in zip(starts,stops)])
        take = p[best]>margin
        return {"mse":float(np.mean((p-v)**2)),"switch_fraction":float(take.mean()),
                "paired_gain_per_root_at_margin":float(np.mean(v[best]*take))}
    history = [diagnostics(base[held])]
    zero = {k:t.detach().cpu().numpy().copy() for k,t in
            {"input":net[0].weight.T,"bias":net[0].bias,"out":net[2].weight.flatten()}.items()}
    best,chosen = 0,zero
    for epoch in range(1,epochs+1):
        for ids in torch.randperm(len(obs),device=device).split(512):
            pred = net(obs[ids]).flatten()
            loss = ((pred-target[ids]).square()*weights[ids]).mean() + .10*pred.square().mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        with torch.no_grad():
            history.append(diagnostics(base[held] + net(z[held]).flatten()))
        if history[-1]["mse"] < history[best]["mse"]:
            best = epoch
            chosen = {k:t.detach().cpu().numpy().copy() for k,t in
                      {"input":net[0].weight.T,"bias":net[0].bias,"out":net[2].weight.flatten()}.items()}
    chosen.update({k:t.detach().cpu().numpy().copy() for k,t in
                   {"mean":mean,"scale":scale,"linear":w[:-1],"intercept":w[-1:]}.items()})
    policy = CurriculumPolicy(Path(parent).read_bytes(),chosen,margin)
    out.mkdir(parents=True,exist_ok=False)
    policy.save(out/"final.npz")
    result = {"format":FORMAT,"seed":seed,"device":device,"epochs":epochs,"ridge":ridge,"margin":margin,
              "fit_examples":len(obs),"heldout_examples":len(vy),"updates":epochs*((len(obs)+511)//512),
              "selected_epoch":best,"validation":history,"zero_mse":float(vy.square().mean()),
              "data_receipt_sha256":digest(folder/"collection.json"),"source_sha256":digest(__file__),
              "model_sha256":digest(out/"final.npz")}
    write_report(result,out/"training.json")
    print(json.dumps(result))


@lru_cache(maxsize=4)
def _curriculum(path, margin=None):
    policy = CurriculumPolicy.load(path)
    if margin is not None:
        policy.margin = margin
    return policy


def _eval_job(job):
    path, seed, i, empty, margin = job
    policy = _curriculum(path, margin)
    deck,_ = deal_seeds("validation",seed,i)
    row = {}
    for role,player in (("student",policy),("teacher",policy.parent)):
        for name in ("self","group","lantern","spark"):
            for seat in ((0,) if name=="self" else (0,1)):
                g = Game(deck,empty_clues=empty)
                score = _continuation(g,player,name,seat)
                row[f"{role}/{name}/{seat}"] = (score,g.end,g.turn)
    return row


def evaluate(model, output, seed, *, deals=128, workers=3, empty_clues=False, margin=None):
    if not 1<=workers<=3 or deals<1:
        raise ValueError("Invalid evaluation budget")
    jobs = [(str(model),seed,i,empty_clues,margin) for i in range(deals)]
    with (ProcessPoolExecutor(workers) if workers>1 else nullcontext()) as pool:
        rows = list(map(_eval_job,jobs) if pool is None else pool.map(_eval_job,jobs))
    summary = {}
    for name in ("self","group","lantern","spark"):
        s = summary[name] = {}
        records = []
        for role in ("student","teacher"):
            per_deal = [[a for k,a in row.items() if k.startswith(f"{role}/{name}/")] for row in rows]
            means = np.asarray([np.mean([a[0] for a in group]) for group in per_deal])
            flat = [a for group in per_deal for a in group]
            s[role] = {"mean_score":float(means.mean()),"games":len(flat),
                       "fuse_outs":sum(a[1]=="fuse" for a in flat),"perfect":sum(a[0]==25 for a in flat)}
            records.append(means)
        s["paired_student_lift"] = paired_lift((records[0]-records[1]).tolist(),f"{FORMAT}/{seed}/{name}")
    result = {"format":FORMAT,"seed":seed,"deals":deals,"empty_clues":empty_clues,"margin":margin,
              "model_sha256":digest(model),"source_sha256":digest(__file__),"summary":summary,"rows":rows,
              "actions":sum(a[2] for row in rows for a in row.values())}
    write_report(result,output)
    print(json.dumps(summary),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command",required=True)
    collect_parser = sub.add_parser("collect")
    collect_parser.add_argument("--deals",type=int,default=7200)
    collect_parser.add_argument("--trials",type=int,default=3)
    collect_parser.add_argument("--shard-size",type=int,default=120)
    fit_parser = sub.add_parser("fit")
    fit_parser.add_argument("--data",type=Path,required=True)
    fit_parser.add_argument("--epochs",type=int,default=24)
    fit_parser.add_argument("--ridge",type=float,default=96.)
    fit_parser.add_argument("--margin",type=float,default=.9)
    fit_parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    eval_parser = sub.add_parser("evaluate")
    eval_parser.add_argument("--deals",type=int,default=128)
    eval_parser.add_argument("--empty-clues",action="store_true")
    eval_parser.add_argument("--margin",type=float)
    eval_parser.add_argument("--model",type=Path,required=True)
    for parser in (collect_parser,fit_parser):
        parser.add_argument("--parent",type=Path,required=True)
    for parser in (collect_parser,eval_parser):
        parser.add_argument("--workers",type=int,default=3)
    for parser in (collect_parser,fit_parser,eval_parser):
        parser.add_argument("--output",type=Path,required=True)
        parser.add_argument("--seed",type=int,required=True)
    args=vars(p.parse_args())
    {"collect":collect,"fit":fit,"evaluate":evaluate}[args.pop("command")](**args)


if __name__=="__main__":
    main()
