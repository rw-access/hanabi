"""Evaluate frozen Hanabi candidates and heuristics on shared deals and both seat orders."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from random import Random
from statistics import mean

from .arena import MAX_TURNS
from .bots import POLICIES, choose
from .evaluate import BOOTSTRAPS, deal_seeds, paired_lift, write_report
from .game import Game


STATELESS_KINDS = {
    "action", "advantage", "belief", "discard", "distill", "endgame", "late", "partner", "protocol", "protocolvalue",
    "ranker", "search", "specialist", "specialist-mixed", "team", "student", "curriculum", "response", "response-search",
}
THRESHOLD_KINDS = {"protocolvalue", "ranker", "partner", "specialist", "specialist-mixed"}


def parse_candidate(arg):
    declaration, equal, path = arg.partition("=")
    method, colon, name = declaration.partition(":")
    kind, at, value = method.partition("@")
    if not equal or not colon or not name or not path or kind not in STATELESS_KINDS | {"accelerated", "dominance", "signal", "recurrent-search", "apprentice", "recurrent"}:
        raise argparse.ArgumentTypeError("Use KIND:NAME=PATH; ranker, specialist and partner models accept KIND@THRESHOLD:NAME=PATH")
    if at:
        try:
            threshold = float(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("Invalid numeric threshold") from exc
        if kind not in THRESHOLD_KINDS or not math.isfinite(threshold) or threshold < 0:
            raise argparse.ArgumentTypeError("Thresholds must be finite and nonnegative for ranker and partner models")
        if kind == "partner" and not 0 < threshold < 1:
            raise argparse.ArgumentTypeError("Partner threshold must be strictly between zero and one")
    else:
        threshold = None
    return name, kind, Path(path), threshold


def _load(specs):
    policies = {}
    for name, kind, path, threshold in specs:
        if kind == "recurrent-search":
            from .recurrent_search import load_policy
            model = load_policy(path)
        elif kind == "signal":
            from .terminal_signal import SignalPolicy
            model = SignalPolicy.load(path)
        elif kind == "curriculum":
            from .team_curriculum import CurriculumPolicy
            model = CurriculumPolicy.load(path)
        elif kind == "dominance":
            from .terminal_dominance import DominancePolicy
            model = DominancePolicy.load(path)
        elif kind == "accelerated":
            from .accelerated import AcceleratedPolicy
            model = AcceleratedPolicy.load(path)
        elif kind == "student":
            from .team_distill import TeamStudent
            model = TeamStudent.load(path)
        elif kind in ("response", "response-search"):
            from .response_clues import ResponseClues, ResponseSearch
            model = (ResponseClues if kind == "response" else ResponseSearch).load(path)
        elif kind == "belief":
            from .pragmatic_belief import PragmaticBelief
            model = PragmaticBelief.load(path)
        elif kind == "protocolvalue":
            from .protocol_value import ProtocolValue
            model = ProtocolValue.load(path, margin=threshold)
        elif kind == "protocol":
            from .protocol import Protocol
            model = Protocol.load(path)
        elif kind in ("specialist", "specialist-mixed"):
            from .literal_specialist import LiteralSpecialist
            model = LiteralSpecialist.load(path, mode="literal" if kind == "specialist" else "mixed", margin=threshold)
        elif kind == "advantage":
            from .advantage_net import AdvantageNet
            model = AdvantageNet.load(path)
        elif kind == "team":
            from .partner_team import PartnerTeam
            model = PartnerTeam.load(path)
        elif kind == "late":
            from .late_search import LateSearch
            model = LateSearch.load(path)
        elif kind == "distill":
            from .distill_ranker import DistilledPolicy
            model = DistilledPolicy.load(path)
        elif kind == "discard":
            from .discard_policy import DiscardPolicy
            model = DiscardPolicy.load(path)
        elif kind == "endgame":
            from .endgame import Endgame
            model = Endgame.load(path)
        elif kind == "search":
            from .policy_search import SearchPolicy
            model = SearchPolicy.load(path)
        elif kind == "action":
            from .action_student import ActionStudent
            model = ActionStudent.load(path)
        elif kind == "ranker":
            from .clue_ranker import ClueRanker
            model = ClueRanker.load(path, margin=threshold)
        elif kind == "partner":
            from .partner_model import PartnerModel
            model = PartnerModel.load(path, threshold=threshold)
        else:
            from .learner import Learner
            model = Learner.load(path)
        policies[name] = kind, model
    return policies


def _seat_player(name, policies, seed):
    if name in POLICIES:
        return partial(choose, policy=name, rng=Random(seed))
    kind, model = policies[name]
    if kind in STATELESS_KINDS:
        return model.choose
    hidden = model.initial_state()
    if kind in ("accelerated", "dominance", "signal", "recurrent-search"):
        def accelerated(view):
            nonlocal hidden
            action, hidden = model.step(view, hidden)
            return action
        return accelerated
    if kind == "apprentice":
        from .apprentice import greedy_action

        def apprentice(view):
            nonlocal hidden
            action, hidden = greedy_action(model, view, hidden)
            return action
        return apprentice

    import numpy as np
    rng = np.random.Generator(np.random.PCG64(seed))

    def recurrent(view):
        nonlocal hidden
        action, hidden, _ = model.act(view, hidden, rng)
        return action
    return recurrent


def _game(deck, streams, order, policies, empty_clues):
    game = Game(seed=deck, empty_clues=empty_clues)
    seats = [_seat_player(name, policies, seed) for name, seed in zip(order, streams)]
    counts = [Counter(), Counter()]
    while not game.over and game.turn < MAX_TURNS:
        seat = game.current
        action = seats[seat](game.view(seat))
        game.apply(action)
        counts[seat][action["type"]] += 1
    if not game.over:
        raise RuntimeError("Game exceeded arena turn limit")
    return {"score": game.score, "end": game.end, "actions": counts}


def _orders(name, partner):
    if partner == "self" or partner == name:
        return [(name, name)]
    return [(name, partner), (partner, name)]


def _deal(index, *, policies, orders, seed, split, empty_clues):
    deck, streams = deal_seeds(split, seed, index)
    return {"index": index, "deck_seed": deck, "seat_seeds": streams,
            "games": [_game(deck, streams, order, policies, empty_clues) for order in orders]}


def _init_workers(specs, config):
    global _run_deal
    _run_deal = partial(_deal, policies=_load(specs), **config)


def _worker(index):
    return _run_deal(index)


def _summaries(rows, names, partners, baselines, orders, seed, split):
    lookup = {order: index for index, order in enumerate(orders)}
    summaries = {name: {} for name in names}
    scores = {}
    for name in names:
        for partner in partners:
            selected = _orders(name, partner)
            indices = [lookup[order] for order in selected]
            endings = Counter()
            actions = Counter()
            per_deal = []
            for row in rows:
                games = [row["games"][i] for i in indices]
                per_deal.append(mean(game["score"] for game in games))
                for game, order in zip(games, selected):
                    endings[game["end"]] += 1
                    for seat, policy in enumerate(order):
                        if policy == name:
                            actions.update(game["actions"][seat])
            total = sum(endings.values())
            scores[name, partner] = per_deal
            summaries[name][partner] = {
                "games": total, "mean_score": mean(per_deal), "perfect_rate": endings["perfect"] / total,
                "fuse_out_rate": endings["fuse"] / total, "candidate_action_counts": dict(actions),
            }
    for name in names:
        for partner in partners:
            lifts = {}
            for baseline in baselines:
                if baseline != name:
                    differences = [a - b for a, b in zip(scores[name, partner], scores[baseline, partner])]
                    lifts[baseline] = paired_lift(differences, f"overnight/{split}/{seed}/{partner}")
            summaries[name][partner]["paired_lift"] = lifts
    return summaries


def _source_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))}


def _checkpoint_rows(directory, signature, deals, run_batch):
    """Persist complete deal batches under a digest of the frozen inputs."""
    import tempfile

    identity = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    directory = Path(directory) / identity
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for start in range(0, deals, 32):
        indices = range(start, min(start + 32, deals))
        destination = directory / f"{start:06}.json"
        recovered = None
        if destination.exists():
            try:
                packet = json.loads(destination.read_bytes())
                payload = packet["rows"]
                checksum = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
                if packet["sha256"] == checksum and [row["index"] for row in payload] == list(indices):
                    recovered = payload
            except (KeyError, TypeError, ValueError):
                pass
        if recovered is None:
            recovered = list(run_batch(indices))
            checksum = hashlib.sha256(json.dumps(recovered, sort_keys=True).encode()).hexdigest()
            with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as temp:
                json.dump({"sha256": checksum, "rows": recovered}, temp, separators=(",", ":"))
            os.replace(temp.name, destination)
        rows.extend(recovered)
    return rows


def evaluate(specs, baselines, partners, deals, seed, split, *, workers=1, empty_clues=True, resume_dir=None):
    source_hashes = _source_hashes()
    candidates = [name for name, *_ in specs]
    names = [*baselines, *candidates]
    if not baselines or not partners or len(names) != len(set(names)) or len(partners) != len(set(partners)):
        raise ValueError("Provide distinct candidate and baseline names, at least one baseline, and distinct partners")
    if any(name in (*POLICIES, "self") for name in candidates) or any(base not in POLICIES for base in baselines):
        raise ValueError("Candidate names must be distinct from heuristics and 'self'; baselines must be known")
    if any(p not in (*POLICIES, "self", *candidates) for p in partners):
        raise ValueError("Partner must be self, a known heuristic or a named checkpoint")
    if workers < 1 or deals < 1:
        raise ValueError("deals and workers must be positive")
    info = {name: {"kind": "heuristic"} for name in set(baselines) | (set(partners) & POLICIES.keys())}
    for name, kind, path, threshold in specs:
        info[name] = {"kind": kind, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        if threshold is not None:
            info[name]["margin" if kind == "ranker" else "threshold"] = threshold
    orders = list(dict.fromkeys(order for n in names for p in partners for order in _orders(n, p)))
    config = dict(orders=orders, seed=seed, split=split, empty_clues=empty_clues)
    def collect(run_batch):
        if resume_dir is None:
            return list(run_batch(range(deals)))
        signature = dict(participants=info, sources=source_hashes, config=config, python=platform.python_version())
        return _checkpoint_rows(resume_dir, signature, deals, run_batch)

    # One game per distinct ordered team per deck, even if several contrasts reuse it.
    if workers == 1:
        run = partial(_deal, policies=_load(specs), **config)
        rows = collect(partial(map, run))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, deals), initializer=_init_workers,
                                 initargs=(specs, config)) as pool:
            rows = collect(partial(pool.map, _worker))
    if source_hashes != _source_hashes() or any(
            info[name]["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest() for name, _, path, _ in specs):
        raise RuntimeError("Evaluation sources or checkpoints changed during the run")
    return {"format": "hanabi-matched-teams-v1", "split": split, "seed": seed, "deals_per_order": deals,
            "empty_clues": empty_clues, "baselines": list(baselines), "partners": list(partners),
            "participants": info, "orders": orders, "deals": rows,
            "summary": _summaries(rows, names, partners, baselines, orders, seed, split),
            "bootstrap": {"method": "paired-whole-deal-percentile", "samples": BOOTSTRAPS},
            "python": platform.python_version(),
            "source_sha256": source_hashes}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=parse_candidate, action="append", default=[])
    p.add_argument("--baselines", nargs="+", choices=POLICIES, default=["group", "adaptive"])
    p.add_argument("--partners", nargs="+", default=["self", "group", "lantern", "spark"])
    p.add_argument("--deals", type=int, default=128)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--split", choices=("validation", "test"), required=True)
    p.add_argument("--empty-clues", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume-dir", type=Path, help="Reuse completed deal batches for identical frozen inputs")
    a = p.parse_args()
    if a.output.exists():
        p.error(f"Output already exists: {a.output}")
    for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[env] = "1"
    try:
        report = evaluate(a.candidate, a.baselines, a.partners, a.deals, a.seed, a.split,
                          workers=a.workers, empty_clues=a.empty_clues, resume_dir=a.resume_dir)
        write_report(report, a.output)
    except (ValueError, OSError, ImportError) as exc:
        p.error(str(exc))
    for name, results in report["summary"].items():
        print(name, json.dumps({p: round(s["mean_score"], 3) for p, s in results.items()}))


if __name__ == "__main__":
    main()
