"""Evaluate frozen two-player policies with planned partners and fresh deals."""

import argparse
from base64 import b64decode, b64encode
from collections import Counter
from dataclasses import dataclass
import gzip
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

import numpy as np

from hanabi.accelerated import AcceleratedPolicy, move_id, observation
from hanabi.arena import MAX_TURNS
from hanabi.beliefs import hand_beliefs
from hanabi.bots import choose
from hanabi.evaluate import deal_seeds
from hanabi.game import COLORS, Game
from hanabi.team_curriculum import CurriculumPolicy


ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / "docs/training-20261205-evening"
SCRIPTS = ROOT / "scripts/accelerated_hanabi"
CLEARER_CONTROL_SOURCE = Path(__file__).resolve().with_name("frozen_safety_controls.py")
PUBLISHED = ("obl", "sad", "sad-op")
TRAINING_STYLES = ("literal", "priority", "token_saver", "color_focus")
RESERVED_STYLES = ("rank_focus", "protection_first")
PUBLIC_CONTROL_PENALTIES = {
    "-impossible-only": 0.0,
    "-clearer-clues": 1.5,
}
BASELINES = {
    "recurrent": ARCHIVE / "models/recurrent.npz",
    "recurrent-casual": ARCHIVE / "models/recurrent.npz",
    **{f"recurrent{suffix}": ARCHIVE / "models/recurrent.npz" for suffix in PUBLIC_CONTROL_PENALTIES},
    "curriculum": ARCHIVE / "mixed/curriculum.npz",
    "from-scratch": ARCHIVE / "models/from-scratch.npz",
}
DECK_ROOTS = {"validation": 8621306, "reserved": 8621307, "external": 8621307}
DIAGNOSTICS = ("plays", "misplays", "just_clued_plays", "just_clued_misplays", "third_misplays")


@dataclass(frozen=True)
class StatelessPolicy:
    choose: object

    def initial_state(self):
        return None

    def step(self, view, previous):
        return self.choose(view), previous


@dataclass(frozen=True)
class LastFusePolicy:
    policy: AcceleratedPolicy

    def initial_state(self):
        return self.policy.initial_state()

    def step(self, view, previous):
        if view["lives"] != 1:
            return self.policy.step(view, previous)
        stacks = view["fireworks"]
        playable_ids = {5 * i + stacks[color] for i, color in enumerate(COLORS) if stacks[color] < 5}
        certain = {
            i for i, belief in enumerate(hand_beliefs(view))
            if belief["possible"] and playable_ids.issuperset(belief["possible"])
        }
        preferred = [
            move for move in view["legal"] if move["type"] != "play" or move["index"] in certain
        ]
        # Strict games have already removed empty clues from the legal list.
        return self.policy.step({**view, "legal": preferred or view["legal"]}, previous)


def published_adapter():
    path = ARCHIVE / "external-learned/evaluate.py"
    spec = spec_from_file_location("original_actor_bridge", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.torch.set_num_threads(1)
    module.torch.set_num_interop_threads(1)
    return module


def style_policies(names):
    if not names:
        return {}
    sys.path.insert(0, str(SCRIPTS))
    import jax
    from jaxmarl.environments.hanabi.hanabi import HanabiEnv
    from partner_styles import STYLE_NAMES, style_logits

    assert STYLE_NAMES == TRAINING_STYLES + RESERVED_STYLES
    env = HanabiEnv(num_agents=2)
    rank_moves = jax.jit(lambda view, index: style_logits(view, env, index))

    def policy(index):
        def step(view):
            logits = np.asarray(rank_moves(observation(view), index))
            return max(sorted(view["legal"], key=move_id), key=lambda move: logits[move_id(move)])
        return StatelessPolicy(step)

    return {name: policy(STYLE_NAMES.index(name)) for name in names}


def local_game(deck, policies):
    game = Game.from_draw_order(deck)
    states = [policy.initial_state() for policy in policies]
    moves = bytearray()
    for _ in range(MAX_TURNS):
        if game.over:
            break
        seat = game.current
        view = game.view(seat)
        action, states[seat] = policies[seat].step(view, states[seat])
        game.apply(action)
        moves.append(move_id(action))
    if not game.over:
        raise ValueError("Game exceeded the public turn bound")
    return {"score": game.score, "end": game.end, "moves": b64encode(bytes(moves)).decode("ascii")}


def audit_game(deck, row):
    counters = [Counter(), Counter()]
    game = Game.from_draw_order(deck)
    moves = b64decode(row["moves"], validate=True)
    for index, uid in enumerate(moves):
        seat = game.current
        view = game.view(seat)
        legal = {move_id(move): move for move in view["legal"]}
        if uid not in legal or game.over:
            raise ValueError(f"Illegal tape action at turn {index}")
        action = legal[uid]
        game.apply(action)
        if action["type"] == "play":
            last = view["history"][-1] if view["history"] else {}
            just_clued = last.get("type") == "hint" and action["index"] in last["matched"]
            misplay = game.lives < view["lives"]
            counter = counters[seat]
            counter["plays"] += 1
            counter["misplays"] += misplay
            counter["just_clued_plays"] += just_clued
            counter["just_clued_misplays"] += just_clued and misplay
            counter["third_misplays"] += misplay and game.end == "fuse"
    if not game.over or (game.score, game.end) != (row["score"], row["end"]):
        raise ValueError("Tape score or termination differed")
    return len(moves), counters


def summary(rows):
    rng = np.random.default_rng(8623719)
    bootstrap_indices = rng.integers(len(rows), size=(4096, len(rows)))
    scores = np.array([[row["score"] for row in pair] for pair in rows], dtype=np.int8)
    per_deal = scores.mean(axis=1)
    return {
        "mean": float(per_deal.mean()),
        "mean_ci95": interval(per_deal, bootstrap_indices),
        "games": int(scores.size),
        "perfect": int((scores == 25).sum()),
        "fuse_outs": sum(row["end"] == "fuse" for pair in rows for row in pair),
        "by_candidate_seat": np.mean(scores, axis=0).tolist(),
    }


def interval(data, indices):
    return np.quantile(data[indices].mean(axis=1), [0.025, 0.975]).tolist()


def benchmark(args):
    split = "validation" if args.panel == "validation" else "test"
    root = args.root if args.root is not None else DECK_ROOTS[args.panel]
    seed = [deal_seeds(split, root, i)[0] for i in range(args.start, args.start + args.deals)]
    decks = [Game(value, empty_clues=False).initial_draw_order() for value in seed]
    paired = [sha256(json.dumps(deck, sort_keys=True).encode()).hexdigest() for deck in decks]
    if len(set(paired)) != len(decks):
        raise ValueError("Duplicate physical deal")
    deck_digest = sha256("".join(paired).encode("ascii")).hexdigest()

    names = dict(load_spec(value) for value in args.candidate)
    if len(names) != len(args.candidate):
        raise ValueError("Duplicate candidate name")
    fingerprints = {key: fingerprint(key, path) for key, path in names.items()}
    policies = {key: load_policy(key, path) for key, path in names.items()}
    report = {
        "format": "hanabi-2p-partner-panel-v1",
        "panel": args.panel,
        "split": split,
        "root": root,
        "start": args.start,
        "deals": len(decks),
        "deck_sha256": deck_digest,
        "decks": [{"seed": value, "sha256": digest} for value, digest in zip(seed, paired)],
        "strict": True,
        "fuse_score": 0,
        "candidates": fingerprints,
        "results": {},
    }
    parities = {"feature_vectors": 0, "largest_knowledge_difference": 0.0}
    if args.panel == "external":
        if not args.assets or not args.bridge:
            raise ValueError("External evaluation needs the upstream assets and bridge")
        if any(name not in PUBLISHED for name in args.partner or PUBLISHED):
            raise ValueError("Unrecognized external actor")
        partners = args.partner or PUBLISHED
        ev = published_adapter()
        bridge = ev.Bridge(args.bridge)
        report["external_runtime"] = {
            "actor_source_commit": ev.UPSTREAM,
            "encoder_commit": ev.FORK,
            "checkpoint_digests": {p: ev.WEIGHTS[p][1] for p in partners},
            "actor_action_entry_point": "full upstream act at epsilon zero",
            "bridge_sha256": sha256(args.bridge.read_bytes()).hexdigest(),
            "torch": str(ev.torch.__version__),
            "numpy": np.__version__,
        }
    else:
        partners = args.partner or (TRAINING_STYLES if args.panel == "validation" else RESERVED_STYLES)
        permitted = TRAINING_STYLES if args.panel == "validation" else RESERVED_STYLES
        if any(name not in permitted and name not in BASELINES and name not in ("self", "lantern", "group", "spark")
               for name in partners):
            raise ValueError("Partner outside the selected panel")
        synthetic = style_policies(tuple(p for p in partners if p in permitted))
        synthetic.update({p: load_policy(p, BASELINES[p]) for p in partners if p in BASELINES})
        synthetic.update({p: StatelessPolicy(lambda view, p=p: choose(view, p))
                          for p in partners if p in ("lantern", "group", "spark")})

    for partner in partners:
        actor = ev.load_agent(args.assets, partner) if args.panel == "external" else None
        report["results"][partner] = {}
        for name, policy in policies.items():
            print(f"Evaluating {name} with {partner} on {len(decks)} deals", flush=True)
            if args.panel == "external":
                rows = external_games(ev, bridge, actor, partner, policy, decks, args.batch, parities)
            else:
                other = policy if partner == "self" else synthetic[partner]
                rows = [[local_game(deck, order) for order in (
                    ((policy, other),) if partner == "self" else ((policy, other), (other, policy))
                )] for deck in decks]
            report["results"][partner][name] = summarize_result(decks, rows)
            print(json.dumps(report["results"][partner][name]["summary"]), flush=True)
    report["external_checks"] = parities if args.panel == "external" else None
    if fingerprints != {key: fingerprint(key, path) for key, path in names.items()}:
        raise ValueError("A policy checkpoint changed during evaluation")
    return report


def load_spec(value):
    name, separator, path = value.partition("=")
    if not name or (not separator and name not in BASELINES) or (separator and not path):
        raise ValueError("Use NAME=CHECKPOINT or a published local baseline name")
    return name, Path(path) if separator else BASELINES[name]


def load_policy(name, path):
    if name == "curriculum":
        return StatelessPolicy(CurriculumPolicy.load(path).choose)
    policy = AcceleratedPolicy.load(path)
    penalty = public_control_penalty(name)
    if penalty is not None:
        from frozen_safety_controls import RecurrentGuard

        return RecurrentGuard(policy, "public", penalty)
    return LastFusePolicy(policy) if name.endswith("-casual") else policy


def public_control_penalty(name):
    return next((value for suffix, value in PUBLIC_CONTROL_PENALTIES.items() if name.endswith(suffix)), None)


def fingerprint(name, path):
    payload = path.read_bytes()
    data = {"sha256": sha256(payload).hexdigest(), "checkpoint_bytes": len(payload)}
    if name.endswith("-casual"):
        data["move_filter"] = "browser Casual last-fuse certainty with touch-required clues"
    penalty = public_control_penalty(name)
    if penalty is not None:
        data["rule"] = "public"
        data["clue_penalty"] = penalty
        data["controller_sha256"] = sha256(CLEARER_CONTROL_SOURCE.read_bytes()).hexdigest()
    return data


def external_games(ev, bridge, actor, agent, policy, decks, batch, counters):
    orders = (("recurrent", agent), (agent, "recurrent"))
    rows = []
    for start in range(0, len(decks), batch):
        block = decks[start:start + batch]
        games = [ev.batch_games(block, team, agent, actor, bridge, None, counters,
                                recurrent=policy, full_actor=True) for team in orders]
        rows.extend(map(list, zip(*games)))
    return rows


def summarize_result(decks, rows):
    totals = [Counter(), Counter()]
    turns = 0
    for deck, pair in zip(decks, rows):
        for seat, result in enumerate(pair):
            checked, counters = audit_game(deck, result)
            turns += checked
            totals[0].update(counters[seat])
            totals[1].update(counters[1 - seat])
    diagnostics = {
        label: {entry: group[entry] for entry in DIAGNOSTICS}
        for label, group in zip(("candidate", "partner"), totals)
    }
    metrics = summary(rows)
    metrics.update({"replayed_turns": turns, "moves_by_policy": diagnostics})
    return {"summary": metrics, "per_deal": rows}


def matched_report(report, baseline, digest):
    first = report["start"] - baseline["start"]
    stop = first + report["deals"]
    if (report["panel"], report["split"], report["root"]) != (baseline["panel"], baseline["split"], baseline["root"]):
        raise ValueError("Baseline comparison needs matching deals and panel")
    if first < 0 or baseline["decks"][first:stop] != report["decks"]:
        raise ValueError("Baseline comparison needs the exact physical decks")
    rng = np.random.default_rng(8623719)
    samples = rng.integers(report["deals"], size=(4096, report["deals"]))
    for reference in baseline["candidates"]:
        matched_reference(report, baseline, reference, digest, slice(first, stop), samples)


def matched_reference(report, baseline, reference, digest, deck_range, samples):
    fingerprints = report.setdefault("matched_baselines", {})
    if reference in fingerprints:
        raise ValueError("Baseline names must be distinct")
    fingerprints[reference] = {
        **baseline["candidates"][reference],
        "report_sha256": digest,
    }
    cross_play_differences = {name: [] for name in report["candidates"]}
    for partner, measured in report["results"].items():
        prior = baseline["results"][partner][reference]
        reference_rows = prior["per_deal"][deck_range]
        reference_scores = np.mean([[g["score"] for g in pair] for pair in reference_rows], axis=1)
        reference_fuse_outs = sum(row["end"] == "fuse" for pair in reference_rows for row in pair)
        for name, row in measured.items():
            scores = np.mean([[g["score"] for g in pair] for pair in row["per_deal"]], axis=1)
            paired = scores - reference_scores
            gain = {
                "baseline": reference,
                "mean": float(paired.mean()),
                "ci95": interval(paired, samples),
                "fuse_outs_delta": row["summary"]["fuse_outs"] - reference_fuse_outs,
            }
            row["summary"].setdefault("matched_gain", gain)
            row["summary"].setdefault("gains_over_baselines", {})[reference] = gain
            if partner != "self":
                cross_play_differences[name].append(paired)
    macro = report.setdefault("mean_cross_play_gain", {})
    for name, differences in cross_play_differences.items():
        if differences:
            pooled = np.mean(differences, axis=0)
            macro.setdefault(name, {})[reference] = {
                "baseline": reference,
                "partners": list(p for p in report["results"] if p != "self"),
                "mean": float(pooled.mean()),
                "ci95": interval(pooled, samples),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=DECK_ROOTS, required=True)
    parser.add_argument("--candidate", action="append", required=True)
    parser.add_argument("--partner", action="append")
    parser.add_argument("--root", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--deals", type=int, default=128)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--bridge", type=Path)
    parser.add_argument("--baseline", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.deals < 1 or args.batch < 1 or args.start < 0 or args.output.exists():
        parser.error("Use a positive game budget and a new output file")
    report = benchmark(args)
    for path in args.baseline:
        raw = path.read_bytes()
        baseline = json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)
        matched_report(report, baseline, sha256(raw).hexdigest())
    payload = (json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    with args.output.open("xb") as stream:
        stream.write(gzip.compress(payload, mtime=0) if args.output.suffix == ".gz" else payload)


if __name__ == "__main__":
    main()
