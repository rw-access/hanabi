"""Independently replay all recorded outcomes and re-run a prefix through the complete author actor."""

import argparse
import base64
import gzip
import json
from pathlib import Path
from statistics import mean

import evaluate as ev
import numpy as np
import torch


def audit(report, bridge, curriculum, checkpoint_root, policy_deals):
    name = report["agent"]
    ev.require(report["checkpoint_sha256"] == ev.WEIGHTS[name][1], "Unknown checkpoint")
    ev.require(
        report["actor_source_commit"] == ev.UPSTREAM and report["encoder_commit"] == ev.FORK,
        "Upstream revisions differ",
    )
    ev.require(report["strict"] and report["fuse_score"] == 0, "Benchmark rules differ")
    ev.require(report["deck_domain"] == ev.DOMAIN, "Unknown deck domain")
    ev.require(report["parity"]["largest_knowledge_difference"] <= 1e-6, "Private belief encoding differs")
    ev.require(
        len(report["rows"]) == report["deals"] and report["deals"] >= policy_deals > 0, "Invalid deal count"
    )
    generator = ev.helper()
    ev.require(report["deck_generator_commit"] == generator.HLE_COMMIT, "Unknown deck generator")
    actor = ev.load_agent(checkpoint_root, name)
    scores = {}
    first = []
    actions = games = 0
    panel = report.get("panel", "core")
    teams = ev.team_orders(name, panel)
    recurrent = None
    if panel in ("recurrent", "search"):
        path = ev.HERE.parent / (
            "models/recurrent.npz" if panel == "recurrent" else "clues/prefix-search.npz"
        )
        ev.require(ev.sha(path.read_bytes()) == report["recurrent_sha256"], "Recurrent checkpoint differs")
        recurrent = ev.AcceleratedPolicy.load(path) if panel == "recurrent" else ev.load_search(path)
    for i, row in enumerate(report["rows"]):
        ev.require(i == row["index"] and row["hle_seed"] == ev.seed_for(i), "Invalid shuffled-deal stream")
        deck = generator.draw_order(ev.seed_for(i))
        ev.require(
            row["deck_sha256"] == ev.sha(json.dumps(deck, sort_keys=True).encode()), "Physical deck differs"
        )
        if i < policy_deals:
            first.append(deck)
        ev.require(set(row["games"]) == {"/".join(t) for t in teams}, "Incomplete team panel")
        for team in teams:
            label = "/".join(team)
            raw = row["games"][label]
            game = ev.Game.from_draw_order(deck)
            ptr = bridge.open(deck)
            tape = base64.b64decode(raw["moves"], validate=True)
            try:
                for uid in tape:
                    ev.require(not game.over, "Tape extends beyond the terminal state")
                    bridge.check_board(ptr, game)
                    v = game.view(game.current)
                    moves = {ev.move_id(a): a for a in v["legal"]}
                    ev.require(
                        bridge.lib.mask(ptr, game.current) == sum(1 << i for i in moves),
                        "Legal mask mismatch",
                    )
                    ev.require(uid in moves and bridge.lib.advance(ptr, uid), "Illegal recorded action")
                    game.apply(moves[uid])
                bridge.check_board(ptr, game)
                ev.require(
                    game.over and (game.score, game.end) == (raw["score"], raw["end"]),
                    "Final outcome mismatch",
                )
            finally:
                bridge.lib.close_match(ptr)
            actions += len(tape)
            games += 1
            scores.setdefault(label, []).append(game.score)
    # Use the original act(obs) entry, with epsilon zero and single-seat recurrent tensors.
    # The recorded panel uses the same author's greedy_act for batched inference.
    counters = {"feature_vectors": 0, "largest_knowledge_difference": 0.0}
    checked_policy_actions = 0
    actor_teams = [t for t in teams if name in t]
    for t in actor_teams:
        rerun = ev.batch_games(
            first, t, name, actor, bridge, curriculum, counters, full_actor=True, recurrent=recurrent
        )
        for row, actual in zip(report["rows"], rerun):
            ev.require(actual == row["games"]["/".join(t)], "Full upstream actor replay diverged")
            checked_policy_actions += len(base64.b64decode(actual["moves"]))
    for label, summary in report["summary"].items():
        aliases = list(summary["seat_means"])
        data = [value for alias in aliases for value in scores[alias]]
        ev.require(
            summary["mean"] == mean(data) and summary["perfect"] == data.count(25),
            "Reported statistics differ",
        )
        ev.require(
            summary["games"] == len(data)
            and summary["fuses"]
            == sum(row["games"][alias]["end"] == "fuse" for row in report["rows"] for alias in aliases),
            "Ending counts differ",
        )
    ev.require(
        ev.summarize(report["rows"], teams, name) == report["summary"],
        "Paired bootstrap or seat mean differs",
    )
    return {
        "agent": name,
        "deals": len(report["rows"]),
        "native_and_upstream_games_replayed": games,
        "actions_replayed": actions,
        "full_actor_deals": policy_deals,
        "full_actor_team_games": policy_deals * len(actor_teams),
        "full_actor_game_actions_reproduced": checked_policy_actions,
        "full_actor_parity": counters,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--bridge", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--policy-deals", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = a.report.read_bytes()
    report = json.loads(gzip.decompress(data) if a.report.suffix == ".gz" else data)
    model_path = ev.HERE.parent / "mixed" / "curriculum.npz"
    ev.require(
        ev.sha(model_path.read_bytes()) == report["curriculum_sha256"], "Curriculum checkpoint mismatch"
    )
    verified = audit(
        report, ev.Bridge(a.bridge), ev.CurriculumPolicy.load(model_path), a.assets, a.policy_deals
    )
    verified.update(
        report_sha256=ev.sha(data), torch_version=str(torch.__version__), numpy_version=np.__version__
    )
    text = json.dumps(verified, indent=2) + "\n"
    with a.output.open("x") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
