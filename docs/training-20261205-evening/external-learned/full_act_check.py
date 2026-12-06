"""Repeat archived external-agent games through the complete published act method."""

import argparse
import base64
import gzip
import json
from pathlib import Path

import evaluate as ev
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--bridge", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--deals", type=int, default=256)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = args.report.read_bytes()
    report = json.loads(gzip.decompress(data))
    panel, name = report.get("panel", "core"), report["agent"]
    width = 8 if panel == "search" else 24
    start, end = args.start, args.start + args.deals
    ev.require(start % width == 0 and 0 <= start < end <= report["deals"], "Invalid batch or partition")
    ev.require(end == report["deals"] or end % width == 0, "Split a recorded batch")
    ev.require(
        report["actor_source_commit"] == ev.UPSTREAM and report["encoder_commit"] == ev.FORK,
        "Unrecognized upstream revisions",
    )
    ev.require(report["checkpoint_sha256"] == ev.WEIGHTS[name][1], "Unrecognized external weight")
    ev.require(report["strict"] and report["fuse_score"] == 0, "Unexpected game rules")
    generator = ev.helper()
    ev.require(generator.HLE_COMMIT == report["deck_generator_commit"], "Unrecognized deck source")
    ev.require(report["deck_domain"] == ev.DOMAIN, "Unrecognized deal stream")
    actor, bridge = ev.load_agent(args.assets, name), ev.Bridge(args.bridge)
    cpath = ev.HERE.parent / "mixed" / "curriculum.npz"
    ev.require(ev.sha(cpath.read_bytes()) == report["curriculum_sha256"], "Curriculum changed")
    curriculum = ev.CurriculumPolicy.load(cpath)
    recurrent = None
    if panel in ("recurrent", "search"):
        path = ev.HERE.parent / (
            "models/recurrent.npz" if panel == "recurrent" else "clues/prefix-search.npz"
        )
        ev.require(ev.sha(path.read_bytes()) == report["recurrent_sha256"], "Native actor changed")
        recurrent = ev.AcceleratedPolicy.load(path) if panel == "recurrent" else ev.load_search(path)
    teams = [t for t in ev.team_orders(name, panel) if name in t]
    counters = {"feature_vectors": 0, "largest_knowledge_difference": 0.0}
    games = actions = 0
    mismatches = []
    for lo in range(start, end, width):
        block = report["rows"][lo : min(lo + width, end)]
        decks = []
        for i, row in enumerate(block, start=lo):
            ev.require(row["index"] == i and row["hle_seed"] == ev.seed_for(i), "Wrong deal index")
            deck = generator.draw_order(ev.seed_for(i))
            ev.require(ev.sha(json.dumps(deck, sort_keys=True).encode()) == row["deck_sha256"], "Wrong deck")
            decks.append(deck)
        for team in teams:
            order = "/".join(team)
            rerun = ev.batch_games(
                decks, team, name, actor, bridge, curriculum, counters, full_actor=True, recurrent=recurrent
            )
            for row, observed in zip(block, rerun):
                games += 1
                actual = base64.b64decode(observed["moves"], validate=True)
                actions += len(actual)
                expected = row["games"][order]
                if expected == observed:
                    continue
                prior = base64.b64decode(expected["moves"], validate=True)
                first = next(
                    (j for j, (a, b) in enumerate(zip(prior, actual)) if a != b), min(len(prior), len(actual))
                )
                mismatches.append(
                    {
                        "index": row["index"],
                        "order": order,
                        "first_different_move": first,
                        "expected_score": expected["score"],
                        "observed_score": observed["score"],
                        "expected_end": expected["end"],
                        "observed_end": observed["end"],
                    }
                )
        print(f"Checked through deal {lo + len(block)}", flush=True)
    ev.require(counters["largest_knowledge_difference"] <= 1e-6, "Belief encoder mismatch")
    receipt = {
        "agent": name,
        "panel": panel,
        "start": start,
        "deals": args.deals,
        "batch": width,
        "report_sha256": ev.sha(data),
        "original_act_games": games,
        "original_act_actions": actions,
        "parity": counters,
        "differences": mismatches,
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
    }
    with args.output.open("x") as f:
        f.write(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
