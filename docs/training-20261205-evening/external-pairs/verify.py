"""Check a complete cross-play tape against the original actors and both rule engines."""

import argparse
import base64
import gzip
import json
from pathlib import Path

import evaluate as pair


def verify(path, assets, bridge_path, control_path, batch, self_count):
    ev = pair.ev
    report = json.loads(gzip.decompress(path.read_bytes()))
    left, right = report["agents"]
    ev.require(
        report["checkpoint_sha256"] == {n: ev.WEIGHTS[n][1] for n in (left, right)}, "Checkpoint IDs differ"
    )
    ev.require(
        report["actor_commit"] == ev.UPSTREAM and report["encoder_commit"] == ev.FORK,
        "Upstream revision differs",
    )
    ev.require(report["touch_required"] and report["third_misplay_score"] == 0, "Benchmark rules differ")
    ev.require(report["deck_domain"] == ev.DOMAIN and len(report["rows"]) == 256, "Panel definition differs")
    bridge = ev.Bridge(bridge_path)
    generator = ev.helper()
    ev.require(generator.HLE_COMMIT == report["deck_generator_commit"], "Shuffle implementation differs")
    models = {n: ev.load_agent(assets, n) for n in (left, right)}
    controls = {
        n: json.loads(gzip.decompress((control_path / f"{n}-256.json.gz").read_bytes()))
        for n in (left, right)
    }
    counts = {"feature_vectors": 0, "largest_knowledge_difference": 0.0}
    independent = {"feature_vectors": 0, "largest_knowledge_difference": 0.0}
    actions = games = self_actions = 0
    orders = ((left, right), (right, left))
    for start in range(0, len(report["rows"]), batch):
        rows = report["rows"][start : start + batch]
        decks = [generator.draw_order(ev.seed_for(i)) for i in range(start, start + len(rows))]
        for i, (row, deck) in enumerate(zip(rows, decks), start):
            ev.require(row["index"] == i and row["hle_seed"] == ev.seed_for(i), "Shuffled seed differs")
            ev.require(
                row["deck_sha256"] == ev.sha(json.dumps(deck, sort_keys=True).encode()),
                "Physical deck differs",
            )
            ev.require(set(row["games"]) == {"/".join(t) for t in orders}, "Unexpected seat orders")
            for n, control in controls.items():
                ev.require(
                    control["rows"][i]["deck_sha256"] == row["deck_sha256"], "Self-play control deck differs"
                )
        for team in orders:
            result = pair.run(decks, team, [models[n] for n in team], bridge, counts, full=True)
            for original, observed in zip(rows, result):
                ev.require(
                    original["games"]["/".join(team)] == observed,
                    "Original upstream actors failed to reproduce the exact tape",
                )
                games += 1
                actions += len(base64.b64decode(observed["moves"], validate=True))
        k = max(0, min(len(decks), self_count - start))
        if k:
            for n in (left, right):
                original = controls[n]["rows"][start : start + k]
                other_seat = ev.load_agent(assets, n)
                result = pair.run(decks[:k], (n, n), [models[n], other_seat], bridge, independent, full=True)
                for row, observed in zip(original, result):
                    ev.require(
                        row["games"][n + "/" + n] == observed, "Independent-copy self-play control differs"
                    )
                    self_actions += len(base64.b64decode(observed["moves"], validate=True))
    ev.require(pair.summarize(report["rows"], orders) == report["summary"], "Statistics differ")
    ev.require(
        actions == report["verification"]["replayed_game_actions"]
        and counts["feature_vectors"] == 2 * actions,
        "Incomplete full replay",
    )
    ev.require(
        max(counts["largest_knowledge_difference"], independent["largest_knowledge_difference"]) <= 1e-6,
        "Canonical encoding differs",
    )
    return {
        "agents": [left, right],
        "tape_sha256": ev.sha(path.read_bytes()),
        "physical_decks": len(report["rows"]),
        "full_published_actor_games_matched": games,
        "full_published_actor_actions_matched": actions,
        "both_engine_boards_and_legal_masks_checked": actions,
        "public_views_checked": counts["feature_vectors"],
        "maximum_knowledge_encoding_error": counts["largest_knowledge_difference"],
        "self_control_games_matched": 2 * self_count,
        "self_control_actions_matched": self_actions,
        "self_control_prefix_deals": self_count,
        "self_control_checkpoint_reports": {
            n: ev.sha((control_path / f"{n}-256.json.gz").read_bytes()) for n in (left, right)
        },
        "torch_version": str(pair.torch.__version__),
        "numpy_version": pair.np.__version__,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--bridge", type=Path, required=True)
    p.add_argument("--controls", type=Path, default=pair.ev.HERE)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--self-deals", type=int, default=8)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    pair.torch.set_num_threads(1)
    pair.torch.set_num_interop_threads(1)
    pair.ev.require(
        not a.output.exists() and 0 < a.self_deals <= 256 and a.batch > 0, "Invalid verification parameters"
    )
    result = verify(a.report, a.assets, a.bridge, a.controls, a.batch, a.self_deals)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
