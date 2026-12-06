"""Combine contiguous, non-overlapping shards of the same frozen evaluation before verification."""

import argparse
import gzip
import json
from pathlib import Path

import evaluate as ev


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("shards", nargs="+", type=Path)
    a = p.parse_args()
    all_parts = [json.loads(gzip.decompress(f.read_bytes())) for f in a.shards]
    all_parts.sort(key=lambda r: r.get("start", 0))
    report = all_parts[0].copy()

    def metadata(part):
        return {k: v for k, v in part.items() if k not in {"start", "deals", "parity", "rows", "summary"}}

    rows = []
    for part in all_parts:
        ev.require(metadata(part) == metadata(report), "Shard metadata differs")
        ev.require(
            part["start"] == len(rows) and len(part["rows"]) == part["deals"], "Missing or duplicate shard"
        )
        rows.extend(part["rows"])
    report["start"] = 0
    report["deals"] = len(rows)
    report["rows"] = rows
    ev.require([r["index"] for r in rows] == list(range(len(rows))), "Invalid deal indices")
    report["parity"] = {
        "feature_vectors": sum(r["parity"]["feature_vectors"] for r in all_parts),
        "largest_knowledge_difference": max(r["parity"]["largest_knowledge_difference"] for r in all_parts),
    }
    report["summary"] = ev.summarize(rows, ev.team_orders(report["agent"], report["panel"]), report["agent"])
    with a.output.open("xb") as output:
        output.write(gzip.compress((json.dumps(report, separators=(",", ":")) + "\n").encode(), mtime=0))


if __name__ == "__main__":
    main()
