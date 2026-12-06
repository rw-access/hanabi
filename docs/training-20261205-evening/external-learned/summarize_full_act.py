"""Verify coverage of the full-actor inference receipts against archived game tapes."""

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path(__file__).parent)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    snapshots = [json.loads(p.read_bytes()) for p in sorted(args.receipts.glob("*-full-act.json"))]
    require(snapshots, "Missing original-act receipts")
    checked, unique, changed = set(), {}, []
    reports = {}
    for path in args.reports.glob("*-256.json.gz"):
        payload = path.read_bytes()
        reports[hashlib.sha256(payload).hexdigest()] = json.loads(gzip.decompress(payload))
    for s in snapshots:
        report = reports[s["report_sha256"]]
        agent, panel = report["agent"], report.get("panel", "core")
        require((s["agent"], s["panel"]) == (agent, panel), "Bad report identity")
        require(s["batch"] == (8 if panel == "search" else 24), "Wrong batch width")
        lo, hi = s["start"], s["start"] + s["deals"]
        require(0 <= lo < hi <= len(report["rows"]), "Receipt outside panel")
        orders = [name for name in report["rows"][0]["games"] if agent in name.split("/")]
        require(s["original_act_games"] == len(orders) * (hi - lo), "Incomplete team set")
        require(s["parity"]["largest_knowledge_difference"] <= 1e-6, "Belief parity differs")
        mismatches = {(m["index"], m["order"]) for m in s["differences"]}
        require(len(mismatches) == len(s["differences"]), "Duplicate mismatch")
        count = 0
        valid = set()
        for i in range(lo, hi):
            for order in orders:
                valid.add((i, order))
                key = (agent, panel, i, order)
                require(key not in checked, "Receipt overlap")
                checked.add(key)
                game = report["rows"][i]["games"][order]
                count += len(base64.b64decode(game["moves"], validate=True))
                physical = (report["rows"][i]["deck_sha256"], order)
                require(physical not in unique or unique[physical] == game, "Repeated team tape differs")
                unique[physical] = game
        require(mismatches <= valid, "Mismatch references another game")
        if not mismatches:
            require(s["original_act_actions"] == count, "Action count differs")
        changed.extend(s["differences"])
    expected = {
        (r["agent"], r.get("panel", "core"), row["index"], order)
        for r in reports.values()
        for row in r["rows"]
        for order in row["games"]
        if r["agent"] in order.split("/")
    }
    require(checked == expected, "Full-actor receipts do not cover every external seat order and deck")
    result = {
        "reports": len(reports),
        "receipts": len(snapshots),
        "games": len(checked),
        "unique_games": len(unique),
        "recorded_actions_in_unique_games": sum(len(base64.b64decode(g["moves"])) for g in unique.values()),
        "original_act_actions": sum(s["original_act_actions"] for s in snapshots),
        "different_transcripts": len(changed),
        "different_scores": sum(m["expected_score"] != m["observed_score"] for m in changed),
    }
    encoded = json.dumps(result, indent=2) + "\n"
    if args.output:
        with args.output.open("x") as f:
            f.write(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
