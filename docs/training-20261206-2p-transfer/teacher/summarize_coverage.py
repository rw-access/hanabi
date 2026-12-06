"""Check a frozen coverage comparison and export paired benchmark statistics."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from hanabi.evaluate import paired_lift, write_report


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    args = parser.parse_args()
    data = json.loads(args.comparison.read_text())
    if data["models"]["released"] != data["models"]["coverage"]:
        raise ValueError("The comparison used different checkpoints")
    if len(data["rows"]) != data["deals"]:
        raise ValueError("The comparison is incomplete")
    tape = data["replay"]
    if fingerprint(args.comparison.with_suffix(".trace.npz")) != tape["sha256"]:
        raise ValueError("The action tape does not match the benchmark fingerprint")
    differences = [row["coverage"]["score"] - row["released"]["score"] for row in data["rows"]]
    report = dict(
        deals=data["deals"],
        split=data["split"],
        seed=data["seed"],
        baseline=data["summary"]["released"],
        candidate=data["summary"]["coverage"],
        delta=paired_lift(differences, f"coverage:{data['seed']}"),
        score_outcomes=dict(sorted(Counter(differences).items())),
        tape=tape,
        checkpoint_sha256=data["models"]["released"],
        candidate_source_sha256=fingerprint(Path(__file__).with_name("last_five_coverage.py")),
    )
    write_report(report, args.comparison.with_suffix(".summary.json"))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
