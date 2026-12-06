"""Run one preregistered Hanabi panel with the native simulator and resume completed deal batches."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile

from hanabi.overnight_eval import _source_hashes, evaluate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def member(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("A manifest file is outside the archive")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze", type=Path)
    parser.add_argument("panel")
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest_bytes = args.freeze.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != args.freeze_sha256:
        raise ValueError("Freeze manifest digest differs")
    freeze = json.loads(manifest_bytes)
    if freeze["format"] != "hanabi-strict-freeze-v1" or freeze["empty_clues"] is not False:
        raise ValueError("Unrecognized frozen strict evaluation")
    if freeze["source_sha256"] != _source_hashes():
        raise ValueError("Simulator or policy sources differ from the freeze")
    panel = freeze["panels"][args.panel]
    root = args.freeze.parent.resolve()
    destination = member(root, panel["file"])
    if destination.exists():
        raise FileExistsError(destination)
    specs = []
    for name in panel["candidates"]:
        model = freeze["participants"][name]
        path = member(root, model["file"])
        if digest(path) != model["sha256"]:
            raise ValueError(f"Frozen checkpoint differs for {name}")
        overrides = model.get("overrides", {})
        threshold = overrides.get("threshold", overrides.get("margin"))
        specs.append((name, model["kind"], path, threshold))
    report = evaluate(specs, panel["baselines"], panel["partners"], freeze["deals_per_order"],
                      freeze["seed"], freeze["split"], workers=args.workers, empty_clues=False,
                      resume_dir=args.resume_dir)
    payload = json.dumps(report, separators=(",", ":"), allow_nan=False).encode()
    if destination.suffix == ".gz":
        payload = gzip.compress(payload, mtime=0)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as output:
        output.write(payload)
    try:
        os.link(output.name, destination)
    finally:
        os.unlink(output.name)
    print(json.dumps({name: {p: s["mean_score"] for p, s in scores.items()}
                      for name, scores in report["summary"].items()}))


if __name__ == "__main__":
    main()
