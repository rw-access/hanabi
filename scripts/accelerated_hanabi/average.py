"""Average matching numeric weights from successive checkpoints on one training trajectory."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    args = parser.parse_args()
    total = {}
    inputs = []
    for path in args.checkpoints:
        inputs.append(hashlib.sha256(path.read_bytes()).hexdigest())
        with np.load(path, allow_pickle=False) as data:
            if total and set(total) != set(data.files):
                raise ValueError("Checkpoint fields differ")
            for key in data.files:
                value = data[key]
                if value.dtype != np.float32 or not np.isfinite(value).all():
                    raise ValueError(f"Unexpected weights at {key}")
                if key not in total:
                    total[key] = value.astype(np.float64)
                elif total[key].shape == value.shape:
                    total[key] += value
                else:
                    raise ValueError(f"Checkpoint shapes differ at {key}")
    if len(set(inputs)) != len(inputs):
        raise ValueError("Repeated checkpoint")
    with args.output.open("xb") as target:
        np.savez_compressed(target, **{k: (v / len(inputs)).astype(np.float32) for k, v in total.items()})
    print(json.dumps({"source_sha256": inputs, "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
