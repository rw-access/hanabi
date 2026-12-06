"""Export the recurrent actor's inference weights as a little-endian binary."""

import argparse
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hanabi.accelerated import BROWSER_LAYERS as LAYERS, BROWSER_MAGIC as MAGIC


def export(checkpoint, output):
    chunks = [MAGIC]
    with np.load(checkpoint, allow_pickle=False) as weights:
        for layer, inputs, outputs, bias in LAYERS:
            pairs = [("kernel", (inputs, outputs))]
            if bias:
                pairs.append(("bias", (outputs,)))
            for name, shape in pairs:
                parameter = weights[f"{layer}/{name}"]
                if parameter.shape != shape or parameter.dtype != np.float32 or not np.isfinite(parameter).all():
                    raise ValueError(f"Invalid recurrent parameter {layer}/{name}: expected finite float32 {shape}")
                chunks.append(parameter.astype("<f4", copy=False).tobytes(order="C"))
    output.write_bytes(b"".join(chunks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path,
                        default=ROOT / "docs/training-20261206-2p-transfer/models/balance.npz")
    parser.add_argument("output", nargs="?", type=Path, default=ROOT / "hanabi/static/recurrent.weights")
    args = parser.parse_args()
    export(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
