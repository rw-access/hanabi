"""Export the recurrent actor's inference weights as a little-endian binary."""

import argparse
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MAGIC = b"HANABI01"

# The browser reads these matrices in this order using the Flax kernel layout.
LAYERS = (
    ("Dense_0", 1033, 128, True),
    ("GRUCell_0/ir", 128, 128, True),
    ("GRUCell_0/hr", 128, 128, False),
    ("GRUCell_0/iz", 128, 128, True),
    ("GRUCell_0/hz", 128, 128, False),
    ("GRUCell_0/in", 128, 128, True),
    ("GRUCell_0/hn", 128, 128, True),
    ("Dense_1", 256, 128, True),
    ("Dense_2", 128, 20, True),
    ("Dense_3", 34, 48, True),
    ("Dense_4", 128, 48, True),
    ("Dense_5", 48, 1, True),
)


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
                        default=ROOT / "docs/training-20261205-evening/models/recurrent.npz")
    parser.add_argument("output", nargs="?", type=Path, default=ROOT / "hanabi/static/recurrent.weights")
    args = parser.parse_args()
    export(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
