"""Export native benchmark decks in the initial hand order expected by JaxMARL."""
import argparse
from pathlib import Path

import numpy as np

from hanabi.evaluate import deal_seeds
from hanabi.game import Game
from demonstrations import COLORS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--deals", type=int, required=True)
    parser.add_argument("--split", choices=("train", "test", "validation"), required=True)
    a = parser.parse_args()
    decks = []
    for i in range(a.deals):
        if a.split == "train":
            import hashlib
            digest = hashlib.sha256(f"hanabi-dagger-v1/{a.seed}/{i}".encode()).digest()
            seed = int.from_bytes(digest[:8], "big") | (1 << 63)
        else:
            seed, _ = deal_seeds(a.split, a.seed, i)
        draw = Game(seed, empty_clues=False).initial_draw_order()
        ordered = draw[:10:2] + draw[1:10:2] + draw[10:]
        decks.append([(COLORS.index(card["color"]), card["rank"] - 1) for card in ordered])
    with a.output.open("xb") as output:
        np.savez_compressed(output, decks=np.array(decks, np.int8))


if __name__ == "__main__":
    main()
