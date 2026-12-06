"""Recompute the external matrix, its paired comparison and all receipt fingerprints."""

import base64
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CONTROLS = HERE.parent / "external-learned"
AGENTS = ("obl", "sad", "sad-op")
PAIRS = ("obl-sad", "obl-sadop", "sad-sadop")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def main():
    scores, hashes, cells, deck_ids = {}, {}, {}, {}
    rng = np.random.default_rng(14917)
    samples = rng.integers(256, size=(4096, 256))

    def register(label, data, orders):
        results = [[row["games"][o] for o in orders] for row in data["rows"]]
        ids = {r["index"]: (r["hle_seed"], r["deck_sha256"]) for r in data["rows"]}
        require(len(ids) == 256 and list(ids) == list(range(256)), "Invalid deck indices")
        if not deck_ids:
            deck_ids.update(ids)
        require(deck_ids == ids, "Panels disagree on physical decks")
        hands = np.asarray([[g["score"] for g in pair] for pair in results])
        means = hands.mean(axis=1)
        scores[label] = means
        endings = Counter(g["end"] for pair in results for g in pair)
        cells[label] = {
            "games": int(hands.size),
            "mean_score": float(means.mean()),
            "ci95": np.quantile(means[samples].mean(1), [0.025, 0.975]).tolist(),
            "perfect": endings["perfect"],
            "fuse_outs": endings["fuse"],
            "fuse_rate": endings["fuse"] / hands.size,
            "seat0_means": dict(zip(orders, hands.mean(0).tolist())),
        }

    for n in AGENTS:
        path = CONTROLS / f"{n}-256.json.gz"
        label = "/".join((n, n))
        register(label, read(path), [label])
        hashes["../external-learned/" + path.name] = digest(path)
    verification = Counter()
    for stem in PAIRS:
        path = HERE / (stem + ".json.gz")
        verification_path = HERE / (stem + "-verification.json")
        data = read(path)
        receipt = json.loads(verification_path.read_text())
        require(digest(path) == receipt["tape_sha256"], "Tape digest differs")
        left, right = data["agents"]
        label = left + "/" + right
        orders = [label, right + "/" + left]
        register(label, data, orders)
        turns = sum(
            len(base64.b64decode(r["games"][o]["moves"], validate=True)) for r in data["rows"] for o in orders
        )
        require(
            turns
            == receipt["full_published_actor_actions_matched"]
            == receipt["both_engine_boards_and_legal_masks_checked"],
            "Incomplete verification",
        )
        require(
            receipt["full_published_actor_games_matched"] == 512
            and receipt["public_views_checked"] == 2 * turns,
            "Incomplete seat verification",
        )
        require(cells[label]["mean_score"] == data["summary"]["mean"], "Score differs")
        require(cells[label]["ci95"] == data["summary"]["mean_ci95"], "Confidence interval differs")
        hashes[path.name], hashes[verification_path.name] = digest(path), digest(verification_path)
        verification.update(games=512, actions=turns, seat_views=2 * turns)
    delta = scores["obl/sad-op"] - scores["obl/sad"]
    result = {
        "format": "hanabi-external-cooperation-matrix-v1",
        "physical_decks": 256,
        "deck_stream": "hanabi-external-learned-20261205-v1",
        "strict_clues": True,
        "third_misplay_score": 0,
        "checkpoint_combinations": cells,
        "mixed_pair_verification": dict(verification),
        "obl_partner_difference_sad_op_minus_sad": {
            "mean": float(delta.mean()),
            "paired_ci95": np.quantile(delta[samples].mean(1), [0.025, 0.975]).tolist(),
        },
        "bootstrap": {
            "method": "resample whole physical decks, averaging seat orders within deck",
            "samples": 4096,
            "seed": 14917,
        },
        "input_sha256": hashes,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
