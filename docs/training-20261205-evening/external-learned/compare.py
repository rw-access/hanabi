"""Calculate paired cross-panel effects from complete verified recordings on identical decks."""

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path(__file__).parent)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    datasets = {}
    tape = None
    shared = {}
    for path in sorted(a.directory.glob("*-256.json.gz")):
        payload = path.read_bytes()
        verification = a.directory / (path.name.removesuffix(".json.gz") + "-verification.json")
        receipt = json.loads(verification.read_bytes())
        if receipt["report_sha256"] != hashlib.sha256(payload).hexdigest():
            raise ValueError("Verification receipt does not match raw panel")
        r = json.loads(gzip.decompress(payload))
        decks = [(x["index"], x["hle_seed"], x["deck_sha256"]) for x in r["rows"]]
        if len(decks) != 256 or [d[0] for d in decks] != list(range(256)):
            raise ValueError("Panel must cover all 256 consecutive physical deals")
        if len({d[1] for d in decks}) != 256 or len({d[2] for d in decks}) != 256:
            raise ValueError("Duplicate seed or physical deck")
        if tape is not None and tape != decks:
            raise ValueError("Physical shuffled decks differ between panels")
        tape = decks
        for team in r["rows"][0]["games"]:
            series = [row["games"][team] for row in r["rows"]]
            if team in shared and shared[team] != series:
                raise ValueError("Repeated team trajectories differ between these panels")
            shared[team] = series
        for team, summary in r["summary"].items():
            orders = list(summary["seat_means"])
            datasets[team] = np.mean(
                [[row["games"][o]["score"] for o in orders] for row in r["rows"]], axis=1
            )
    if not datasets:
        raise ValueError("No verified result panels")
    n = len(tape)
    samples = np.random.default_rng(61827).integers(n, size=(4096, n))

    def effect(x, y):
        d = datasets[x] - datasets[y]
        return {
            "treatment": x,
            "reference": y,
            "mean": float(d.mean()),
            "ci95": np.quantile(d[samples].mean(1), [0.025, 0.975]).tolist(),
        }

    effects = []
    for model in ("obl", "sad", "sad-op"):
        for a0, b0 in (("recurrent", "curriculum"), ("curriculum", "lantern"), ("recurrent", "lantern")):
            effects.append(effect(f"{model}/{a0}", f"{model}/{b0}"))
        effects.append(effect("recurrent/self", f"{model}/self"))
    if "obl/search" in datasets:
        for name in ("obl", "sad", "sad-op"):
            effects.append(effect("search/self", f"{name}/self"))
        effects.extend(
            [
                effect("obl/search", "obl/recurrent"),
                effect("search/self", "recurrent/self"),
                effect("obl/search", "obl/curriculum"),
            ]
        )
    value = {
        "deals": n,
        "distinct_ordered_teams": len(shared),
        "unique_games": n * len(shared),
        "unique_recorded_actions": sum(
            sum(len(base64.b64decode(g["moves"])) for g in games) for games in shared.values()
        ),
        "bootstrap_resamples": 4096,
        "bootstrap_seed": 61827,
        "effects": effects,
    }
    text = json.dumps(value, indent=2) + "\n"
    if a.output:
        with a.output.open("x") as f:
            f.write(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
