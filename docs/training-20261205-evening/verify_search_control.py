"""Compare the frozen search policy with its exact embedded actor on the same test decks."""

import hashlib
import json
from pathlib import Path

import numpy as np

import verify


HERE = Path(__file__).resolve().parent
FINGERPRINT = "08cca530b193b29f8a05f96f0451e66f8b6f564d0a368c4eb72449650b218aca"
LANTERN_FINGERPRINT = "057f311312cccb69a6fc57903a4b17c590f76a0db7c10c891ad95bc5498392bf"


def main():
    freeze_path = HERE / "freeze.json"
    verify.match(verify.sha256(freeze_path), FINGERPRINT, "Primary freeze fingerprint")
    freeze = verify.load_json(freeze_path)
    other_path = HERE / "search-lantern-freeze.json"
    verify.match(verify.sha256(other_path), LANTERN_FINGERPRINT, "Supplemental pairing manifest")
    other = verify.load_json(other_path)
    for k in ("seed", "deals_per_order", "empty_clues", "split", "source_sha256"):
        verify.match(other[k], freeze[k], k)
    verify.match(other["participants"]["search"], freeze["participants"]["search"], "Search participant")
    search = freeze["participants"]["search"]
    bundle = HERE / search["file"]
    verify.match(verify.sha256(bundle), search["sha256"], "Search bundle")
    with np.load(bundle, allow_pickle=False) as archive:
        actor_sha = hashlib.sha256(archive["actor"].tobytes()).hexdigest()
    tape = [verify.deal_streams(freeze["split"], freeze["seed"], i) for i in range(freeze["deals_per_order"])]
    repeated = {}

    def check(config, tag, panel):
        report = verify.load_json(HERE / panel["file"])
        specs = verify.participant_specs(config, panel)
        return verify.verify_panel(report, tag, panel, config, specs, tape, repeated)

    actor = "search-actor"
    isolated = {"candidates": [actor], "baselines": ["lantern"], "partners": ["self", "lantern"],
                "file": "search-actor.json.gz"}
    actor_config = {**freeze, "participants": {actor: {"kind": "accelerated", "sha256": actor_sha}}}
    summary, control = check(actor_config, "isolated actor", isolated)
    _, primary = check(freeze, "primary self-play", freeze["panels"]["selfplay"])
    _, mixed = check(other, "search with Lantern", other["panels"]["search-lantern"])
    results = {}
    for partner, candidate in (("self", primary), ("lantern", mixed)):
        results[partner] = {"actor": summary[actor, partner],
                            "search_minus_actor": verify.contrast(candidate["search", partner],
                                                                  control[actor, partner], freeze, partner)}
    print(json.dumps({"embedded_actor_sha256": actor_sha, "comparisons": results}, indent=2))


if __name__ == "__main__":
    main()
