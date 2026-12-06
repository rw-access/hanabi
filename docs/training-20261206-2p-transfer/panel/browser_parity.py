"""Export an ordinary recurrent actor and replay it in the browser runtime."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from evaluate import LastFusePolicy, local_game
from hanabi.accelerated import AcceleratedPolicy
from hanabi.evaluate import deal_seeds
from hanabi.game import Game
from scripts.export_browser_model import export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--deals", type=int, default=16)
    parser.add_argument("--root", type=int, default=8621310)
    parser.add_argument("--mode", choices=("competitive", "casual"), default="competitive")
    args = parser.parse_args()
    if args.deals < 1:
        parser.error("Use a positive deal count")
    policy = AcceleratedPolicy.load(args.checkpoint)
    if args.mode == "casual":
        policy = LastFusePolicy(policy)
    fixtures = []
    for index in range(args.deals):
        seed, _ = deal_seeds("test", args.root, index)
        order = Game(seed).initial_draw_order()
        fixtures.append({"order": order, "tape": local_game(order, (policy, policy))})
    with TemporaryDirectory() as tmp:
        weights = Path(tmp) / "recurrent.weights"
        export(args.checkpoint, weights)
        asset_digest = sha256(weights.read_bytes()).hexdigest()
        response = subprocess.run(
            ("node", Path(__file__).with_suffix(".mjs"), weights, args.mode),
            input=json.dumps(fixtures), text=True, check=True, capture_output=True,
        )
    result = json.loads(response.stdout)
    result["checkpoint_bytes"] = args.checkpoint.stat().st_size
    result["checkpoint_sha256"] = sha256(args.checkpoint.read_bytes()).hexdigest()
    result["browser_weights_sha256"] = asset_digest
    result["inference_parameters"] = (result["browser_weights_bytes"] - 8) // 4
    result["root"] = args.root
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
