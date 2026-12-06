"""Compare the held-out guards and inspect SmartBot responses to touched cards."""
from collections import Counter
import json
from pathlib import Path
import sys

from hanabi.accelerated import move_id
from hanabi.evaluate import deal_seeds, paired_lift
from hanabi.game import Game


def compare(first, second, seed):
    pairs = list(zip(first, second, strict=True))
    assert all((a["deal"], a["seat"]) == (b["deal"], b["seat"]) for a, b in pairs)
    points = [(a0["score"] + a1["score"] - b0["score"] - b1["score"]) / 2
              for (a0, b0), (a1, b1) in zip(pairs[::2], pairs[1::2])]
    fused = [50 * sum(int(x["end"] == "fuse") for x in (a0, a1))
             - 50 * sum(int(x["end"] == "fuse") for x in (b0, b1))
             for (a0, b0), (a1, b1) in zip(pairs[::2], pairs[1::2])]
    return {"points": paired_lift(points, seed), "fuse_out_percentage_points": paired_lift(fused, seed)}


def audit_games(games, root):
    counts = Counter()
    for row in games:
        seed, _ = deal_seeds("test", root, row["deal"])
        game = Game(seed=seed)
        smart = 1 - row["seat"]
        for code in row["actions"]:
            view = game.view(game.current)
            action = {move_id(move): move for move in view["legal"]}[code]
            previous = view["history"][-1] if view["history"] else None
            smart_play = game.current == smart and action["type"] == "play"
            touched = (smart_play and previous is not None and previous["type"] == "hint"
                       and action["index"] in previous["matched"])
            lives = game.lives
            game.apply(action)
            misplay = game.lives < lives
            counts["smartbot_plays"] += int(smart_play)
            counts["smartbot_misplays"] += int(smart_play and misplay)
            counts["plays_on_immediately_touched_slots"] += int(touched)
            counts["misplays_on_immediately_touched_slots"] += int(touched and misplay)
            counts["third_misplays_on_immediately_touched_slots"] += int(touched and misplay and game.lives == 0)
        assert (game.over, game.turn, game.score, game.end) == (True, row["turns"], row["score"], row["end"])
    return dict(counts)


first, second = (json.loads(Path(path).read_text()) for path in sys.argv[1:3])
for field in ("seed", "split", "deals", "physical_deck_sha256", "bridge_sha256", "checkpoint_sha256"):
    assert first[field] == second[field]
groups = first["groups"] | second["groups"]
profiles = {}
for name, data in groups.items():
    audit = audit_games(data["games"], first["seed"])
    assert audit["smartbot_misplays"] == data["summary"]["smartbot_misplays"]
    profiles[name] = {"game_summary": data["summary"], "response_audit": audit}
contrasts = {}
for name, baseline in (("impossible", "casual"), ("clearer-clues", "impossible"),
                       ("clearer-clues", "casual"), ("impossible", "raw")):
    contrasts[f"{name}_vs_{baseline}"] = compare(groups[f"incumbent:{name}"]["games"],
                                               groups[f"incumbent:{baseline}"]["games"], first["seed"])
metadata = {k: first[k] for k in ("seed", "split", "deals", "physical_deck_sha256", "bridge_sha256", "checkpoint_sha256")}
print(json.dumps(dict(metadata=metadata, profiles=profiles, contrasts=contrasts), indent=2))
