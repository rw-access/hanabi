"""Check native observations or native checkpoint decisions against an accelerated replay."""
import argparse
import json
from pathlib import Path

import numpy as np

from hanabi.accelerated import AcceleratedPolicy, COLORS, move_id, observation
from hanabi.game import Game


def verify(data, *, observations=None, policy=None, deals=None):
    count = min(len(data["lengths"]), deals or len(data["lengths"]))
    checked, mismatches, max_error = 0, 0, 0.
    for i in range(count):
        ds = data["decks"][i]
        first = np.column_stack([np.arange(5), np.arange(5, 10)]).ravel()
        cards = np.concatenate([ds[first], ds[10:]])
        game = Game.from_draw_order([{"color":COLORS[c], "rank":int(r) + 1} for c, r in cards])
        hidden = [policy.initial_state() for _ in range(2)] if policy else None
        for t in range(data["lengths"][i]):
            seat = game.current
            view = game.view(seat)
            legal = {move_id(a):a for a in view["legal"]}
            if sum(1 << k for k in legal) != data["masks"][i, t]:
                raise ValueError(f"Legal moves differ at deal {i}, turn {t}")
            chosen = int(data["moves"][i, t])
            if observations is not None:
                difference = np.abs(observation(view) - observations[i, t])
                max_error = max(max_error, difference.max().item())
                if difference.max() > .0003:
                    raise ValueError(f"Observation mismatch deal {i}, turn {t}, features {np.flatnonzero(difference > .0003)[:20]}")
            if policy:
                action, hidden[seat] = policy.step(view, hidden[seat])
                mismatches += int(move_id(action) != chosen)
            game.apply(legal[chosen])
            checked += 1
            if game.score != data["scores"][i, t] or game.over != (t + 1 == data["lengths"][i]):
                raise ValueError(f"Score or termination differs at deal {i}, turn {t}")
    return {"deals":count, "checked_actions":checked, "max_observation_error":max_error, "decision_mismatches":mismatches}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trajectory", type=Path)
    p.add_argument("--observations", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--deals", type=int)
    a = p.parse_args()
    obs = np.load(a.observations, mmap_mode="r") if a.observations else None
    policy = AcceleratedPolicy.load(a.checkpoint) if a.checkpoint else None
    with np.load(a.trajectory, allow_pickle=False) as f:
        result = verify(dict(f), observations=obs, policy=policy, deals=a.deals)
    print(json.dumps(result))
    if result["decision_mismatches"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
