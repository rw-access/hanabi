"""Cross-play between two independently initialized published policies on audited decks."""

import argparse
import base64
from collections import Counter
import gzip
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import mean

import numpy as np


def load_shared():
    path = Path(__file__).resolve().parent.parent / "external-learned" / "evaluate.py"
    spec = spec_from_file_location("external_hanabi_shared", path)
    shared = module_from_spec(spec)
    spec.loader.exec_module(shared)
    return shared


ev = load_shared()
torch = ev.torch


def act(actor, name, x, mask, previous, full):
    if full:
        reply = actor.act(
            {
                "priv_s": x.unsqueeze(1),
                "legal_move": mask.unsqueeze(1),
                "eps": torch.zeros((len(x), 1)),
                "h0": previous[:, 0].unsqueeze(1),
                "c0": previous[:, 1].unsqueeze(1),
            }
        )
        return reply["a"].reshape(-1), torch.stack([reply[k][:, 0] for k in ("h0", "c0")], dim=1)
    if name == "obl":
        hidden = {k: previous[:, j].unsqueeze(1) for j, k in enumerate(("h0", "c0"))}
        moves, nxt = actor.greedy_act(x[:, 125:783], x[:, 250:783], mask, hidden)
        updated = torch.stack([nxt[k].squeeze(1) for k in ("h0", "c0")], dim=1)
    else:
        hidden = {k: previous[:, j].transpose(0, 1).contiguous() for j, k in enumerate(("h0", "c0"))}
        moves, nxt = actor.greedy_act(x, mask, hidden)
        updated = torch.stack([nxt[k].transpose(0, 1) for k in ("h0", "c0")], dim=1)
    return moves, updated


def run(decks, names, models, bridge, counters, full=False):
    games = [ev.Game.from_draw_order(d) for d in decks]
    ptrs = [bridge.open(d) for d in decks]
    tapes = [bytearray() for _ in decks]
    carry = [torch.zeros((len(decks), 2, 2, 512)) for _ in names]
    try:
        with torch.inference_mode():
            while live := [i for i, g in enumerate(games) if not g.over]:
                for i in live:
                    bridge.check_board(ptrs[i], games[i])
                proposals = {}
                for seat, (name, actor) in enumerate(zip(names, models)):
                    values = [bridge.features(ptrs[i], games[i], seat, counters) for i in live]
                    x = torch.from_numpy(np.stack([entry[0] for entry in values]))
                    mask = torch.tensor([entry[1] for entry in values], dtype=torch.float32)
                    moves, updated = act(actor, name, x, mask, carry[seat][live], full)
                    carry[seat][live] = updated
                    for i, uid in zip(live, moves.tolist()):
                        if seat == games[i].current:
                            proposals[i] = uid
                        else:
                            ev.require(uid == 20, "Inactive seat did not choose the required no-op")
                for i in live:
                    game, uid = games[i], proposals[i]
                    legal = {ev.move_id(a): a for a in game.view(game.current)["legal"]}
                    ev.require(uid in legal and bridge.lib.advance(ptrs[i], uid), "Illegal policy move")
                    game.apply(legal[uid])
                    tapes[i].append(uid)
                    if game.over:
                        bridge.check_board(ptrs[i], game)
        return [
            {"score": g.score, "end": g.end, "moves": base64.b64encode(tape).decode("ascii")}
            for g, tape in zip(games, tapes)
        ]
    finally:
        for ptr in ptrs:
            bridge.lib.close_match(ptr)


def replay(deck, result, bridge):
    game = ev.Game.from_draw_order(deck)
    handle = bridge.open(deck)
    tape = base64.b64decode(result["moves"], validate=True)
    try:
        for uid in tape:
            ev.require(not game.over, "Tape continues after termination")
            bridge.check_board(handle, game)
            legal = {ev.move_id(a): a for a in game.view(game.current)["legal"]}
            ev.require(
                bridge.lib.mask(handle, game.current) == sum(1 << m for m in legal), "Replay mask mismatch"
            )
            ev.require(uid in legal and bridge.lib.advance(handle, uid), "Replay rejected move")
            game.apply(legal[uid])
        bridge.check_board(handle, game)
        ev.require(
            game.over and (game.score, game.end) == (result["score"], result["end"]), "Replay ending mismatch"
        )
    finally:
        bridge.lib.close_match(handle)
    return len(tape)


def summarize(rows, orders):
    by_seat = {}
    scores = []
    ends = Counter()
    for order in orders:
        games = [row["games"]["/".join(order)] for row in rows]
        by_seat["/".join(order)] = mean(g["score"] for g in games)
        scores.append([g["score"] for g in games])
        ends.update(g["end"] for g in games)
    paired = np.mean(scores, axis=0)
    rng = np.random.default_rng(14917)
    sampled = rng.integers(len(rows), size=(4096, len(rows)))
    return {
        "physical_decks": len(rows),
        "games": sum(ends.values()),
        "mean": float(paired.mean()),
        "mean_ci95": np.quantile(paired[sampled].mean(1), [0.025, 0.975]).tolist(),
        "perfect": ends["perfect"],
        "fuses": ends["fuse"],
        "seat_means": by_seat,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agents", choices=tuple(ev.WEIGHTS), nargs=2, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--bridge", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--controls", type=Path, default=ev.HERE)
    p.add_argument("--deals", type=int, default=256)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--full-deals", type=int, default=8)
    a = p.parse_args()
    left, right = a.agents
    ev.require(
        left != right and 0 < a.full_deals <= a.deals and a.batch > 0 and not a.output.exists(), "Invalid run"
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    bridge = ev.Bridge(a.bridge)
    helper = ev.helper()
    agents = {name: ev.load_agent(a.assets, name) for name in a.agents}
    orders = [(left, right), (right, left)]
    rows = []
    counts = {"feature_vectors": 0, "largest_knowledge_difference": 0.0}
    checks = {
        "full_actor_prefix_deals": a.full_deals,
        "full_actor_prefix_game_actions": 0,
        "replayed_game_actions": 0,
    }
    full_counts = {"feature_vectors": 0, "largest_knowledge_difference": 0.0}
    self_checks = {}
    for name in a.agents:
        public = a.controls / f"{name}-256.json.gz"
        report = json.loads(gzip.decompress(public.read_bytes()))
        ev.require(report["checkpoint_sha256"] == ev.WEIGHTS[name][1], "Reference model digest differs")
        self_checks[name] = report
    for start in range(0, a.deals, a.batch):
        indices = range(start, min(a.deals, start + a.batch))
        decks = [helper.draw_order(ev.seed_for(i)) for i in indices]
        batch = [
            {
                "index": i,
                "hle_seed": ev.seed_for(i),
                "deck_sha256": ev.sha(json.dumps(d, sort_keys=True).encode()),
                "games": {},
            }
            for i, d in zip(indices, decks)
        ]
        for row in batch:
            for previous in self_checks.values():
                ref = previous["rows"][row["index"]]
                ev.require(
                    row["hle_seed"] == ref["hle_seed"] and row["deck_sha256"] == ref["deck_sha256"],
                    "Control deck mismatch",
                )
        for order in orders:
            result = run(decks, order, [agents[n] for n in order], bridge, counts)
            k = max(0, min(len(decks), a.full_deals - start))
            if k:
                original = run(decks[:k], order, [agents[n] for n in order], bridge, full_counts, full=True)
                ev.require(original == result[:k], "Published full actors differ from greedy action tapes")
                checks["full_actor_prefix_game_actions"] += sum(
                    len(base64.b64decode(z["moves"])) for z in original
                )
            for row, deck, outcome in zip(batch, decks, result):
                checks["replayed_game_actions"] += replay(deck, outcome, bridge)
                row["games"]["/".join(order)] = outcome
        rows.extend(batch)
        print("Deals", len(rows), flush=True)
    ev.require(
        counts["largest_knowledge_difference"] <= 1e-6
        and full_counts["largest_knowledge_difference"] <= 1e-6,
        "Canonical knowledge mismatch",
    )
    ev.require(counts["feature_vectors"] == 2 * checks["replayed_game_actions"], "Seat-update count mismatch")
    report = {
        "format": "hanabi-external-pairs-v1",
        "agents": a.agents,
        "deck_domain": ev.DOMAIN,
        "deck_generator_commit": helper.HLE_COMMIT,
        "actor_commit": ev.UPSTREAM,
        "encoder_commit": ev.FORK,
        "checkpoint_sha256": {n: ev.WEIGHTS[n][1] for n in a.agents},
        "actor_source_sha256": {k: v[1] for k, v in ev.SOURCE.items()},
        "touch_required": True,
        "third_misplay_score": 0,
        "canonical_encoding": counts,
        "full_actor_encoding": full_counts,
        "verification": checks,
        "summary": summarize(rows, orders),
        "rows": rows,
    }
    a.output.write_bytes(gzip.compress((json.dumps(report, separators=(",", ":")) + "\n").encode(), mtime=0))
    print(json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    main()
