"""Run frozen upstream Hanabi agents on fresh audited HLE decks using CPU PyTorch."""

import argparse
import base64
import ctypes as ct
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
from types import ModuleType
import zipfile

os.environ["PYTORCH_JIT"] = "0"
import numpy as np
import torch

from hanabi.accelerated import AcceleratedPolicy, COLORS, move_id, observation
from hanabi.bots import choose
from hanabi.game import Game
from hanabi.team_curriculum import CurriculumPolicy
from hanabi.recurrent_search import load_policy as load_search


HERE = Path(__file__).resolve().parent
DOMAIN = "hanabi-external-learned-20261205-v1"
UPSTREAM = "415804b531447bb4b8adb12100f994d588589cd8"
FORK = "273c5ca7f583f178c63693ab58161ca7887f3a89"
SOURCE = {
    "obl": ("sad-obl_model.py", "56535be95e1675ac5528c94bd1a316501c8ca3a3709ed4c43c8b952e8a1e2205"),
    "sad": ("sad-r2d2.py", "247b6ee2f2271044d28bd6690e75436d9857f56b269fde4366bac45da2a82a00"),
}
WEIGHTS = {
    "obl": ("obl.zip", "5d1b70c7fe653e61513557006c2c5f0736c053c31e81a5ee07e91fbaac455cec"),
    "sad": ("sad-aux-M1.pthw", "ed105dec9c7f62a0c0013169d8cc08bd2fac5602fc78f6c6955a2882779670ac"),
    "sad-op": ("sad-aux-op-M1.pthw", "0ca92a9ca620f1f593b49b090b516262559576e0deb4f5c81b74815727d82d4d"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def seed_for(index):
    return int.from_bytes(hashlib.sha256(f"{DOMAIN}/{index}".encode()).digest()[:4], "little") & 0x7FFFFFFF


def helper():
    path = HERE.parent / "external" / "evaluate.py"
    module = ModuleType("hle_deck_helper")
    module.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module


def load_agent(root, name):
    family = "obl" if name == "obl" else "sad"
    filename, expected = SOURCE[family]
    raw = (root / filename).read_bytes()
    require(sha(raw) == expected, "Upstream inference module digest differs")
    source = raw.decode()
    if family == "obl":
        # Only the sample singleton's device changes. No network method is edited.
        source = source.replace('"cuda:0"', '"cpu"')
    else:
        # The upstream module imports an unused training logger.
        source = source.replace("import common_utils\n", "")
    module = ModuleType("upstream_hanabi_actor")
    exec(compile(source, filename, "exec"), module.__dict__)
    file, expected = WEIGHTS[name]
    if name == "obl":
        with zipfile.ZipFile(root / file) as archive:
            payload = archive.read("obl/obl.pthw")
    else:
        payload = (root / file).read_bytes()
    require(sha(payload) == expected, "Checkpoint digest differs")
    weights = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if name == "obl":
        model = module.obl_model
        # Author-supplied loader drops these eight unused auxiliary tensors.
        for layer in ("core_ffn.1", "core_ffn.3", "pred_2nd", "pred_t"):
            for parameter in ("weight", "bias"):
                del weights[layer + "." + parameter]
    else:
        model = module.R2D2Agent(
            False,
            3,
            0.999,
            0.9,
            "cpu",
            838,
            512,
            21,
            2,
            5,
            False,
            num_fc_layer=1,
            skip_connect=False,
        )
    model.online_net.load_state_dict(weights, strict=True)
    model.eval()
    return model


class Bridge:
    def __init__(self, path):
        self.lib = ct.CDLL(str(path.resolve()))
        self.integers = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        floats = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
        ptr = ct.c_void_p
        for name, args, result in (
            ("open_match", [self.integers], ptr),
            ("close_match", [ptr], None),
            ("advance", [ptr, ct.c_int], ct.c_int),
            ("encode", [ptr, ct.c_int, floats], ct.c_int),
            ("mask", [ptr, ct.c_int], ct.c_uint),
            ("public_board", [ptr, self.integers], None),
        ):
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = args, result

    def open(self, deck):
        # The native draw list interleaves the initial hands. HLE fills seat zero first.
        cards = deck[:10:2] + deck[1:10:2] + deck[10:]
        values = np.array([5 * COLORS.index(c["color"]) + c["rank"] - 1 for c in cards], dtype=np.int32)
        ptr = self.lib.open_match(values)
        require(ptr, "Failed to deal specified physical deck")
        return ptr

    def check_board(self, ptr, game):
        board = np.empty(11, np.int32)
        self.lib.public_board(ptr, board)
        seat, score, ended, lives, clues, remaining = board[:6]
        view = game.view(game.current)
        require(game.over or seat == game.current, "Acting seats differ")
        require(
            (score, bool(ended), lives, clues, remaining)
            == (game.score, game.over, view["lives"], view["clues"], view["remaining"]),
            "Board state differs",
        )
        require(list(board[6:]) == [view["fireworks"][c] for c in COLORS], "Fireworks differ")

    def features(self, ptr, game, seat, counters):
        features = np.empty(838, dtype=np.float32)
        require(self.lib.encode(ptr, seat, features), "Unexpected upstream feature width")
        require(not np.any(features[:125]), "Owner card faces exposed")
        view = game.view(seat)
        expected = observation(view)
        # Hands, full public board, and last public action precede the beliefs.
        require(np.array_equal(features[125:433], expected[:308]), "Canonical public/partner features differ")
        counters["feature_vectors"] += 1
        delta = np.max(np.abs(features[433:783] - expected[308:]))
        counters["largest_knowledge_difference"] = max(counters["largest_knowledge_difference"], float(delta))
        bits = self.lib.mask(ptr, seat)
        expected_mask = (1 << 20) if seat != game.current else sum(1 << move_id(a) for a in view["legal"])
        require(bits == expected_mask, "Upstream and native legal action IDs differ")
        return features, [(bits >> i) & 1 for i in range(21)]


def batch_games(deck_rows, team, name, actor, bridge, curriculum, counters, full_actor=False, recurrent=None):
    games = [Game.from_draw_order(deck) for deck in deck_rows]
    handles = [bridge.open(deck) for deck in deck_rows]
    actions = [[] for _ in games]
    native_carry = [[recurrent.initial_state() for _ in team] for _ in games] if recurrent else None
    # Both seats observe every real turn. Each seat and deal owns its recurrent memory.
    carry = torch.zeros(len(games), 2, 2, 2, 512)
    try:
        with torch.inference_mode():
            while any(not g.over for g in games):
                features, masks, slots = [], [], []
                proposals = {}
                for i, (g, ptr) in enumerate(zip(games, handles)):
                    if g.over:
                        continue
                    bridge.check_board(ptr, g)
                    v = g.view(g.current)
                    native_mask = sum(1 << move_id(x) for x in v["legal"])
                    require(native_mask == bridge.lib.mask(ptr, g.current), "Acting legal mask differs")
                    for seat, policy in enumerate(team):
                        if policy == name:
                            x, mask = bridge.features(ptr, g, seat, counters)
                            features.append(x)
                            masks.append(mask)
                            slots.append((i, seat))
                        elif seat == g.current:
                            if policy in ("recurrent", "search"):
                                action, native_carry[i][seat] = recurrent.step(v, native_carry[i][seat])
                            else:
                                action = (
                                    curriculum.choose(v) if policy == "curriculum" else choose(v, "lantern")
                                )
                            proposals[i] = move_id(action)
                if slots:
                    pos, seats = zip(*slots)
                    x = torch.from_numpy(np.array(features))
                    mask = torch.tensor(masks, dtype=torch.float32)
                    prev = carry[list(pos), list(seats)]
                    if full_actor:
                        # Independent replay enters the complete upstream actor. This validates
                        # the optimized greedy feature slices and recurrent axis conventions.
                        args = {
                            "priv_s": x.unsqueeze(1),
                            "legal_move": mask.unsqueeze(1),
                            "eps": torch.zeros((len(slots), 1)),
                            "h0": prev[:, 0].unsqueeze(1),
                            "c0": prev[:, 1].unsqueeze(1),
                        }
                        reply = actor.act(args)
                        uid = reply["a"].reshape(-1)
                        new = torch.stack([reply[k][:, 0] for k in ("h0", "c0")], dim=1)
                    elif name == "obl":
                        hid = {k: prev[:, j].unsqueeze(1) for j, k in enumerate(("h0", "c0"))}
                        uid, nxt = actor.greedy_act(x[:, 125:783], x[:, 250:783], mask, hid)
                        new = torch.stack([nxt[k].squeeze(1) for k in ("h0", "c0")], dim=1)
                    else:
                        hid = {k: prev[:, j].transpose(0, 1).contiguous() for j, k in enumerate(("h0", "c0"))}
                        uid, nxt = actor.greedy_act(x, mask, hid)
                        new = torch.stack([nxt[k].transpose(0, 1) for k in ("h0", "c0")], dim=1)
                    carry[list(pos), list(seats)] = new
                    for (i, seat), move in zip(slots, uid.tolist()):
                        if seat == games[i].current:
                            proposals[i] = move
                        else:
                            require(move == 20, "Nonacting player must select no-op")
                for i, uid in proposals.items():
                    g = games[i]
                    native = {move_id(a): a for a in g.view(g.current)["legal"]}
                    require(uid in native, "Policy returned illegal move")
                    require(bridge.lib.advance(handles[i], uid), "Original HLE rejected move")
                    g.apply(native[uid])
                    actions[i].append(uid)
                    if g.over:
                        bridge.check_board(handles[i], g)
        return [
            {"score": g.score, "end": g.end, "moves": base64.b64encode(bytes(a)).decode()}
            for g, a in zip(games, actions)
        ]
    finally:
        for ptr in handles:
            bridge.lib.close_match(ptr)


def summarize(rows, teams, name):
    rng = np.random.default_rng(14917)
    resamples = rng.integers(len(rows), size=(4096, len(rows)))
    partners = [p for p in ("curriculum", "lantern", "recurrent", "search") if (name, p) in teams]
    panels = {f"{name}/self": [(name, name)]}
    for partner in partners:
        panels[f"{name}/{partner}"] = [(name, partner), (partner, name)]
        panels[f"{partner}/self"] = [(partner, partner)]
    means, result = {}, {}
    for label, orders in panels.items():
        outcomes = [[r["games"]["/".join(order)] for order in orders] for r in rows]
        score = np.array([[g["score"] for g in pair] for pair in outcomes])
        values = score.mean(axis=1)
        means[label] = values
        result[label] = {
            "games": int(score.size),
            "mean": float(values.mean()),
            "ci95": np.quantile(values[resamples].mean(1), [0.025, 0.975]).tolist(),
            "perfect": int((score == 25).sum()),
            "fuses": sum(g["end"] == "fuse" for pair in outcomes for g in pair),
            "seat_means": dict(zip(("/".join(o) for o in orders), score.mean(axis=0).tolist())),
        }
    for partner in partners:
        label = f"{name}/{partner}"
        d = means[label] - means[f"{name}/self"]
        result[label]["gain_over_external_self"] = {
            "mean": float(d.mean()),
            "ci95": np.quantile(d[resamples].mean(1), [0.025, 0.975]).tolist(),
        }
    return result


def team_orders(name, panel):
    partners = (panel,) if panel in ("recurrent", "search") else ("curriculum", "lantern")
    return [
        (name, name),
        *(order for p in partners for order in ((name, p), (p, name))),
        *((p, p) for p in partners),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--bridge", type=Path, required=True)
    parser.add_argument("--panel", choices=("core", "recurrent", "search"), default="core")
    parser.add_argument("--agent", choices=WEIGHTS, required=True)
    parser.add_argument("--deals", type=int, default=64)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists() and args.deals > 0 and args.batch > 0, "Invalid output or budget")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    actor = load_agent(args.assets, args.agent)
    bridge = Bridge(args.bridge)
    deck_helper = helper()
    curriculum_path = HERE.parent / "mixed" / "curriculum.npz"
    curriculum = CurriculumPolicy.load(curriculum_path)
    n = args.agent
    teams = team_orders(n, args.panel)
    recurrent_path = HERE.parent / "models" / "recurrent.npz"
    recurrent = AcceleratedPolicy.load(recurrent_path) if args.panel == "recurrent" else None
    if args.panel == "search":
        recurrent_path = HERE.parent / "clues" / "prefix-search.npz"
        recurrent = load_search(recurrent_path)
    rows = []
    counts = {"feature_vectors": 0, "largest_knowledge_difference": 0.0}
    for start in range(0, args.deals, args.batch):
        indices = list(range(args.start + start, args.start + min(start + args.batch, args.deals)))
        seeds = [seed_for(i) for i in indices]
        decks = [deck_helper.draw_order(s) for s in seeds]
        batch = [
            {
                "index": i,
                "hle_seed": s,
                "deck_sha256": sha(json.dumps(d, sort_keys=True).encode()),
                "games": {},
            }
            for i, s, d in zip(indices, seeds, decks)
        ]
        for team in teams:
            games = batch_games(decks, team, n, actor, bridge, curriculum, counts, recurrent=recurrent)
            for row, game in zip(batch, games):
                row["games"]["/".join(team)] = game
        rows.extend(batch)
        print(f"Completed {len(rows)} deals", flush=True)
    require(len({r["deck_sha256"] for r in rows}) == len(rows), "Duplicate physical deck")
    report = {
        "format": "hanabi-external-learned-v1",
        "agent": n,
        "panel": args.panel,
        "start": args.start,
        "deck_domain": DOMAIN,
        "deals": len(rows),
        "actor_source_commit": UPSTREAM,
        "encoder_commit": FORK,
        "deck_generator_commit": deck_helper.HLE_COMMIT,
        "checkpoint_sha256": WEIGHTS[n][1],
        "curriculum_sha256": sha(curriculum_path.read_bytes()),
        "strict": True,
        "fuse_score": 0,
        "parity": counts,
        "summary": summarize(rows, teams, n),
        "rows": rows,
    }
    if recurrent is not None:
        report["recurrent_sha256"] = sha(recurrent_path.read_bytes())
    payload = (json.dumps(report, separators=(",", ":")) + "\n").encode()
    args.output.write_bytes(gzip.compress(payload, mtime=0) if args.output.suffix == ".gz" else payload)
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
