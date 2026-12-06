"""Evaluate frozen two-player policies with pinned native SmartBot on strict deals."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from queue import Empty, Queue
import re
import resource
import subprocess
import sys
import tempfile
from threading import Thread

from hanabi.accelerated import AcceleratedPolicy, COLORS, move_id
from hanabi.evaluate import deal_seeds, paired_lift
from hanabi.game import Game

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "panel"))
from frozen_safety_controls import RecurrentGuard

NATIVE_COLORS = ("red", "orange", "yellow", "green", "blue")
NATIVE_CHARS = "roygb"
PROFILE = {"raw": ("none", 0), "casual": ("last", 0), "clearer-clues": ("public", 1.5)}
ORDINALS = {
    3: ("oldest", "middle", "newest"),
    4: ("oldest", "second-oldest", "second-newest", "newest"),
    5: ("oldest", "second-oldest", "middle", "second-newest", "newest"),
}
STOCK_CARD = re.compile(r"^Player (\d) (played|discarded|tried to play) his (\S+) card \(([1-5])([roygb])\)(.*)$")
STOCK_HINT = re.compile(r"^Player (\d) told player (\d) that .* (red|orange|yellow|green|blue|[1-5]s?)\.$")
STOCK_SCORE = re.compile(r"SmartBot scored (\d+) points in that game")
STOCK_FUSES = re.compile(r"Mulligans used: (\d+)")


def open_deals(root, count):
    for index in range(count):
        seed, _ = deal_seeds("test", root, index)
        draw = Game(seed=seed).initial_draw_order()
        # Game alternates the initial draw. The C++ server deals an entire hand at a time.
        native = draw[:10:2] + draw[1:10:2] + draw[10:]
        yield seed, draw, [(COLORS.index(card["color"]), card["rank"] - 1) for card in native]


def wire_action(seat, kind, first, second):
    if kind in ("play", "discard"):
        assert second == -1 and 0 <= first < 5
        return {"type": kind, "index": first}
    assert first == 1 - seat and 0 <= second < 5
    if kind == "color":
        return {"type": "hint", "kind": kind, "value": COLORS[second]}
    assert kind == "rank"
    return {"type": "hint", "kind": kind, "value": second + 1}


def bridged_game(binary, deck, draw, seat, policy):
    game = Game.from_draw_order(draw)
    memory = policy.initial_state() if policy else None
    pending = result = None
    actions = []
    misplays = [0, 0]
    checks = perfect_native_draws = 0
    messages = Queue()

    def forward(stdout):
        for line in stdout:
            messages.put(line)
        messages.put(None)

    with tempfile.TemporaryFile(mode="w+") as error, subprocess.Popen(
        [str(binary), str(seat)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=error,
        text=True, bufsize=1,
    ) as native:
        reader = Thread(target=forward, args=(native.stdout,), daemon=True)
        reader.start()
        try:
            native.stdin.write(" ".join(f"{color} {rank}" for color, rank in deck) + "\n")
            native.stdin.flush()
            while True:
                try:
                    line = messages.get(timeout=15)
                except Empty as exc:
                    raise RuntimeError(f"Native bridge stopped responding after {game.turn} moves") from exc
                if line is None:
                    break
                topic, *fields = line.split()
                if topic == "@end":
                    assert result is None and pending is None and game.over
                    stacks, lives = map(int, fields)
                    assert stacks == sum(game.fireworks.values()) and lives == game.lives
                    assert game.score == (stacks if lives else 0)
                    result = dict(score=game.score, end=game.end, turns=game.turn, actions=actions,
                                  misplays=misplays, compared_legal_masks=checks,
                                  perfect_native_draws=perfect_native_draws)
                    continue
                assert not game.over and result is None and game.turn < 100, line
                actor = int(fields[0])
                assert actor == game.current, (line, game.current)
                view = game.view(actor)
                if topic == "@want":
                    assert actor == seat and pending is None and policy is not None, line
                    mask = sum(1 << move_id(move) for move in view["legal"])
                    assert len(fields) == 2 and int(fields[1]) == mask, (line, mask)
                    action, memory = policy.step(view, memory)
                    assert action in view["legal"], action
                    pending = move_id(action)
                    native.stdin.write(f"{pending}\n")
                    native.stdin.flush()
                    checks += 1
                    continue
                assert topic == "@move" and len(fields) == 8, line
                _, kind, first, second, stacks, hints, lives, remaining = fields
                action = wire_action(actor, kind, int(first), int(second))
                assert action in view["legal"], (line, view["legal"])
                code = move_id(action)
                assert (actor == seat and code == pending) or (actor != seat and pending is None), line
                pending = None
                actions.append(code)
                game.apply(action)
                after = game.view(game.current)
                misplays[actor] += int(game.lives < view["lives"])
                assert (sum(game.fireworks.values()), game.clues, game.lives) == (
                    int(stacks), int(hints), int(lives)), line
                # The stock server draws before testing a completed five-stack game.
                # Game ends immediately when the 25th card is played.
                final_draw = int(game.end == "perfect" and after["remaining"] > 0)
                assert after["remaining"] - final_draw == int(remaining), line
                perfect_native_draws += final_draw
            status = native.wait(timeout=5)
            if status or result is None:
                error.seek(0)
                raise RuntimeError(f"Native exit {status} after {game.turn} moves: {error.read().strip()}")
        finally:
            if native.poll() is None:
                native.kill()
    return result


def original_game(binary, deck, draw):
    payload = " ".join(f"{rank + 1}{NATIVE_CHARS[color]}" for color, rank in deck)
    native = subprocess.run([str(binary), "--deck", "--players", "2", "--seed", "1"], input=payload,
                            capture_output=True, text=True, timeout=15, check=True)
    game = Game.from_draw_order(draw)
    actions = []
    for line in native.stderr.splitlines():
        card = STOCK_CARD.fullmatch(line)
        hint = STOCK_HINT.fullmatch(line)
        if card:
            player, kind, ordinal, rank, color, suffix = card.groups()
            seat = int(player)
            view = game.view(seat)
            slot = ORDINALS[len(view["hand"])].index(ordinal)
            action = {"type": "discard" if kind == "discarded" else "play", "index": slot}
            assert suffix == (" but failed." if kind == "tried to play" else "."), line
        elif hint:
            player, recipient, value = hint.groups()
            seat = int(player)
            assert int(recipient) == 1 - seat
            kind = "rank" if value[0].isdigit() else "color"
            param = int(value[0]) if kind == "rank" else COLORS[NATIVE_COLORS.index(value)]
            action = {"type": "hint", "kind": kind, "value": param}
        else:
            continue
        assert seat == game.current and not game.over, line
        game.apply(action)
        actions.append(move_id(action))
        if card:
            event = game.view(seat)["history"][-1]
            assert event["card"] == {"rank": int(rank), "color": COLORS[NATIVE_CHARS.index(color)]}, line
            if kind != "discarded":
                assert bool(event["success"]) == (kind == "played"), line
    assert game.over and len(actions) == game.turn
    assert int(STOCK_SCORE.search(native.stdout)[1]) == sum(game.fireworks.values())
    assert int(STOCK_FUSES.search(native.stdout)[1]) == 3 - game.lives
    return dict(actions=actions, score=game.score, end=game.end, turns=game.turn)


def checkpoint(argument):
    name, sep, path = argument.partition("=")
    if not name or not sep or not path or ":" in name:
        raise argparse.ArgumentTypeError("Use NAME=NPZ")
    return name, Path(path)


def summarize(games):
    count = len(games)
    return dict(games=count, mean_score=sum(row["score"] for row in games) / count,
                end_reasons=dict(Counter(row["end"] for row in games)),
                compared_legal_masks=sum(row["compared_legal_masks"] for row in games),
                perfect_native_draws=sum(row["perfect_native_draws"] for row in games))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge", type=Path, required=True)
    parser.add_argument("--original-stock", type=Path, help="Compare both native SmartBot executables on every stock deal")
    parser.add_argument("--checkpoint", type=checkpoint, action="append", default=[])
    parser.add_argument("--profiles", nargs="+", choices=tuple(PROFILE), default=list(PROFILE))
    parser.add_argument("--seed", type=int, default=8621331)
    parser.add_argument("--deals", type=int, default=128)
    parser.add_argument("--reference", type=Path, help="Optional earlier receipt on the same deals for same-profile contrasts")
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    names = [name for name, _ in opts.checkpoint]
    if opts.seed < 0 or opts.deals < 1 or opts.output.exists():
        parser.error("Use a nonnegative seed, positive count and new output path")
    if (not opts.checkpoint and not opts.original_stock) or len(names) != len(set(names)):
        parser.error("Request stock or uniquely named checkpoints")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    table = list(open_deals(opts.seed, opts.deals))
    bridge = opts.bridge.resolve()
    payload = bytes(value for _, _, deck in table for card in deck for value in card)
    report = dict(seed=opts.seed, split="test", deals=len(table), physical_deck_sha256=sha256(payload).hexdigest(),
                  bridge_sha256=sha256(bridge.read_bytes()).hexdigest(), touch_required=True,
                  checkpoint_sha256={}, profiles={name: PROFILE[name] for name in opts.profiles}, groups={})
    if opts.original_stock:
        original = opts.original_stock.resolve()
        games = []
        for index, (_, draw, deck) in enumerate(table):
            native = bridged_game(bridge, deck, draw, -1, None)
            stock = original_game(original, deck, draw)
            assert all(native[key] == stock[key] for key in stock), (index, native, stock)
            games.append(dict(deal=index, **native))
        report["original_stock_sha256"] = sha256(original.read_bytes()).hexdigest()
        report["stock"] = dict(summary=summarize(games), games=games)
        print(json.dumps(dict(group="stock", **report["stock"]["summary"])), flush=True)

    for name, path in opts.checkpoint:
        base = AcceleratedPolicy.load(path)
        report["checkpoint_sha256"][name] = sha256(path.read_bytes()).hexdigest()
        for profile in opts.profiles:
            rule, penalty = PROFILE[profile]
            policy = base if profile == "raw" else RecurrentGuard(base, rule, penalty)
            games = [dict(deal=index, seat=seat, **bridged_game(bridge, deck, draw, seat, policy))
                     for index, (_, draw, deck) in enumerate(table) for seat in (0, 1)]
            group = name + ":" + profile
            summary = summarize(games)
            summary["candidate_misplays"] = sum(row["misplays"][row["seat"]] for row in games)
            summary["smartbot_misplays"] = sum(row["misplays"][1 - row["seat"]] for row in games)
            summary["candidate_third_misplays"] = sum(
                row["end"] == "fuse" and (row["turns"] - 1) % 2 == row["seat"] for row in games
            )
            summary["smartbot_third_misplays"] = summary["end_reasons"].get("fuse", 0) - summary["candidate_third_misplays"]
            report["groups"][group] = dict(summary=summary, games=games)
            print(json.dumps(dict(group=group, **summary)), flush=True)

    reference = json.loads(opts.reference.read_text()) if opts.reference else report
    keys = ("seed", "split", "deals", "physical_deck_sha256", "bridge_sha256")
    assert all(reference[key] == report[key] for key in keys)
    for name, group in report["groups"].items():
        profile = name.split(":")[1]
        target = "incumbent:" + (profile if opts.reference else "casual")
        if target == name or target not in reference["groups"]:
            continue
        first = group["games"]
        second = reference["groups"][target]["games"]
        pairs = list(zip(first, second, strict=True))
        assert all((a["deal"], a["seat"]) == (b["deal"], b["seat"]) for a, b in pairs)
        score = [a["score"] - b["score"] for a, b in pairs]
        fuses = [100 * (int(a["end"] == "fuse") - int(b["end"] == "fuse")) for a, b in pairs]
        group["summary"]["paired_vs_" + target] = dict(
            score=paired_lift([(score[i] + score[i + 1]) / 2 for i in range(0, len(score), 2)], opts.seed),
            fuse_out_percentage_points=paired_lift([(fuses[i] + fuses[i + 1]) / 2 for i in range(0, len(fuses), 2)], opts.seed),
        )
    with opts.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
