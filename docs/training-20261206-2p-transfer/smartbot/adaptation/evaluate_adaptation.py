"""Test a previously fixed response-triggered clue penalty in strict Classic Hanabi."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys

from hanabi.accelerated import AcceleratedPolicy, COLORS, move_id
from hanabi.evaluate import deal_seeds, paired_lift
from hanabi.game import Game

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluate import RecurrentGuard, bridged_game, original_game

SEEDS = {"validation": 8621351, "test": 8621352}
DEALS = 192
INITIAL_PENALTY = 1.5
RAISED_PENALTY = 3.0
EXPECTED_CHECKPOINT = "36f902070d07c119d13cfa72b81ec8a729801605393607160a1da5beeb4f2e31"


def missed_touched_play(history, seat):
    """Use only the two public actions just before this actor's next turn."""
    if len(history) < 2:
        return False
    clue, response = history[-2:]
    return (clue["player"] == seat and clue["type"] == "hint"
            and response["player"] == 1 - seat and response["type"] == "play"
            and not response["success"] and response["index"] in clue["matched"])


class AdaptiveClearer:
    def __init__(self, base):
        self.initial = RecurrentGuard(base, "public", INITIAL_PENALTY)
        self.raised = RecurrentGuard(base, "public", RAISED_PENALTY)

    def initial_state(self):
        return self.initial.initial_state(), False

    def step(self, view, state):
        memory, raised = state
        raised = raised or missed_touched_play(view["history"], view["seat"])
        profile = self.raised if raised else self.initial
        action, memory = profile.step(view, memory)
        return action, (memory, raised)


def read_deck(split, index):
    seed, _ = deal_seeds(split, SEEDS[split], index)
    draw = Game(seed).initial_draw_order()
    native_order = draw[:10:2] + draw[1:10:2] + draw[10:]
    return draw, [(COLORS.index(card["color"]), card["rank"] - 1) for card in native_order]


def self_game(draw, policy):
    game = Game.from_draw_order(draw)
    memory = [policy.initial_state(), policy.initial_state()]
    actions = []
    while not game.over and game.turn < 100:
        seat = game.current
        view = game.view(seat)
        action, memory[seat] = policy.step(view, memory[seat])
        game.apply(action)
        actions.append(move_id(action))
    assert game.over
    return dict(score=game.score, end=game.end, turns=game.turn, actions=actions)


def replay_evidence(draw, result, tracked):
    """Count eligible triggers and subsequent hints by independent tape replay."""
    game = Game.from_draw_order(draw)
    observed = set()
    hints = 0
    for move in result["actions"]:
        seat = game.current
        view = game.view(seat)
        action = {move_id(choice): choice for choice in view["legal"]}[move]
        if seat in tracked:
            if missed_touched_play(view["history"], seat):
                observed.add(seat)
            hints += int(seat in observed and action["type"] == "hint")
        game.apply(action)
    assert (game.score, game.over, game.end, game.turn) == (result["score"], True, result["end"], result["turns"])
    return {"observed_trigger": bool(observed), "seats_with_trigger": len(observed), "subsequent_hints": hints}


def summarize(rows):
    return dict(games=len(rows), score=sum(x["score"] for x in rows) / len(rows),
                fuse_outs=sum(x["end"] == "fuse" for x in rows), perfect=sum(x["end"] == "perfect" for x in rows),
                games_with_observed_trigger=sum(x["observed_trigger"] for x in rows),
                seats_with_observed_trigger=sum(x["seats_with_trigger"] for x in rows),
                hints_after_trigger=sum(x["subsequent_hints"] for x in rows),
                turns=sum(x["turns"] for x in rows),
                compared_legal_masks=sum(x.get("compared_legal_masks", 0) for x in rows))


def compare(rows, controls, seats, seed):
    pairs = list(zip(rows, controls, strict=True))
    assert all((a["deal"], a["seat"]) == (b["deal"], b["seat"]) for a, b in pairs)
    points = [a["score"] - b["score"] for a, b in pairs]
    fused = [100 * (int(a["end"] == "fuse") - int(b["end"] == "fuse")) for a, b in pairs]

    def by_deal(values):
        return [sum(values[j:j + seats]) / seats for j in range(0, len(values), seats)]

    return {"paired_score": paired_lift(by_deal(points), seed),
            "paired_fuse_out_percentage_points": paired_lift(by_deal(fused), seed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bridge", type=Path, required=True)
    parser.add_argument("--original-stock", type=Path, required=True)
    parser.add_argument("--phase", choices=SEEDS, required=True)
    parser.add_argument("--validation-receipt", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    checkpoint_hash = sha256(opts.checkpoint.read_bytes()).hexdigest()
    if checkpoint_hash != EXPECTED_CHECKPOINT:
        parser.error("The experiment uses the frozen released checkpoint")
    bridge = opts.bridge.resolve()
    original = opts.original_stock.resolve()
    frozen = dict(checkpoint_sha256=checkpoint_hash, bridge_sha256=sha256(bridge.read_bytes()).hexdigest(),
                  original_stock_sha256=sha256(original.read_bytes()).hexdigest(),
                  evaluator_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  fixed_guard="public", initial_penalty=INITIAL_PENALTY, raised_penalty=RAISED_PENALTY)
    if opts.phase == "test":
        if opts.validation_receipt is None:
            parser.error("The test requires the matching positive validation receipt")
        valid = json.loads(opts.validation_receipt.read_text())
        if (valid["phase"] != "validation" or valid["seed"] != SEEDS["validation"] or valid["deals"] != DEALS
                or valid["frozen"] != frozen or not valid["qualified_for_test"]):
            parser.error("The test requires the matching positive validation receipt")

    tables = [read_deck(opts.phase, i) for i in range(DEALS)]
    stock_scores, stock_fuse_outs, stock_turns = [], 0, 0
    for draw, deck in tables:
        control = bridged_game(bridge, deck, draw, -1, None)
        stock = original_game(original, deck, draw)
        assert all(control[k] == value for k, value in stock.items())
        stock_scores.append(stock["score"])
        stock_fuse_outs += int(stock["end"] == "fuse")
        stock_turns += stock["turns"]

    base = AcceleratedPolicy.load(opts.checkpoint)
    policies = [("fixed", RecurrentGuard(base, "public", INITIAL_PENALTY)),
                ("adaptive", AdaptiveClearer(base))]
    report = dict(phase=opts.phase, seed=SEEDS[opts.phase], deals=DEALS,
                  physical_deck_sha256=sha256(bytes(x for _, deck in tables for card in deck for x in card)).hexdigest(),
                  frozen=frozen, stock=dict(tapes_equal=DEALS, mean=sum(stock_scores) / DEALS,
                                             fuse_outs=stock_fuse_outs, turns=stock_turns),
                  results={}, outcomes={})
    for lineup, seats in (("self", (-1,)), ("smartbot", (0, 1))):
        built = {}
        for name, policy in policies:
            rows = []
            for index, (draw, deck) in enumerate(tables):
                for seat in seats:
                    if seat < 0:
                        result = self_game(draw, policy)
                        tracked = (0, 1)
                    else:
                        result = bridged_game(bridge, deck, draw, seat, policy)
                        tracked = (seat,)
                    row = dict(deal=index, seat=seat, **result, **replay_evidence(draw, result, tracked))
                    rows.append(row)
            built[name] = rows
            print(json.dumps(dict(lineup=lineup, arm=name, **summarize(rows))), flush=True)
        scorecard = {name: summarize(rows) for name, rows in built.items()}
        scorecard["adaptive_minus_fixed"] = compare(built["adaptive"], built["fixed"], len(seats), SEEDS[opts.phase])
        report["results"][lineup] = scorecard
        report["outcomes"][lineup] = {
            name: [{k: v for k, v in row.items() if k != "actions"} for row in rows]
            for name, rows in built.items()
        }
    report["qualified_for_test"] = report["results"]["smartbot"]["adaptive_minus_fixed"]["paired_score"]["ci95"][0] > 0
    with opts.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
