import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { test } from "node:test";
import { applyMove, createGame, createSoloSession, viewGame } from "../hanabi/static/solo-worker.js";

test("local engine matches both Python seat views through the final turn", () => {
  const fixture = execFileSync("python3", ["-c", `
from json import dumps
from random import Random
from hanabi.game import COLORS, COPIES, Game, RANKS

suite = []
for seed in (42, 79, 163):
    for empty in (False, True):
        game = Game(seed, empty_clues=empty)
        draw_order = game.initial_draw_order()
        rng = Random(seed + 1)
        script = []
        # Two long trajectories alternate hints and discards. The third
        # plays the oldest card to exercise a third strike and score reset.
        while not game.over:
            views = [game.view(0), game.view(1)]
            legal = views[game.current]["legal"]
            kind = "play" if seed == 163 else ("hint" if game.clues == 8 else "discard")
            choices = [move for move in legal if move["type"] == kind]
            move = choices[0] if kind == "play" else rng.choice(choices)
            script.append([views, move])
            game.apply(move)
        suite.append([draw_order, empty, script, [game.view(0), game.view(1)]])
# Both seats can finish the stacks simply by playing their oldest cards
# on alternating turns, starting with one useful copy of each rank.
distinct = [{"color": color, "rank": rank} for color in COLORS for rank in RANKS]
draw_order = distinct + [card for card in distinct for _ in range(COPIES[card["rank"]] - 1)]
for empty in (False, True):
    game = Game.from_draw_order(draw_order, empty_clues=empty)
    script = []
    while not game.over:
        move = {"type": "play", "index": 0}
        script.append([[game.view(0), game.view(1)], move])
        game.apply(move)
    assert game.end == "perfect"
    suite.append([draw_order, empty, script, [game.view(0), game.view(1)]])
print(dumps(suite))
`], { encoding: "utf8", maxBuffer: 8 * 1024 * 1024 });
  for (const [drawOrder, emptyClues, script, ending] of JSON.parse(fixture)) {
    const game = createGame(drawOrder, { emptyClues });
    for (const [views, move] of script) {
      assert.deepEqual([viewGame(game, 0), viewGame(game, 1)], views);
      applyMove(game, move);
    }
    assert.deepEqual([viewGame(game, 0), viewGame(game, 1)], ending);
  }
});

test("a hidden card exchange leaves the owning seat's entire view identical", () => {
  const copies = [3, 2, 2, 2, 1];
  const drawOrder = ["red", "yellow", "green", "blue", "white"].flatMap((color) =>
    copies.flatMap((count, i) => Array.from({ length: count }, () => ({ color, rank: i + 1 }))));
  const alternate = drawOrder.slice();
  [alternate[0], alternate[12]] = [alternate[12], alternate[0]];
  const original = createGame(drawOrder);
  const swapped = createGame(alternate);
  assert.deepEqual(viewGame(swapped, 0), viewGame(original, 0));
  assert.notDeepEqual(viewGame(swapped, 1).partner, viewGame(original, 1).partner);
});

test("solo requests expose just the human view and commit a move pair once", async () => {
  let observed;
  const request = createSoloSession(async (mode) => {
    assert.equal(mode, "casual");
    return {
      getState: () => 0,
      restoreState() {},
      choose(view) {
        observed = view;
        return view.legal.find((move) => move.type === "hint");
      },
    };
  });
  assert.equal(await request("view"), null);
  const first = await request("new");
  const action = first.legal.find((move) => move.type === "hint");
  const choice = { id: first.id, turn: first.turn, action };
  await assert.rejects(request("move", { ...choice, action: { ...action, extra: true } }), /not legal/);
  assert.deepEqual(await request("view"), first);

  const after = await request("move", choice);
  assert.equal(after.turn, 2);
  assert.equal(after.current, 0);
  assert.equal(observed.current, 1);
  assert.equal(observed.seat, 1);
  assert.deepEqual(observed.hand.map(Object.keys), Array.from({ length: 5 }, () => ["colors", "ranks"]));
  assert.deepEqual(after.hand.map(Object.keys), Array.from({ length: 5 }, () => ["colors", "ranks"]));
  assert.equal(Object.hasOwn(after, "deck"), false);
  assert.equal(Object.hasOwn(after, "hands"), false);
  await assert.rejects(request("move", choice), /position has changed/);
  assert.deepEqual(await request("view"), after);
});

test("saved solo deals resume lazily and preserve carry through writes and failures", async () => {
  let record;
  let fail = false;
  const store = {
    async read() { return structuredClone(record); },
    async write(next, previous) {
      if (fail) throw new Error("Storage unavailable");
      if (previous && (record.id !== previous.id || record.game.turn !== previous.game.turn)) return false;
      record = structuredClone(next);
      return true;
    },
  };
  let loads = 0;
  const makePartner = async (mode) => {
    assert.equal(mode, "competitive");
    loads++;
    let carry = 0;
    return {
      getState: () => carry,
      restoreState(value) { carry = value; },
      choose(view) {
        carry++;
        return view.legal.find((move) => move.type === "hint");
      },
    };
  };
  const hint = (game) => ({
    id: game.id, turn: game.turn, action: game.legal.find((move) => move.type === "hint"),
  });

  const first = createSoloSession(makePartner, store);
  assert.equal(await first("resume"), null);
  assert.equal(loads, 0);
  const initial = await first("new", { mode: "competitive" });
  assert.equal(initial.saved, true);
  const after = await first("move", hint(initial));
  assert.equal(after.turn, 2);
  assert.equal(record.carry, 1);

  const second = createSoloSession(makePartner, store);
  assert.deepEqual(await second("resume"), after);
  assert.equal(loads, 1);
  const advance = await second("move", hint(after));
  assert.equal(advance.turn, 4);
  assert.equal(record.carry, 2);
  await assert.rejects(first("move", hint(after)), /changed in another tab/);
  assert.deepEqual(await first("view"), after);
  assert.deepEqual(await first("resume"), advance);

  fail = true;
  await assert.rejects(second("move", hint(advance)), /Storage unavailable/);
  assert.deepEqual(await second("view"), advance);
  assert.equal(record.carry, 2);
  fail = false;
  assert.equal((await second("move", hint(advance))).turn, 6);
  assert.equal(record.carry, 3);
});
