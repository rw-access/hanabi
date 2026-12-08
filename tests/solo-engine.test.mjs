import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { test } from "node:test";
import { applyMove, createGame, createSoloSession, legalMoves, viewGame } from "../hanabi/static/solo-worker.js";

test("local play and saved replays match Python from first deal to final turn", async () => {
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
            script.append([views, move, game.training_hand(0)])
            game.apply(move)
        suite.append([draw_order, empty, script, [game.view(0), game.view(1)], game.training_hand(0)])
# Both seats can finish the stacks simply by playing their oldest cards
# on alternating turns, starting with one useful copy of each rank.
distinct = [{"color": color, "rank": rank} for color in COLORS for rank in RANKS]
draw_order = distinct + [card for card in distinct for _ in range(COPIES[card["rank"]] - 1)]
for empty in (False, True):
    game = Game.from_draw_order(draw_order, empty_clues=empty)
    script = []
    while not game.over:
        move = {"type": "play", "index": 0}
        script.append([[game.view(0), game.view(1)], move, game.training_hand(0)])
        game.apply(move)
    assert game.end == "perfect"
    suite.append([draw_order, empty, script, [game.view(0), game.view(1)], game.training_hand(0)])
print(dumps(suite))
`], { encoding: "utf8", maxBuffer: 8 * 1024 * 1024 });
  for (const [drawOrder, emptyClues, script, ending, finalHand] of JSON.parse(fixture)) {
    const game = createGame(drawOrder, { emptyClues });
    for (const [views, move] of script) {
      assert.deepEqual([viewGame(game, 0), viewGame(game, 1)], views);
      applyMove(game, move);
    }
    assert.deepEqual([viewGame(game, 0), viewGame(game, 1)], ending);
    const id = "existing-saved-deal";
    const previous = structuredClone(game);
    const restored = createSoloSession(() => assert.fail("Review should not load AI weights."), {
      async read() { return { version: 1, id, mode: "casual", game, carry: null }; },
    });
    const live = await restored("resume");
    const frames = [...script, [ending, null, finalHand]];
    for (const [turn, [[view], , ownHand]] of frames.entries()) {
      const expected = { ...view, legal: [], id, mode: "casual", recording: false, saved: true };
      assert.deepEqual(await restored("replay", { id, turn }), expected);
      assert.deepEqual(await restored("replay", { id, turn, reveal: true }), {
        ...expected, revealed_hand: ownHand,
      });
    }
    assert.deepEqual(game, previous);
    assert.deepEqual(await restored("view"), live);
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
  const { can_finish, ...firstFrame } = first;
  assert.equal(can_finish, false);
  assert.deepEqual(await request("replay", { id: first.id, turn: 0 }), { ...firstFrame, legal: [] });
  await assert.rejects(request("review-notes", { id: first.id }), /Finish the deal/);
  await assert.rejects(request("finish", { id: after.id, turn: after.turn }), /still reachable/);
  await assert.rejects(request("replay", { id: first.id, turn: 0, reveal: true }), /Finish the deal/);
  await assert.rejects(request("replay", { id: "old-deal", turn: 0 }), /no longer available/);
  for (const turn of [-1, 1.5, "1", 3]) {
    await assert.rejects(request("replay", { id: first.id, turn }), /valid turn/);
  }
  await assert.rejects(request("replay", { id: first.id, turn: 0, reveal: "true" }), /valid turn/);
  await assert.rejects(request("move", choice), /position has changed/);
  assert.deepEqual(await request("view"), after);
});

test("watching a complete computer game preserves the current and saved solo game", async () => {
  const partners = [];
  let record;
  let writes = 0;
  const request = createSoloSession(async (mode) => {
    const index = partners.length;
    let carry = 0;
    const turns = [];
    const partner = {
      mode, turns, getState: () => carry,
      restoreState(state) { carry = state; },
      choose(view) {
        carry++;
        turns.push(view.turn);
        assert.equal(view.current, view.seat);
        assert.equal(Object.hasOwn(view, "deck"), false);
        assert.equal(Object.hasOwn(view, "revealed_hand"), false);
        assert.ok(view.hand.every((slot) => Object.keys(slot).join() === "colors,ranks"));
        if (index === 0) return view.legal.find((move) => move.type === "hint");
        assert.equal(view.seat, index - 1);
        return view.legal[0];
      },
    };
    partners.push(partner);
    return partner;
  }, {
    async read() { return structuredClone(record); },
    async write(next) { writes++; record = structuredClone(next); return true; },
  });
  const opening = await request("new", { mode: "competitive" });
  const paused = await request("move", {
    id: opening.id, turn: opening.turn, action: opening.legal.find((move) => move.type === "hint"),
  });
  const saved = structuredClone(record);
  await assert.rejects(request("watch", { mode: "invalid" }), /Choose a solo play style/);
  const { frames } = await request("watch");
  assert.deepEqual(partners.map(({ mode }) => mode), ["competitive", "casual", "casual"]);
  const last = frames.at(-1);
  assert.ok(["deck", "fuse", "perfect"].includes(last.end));
  assert.equal(frames.length, last.turn + 1);
  assert.deepEqual(frames[0].history, []);
  assert.equal(frames[0].score, 0);
  assert.equal(frames[0].revealed_hand.length, 5);
  assert.equal(frames[0].partner.length, 5);
  for (const [turn, frame] of frames.entries()) {
    assert.equal(frame.turn, turn);
    assert.equal(frame.current, turn % 2);
    assert.equal(frame.end, turn === last.turn ? last.end : null);
    assert.deepEqual(frame.names, ["Computer 1", "Computer 2"]);
    assert.equal(Object.hasOwn(frame, "deck"), false);
    assert.equal(Object.hasOwn(frame, "beliefs"), false);
    assert.equal(frame.history.length, turn === 0 ? 0 : 1);
    if (turn) {
      assert.equal(frame.history[0].turn, turn);
      assert.equal(frame.history[0].player, (turn - 1) % 2);
    }
  }
  assert.deepEqual(partners[1].turns, frames.slice(0, -1).filter(({ current }) => current === 0).map(({ turn }) => turn));
  assert.deepEqual(partners[2].turns, frames.slice(0, -1).filter(({ current }) => current === 1).map(({ turn }) => turn));
  assert.equal(partners[0].getState(), 1);
  assert.equal(writes, 2);
  assert.deepEqual(record, saved);
  assert.deepEqual(await request("view"), paused);
  assert.deepEqual(await request("resume"), paused);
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

test("resuming with new weights rebuilds AI memory from the saved deal", async () => {
  const game = createGame();
  const clue = (table) => legalMoves(table).find((move) => move.type === "hint");
  applyMove(game, clue(game));
  applyMove(game, clue(game));
  let stored = {
    version: 1, id: "previous-model", mode: "casual", game, carry: [999], modelRevision: "old",
  };
  const seenTurns = [];
  let carry = [];
  const request = createSoloSession(async () => ({
    modelRevision: "new",
    restoreState() { assert.fail("Carrying memory from the old model changes the new model's decisions."); },
    getState: () => carry.slice(),
    choose(view) {
      assert.equal(view.seat, 1);
      seenTurns.push(view.turn);
      carry.push(view.turn);
      return view.legal.find((move) => move.type === "hint");
    },
  }), {
    async read() { return structuredClone(stored); },
    async write(next) { stored = structuredClone(next); return true; },
  });
  const resumed = await request("resume");
  assert.equal(resumed.turn, 2);
  assert.deepEqual(seenTurns, []);
  const result = await request("move", { id: resumed.id, turn: resumed.turn, action: clue(game) });
  assert.equal(result.turn, 4);
  assert.deepEqual(stored.game.history.slice(0, 2), game.history);
  assert.deepEqual(seenTurns, [1, 3]);
  assert.deepEqual(stored.carry, [1, 3]);
  assert.equal(stored.modelRevision, "new");
});

test("a blocked deal banks its score atomically and reviews the same final turn", async () => {
  const copies = [3, 2, 2, 2, 1];
  const colors = ["red", "yellow", "green", "blue", "white"];
  const all = colors.flatMap((color) =>
    copies.flatMap((count, i) => Array.from({ length: count }, () => ({ color, rank: i + 1 }))));
  const nextRank = (color) => color === "red" ? 2 : 1;
  const blockers = all.filter(({ color, rank }) => rank === nextRank(color));
  const redOne = all.find(({ color, rank }) => color === "red" && rank === 1);
  const leading = [redOne, ...blockers];
  const game = createGame([...leading, ...all.filter((card) => !leading.includes(card))]);
  const hint = () => applyMove(game, legalMoves(game).find(({ type }) => type === "hint"));
  applyMove(game, { type: "play", index: 0 });
  while (game.discard.length < blockers.length) {
    const index = game.hands[game.current].findIndex(({ card }) => card.rank === nextRank(card.color));
    if (game.clues === 8 || index === -1) hint();
    else applyMove(game, { type: "discard", index });
  }
  // Use a final ordinary discard while the deck is still available. Banking
  // after that turn must preserve the card drawn by the discard.
  if (game.current === 1) hint();
  hint();
  applyMove(game, { type: "discard", index: 0 });
  assert.equal(game.current, 0);
  assert.ok(game.deck.length > 0);
  const id = "blocked-fixture";
  const turn = game.turn;
  let record = { version: 1, id, mode: "casual", game, carry: 0 };
  let fail = false;
  const save = {
    async read() { return structuredClone(record); },
    async write(next, previous) {
      if (fail) throw new Error("Storage unavailable");
      if (record.id !== previous.id || record.game.turn !== previous.game.turn ||
          record.game.end !== previous.game.end) return false;
      record = structuredClone(next);
      return true;
    },
  };
  const newSession = () => createSoloSession(() => assert.fail("Finishing should not load AI weights."), save);
  const first = newSession();
  const stale = newSession();
  const before = await first("resume");
  assert.equal(before.can_finish, true);
  assert.deepEqual(await stale("resume"), before);
  await assert.rejects(first("finish", { id, turn: turn - 1 }), /position has changed/);
  fail = true;
  await assert.rejects(first("finish", { id, turn }), /Storage unavailable/);
  assert.deepEqual(await first("view"), before);
  fail = false;

  const finished = await first("finish", { id, turn });
  assert.deepEqual(finished, { ...before, end: "blocked", over: true, legal: [], can_finish: false });
  assert.equal(finished.score, 1);
  await assert.rejects(stale("finish", { id, turn }), /changed in another tab/);
  assert.deepEqual(await stale("resume"), finished);
  const { can_finish, ...lastFrame } = finished;
  const revealedHand = game.hands[0].map(({ card }) => card);
  assert.deepEqual(await first("replay", { id, turn, reveal: true }), {
    ...lastFrame, revealed_hand: revealedHand,
  });
  assert.equal((await first("replay", { id, turn: turn - 1 })).over, false);
  assert.deepEqual(await first("view"), finished);
});

test("review notes explain only the seat's mistakes using observations before each move", async () => {
  const counts = [3, 2, 2, 2, 1];
  const cards = ["red", "yellow", "green", "blue", "white"].flatMap((color) =>
    counts.flatMap((count, i) => Array.from({ length: count }, () => ({ color, rank: i + 1 }))));
  const initial = [
    ["red", 1], ["red", 4], ["red", 2], ["red", 4], ["red", 5], ["blue", 5],
    ["red", 2], ["white", 2], ["red", 3], ["green", 4], ["yellow", 5],
  ].map(([color, rank]) => cards.splice(cards.findIndex((c) => c.color === color && c.rank === rank), 1)[0]);
  const game = createGame([...initial, ...cards]);
  const play = (index) => ({ type: "play", index });
  const discard = (index) => ({ type: "discard", index });
  const hint = (kind, value) => ({ type: "hint", kind, value });
  const red = hint("color", "red");
  const two = hint("rank", 2);
  const observations = [[], []];
  const actions = [
    play(0), hint("rank", 4), discard(0), two, red, discard(0), red, discard(0),
    discard(0), red, play(1), two, discard(0), play(0), play(0),
  ];
  for (const action of actions) {
    observations[game.current].push(viewGame(game, game.current));
    applyMove(game, action);
  }
  assert.equal(game.end, "fuse");
  assert.equal(game.history[14].card.color, "yellow");

  let reviewMode;
  let views;
  const newPartner = async (mode) => {
    reviewMode = mode;
    views = [];
    return {
      choose(view) {
        views.push(view);
        assert.equal(view.history.length, view.turn);
        assert.ok(view.hand.every((slot) => Object.keys(slot).join() === "colors,ranks"));
        assert.equal(Object.hasOwn(view, "revealed_hand"), false);
        // A recommendation for a later mistake will depend on earlier calls.
        return views.length > 1 ? view.legal.find((move) => move.type === "hint" &&
          move.kind === "color" && move.value === "red") : view.legal[0];
      },
    };
  };
  const id = "terminal-review";
  const record = { version: 1, id, mode: "competitive", game, carry: new Float32Array(128).fill(1) };
  const store = {
    async read() { return structuredClone(record); },
    async write() { assert.fail("Reading notes must not save a game."); },
  };
  const local = createSoloSession(newPartner, store);
  const before = await local("resume");
  await assert.rejects(local("review-notes", { id: "wrong-id" }), /no longer available/);
  const result = await local("review-notes", { id });
  assert.deepEqual(views, observations[0]);
  assert.equal(reviewMode, "competitive");
  assert.deepEqual(result.notes.map((note) => [note.turn, note.fuseLost, note.lastFuse,
    note.previousScore, note.blockedPoints, note.playChance === null]), [
    [11, true, false, 1, 0, false],
    [13, false, false, 1, 2, true],
    [15, true, true, 1, 1, false],
  ]);
  assert.equal(result.notes[0].playChance, 0);
  assert.ok(result.notes[2].playChance > 0 && result.notes[2].playChance < 1);
  for (const note of result.notes) {
    const { partner } = observations[0].find((frame) => frame.turn === note.turn - 1);
    assert.deepEqual(note.recommendation, {
      ...red, matched: partner.flatMap((card, i) => card.color === "red" ? [i] : []),
    });
  }
  assert.deepEqual(await local("view"), before);

  const hosted = createSoloSession(newPartner);
  const report = (seat) => ({
    seat, history: game.history.map((event) => ({ ...event, hidden_deck: initial })),
    observations: observations[seat].map((frame) => ({
      ...frame, history: game.history, revealed_hand: [{ color: "red", rank: 5 }],
      hand: frame.hand.map((slot) => ({ ...slot, color: "red", rank: 5 })),
    })),
  });
  assert.deepEqual(await hosted("review-notes", { report: report(0) }), result);
  assert.equal(reviewMode, "casual");
  assert.deepEqual(views, observations[0].map(({ over, end, ...frame }) => frame));
  const second = await hosted("review-notes", { report: report(1) });
  assert.deepEqual(second.notes.map(({ turn, blockedPoints }) => [turn, blockedPoints]), [[8, 2], [14, 1]]);
  assert.deepEqual(views, observations[1].map(({ over, end, ...frame }) => frame));
  await assert.rejects(hosted("review-notes", { report: { ...report(0), observations: [] } }), /Invalid game review/);
});
