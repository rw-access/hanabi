import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import { candidateMoves, createPartner } from "../hanabi/static/solo-policy.js";

test("Casual preserves the final life when a card could fail", () => {
  const safePlay = { type: "play", index: 0 };
  const uncertainPlay = { type: "play", index: 1 };
  const clue = { type: "hint", kind: "rank", value: 1 };
  const view = {
    legal: [safePlay, uncertainPlay, clue],
    partner: [{ color: "red", rank: 1 }],
    beliefs: [{ possible: [16] }, { possible: [16, 21] }],
    fireworks: { red: 0, yellow: 0, green: 0, blue: 1, white: 0 },
    lives: 1,
  };
  const own = new Float32Array(125);
  own[0] = 1;
  own[25] = 0.5;
  assert.deepEqual(candidateMoves(view, own, "casual"), [safePlay, clue]);
  assert.deepEqual(candidateMoves(view, own, "competitive"), view.legal);
  assert.deepEqual(candidateMoves({ ...view, lives: 2 }, own, "casual"), view.legal);
  assert.deepEqual(candidateMoves({ ...view, beliefs: undefined }, own, "casual"), [safePlay, clue]);
  assert.deepEqual(candidateMoves({ ...view, legal: [uncertainPlay] }, own, "casual"), [uncertainPlay]);
  const emptyClue = { type: "hint", kind: "rank", value: 5 };
  assert.deepEqual(candidateMoves({ ...view, legal: [uncertainPlay, emptyClue] }, own, "casual"), [emptyClue]);
});

test("the model loads on demand, retries failures, and shares downloaded weights", async (context) => {
  const asset = new URL("../hanabi/static/recurrent.weights", import.meta.url);
  const weights = await readFile(asset);
  let attempts = 0;
  const fetch = context.mock.method(globalThis, "fetch", async (url) => {
    assert.equal(url.href, asset.href);
    if (++attempts === 1) return new Response(null, { status: 503 });
    return new Response(weights);
  });
  assert.equal(fetch.mock.callCount(), 0);
  await assert.rejects(createPartner(), /download/);
  const [first, second] = await Promise.all([createPartner(), createPartner()]);
  assert.equal(fetch.mock.callCount(), 2);
  assert.equal(first.modelRevision, createHash("sha256").update(weights).digest("hex"));
  assert.equal(second.modelRevision, first.modelRevision);
  assert.notEqual(first.choose, second.choose);
});
