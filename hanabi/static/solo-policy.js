// Recurrent actor exported by scripts/export_browser_model.py.
const COLORS = ["red", "yellow", "green", "white", "blue"];
const BELIEF_COLORS = ["red", "yellow", "green", "blue", "white"];
const COPIES = [3, 2, 2, 2, 1];
const OFFSETS = [0, 3, 5, 7, 9];
const WIDTH = 128;
const MODEL_REVISION = "eebc8fbbd739393750bc473468ff4efd4f37bc8450ec3567efa6cbed73afb399";
const LEGACY_REVISION = "35d7a340cfada50ec6efcb3827aa8dada80d6135d36d811116d532034b001661";
const LAYERS = [
  ["projection", 1033, WIDTH, true],
  ["inputReset", WIDTH, WIDTH, true],
  ["hiddenReset", WIDTH, WIDTH, false],
  ["inputKeep", WIDTH, WIDTH, true],
  ["hiddenKeep", WIDTH, WIDTH, false],
  ["inputProposal", WIDTH, WIDTH, true],
  ["hiddenProposal", WIDTH, WIDTH, true],
  ["context", 2 * WIDTH, WIDTH, true],
  ["policy", WIDTH, 20, true],
  ["move", 34, 48, true],
  ["moveContext", WIDTH, 48, true],
  ["moveOut", 48, 1, true],
];

function decodeWeights(buffer) {
  const magic = String.fromCharCode(...new Uint8Array(buffer, 0, Math.min(buffer.byteLength, 8)));
  const count = LAYERS.reduce((total, [, inputs, outputs, bias]) =>
    total + inputs * outputs + (bias ? outputs : 0), 0);
  if (magic !== "HANABI01" || buffer.byteLength !== 8 + count * Float32Array.BYTES_PER_ELEMENT) {
    throw new Error("Invalid Hanabi model weights.");
  }
  const weights = new Float32Array(buffer, 8);
  if (!weights.every(Number.isFinite)) throw new Error("Invalid Hanabi model weights.");
  const layers = {};
  let offset = 0;
  for (const [name, inputs, outputs, hasBias] of LAYERS) {
    const kernel = weights.subarray(offset, offset + inputs * outputs);
    offset += inputs * outputs;
    const bias = hasBias ? weights.subarray(offset, offset + outputs) : new Float32Array(outputs);
    offset += hasBias ? outputs : 0;
    layers[name] = { kernel, bias };
  }
  return layers;
}

let loading;
async function identifyWeights(buffer, revision) {
  const digest = new Uint8Array(await globalThis.crypto.subtle.digest("SHA-256", buffer));
  const actual = Array.from(digest, (byte) => byte.toString(16).padStart(2, "0")).join("");
  if (actual !== revision) throw new Error("Unexpected Hanabi model version.");
  return { layers: decodeWeights(buffer), revision };
}

async function downloadWeights() {
  const url = new URL("./recurrent.weights", import.meta.url);
  let cache;
  try {
    cache = await globalThis.caches?.open(`hanabi-solo-model-${MODEL_REVISION}`);
    const stored = await cache?.match(url.href);
    if (stored) return await identifyWeights(await stored.arrayBuffer(), MODEL_REVISION);
  } catch {
    // Retry the network if the cache is unavailable or its copy is invalid.
  }
  try {
    const response = await fetch(url, { cache: "reload" });
    if (!response.ok) throw new Error("Could not download the Hanabi teammate.");
    const buffer = await response.arrayBuffer();
    const latest = await identifyWeights(buffer, MODEL_REVISION);
    try {
      await cache?.put(url.href, new Response(buffer));
    } catch {
      // Inference remains available for this page when storage is unavailable.
    }
    return latest;
  } catch (error) {
    try {
      // A device that already cached the previous partner can still play offline.
      const legacy = await globalThis.caches?.open("hanabi-solo-model-v1");
      const saved = await legacy?.match(url.href);
      if (saved) return await identifyWeights(await saved.arrayBuffer(), LEGACY_REVISION);
    } catch {
      // An invalid legacy copy does not replace the download error.
    }
    throw error;
  }
}

async function getWeights() {
  if (!loading) {
    loading = downloadWeights().then((model) => {
      // Try the current release again when another deal starts.
      if (model.revision !== MODEL_REVISION) loading = undefined;
      return model;
    }, (error) => {
      loading = undefined;
      throw error;
    });
  }
  return loading;
}

function cardId(card) {
  return 5 * COLORS.indexOf(card.color) + card.rank - 1;
}

export function moveId(move) {
  if (move.type === "discard") return move.index;
  if (move.type === "play") return 5 + move.index;
  return move.kind === "color" ? 10 + COLORS.indexOf(move.value) : 14 + move.value;
}

function publicMarks(history) {
  const hand = () => Array.from({ length: 5 }, () => new Set());
  const marks = [hand(), hand()];
  let remaining = 40;
  let clues = 8;
  let gained = false;
  for (const action of history) {
    gained = false;
    const seat = action.player;
    if (action.type === "hint") {
      for (const i of action.matched) marks[1 - seat][i].add(moveId(action) - 10);
      clues -= 1;
      continue;
    }
    marks[seat].splice(action.index, 1);
    if (remaining) {
      marks[seat].push(new Set());
      remaining -= 1;
    }
    if (action.type === "discard") {
      clues += 1;
    } else if (action.success && action.card.rank === 5) {
      gained = clues < 8;
      clues = Math.min(8, clues + 1);
    }
  }
  return { marks, gained };
}

function encodeLast(obs, view, gained) {
  const move = view.history.at(-1);
  if (!move) return;
  const last = obs.subarray(253, 308);
  const actor = Number(move.player !== view.seat);
  last[actor] = 1;
  if (move.type === "hint") {
    last[move.kind === "color" ? 4 : 5] = 1;
    last[7 - actor] = 1;
    last[8 + moveId(move) - 10] = 1;
    for (const i of move.matched) last[18 + i] = 1;
  } else {
    last[move.type === "play" ? 2 : 3] = 1;
    last[23 + move.index] = 1;
    last[28 + cardId(move.card)] = 1;
    last[53] = Boolean(move.success);
    last[54] = gained;
  }
}

// Actor features are derived from the same public view as hanabi.accelerated.
// In particular, the count adjustment never looks at the actor's card faces.
export function encodeView(view) {
  const obs = new Float32Array(658);
  const partner = view.partner.map(cardId);
  const heights = COLORS.map(color => view.fireworks[color]);
  const remaining = Int8Array.from({ length: 25 }, (_, id) => COPIES[id % 5] - (id % 5 < heights[Math.floor(id / 5)]));
  const unseen = new Int8Array(25);
  const discarded = new Uint8Array(25);
  for (const card of view.discard) {
    const id = cardId(card);
    obs[203 + 10 * Math.floor(id / 5) + OFFSETS[id % 5] + discarded[id]] = 1;
    discarded[id] += 1;
    remaining[id] -= 1;
  }
  for (let i = 0; i < partner.length; i++) obs[25 * i + partner[i]] = 1;
  unseen.set(remaining);
  for (const id of partner) unseen[id] -= 1;
  obs[125] = view.hand.length < 5;
  obs[126] = partner.length < 5;
  obs.fill(1, 127, 127 + view.remaining);
  for (let c = 0; c < 5; c++) {
    if (heights[c]) obs[166 + 5 * c + heights[c]] = 1;
  }
  obs.fill(1, 192, 192 + view.clues);
  obs.fill(1, 200, 200 + view.lives);
  const { marks, gained } = publicMarks(view.history);
  encodeLast(obs, view, gained);
  const hands = [view.hand, view.partner.map(card => card.knowledge)];
  for (let relative = 0; relative < hands.length; relative++) {
    for (const [i, known] of hands[relative].entries()) {
      const offset = 308 + 175 * relative + 35 * i;
      let total = 0;
      for (const color of known.colors) {
        for (const rank of known.ranks) {
          const id = 5 * COLORS.indexOf(color) + rank - 1;
          obs[offset + id] = remaining[id];
          total += remaining[id];
        }
      }
      for (let id = 0; id < 25; id++) obs[offset + id] /= total;
      for (const flag of marks[(view.seat + relative) % 2][i]) obs[offset + 25 + flag] = 1;
    }
  }

  const own = new Float32Array(125);
  const clues = new Float32Array(250);
  const playable = (id) => id % 5 === heights[Math.floor(id / 5)];
  const obsolete = (id) => id % 5 < heights[Math.floor(id / 5)];
  const critical = (id) => remaining[id] === 1 && !obsolete(id);
  for (let i = 0; i < view.hand.length; i++) {
    const index = 308 + 35 * i;
    let total = 0;
    const features = new Float64Array(15);
    for (let id = 0; id < 25; id++) {
      const n = obs[index + id] > 0 ? unseen[id] : 0;
      if (n <= 0) continue;
      total += n;
      features[0] += n * playable(id);
      features[1] += n * obsolete(id);
      features[2] += n * critical(id);
      features[3] += n * (id % 5 === 4);
      features[4] += 1;
      features[5 + id % 5] += n;
      features[10 + Math.floor(id / 5)] += n;
    }
    for (let f = 0; f < features.length; f++) {
      own[25 * i + f] = features[f] / (f === 4 ? 25 : Math.max(1, total));
    }
    own.set(obs.subarray(index + 25, index + 35), 25 * i + 15);
  }
  for (const [i, id] of partner.entries()) {
    const knowledge = obs.subarray(483 + 35 * i, 508 + 35 * i);
    let apparent = 0;
    for (let j = 0; j < 25; j++) if (playable(j)) apparent += knowledge[j];
    for (const clue of [Math.floor(id / 5), 5 + id % 5]) {
      const start = 25 * clue + i;
      clues[start] = 1;
      clues[start + 5] = playable(id);
      clues[start + 10] = critical(id);
      clues[start + 15] = apparent;
      clues[start + 20] = obsolete(id);
    }
  }
  return { obs, own, clues };
}

function linear(input, { kernel, bias }) {
  // Accumulate one dot product per output with one Float32 rounding at the end.
  const sums = new Float64Array(bias.length);
  for (let i = 0; i < input.length; i++) {
    const value = input[i];
    if (!value) continue;
    const start = i * sums.length;
    for (let j = 0; j < sums.length; j++) sums[j] += value * kernel[start + j];
  }
  return Float32Array.from(sums, (value, i) => Math.fround(value) + bias[i]);
}

const relu = (value) => Math.max(0, value);
const sigmoid = (value) => 1 / (1 + Math.exp(-Math.min(80, Math.max(-80, value))));

export function candidateMoves(view, own, mode) {
  // The model was trained on clues that touch a card.
  const trained = view.legal.filter((move) => move.type !== "hint"
    || view.partner.some((card) => card[move.kind] === move.value));
  if (mode !== "casual" || view.lives !== 1) return trained;

  const surePlay = (slot) => {
    const possible = view.beliefs?.[slot]?.possible;
    if (!possible) return own[25 * slot] === 1;
    return possible.length > 0 && possible.every((id) =>
      view.fireworks[BELIEF_COLORS[Math.floor(id / 5)]] === id % 5);
  };
  const preferred = trained.filter((move) => move.type !== "play" || surePlay(move.index));
  if (preferred.length) return preferred;
  // Keep the score when a clue without matches is the only way to avoid a blind play.
  const safe = view.legal.filter((move) => move.type !== "play");
  return safe.length ? safe : trained;
}

export function recurrentPartner(buffer, mode = "competitive") {
  return partnerWithLayers(decodeWeights(buffer), mode);
}

function partnerWithLayers(layers, mode) {
  let hidden = new Float32Array(WIDTH);
  return {
    getState() {
      return hidden.slice();
    },
    restoreState(state) {
      if (!(state instanceof Float32Array) || state.length !== WIDTH || !state.every(Number.isFinite)) {
        throw new Error("Invalid saved Hanabi teammate state.");
      }
      hidden = state.slice();
    },
    choose(view) {
      const { obs, own, clues } = encodeView(view);
      const features = new Float32Array(1033);
      features.set(obs);
      features.set(own, obs.length);
      features.set(clues, obs.length + own.length);
      const x = linear(features, layers.projection).map(relu);
      const ir = linear(x, layers.inputReset);
      const hr = linear(hidden, layers.hiddenReset);
      const iz = linear(x, layers.inputKeep);
      const hz = linear(hidden, layers.hiddenKeep);
      const proposal = linear(x, layers.inputProposal);
      const previous = linear(hidden, layers.hiddenProposal);
      const nextHidden = hidden.map((value, i) => {
        const reset = Math.fround(sigmoid(Math.fround(ir[i] + hr[i])));
        const keep = Math.fround(sigmoid(Math.fround(iz[i] + hz[i])));
        const candidate = Math.fround(Math.tanh(proposal[i] + Math.fround(reset * previous[i])));
        return Math.fround(keep * value) + Math.fround(Math.fround(1 - keep) * candidate);
      });
      const both = new Float32Array(2 * WIDTH);
      both.set(x);
      both.set(nextHidden, WIDTH);
      const context = linear(both, layers.context).map(relu);
      const base = linear(context, layers.policy);
      const extra = linear(context, layers.moveContext);
      const row = new Float32Array(34);
      let chosen;
      let best = -Infinity;
      for (const move of candidateMoves(view, own, mode)) {
        const id = moveId(move);
        const slot = id % 5;
        const attributes = id < 10 ? own : clues;
        const offset = id < 10 ? 25 * slot : 25 * (id - 10);
        row.set(attributes.subarray(offset, offset + 25));
        row.fill(0, 25);
        row[25 + Math.floor(id / 5)] = 1;
        row[29 + slot] = 1;
        const perMove = linear(row, layers.move).map((value, i) => relu(value + extra[i]));
        const score = Math.fround(base[id] + linear(perMove, layers.moveOut)[0]);
        if (score > best || (score === best && chosen && id < moveId(chosen))) {
          chosen = move;
          best = score;
        }
      }
      if (!chosen) throw new Error("The Hanabi teammate could not choose a legal move.");
      hidden = nextHidden;
      return chosen;
    },
  };
}

export async function createPartner(mode = "casual") {
  const { layers, revision } = await getWeights();
  return { ...partnerWithLayers(layers, mode), modelRevision: revision };
}
