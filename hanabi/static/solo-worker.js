const COLORS = ["red", "yellow", "green", "blue", "white"];
const RANKS = [1, 2, 3, 4, 5];
const COPIES = [3, 2, 2, 2, 1];
const COUNTS = COLORS.flatMap(() => COPIES);
const HAND_SIZE = 5;
const DECK_SIZE = COUNTS.reduce((total, count) => total + count, 0);
const MAX_CLUES = 8;

const cardId = ({ color, rank }) => COLORS.indexOf(color) * RANKS.length + rank - 1;

function randomBelow(limit) {
  const sample = new Uint32Array(1);
  const ceiling = 2 ** 32 - (2 ** 32 % limit);
  do globalThis.crypto.getRandomValues(sample); while (sample[0] >= ceiling);
  return sample[0] % limit;
}

function shuffledDeal() {
  const cards = COLORS.flatMap((color) => RANKS.flatMap((rank) =>
    Array.from({ length: COPIES[rank - 1] }, () => ({ color, rank }))));
  for (let i = cards.length - 1; i > 0; i--) {
    const j = randomBelow(i + 1);
    [cards[i], cards[j]] = [cards[j], cards[i]];
  }
  return cards;
}

function slot(card) {
  return { card, colors: COLORS.slice(), ranks: RANKS.slice() };
}

export function createGame(drawOrder = shuffledDeal(), { emptyClues = true } = {}) {
  const counts = COUNTS.slice();
  if (drawOrder.length !== DECK_SIZE) throw new Error("Expected a 50-card draw order.");
  const deck = Array.from(drawOrder, (card) => {
    if (!COLORS.includes(card?.color) || !RANKS.includes(card.rank) || --counts[cardId(card)] < 0) {
      throw new Error("Invalid card in draw order.");
    }
    return { color: card.color, rank: card.rank };
  }).reverse();
  const hands = [[], []];
  for (let i = 0; i < HAND_SIZE; i++) {
    for (const hand of hands) hand.push(slot(deck.pop()));
  }
  return {
    deck, hands, emptyClues,
    fireworks: Object.fromEntries(COLORS.map((color) => [color, 0])),
    discard: [], history: [], clues: MAX_CLUES, lives: 3, current: 0, turn: 0,
    finalTurns: null, end: null,
  };
}

export function legalMoves(game) {
  if (game.end) return [];
  const hand = game.hands[game.current];
  const partner = game.hands[1 - game.current];
  const moves = hand.map((_, index) => ({ type: "play", index }));
  if (game.clues < MAX_CLUES) {
    moves.push(...hand.map((_, index) => ({ type: "discard", index })));
  }
  if (game.clues) {
    for (const [kind, values] of [["rank", RANKS], ["color", COLORS]]) {
      for (const value of values) {
        if (game.emptyClues || partner.some(({ card }) => card[kind] === value)) {
          moves.push({ type: "hint", kind, value });
        }
      }
    }
  }
  return moves;
}

function score(game) {
  return game.end === "fuse" ? 0 : Object.values(game.fireworks).reduce((sum, rank) => sum + rank, 0);
}

function canFinish(game) {
  if (game.end) return false;
  const discarded = COUNTS.map(() => 0);
  for (const card of game.discard) discarded[cardId(card)]++;
  return COLORS.every((color) => {
    const height = game.fireworks[color];
    return height === RANKS.length || discarded[cardId({ color, rank: height + 1 })] === COPIES[height];
  });
}

function knowledge({ colors, ranks }) {
  return { colors: colors.slice(), ranks: ranks.slice() };
}

export function viewGame(game, seat) {
  if (seat !== 0 && seat !== 1) throw new Error("Invalid seat.");
  const view = {
    seat, current: game.current, turn: game.turn, score: score(game), fireworks: { ...game.fireworks },
    clues: game.clues, lives: game.lives, remaining: game.deck.length, final_turns: game.finalTurns,
    over: game.end !== null, end: game.end, hand: game.hands[seat].map(knowledge),
    partner: game.hands[1 - seat].map((s) => ({ ...s.card, knowledge: knowledge(s) })),
    discard: game.discard.map((card) => ({ ...card })), history: structuredClone(game.history),
    legal: game.current === seat ? legalMoves(game) : [],
  };
  if (game.emptyClues) {
    view.empty_clues = true;
    view.beliefs = handBeliefs(view);
  }
  return view;
}

function handBeliefs(view) {
  const handSize = view.hand.length;
  if (!handSize) return [];
  const counts = COUNTS.slice();
  for (const [color, height] of Object.entries(view.fireworks)) {
    for (let rank = 1; rank <= height; rank++) counts[cardId({ color, rank })]--;
  }
  for (const card of [...view.partner, ...view.discard]) counts[cardId(card)]--;
  const masks = COUNTS.map(() => 0);
  view.hand.forEach(({ colors, ranks }, i) => {
    for (const color of colors) {
      for (const rank of ranks) masks[cardId({ color, rank })] |= 1 << i;
    }
  });

  // Count assignments of distinct physical cards to subsets of the hand.
  const full = (1 << handSize) - 1;
  const ways = new Float64Array(full + 1);
  ways[0] = 1;
  counts.forEach((count, id) => {
    for (let copy = 0; copy < count; copy++) {
      for (let filled = full; filled > 0; filled--) {
        let slots = filled & masks[id];
        while (slots) {
          const bit = slots & -slots;
          ways[filled] += ways[filled ^ bit];
          slots ^= bit;
        }
      }
    }
  });
  if (!ways[full]) throw new Error("No hand is consistent with the visible cards and clues.");

  // Count compatible completions after reserving one physical copy for a slot.
  const beliefs = view.hand.map(() => ({ possible: [], probabilities: [] }));
  counts.forEach((count, id) => {
    if (!count || !masks[id]) return;
    const without = ways.slice();
    for (let filled = 1; filled < full; filled++) {
      let slots = filled & masks[id];
      while (slots) {
        const bit = slots & -slots;
        without[filled] -= without[filled ^ bit];
        slots ^= bit;
      }
    }
    beliefs.forEach(({ possible, probabilities }, i) => {
      const bit = 1 << i;
      const weight = masks[id] & bit ? count * without[full ^ bit] : 0;
      if (weight) {
        possible.push(id);
        probabilities.push(weight / ways[full]);
      }
    });
  });
  return beliefs;
}

export function applyMove(game, action) {
  const move = action && typeof action === "object" && !Array.isArray(action)
    && legalMoves(game).find((legal) => {
      const keys = Object.keys(legal);
      return keys.length === Object.keys(action).length
        && keys.every((key) => Object.hasOwn(action, key) && action[key] === legal[key]);
    });
  if (!move) throw new Error("That action is not legal now.");

  const wasFinal = game.finalTurns !== null;
  const event = { ...move, player: game.current, turn: game.turn + 1 };
  if (move.type === "hint") {
    game.clues--;
    event.matched = [];
    const field = move.kind === "rank" ? "ranks" : "colors";
    game.hands[1 - game.current].forEach((s, i) => {
      const matches = s.card[move.kind] === move.value;
      s[field] = s[field].filter((value) => (value === move.value) === matches);
      if (matches) event.matched.push(i);
    });
  } else {
    const hand = game.hands[game.current];
    const { card } = hand.splice(move.index, 1)[0];
    event.card = card;
    if (move.type === "discard") {
      game.clues++;
      game.discard.push(card);
    } else {
      event.success = card.rank === game.fireworks[card.color] + 1;
      if (event.success) {
        game.fireworks[card.color] = card.rank;
        if (card.rank === 5) game.clues = Math.min(MAX_CLUES, game.clues + 1);
      } else {
        game.lives--;
        game.discard.push(card);
      }
    }
    if (!game.lives) game.end = "fuse";
    else if (score(game) === 25) game.end = "perfect";
    else if (game.deck.length) {
      hand.push(slot(game.deck.pop()));
      if (!game.deck.length) game.finalTurns = 2;
    }
  }
  if (wasFinal && --game.finalTurns === 0 && !game.end) game.end = "deck";
  game.turn++;
  game.current = 1 - game.current;
  game.history.push(event);
}

function recoverDrawOrder(game) {
  // A card's private identifier is its index in the original draw order.
  // The first ten draws alternate seats. Later draws follow removals.
  const held = [0, 1].map((seat) => Array.from({ length: HAND_SIZE }, (_, i) => 2 * i + seat));
  const cards = Array(DECK_SIZE);
  let drawn = 2 * HAND_SIZE;
  for (const event of game.history) {
    if (event.type === "hint") continue;
    const hand = held[event.player];
    const [removed] = hand.splice(event.index, 1);
    cards[removed] = event.card;
    const endedWithoutDraw = event.turn === game.turn && (game.end === "fuse" || game.end === "perfect");
    if (drawn < DECK_SIZE && !endedWithoutDraw) hand.push(drawn++);
  }
  game.hands.forEach((hand, seat) => {
    if (held[seat].length !== hand.length) throw new Error("Could not reconstruct the saved hand.");
    hand.forEach(({ card }, index) => { cards[held[seat][index]] = card; });
  });
  game.deck.forEach((card, index) => { cards[DECK_SIZE - 1 - index] = card; });
  return cards;
}

const moveFromEvent = ({ type, index, kind, value }) =>
  type === "hint" ? { type, kind, value } : { type, index };

function replayView(game, turn, reveal = false) {
  if (!Number.isInteger(turn) || turn < 0 || turn > game.turn || typeof reveal !== "boolean") {
    throw new Error("Choose a valid turn to review.");
  }
  if (reveal && !game.end) throw new Error("Finish the deal before revealing your cards.");
  const historical = createGame(recoverDrawOrder(game), { emptyClues: game.emptyClues });
  for (const event of game.history.slice(0, turn)) applyMove(historical, moveFromEvent(event));
  if (turn === game.turn && game.end === "blocked") historical.end = "blocked";
  const view = { ...viewGame(historical, 0), legal: [] };
  if (reveal) view.revealed_hand = historical.hands[0].map(({ card }) => ({ ...card }));
  return view;
}

function newlyBlockedPoints(view, card) {
  const height = view.fireworks[card.color];
  if (card.rank <= height) return 0;
  const discarded = new Array(RANKS.length).fill(0);
  for (const item of view.discard) {
    if (item.color === card.color) discarded[item.rank - 1]++;
  }
  const firstMissing = RANKS.find((rank) => rank > height && discarded[rank - 1] === COPIES[rank - 1])
    ?? RANKS.length + 1;
  return card.rank < firstMissing && discarded[card.rank - 1] === COPIES[card.rank - 1] - 1
    ? firstMissing - card.rank
    : 0;
}

function chanceOfPlay(view, index) {
  const belief = view.beliefs?.[index];
  if (!belief) return null;
  const probability = belief.possible.reduce((total, identity, i) => {
    const color = COLORS[Math.floor(identity / RANKS.length)];
    const height = identity % RANKS.length;
    return total + (view.fireworks[color] === height ? belief.probabilities[i] : 0);
  }, 0);
  return Math.min(probability, 1);
}

function soloMode(mode) {
  if (mode !== "casual" && mode !== "competitive") throw new Error("Choose a solo play style.");
  return mode;
}

async function reviewNotes(positions, createPartner, mode) {
  const partner = await createPartner(soloMode(mode));
  const notes = [];
  for (const [view, event] of positions) {
    const move = await partner.choose(view);
    const fuseLost = event.type === "play" && event.success === false;
    const blockedPoints = fuseLost || event.type === "discard" ? newlyBlockedPoints(view, event.card) : 0;
    if (!fuseLost && !blockedPoints) continue;
    const recommendation = moveFromEvent(move);
    if (move.type === "hint") {
      recommendation.matched = [];
      view.partner.forEach((card, index) => {
        if (card[move.kind] === move.value) recommendation.matched.push(index);
      });
    }
    notes.push({
      turn: event.turn, fuseLost, lastFuse: fuseLost && view.lives === 1,
      previousScore: view.score, blockedPoints, playChance: fuseLost ? chanceOfPlay(view, event.index) : null,
      recommendation,
    });
  }
  return { notes };
}

function* localReviewPositions(game, seat = 0) {
  const historical = createGame(recoverDrawOrder(game), { emptyClues: game.emptyClues });
  for (const event of game.history) {
    if (historical.current === seat) yield [viewGame(historical, seat), event];
    applyMove(historical, moveFromEvent(event));
  }
}

const cardFace = ({ color, rank }) => ({ color, rank });

function publicEvent(event) {
  const view = { ...moveFromEvent(event), player: event.player, turn: event.turn };
  if (event.type === "hint") view.matched = event.matched.slice();
  else view.card = cardFace(event.card);
  if (event.type === "play") view.success = event.success;
  return view;
}

function watchFrame(game) {
  const [first, second] = game.hands;
  const latest = game.history.at(-1);
  return {
    seat: 0, current: game.current, turn: game.turn, end: game.end, score: score(game),
    fireworks: { ...game.fireworks }, clues: game.clues, lives: game.lives, remaining: game.deck.length,
    hand: first.map(knowledge), revealed_hand: first.map(({ card }) => cardFace(card)),
    partner: second.map((slot) => ({ ...cardFace(slot.card), knowledge: knowledge(slot) })),
    names: ["Computer 1", "Computer 2"], history: latest ? [publicEvent(latest)] : [],
  };
}

async function watchGame(createPartner, mode) {
  const partners = await Promise.all([createPartner(mode), createPartner(mode)]);
  const game = createGame();
  const frames = [watchFrame(game)];
  while (!game.end) {
    const seat = game.current;
    applyMove(game, await partners[seat].choose(viewGame(game, seat)));
    frames.push(watchFrame(game));
  }
  return { frames };
}

function hostedReviewPositions({ seat, history, observations }) {
  if ((seat !== 0 && seat !== 1) || !Array.isArray(history) || !Array.isArray(observations)
      || history.some((event, i) => event.turn !== i + 1 || (event.player !== 0 && event.player !== 1))) {
    throw new Error("Invalid game review.");
  }
  const events = history.map(publicEvent);
  const own = events.filter((event) => event.player === seat);
  if (own.length !== observations.length) throw new Error("Invalid game review.");
  return observations.map((frame, i) => {
    const { current, turn, score, fireworks, clues, lives, remaining, final_turns, empty_clues } = frame;
    if (current !== seat || frame.seat !== seat || turn !== own[i].turn - 1) {
      throw new Error("Invalid game review.");
    }
    // Only the acting seat's card knowledge and the history before this action
    // enter the model, even though the report also carries actual outcomes.
    const view = {
      seat, current, turn, score, fireworks, clues, lives, remaining, final_turns, empty_clues,
      hand: frame.hand.map(knowledge),
      partner: frame.partner.map((card) => ({ ...cardFace(card), knowledge: knowledge(card.knowledge) })),
      discard: frame.discard.map(cardFace),
      history: events.slice(0, turn),
      legal: frame.legal.map(moveFromEvent),
      beliefs: frame.beliefs?.map(({ possible, probabilities }) => ({ possible, probabilities })),
    };
    return [view, own[i]];
  });
}

function openSaveDatabase() {
  return new Promise((resolve, reject) => {
    const open = globalThis.indexedDB.open("hanabi-solo", 1);
    open.onupgradeneeded = () => open.result.createObjectStore("deals");
    open.onsuccess = () => {
      open.result.onversionchange = () => open.result.close();
      resolve(open.result);
    };
    open.onerror = () => reject(open.error);
  });
}

function samePosition(a, b) {
  return a?.id === b.id && a.game.turn === b.game.turn && a.game.end === b.game.end;
}

function createSaveStore() {
  let database;
  async function access(next, previous) {
    database ??= openSaveDatabase().catch((error) => {
      database = undefined;
      throw error;
    });
    const db = await database;
    return new Promise((resolve, reject) => {
      const tx = db.transaction("deals", next ? "readwrite" : "readonly");
      const deals = tx.objectStore("deals");
      const request = deals.get("latest");
      let result;
      request.onsuccess = () => {
        const saved = request.result;
        if (!next) {
          result = saved;
        } else {
          result = !previous || samePosition(saved, previous);
          if (result) deals.put(next, "latest");
        }
      };
      tx.oncomplete = () => resolve(result);
      tx.onabort = () => reject(tx.error ?? new Error("Could not save this solo game."));
    });
  }
  return { read: () => access(), write: (next, previous) => access(next, previous) };
}

const SAVE_VERSION = 1;
function saveRecord({ id, mode, game, carry, modelRevision }) {
  return { version: SAVE_VERSION, id, mode, game, carry, modelRevision };
}

export function createSoloSession(createPartner, save = null) {
  let current = null;
  const snapshot = (view) => current && ({
    ...(view ?? { ...viewGame(current.game, 0), can_finish: canFinish(current.game) }),
    id: current.id, recording: false, mode: current.mode, saved: current.saved,
  });
  const commit = async (next) => {
    if (next.saved && !await save.write(saveRecord(next), current)) {
      throw new Error("This deal changed in another tab. Resume the latest game.");
    }
    current = next;
    return snapshot();
  };
  return async (method, body = {}) => {
    if (method === "view") return snapshot();
    if (method === "watch") return watchGame(createPartner, soloMode(body.mode ?? "casual"));
    if (method === "replay") {
      if (!current || body?.id !== current.id) throw new Error("This deal is no longer available.");
      return snapshot(replayView(current.game, body.turn, body.reveal));
    }
    if (method === "review-notes") {
      if (body?.report) {
        return reviewNotes(hostedReviewPositions(body.report), createPartner, body.mode ?? "casual");
      }
      if (!current || body?.id !== current.id) throw new Error("This deal is no longer available.");
      if (!current.game.end) throw new Error("Finish the deal before asking for review notes.");
      return reviewNotes(localReviewPositions(current.game), createPartner, current.mode);
    }
    if (method === "resume") {
      if (!save || current?.saved === false) return snapshot();
      let stored;
      try {
        stored = await save.read();
      } catch {
        return snapshot();
      }
      if (stored?.version !== SAVE_VERSION) {
        current = null;
      } else if (!samePosition(current, stored)) {
        current = { ...stored, saved: true, partner: null };
      }
      return snapshot();
    }
    if (method === "new") {
      const mode = soloMode(body.mode ?? "casual");
      const partner = await createPartner(mode);
      const next = {
        game: createGame(), partner, carry: partner.getState(), id: globalThis.crypto.randomUUID(),
        mode, saved: false, modelRevision: partner.modelRevision,
      };
      if (save) {
        try {
          next.saved = await save.write(saveRecord(next));
        } catch {
          // Browser storage can be disabled. Start a playable table for this tab.
        }
      }
      current = next;
      return snapshot();
    }
    if (method !== "move" && method !== "finish") throw new Error("Unknown solo request.");
    if (!current || body?.id !== current.id || body.turn !== current.game.turn) {
      throw new Error("This position has changed. Refresh the table.");
    }
    if (current.game.end || current.game.current !== 0) throw new Error("It is not your turn.");
    if (method === "finish") {
      if (!canFinish(current.game)) throw new Error("There are still reachable points.");
      return commit({ ...current, game: { ...current.game, end: "blocked" } });
    }

    const next = { ...current, game: structuredClone(current.game) };
    applyMove(next.game, body.action);
    try {
      if (!next.game.end) {
        next.partner ??= await createPartner(next.mode);
        if (next.partner.modelRevision === current.modelRevision) {
          next.partner.restoreState(current.carry);
        } else {
          // Rebuild memory using the acting seat's historical observations.
          for (const [view] of localReviewPositions(current.game, 1)) await next.partner.choose(view);
        }
        applyMove(next.game, await next.partner.choose(viewGame(next.game, 1)));
        next.carry = next.partner.getState();
        next.modelRevision = next.partner.modelRevision;
      }
      return await commit(next);
    } catch (error) {
      current.partner?.restoreState(current.carry);
      throw error;
    }
  };
}

// A request pair advances the table in one operation, even if loading the model
// or choosing a move is asynchronous.
if (typeof WorkerGlobalScope !== "undefined" && globalThis instanceof WorkerGlobalScope) {
  const request = createSoloSession(async (mode) => {
    const { createPartner } = await import("./solo-policy.js");
    return createPartner(mode);
  }, createSaveStore());
  let queue = Promise.resolve();
  globalThis.addEventListener("message", ({ data: { id, method, body } }) => {
    queue = queue.then(async () => {
      try {
        globalThis.postMessage({ id, game: await request(method, body) });
      } catch (error) {
        globalThis.postMessage({ id, error: error.message });
      }
    });
  });
}
