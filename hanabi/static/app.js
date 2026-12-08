"use strict";

const $ = (id) => document.getElementById(id);
const roomsEnabled = document.documentElement.dataset.rooms === "enabled";
const botName = $("teammate-name").textContent;
let teammateName = botName;
let roomClient = null;
let soloWorker = null;
let soloActive = false;
let soloRequestId = 0;
let soloSaveAvailable = false;
const recordingSettings = $("recording-settings");
const saveReplay = $("save-replay");
const recordingEnabled = !recordingSettings.hidden;
if (recordingEnabled) {
  try {
    saveReplay.checked = localStorage.getItem("hanabi.save-replays") !== "off";
  } catch {
    // Browser storage can be disabled. The checkbox still applies to this deal.
  }
}
const colors = ["red", "yellow", "green", "blue", "white"];
const ranks = [1, 2, 3, 4, 5];
const copiesByRank = [3, 2, 2, 2, 1];
const cap = (value) => value[0].toUpperCase() + value.slice(1);
const cardName = ({ color, rank }) => `${cap(color)} ${rank}`;
const cardList = new Intl.ListFormat("en");
// Each suit has its own printing mark so the deck also reads without color.
const suitPaths = {
  red: "M12 8C7 1 3 7 7 11C0 11 2 18 8 16C6 23 13 23 14 17C19 22 24 16 18 13C25 10 20 4 15 8C15 1 8 1 12 8Z",
  yellow: "M12 1L14 6L19 4L18 9L23 12L18 14L20 20L14 18L12 23L9 18L4 20L6 14L1 12L6 9L4 4L10 6Z",
  green: "M12 1L18 9H15L21 15H17L23 20H14V23H10V20H1L7 15H3L9 9H6Z",
  blue: "M1 10C5 10 7 4 12 4C16 4 18 7 18 10C16 8 14 8 13 9C12 11 15 13 18 12C20 12 22 10 23 9V13C20 17 16 17 12 14C8 11 5 15 1 15ZM1 18C5 18 8 14 12 17C16 20 19 20 23 17V20C19 23 15 23 11 20C8 18 5 22 1 21Z",
  white: "M10 2C11 9 13 11 19 12C13 13 11 16 10 23C9 16 7 13 1 12C7 11 9 9 10 2ZM19 1L20.4 4.6L24 6L20.4 7.4L19 11L17.6 7.4L14 6L17.6 4.6Z",
};

function suitMark(color) {
  const ns = "http://www.w3.org/2000/svg";
  const mark = document.createElementNS(ns, "svg");
  mark.setAttribute("viewBox", "0 0 24 24");
  mark.setAttribute("aria-hidden", "true");
  mark.setAttribute("class", "suit-mark");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", suitPaths[color]);
  mark.append(path);
  return mark;
}

let game = null;
let busy = false;
let online = false;
let selected = null;
let clue = null;
let mobileCluesOpen = false;
let partnerClueHold = null;
let replay = null;
let replayNotesCache = null;

function el(tag, text = "", className = "") {
  const elem = document.createElement(tag);
  elem.textContent = text;
  if (className) elem.className = className;
  return elem;
}

function nameClue({ kind, value }) {
  return kind === "color" ? cap(value) : String(value);
}

function absentValue({ kind, value }) {
  return kind === "color" ? value : `${value}s`;
}

function sameClue(a, b) {
  return a && b && a.kind === b.kind && a.value === b.value;
}

function eventsText(event, seat = game.seat, names = null) {
  const who = event.player === seat ? "You" : names?.[event.player] ?? teammateName;
  if (event.type === "hint") {
    const recipient = names?.[1 - event.player];
    if (event.matched.length === 0) {
      const receiver = recipient ? `${recipient}’s hand` : event.player === seat ? `${teammateName}’s hand` : "your hand";
      return `${who} gave “No ${absentValue(event)}”. No cards in ${receiver} matched.`;
    }
    const slots = event.matched.map((i) => i + 1).join(", ");
    const target = recipient ? ` for ${recipient}` : "";
    return `${who} clued ${nameClue(event)} (card${event.matched.length === 1 ? "" : "s"} ${slots})${target}.`;
  }
  const card = cardName(event.card);
  if (event.type === "discard") return `${who} discarded ${card}.`;
  return event.success ? `${who} played ${card}.` : `${who} misplayed ${card}. One fuse lost.`;
}

function accessibleKnowledge(knowledge) {
  const knownColors = knowledge.colors.length === 5 ? "any color" : knowledge.colors.map(cap).join(" or ");
  const knownRanks = knowledge.ranks.length === 5 ? "any number" : knowledge.ranks.join(" or ");
  return `${knownColors}; ${knownRanks}`;
}

function clueSymbols(values, all, isColor) {
  if (values.length === all.length) return null;
  const excluded = all.filter((value) => !values.includes(value));
  const ruledOut = excluded.length < values.length;
  const row = el("span", "", "clue-symbols");
  if (ruledOut) row.append(el("span", "No", "clue-no"));
  for (const value of ruledOut ? excluded : values) {
    const symbol = el("span", isColor ? "" : value, "clue-symbol");
    if (isColor) {
      symbol.dataset.color = value;
      symbol.append(suitMark(value));
    }
    row.append(symbol);
  }
  return row;
}

function clueSlip(knowledge) {
  const rows = [clueSymbols(knowledge.colors, colors, true), clueSymbols(knowledge.ranks, ranks, false)].filter(Boolean);
  if (!rows.length) return null;
  const slip = el("span", "", "clue-slip");
  slip.setAttribute("aria-hidden", "true");
  slip.append(...rows);
  return slip;
}

function printFace(face, color, rank) {
  face.dataset.color = color;
  const corner = el("span", "", "card-corner");
  corner.append(el("b", rank, "card-index"), suitMark(color));
  face.append(el("span", "", "card-art"), corner, el("small", cap(color), "card-suit"));
}

const suitOf = (id) => colors[Math.floor(id / ranks.length)];
const rankOf = (id) => id % ranks.length + 1;
const cardId = ({ color, rank }) => colors.indexOf(color) * ranks.length + rank - 1;

function countDiscards() {
  const discarded = Array(colors.length * ranks.length).fill(0);
  for (const card of game.discard) discarded[cardId(card)]++;
  return discarded;
}

function cardStatuses(discarded = countDiscards()) {
  return colors.flatMap((color, colorIndex) => {
    let blocked = false;
    return ranks.map((rank, rankIndex) => {
      if (rank <= game.fireworks[color]) return "unusable";
      const remaining = copiesByRank[rankIndex] - discarded[colorIndex * ranks.length + rankIndex];
      blocked ||= remaining === 0;
      if (blocked) return "unusable";
      return remaining === 1 ? "last-copy" : null;
    });
  });
}

function cardOptions(possible) {
  return {
    colors: colors.filter((color) => possible.some((id) => suitOf(id) === color)),
    ranks: ranks.filter((rank) => possible.some((id) => rankOf(id) === rank)),
  };
}

function possibilitySlip(options) {
  const slip = el("span", "", "possible-slip");
  slip.setAttribute("aria-hidden", "true");
  const suits = el("span", "", "possible-suits");
  for (const color of options.colors) {
    const suit = el("span");
    suit.dataset.color = color;
    suit.title = cap(color);
    suit.append(suitMark(color));
    if (options.colors.length === 1) suit.append(cap(color));
    suits.append(suit);
  }
  const numbers = el("span", "", "possible-numbers");
  numbers.append(...options.ranks.map((rank) => el("span", rank)));
  slip.append(suits, numbers);
  return slip;
}

function percent(probability) {
  const rounded = Math.round(probability * 100);
  if (rounded === 0 && probability > 0) return "<1%";
  if (rounded === 100 && probability < 1) return ">99%";
  return `${rounded}%`;
}

function renderOdds() {
  $("card-odds").hidden = selected === null;
  if (selected === null) return;
  const { possible, probabilities } = game.beliefs[selected];
  const odds = new Map(possible.map((id, i) => [id, probabilities[i]]));
  const playable = possible.filter((id) => rankOf(id) === game.fireworks[suitOf(id)] + 1);
  $("odds-title").textContent = `Card ${selected + 1} odds`;
  $("play-odds").textContent = playable.length === possible.length ? "Every possibility plays safely."
    : !playable.length ? "No possibility plays now."
    : `${percent(playable.reduce((sum, id) => sum + odds.get(id), 0))} chance of a successful play.`;
  $("identity-odds").replaceChildren(...colors.map((color, colorIndex) => {
    const row = el("tr");
    const suit = el("th", cap(color));
    suit.scope = "row";
    suit.dataset.color = color;
    suit.prepend(suitMark(color));
    row.append(suit);
    for (const rank of ranks) {
      const probability = odds.get(colorIndex * ranks.length + rank - 1);
      const cell = el("td", probability === undefined ? "—" : percent(probability));
      if (probability === undefined) {
        cell.className = "impossible";
        cell.setAttribute("aria-label", "Impossible");
      }
      row.append(cell);
    }
    return row;
  }));
}

function selectCard(index, button) {
  selected = selected === index ? null : index;
  clue = null;
  updateControls();
  button.focus();
}

function renderHand(partner, statuses, incoming = null) {
  const cards = partner ? game.partner : game.hand;
  const container = $(partner ? "partner" : "hand");
  const clueBacks = partner && partnerClueHold !== null;
  const items = cards.map((entry, index) => {
    const slot = index + 1;
    const possible = clueBacks ? [] : partner ? [cardId(entry)] : game.beliefs[index].possible;
    const knowledge = partner ? entry.knowledge : cardOptions(possible);
    const face = el(partner ? "div" : "button", "", `card${!partner || clueBacks ? " hidden-card" : ""}`);
    const full = accessibleKnowledge(knowledge);
    const status = statuses[possible[0]];
    let statusNote = "";
    if (status && possible.every((id) => statuses[id] === status)) {
      face.classList.add(`card-${status}`);
      statusNote = status === "last-copy" ? " Last useful copy." : " Can no longer be played.";
    }
    const item = el("li");
    if (partner) {
      face.setAttribute("role", "img");
      if (clueBacks) {
        face.setAttribute("aria-label", `${teammateName} card ${slot}. Its clues: ${full}.`);
        face.append(el("span", "", "card-art card-back"));
      } else {
        face.setAttribute("aria-label", `${teammateName} card ${slot}: ${cardName(entry)}. Its clues: ${full}.${statusNote}`);
        printFace(face, entry.color, entry.rank);
      }
      face.title = `${teammateName}'s clues: ${full}.${statusNote}`;
    } else {
      face.type = "button";
      face.dataset.index = index;
      face.setAttribute("aria-label", `Your card ${slot}: ${full}.${statusNote}`);
      face.setAttribute("aria-controls", "card-odds");
      face.title = `Possible: ${full}.${statusNote}`;
      face.append(el("span", "", "card-art card-back"), possibilitySlip(knowledge));
      if (incoming?.matched.includes(index)) {
        const ribbon = el("span", "", "clue-ribbon");
        ribbon.setAttribute("aria-hidden", "true");
        if (incoming.kind === "color") ribbon.append(suitMark(incoming.value));
        else ribbon.textContent = nameClue(incoming);
        face.append(ribbon);
        face.setAttribute("aria-describedby", "incoming-clue");
      }
      face.addEventListener("click", () => selectCard(index, face));
    }
    item.append(face);
    const slotLabel = el("span", String(slot), "slot");
    slotLabel.setAttribute("aria-hidden", "true");
    item.append(slotLabel);
    if (partner) {
      const slip = clueSlip(knowledge);
      if (slip) item.append(slip);
    }
    return item;
  });
  container.replaceChildren(...items);
}

function renderClues() {
  if (partnerClueHold !== null) {
    $("clue-choices").replaceChildren();
    return;
  }
  const groups = ["color", "rank"].map((kind) => {
    const group = el("div", "", "clue-group");
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", kind === "color" ? "Colors" : "Numbers");
    for (const action of game.legal.filter((option) => option.type === "hint" && option.kind === kind)) {
      const empty = !game.partner.some((card) => card[kind] === action.value);
      const label = empty ? `No ${absentValue(action)}` : nameClue(action);
      const chip = el("button", label, empty ? "chip empty-clue" : "chip");
      chip.type = "button";
      chip.dataset.kind = action.kind;
      chip.dataset.value = action.value;
      if (kind === "color") {
        chip.dataset.color = action.value;
        chip.prepend(suitMark(action.value));
      }
      chip.setAttribute("aria-label", empty ? label : kind === "color" ? `Color: ${label}` : `Number: ${label}`);
      chip.addEventListener("click", () => {
        clue = sameClue(clue, action) ? null : action;
        if (clue) selected = null;
        updateControls();
      });
      group.append(chip);
    }
    return group;
  });
  $("clue-choices").replaceChildren(...groups);
}

const narrowTable = window.matchMedia("(max-width: 740px)");
const mobileClueToggle = $("mobile-clue-toggle");
function updateClueVisibility() {
  const canClue = game && !game.over && game.seat === game.current;
  const cluesHidden = !canClue || partnerClueHold !== null;
  mobileClueToggle.hidden = !narrowTable.matches || !canClue;
  mobileClueToggle.disabled = busy || cluesHidden;
  mobileClueToggle.setAttribute("aria-expanded", String(mobileCluesOpen && !cluesHidden));
  $("mobile-clue-panel").hidden = !narrowTable.matches || cluesHidden || !mobileCluesOpen;
  $("desktop-clue-panel").hidden = narrowTable.matches || cluesHidden;
  return cluesHidden;
}

function positionClues() {
  const panel = $("mobile-clue-panel");
  const desktop = $("desktop-clue-panel");
  const controls = $("clue-controls");
  const cardControls = $("card-controls");
  const odds = $("card-odds");
  const active = document.activeElement;
  const focusedControl = controls.contains(active) || cardControls.contains(active);
  const focusedToggle = mobileClueToggle === active;
  const target = narrowTable.matches ? panel : desktop;
  $("mobile-actions").hidden = !narrowTable.matches;
  if (narrowTable.matches) {
    $("mobile-moves").append(cardControls);
    $("mobile-odds").append(odds);
    if (controls.contains(active)) mobileCluesOpen = true;
  } else {
    $("desktop-moves").append(cardControls, odds);
  }
  target.append(controls);
  updateClueVisibility();
  if (focusedControl) active.focus({ preventScroll: true });
  else if (focusedToggle && !narrowTable.matches) controls.querySelector("button:enabled")?.focus({ preventScroll: true });
}
narrowTable.addEventListener("change", positionClues);
mobileClueToggle.addEventListener("click", () => {
  mobileCluesOpen = !mobileCluesOpen;
  updateClueVisibility();
});
positionClues();

function updateControls() {
  $("retry").disabled = busy;
  $("deal").disabled = busy || !online;
  $("resume-solo").disabled = busy;
  $("restart").disabled = busy || !online;
  $("review-game").disabled = busy;
  $("finish-deal").disabled = busy;
  const dealText = roomsEnabled ? (soloSaveAvailable ? "New solo game" : "Play solo") : "Deal me in";
  $("deal").textContent = busy ? "Loading table…" : dealText;
  if (roomsEnabled) {
    $("play-style").disabled = busy;
    $("create-room").disabled = busy;
    $("join-seat").disabled = busy;
  }
  const cluesHidden = updateClueVisibility();
  if (!game) return;

  const canMove = online && !busy && !game.over && game.current === game.seat;
  const clueReady = game.legal.some((action) => sameClue(clue, action));
  const discardReady = game.legal.some((action) => action.type === "discard" && action.index === selected);
  const playReady = game.legal.some((action) => action.type === "play" && action.index === selected);
  $("card-controls").hidden = game.over;
  $("play").disabled = !canMove || !playReady;
  $("discard").disabled = !canMove || !discardReady;
  $("send-clue").disabled = !canMove || !clueReady || cluesHidden;
  $("turn").textContent = game.over ? "Game over" : busy ? "Updating…" : game.current === game.seat ? "Your turn" : `${teammateName}’s turn`;
  $("selection").textContent = selected === null ? "Select a card to play or discard."
    : `Card ${selected + 1}: ${accessibleKnowledge(cardOptions(game.beliefs[selected].possible))}.`;
  if (selected !== null && game.clues === 8) {
    $("selection").textContent += " You can’t discard with 8 clues.";
  }
  const discardSignal = game.slot_guide?.previews[`discard:${selected}`];
  if (discardReady && discardSignal) {
    $("selection").textContent += ` Discarding this card asks ${teammateName} to ${discardSignal}.`;
  }
  renderOdds();
  for (const card of $("hand").querySelectorAll("button")) {
    card.disabled = busy;
    card.setAttribute("aria-pressed", String(Number(card.dataset.index) === selected));
  }

  for (const choice of $("clue-choices").querySelectorAll("button")) {
    choice.disabled = !canMove;
    const pressed = clue && clue.kind === choice.dataset.kind && String(clue.value) === choice.dataset.value;
    choice.setAttribute("aria-pressed", String(Boolean(pressed)));
  }
  if (partnerClueHold !== null) {
    $("clue-desc").textContent = "";
    $("send-clue").textContent = "Give clue";
    return;
  }
  const slots = [];
  for (const [index, face] of Array.from($("partner").querySelectorAll(".card")).entries()) {
    const match = Boolean(clue && game.partner[index][clue.kind] === clue.value);
    face.classList.toggle("clue-match", match);
    face.classList.toggle("clue-miss", Boolean(clue) && !match);
    if (match) slots.push(index + 1);
  }
  if (clue) {
    const targets = slots.length === 1 ? `card ${slots[0]}` : `cards ${slots.join(", ")}`;
    $("clue-desc").textContent = slots.length ? `${nameClue(clue)} will mark ${targets}.`
      : `No cards match. This rules out ${nameClue(clue)} for every card in ${teammateName}’s current hand.`;
    const signal = game.slot_guide?.previews[`${clue.kind}:${clue.value}`];
    if (signal) $("clue-desc").textContent += ` This asks ${teammateName} to ${signal}.`;
    $("send-clue").textContent = slots.length ? `Give ${nameClue(clue)} clue` : `Give “No ${absentValue(clue)}” clue`;
  } else {
    $("clue-desc").textContent = game.clues === 0
      ? "No clue tokens left. Discard a card to earn one."
      : game.slot_guide ? "Choose a clue to preview its slot instruction. Each clue costs one token."
      : "Choose a clue to preview it. Each clue costs one token.";
    $("send-clue").textContent = "Give clue";
  }
}

function render() {
  const showing = game !== null;
  $("opening-table").hidden = true;
  $("table").hidden = !showing;
  const waiting = roomClient?.snapshot?.status === "waiting";
  $("welcome").hidden = showing || waiting || !online;
  $("restart").hidden = !showing && !waiting;
  $("waiting-room").hidden = !waiting;
  $("review-game").hidden = !game?.turn;
  if (!showing) {
    updateControls();
    return;
  }
  $("stacks-score").replaceChildren(document.createTextNode(game.score), el("small", " / 25"));
  $("stacks-score").setAttribute("aria-label", `Team score: ${game.score} out of 25`);
  $("fireworks").replaceChildren(...colors.map((color) => {
    const top = game.fireworks[color];
    const stack = el("div", "", "firework");
    stack.dataset.color = color;
    stack.dataset.top = top;
    stack.setAttribute("role", "img");
    stack.setAttribute("aria-label", `${cap(color)} stack: ${top} of 5`);
    stack.title = top < 5 ? `Next: ${cap(color)} ${top + 1}` : `${cap(color)} complete`;
    if (top === 0) {
      stack.classList.add("empty-stack");
      stack.append(suitMark(color), el("small", cap(color), "stack-suit"));
    } else {
      stack.classList.add("card", "stack-face");
      printFace(stack, color, top);
    }
    return stack;
  }));
  for (const key of ["clues", "lives", "remaining"]) $(key).textContent = game[key];
  for (const [selector, total, available] of [[".clue-tokens", 8, game.clues], [".fuse-tokens", 3, game.lives]]) {
    const row = document.querySelector(selector);
    row.replaceChildren(...Array.from({ length: total }, (_, index) => el("i", "", index < available ? "full" : "spent")));
  }
  document.querySelector(".resources .stock").classList.toggle("empty-stock", game.remaining === 0);
  $("countdown").hidden = game.over || game.final_turns === null;
  $("blocked-deal").hidden = !soloActive || !game.can_finish;
  if (!$("countdown").hidden) {
    const n = game.final_turns;
    $("countdown").textContent = `The deck is empty. ${n} turn${n === 1 ? "" : "s"} left for the team.`;
  }
  $("outcome").hidden = !game.over;
  if (game.over) {
    $("outcome-title").textContent = {
      perfect: "Perfect game", fuse: "Out of fuses", blocked: "No more points available",
    }[game.end] ?? "Final score";
    const built = Object.values(game.fireworks).reduce((sum, top) => sum + top, 0);
    $("outcome-body").textContent = game.end === "fuse"
      ? `Your team played ${built} cards before the last fuse went out. Your final score is 0.`
      : `You scored ${game.score} out of 25.`;
  }

  const latest = game.history.at(-1);
  const incoming = latest?.type === "hint" && latest.player !== game.seat ? latest : null;
  const message = $("incoming-clue");
  const signal = game.slot_guide?.incoming;
  message.classList.toggle("protocol-clue", Boolean(signal));
  message.hidden = !incoming && !signal;
  message.textContent = incoming || signal ? eventsText(latest) : "";
  if (signal) message.textContent += ` ${teammateName} asks you to ${signal}.`;
  renderTableActivity(latest);
  const discarded = countDiscards();
  const statuses = cardStatuses(discarded);
  renderHand(true, statuses);
  renderHand(false, statuses, incoming);
  renderClues();

  $("history").replaceChildren(...game.history.slice().reverse().map((event) => {
    const item = el("li");
    const turn = el("small", event.turn);
    turn.setAttribute("aria-label", `Turn ${event.turn}`);
    item.append(turn, el("span", eventsText(event)));
    return item;
  }));
  $("empty-history").hidden = game.history.length !== 0;
  $("recording-status").hidden = !recordingEnabled;
  $("recording-status").textContent = game.recording ? "Saving this replay on the server." : "Replay saving is off for this deal.";
  renderDiscardPile(discarded);
  updateControls();
}

function renderTableActivity(latest) {
  const lastMove = $("table-last-move");
  $("table-activity").hidden = !latest;
  lastMove.hidden = !latest || latest.type === "hint";
  lastMove.textContent = lastMove.hidden ? "" : eventsText(latest);
  for (const [id, own] of [["clue-given", true], ["clue-received", false]]) {
    const row = $(id);
    const hint = game.history.findLast((event) => event.type === "hint" && (event.player === game.seat) === own);
    row.hidden = !hint;
    if (!hint) continue;
    const slots = hint.matched.map((index) => String(index + 1));
    const text = slots.length
      ? `${nameClue(hint)} on ${slots.length === 1 ? "card" : "cards"} ${cardList.format(slots)}`
      : `No ${absentValue(hint)}`;
    row.querySelector("dd").replaceChildren(document.createTextNode(text), el("small", ` Turn ${hint.turn}`));
  }
}

function renderDiscardPile(discarded) {
  const entries = colors.flatMap((color) => {
    const cards = ranks.flatMap((rank) => {
      const count = discarded[cardId({ color, rank })];
      if (!count) return [];
      const chip = el("span", rank, "discard-card");
      chip.setAttribute("aria-label", `${cap(color)} ${rank}, ${count} discarded`);
      if (count > 1) chip.append(el("small", `×${count}`));
      return [chip];
    });
    if (!cards.length) return [];
    const row = el("li");
    row.dataset.color = color;
    const suit = el("span", "", "discard-suit");
    suit.append(suitMark(color), document.createTextNode(cap(color)));
    row.append(suit, ...cards);
    return [row];
  });
  $("discard-list").replaceChildren(...entries);
  $("empty-discard").hidden = entries.length > 0;
}

class ApiError extends Error {}

async function api(path, body) {
  const init = { cache: "no-store", credentials: "same-origin", signal: AbortSignal.timeout(8000) };
  if (body !== undefined) {
    init.method = "POST";
    init.body = JSON.stringify(body);
    init.headers = { "Content-Type": "application/json" };
  }
  const response = await fetch(path, init);
  if (!response.ok) {
    const failed = await response.json().catch(() => ({}));
    const error = new ApiError(failed.error || `The server returned HTTP ${response.status}.`);
    error.status = response.status;
    throw error;
  }
  const result = await response.json();
  if (!result || !Object.hasOwn(result, "game")) throw new Error("Missing game state");
  return result;
}

function notice(message = "") {
  $("error").hidden = !message;
  $("error-text").textContent = message;
}

function applyGame(next) {
  if (next?.id !== game?.id || next?.turn !== game?.turn) mobileCluesOpen = false;
  if (next?.id !== game?.id) partnerClueHold = null;
  game = next;
  clue = null;
  selected = null;
  online = true;
}

function setPartnerClueHold(hold) {
  if (!game || partnerClueHold === hold) return;
  partnerClueHold = hold;
  renderHand(true, cardStatuses());
  renderClues();
  updateControls();
}

const partnerHand = $("partner");
partnerHand.addEventListener("pointerdown", (event) => {
  if (partnerClueHold !== null || event.button !== 0 || !event.target.closest(".card")) return;
  partnerHand.setPointerCapture(event.pointerId);
  setPartnerClueHold(event.pointerId);
});
for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
  partnerHand.addEventListener(type, (event) => {
    if (partnerClueHold === event.pointerId) setPartnerClueHold(null);
  });
}
partnerHand.addEventListener("contextmenu", (event) => event.preventDefault());
partnerHand.addEventListener("keydown", (event) => {
  if (event.key !== " " && event.key !== "Enter") return;
  event.preventDefault();
  if (partnerClueHold === null) setPartnerClueHold("keyboard");
});
partnerHand.addEventListener("keyup", (event) => {
  if ((event.key === " " || event.key === "Enter") && partnerClueHold === "keyboard") {
    event.preventDefault();
    setPartnerClueHold(null);
  }
});
partnerHand.addEventListener("blur", () => {
  if (partnerClueHold === "keyboard") setPartnerClueHold(null);
});
window.addEventListener("blur", () => setPartnerClueHold(null));

function newSoloWorker() {
  return new Worker(new URL("solo-worker.js", location.href), { type: "module" });
}

function askWorker(worker, method, body, { signal, onFailure } = {}) {
  const id = ++soloRequestId;
  return new Promise((resolve, reject) => {
    const timeout = setTimeout(() => fail(), 20000);
    const cleanup = () => {
      clearTimeout(timeout);
      worker.removeEventListener("message", read);
      worker.removeEventListener("error", fail);
      signal?.removeEventListener("abort", abort);
    };
    const fail = () => {
      cleanup();
      worker.terminate();
      onFailure?.();
      const message = method === "watch" ? "The computer game stopped. Try a new deal."
        : "The local game stopped. Start a new deal to reconnect.";
      reject(new Error(message));
    };
    const abort = () => {
      cleanup();
      reject(signal.reason);
    };
    const read = ({ data }) => {
      if (data.id !== id) return;
      cleanup();
      if (data.error) reject(new Error(data.error));
      else resolve(data.game);
    };
    worker.addEventListener("message", read);
    worker.addEventListener("error", fail);
    if (signal?.aborted) return abort();
    signal?.addEventListener("abort", abort, { once: true });
    worker.postMessage({ id, method, body });
  });
}

function askSolo(method, body) {
  const worker = soloWorker ??= newSoloWorker();
  return askWorker(worker, method, body, { onFailure() { if (soloWorker === worker) soloWorker = null; } });
}

async function writeSolo(method, body) {
  if (busy) return;
  busy = true;
  notice();
  updateControls();
  try {
    const next = await askSolo(method, body);
    if (method === "resume" && !next) {
      soloSaveAvailable = false;
      $("resume-solo").hidden = true;
      if (new URLSearchParams(location.search).has("solo")) history.replaceState(null, "", "./");
      return;
    }
    const oldTurn = method === "move" || method === "finish" ? game.turn : 0;
    soloActive = !!next;
    soloSaveAvailable = !!next?.saved;
    if (next && (method === "new" || method === "resume")) {
      history.replaceState(null, "", "?solo=1");
      $("play-style").value = next.mode;
      updateStyleDetails();
    }
    setTeammate("Computer", next ? "On-device · " + cap(next.mode) : "AI partner",
      "The computer may clue a card so you keep it for later.");
    applyGame(next);
    $("solo-save-status").hidden = next?.saved !== false;
    $("solo-save-status").textContent = next?.saved === false
      ? "This browser couldn’t save the deal. Keep this tab open to continue." : "";
    const moves = next?.history.filter((event) => event.turn > oldTurn) ?? [];
    $("announcement").textContent = method === "resume"
      ? (next.over ? "Finished solo deal restored." : "Solo deal resumed. Your turn.")
      : [...moves.map((event) => eventsText(event)), next?.over ? "Game over." : "Your turn."].join(" ");
    render();
    if (next?.over && method !== "resume") $("outcome-title").focus({ preventScroll: true });
    else if (method === "new") $("table-title").focus({ preventScroll: true });
  } catch (error) {
    if (!soloWorker && soloActive) {
      soloActive = false;
      applyGame(null);
      $("solo-save-status").hidden = true;
      render();
    }
    notice(error.message);
  } finally {
    busy = false;
    updateControls();
  }
}

function setTeammate(name, label, rules) {
  teammateName = name;
  $("teammate-name").textContent = name;
  $("partner-type").textContent = label;
  $("partner").setAttribute("aria-label", `${name}’s cards`);
  $("bot-rules").hidden = !rules;
  $("bot-rules").textContent = rules;
}

function renderReplayHand(container, cards, known, visible, matched) {
  container.replaceChildren(...cards.map((card, i) => {
    const knowledge = known[i];
    const item = el("li");
    const face = el("div", "", visible ? "card" : "card hidden-card");
    face.setAttribute("role", "img");
    face.setAttribute("aria-label", [`Card ${i + 1}`, visible ? cardName(card) : null,
      accessibleKnowledge(knowledge)].filter(Boolean).join(". "));
    if (visible) printFace(face, card.color, card.rank);
    else face.append(el("span", "", "card-art card-back"), possibilitySlip(knowledge));
    if (matched.includes(i)) face.classList.add("clue-match");
    item.append(face, el("span", String(i + 1), "slot"));
    if (visible) {
      const badge = clueSlip(knowledge);
      if (badge) item.append(badge);
    }
    return item;
  }));
}

function showReplayFrame(frame, watching = false) {
  $("replay-partner-label").textContent = watching ? `${frame.names[1 - frame.seat]}’s hand` : "Partner’s hand";
  $("replay-hand-label").textContent = watching ? `${frame.names[frame.seat]}’s hand` : "Your hand";
  const latest = frame.history.at(-1);
  const marks = latest?.type === "hint" ? latest.matched : [];
  const gaveClue = latest?.player === frame.seat;
  const ownFaces = frame.revealed_hand;
  renderReplayHand($("replay-partner"), frame.partner, frame.partner.map((card) => card.knowledge), true,
    gaveClue ? marks : []);
  const ownKnowledge = ownFaces ? frame.hand : frame.beliefs?.map((entry) => cardOptions(entry.possible)) ?? frame.hand;
  renderReplayHand($("replay-hand"), ownFaces ?? frame.hand, ownKnowledge, Boolean(ownFaces), gaveClue ? [] : marks);
  $("replay-stacks").replaceChildren(...colors.map((color) => {
    const stack = el("li");
    stack.dataset.color = color;
    stack.setAttribute("aria-label", `${cap(color)} stack: ${frame.fireworks[color]}`);
    stack.append(suitMark(color), document.createTextNode(frame.fireworks[color]));
    return stack;
  }));
  $("replay-resources").textContent = `${frame.score}/25 · ${frame.clues} clues · ${frame.lives} fuses · ${frame.remaining} in deck`;
  const description = latest ? eventsText(latest, watching ? null : frame.seat, watching ? frame.names : null)
    : watching ? `${frame.names[frame.current]} to move.` : "Before the first move.";
  $("replay-event").textContent = watching && frame.end ? `${description} Game over.` : description;
  $("replay-board").hidden = false;
}

function reviewRecommendation(move) {
  if (move.type !== "hint") return `${move.type} card ${move.index + 1}`;
  if (!move.matched.length) return `give “No ${absentValue(move)}”`;
  const cards = move.matched.map((index) => String(index + 1));
  return `clue ${nameClue(move)} on ${cards.length === 1 ? "card" : "cards"} ${cardList.format(cards)}`;
}

function renderReplayNote() {
  const notedTurn = replay?.beforeNote ?? replay?.turn;
  const note = replay?.notes?.find(({ turn }) => turn === notedTurn);
  $("replay-note").hidden = !note;
  for (const button of $("replay-note-turns").querySelectorAll("button")) {
    button.setAttribute("aria-current", Number(button.dataset.turn) === notedTurn ? "step" : "false");
    button.setAttribute("aria-disabled", String(Boolean(replay?.loading)));
  }
  if (!note) return;

  const event = replay.history[note.turn - 1];
  const impact = [];
  if (note.lastFuse) {
    impact.push(note.previousScore ? `The last fuse took the score from ${note.previousScore} to 0.`
      : "That was the last fuse. The deal ended at 0.");
  }
  if (note.blockedPoints) {
    impact.push(`Losing the last ${cardName(event.card)} blocked ${note.blockedPoints} ${note.blockedPoints === 1 ? "point" : "points"}.`);
  }
  $("replay-note-impact").textContent = impact.join(" ");
  $("replay-note-impact").hidden = impact.length === 0;
  $("replay-note-odds").hidden = note.playChance === null;
  if (note.playChance !== null) {
    const card = `Card ${event.index + 1}`;
    $("replay-note-odds").textContent = note.playChance === 0
      ? `${card} couldn’t play based on your clues and visible cards.`
      : `${card} had a ${percent(note.playChance)} chance of playing based on your clues and visible cards.`;
  }
  const move = note.recommendation;
  const agrees = ["type", "index", "kind", "value"].every((key) => event[key] === move[key]);
  $("replay-note-coach").textContent = agrees ? "The computer would have made the same move."
    : `The computer would ${reviewRecommendation(move)}.`;
  const compare = $("replay-note-compare");
  compare.textContent = replay.beforeNote ? "See result" : "See hand before move";
  compare.setAttribute("aria-disabled", String(replay.loading));
}

async function loadReplayNotes(review) {
  $("replay-notes-status").textContent = "Checking your moves…";
  $("replay-notes-status").hidden = false;
  if (replayNotesCache?.id !== review.id) {
    const result = review.solo ? askSolo("review-notes", { id: review.id })
      : api(`${review.path}/review?${new URLSearchParams({ id: review.id })}`).then(({ game: report }) =>
        askSolo("review-notes", { report }));
    replayNotesCache = { id: review.id, result };
  }
  const cached = replayNotesCache;
  try {
    const { notes } = await cached.result;
    if (replay !== review) return;
    review.notes = notes;
    $("replay-notes-status").hidden = notes.length > 0;
    $("replay-notes-status").textContent = notes.length ? "" : "No misplays or last-copy losses on your turns.";
    $("replay-note-turns").replaceChildren(...notes.map((note) => {
      const kind = note.lastFuse ? "Last fuse" : note.fuseLost ? "Fuse lost" : "Last copy";
      const item = el("li");
      const button = el("button", `${note.turn} · ${kind}`, "button quiet");
      button.type = "button";
      button.setAttribute("aria-label", `Turn ${note.turn} · ${kind}`);
      button.dataset.turn = note.turn;
      button.addEventListener("click", () => void seekReplay(note.turn));
      item.append(button);
      return item;
    }));
    renderReplayNote();
  } catch {
    if (replayNotesCache === cached) replayNotesCache = null;
    if (replay === review) $("replay-notes-status").textContent = "Couldn’t load move notes. Reopen the replay to try again.";
  }
}

function updateReplayControls() {
  if (!replay) return;
  const { turn, last, loading, finished, watching, frames, playing } = replay;
  const position = turn ? `Turn ${turn} of ${last}` : "Start of deal";
  $("replay-position").textContent = position;
  const slider = $("replay-slider");
  slider.max = last;
  slider.value = turn;
  slider.setAttribute("aria-valuetext", position);
  slider.disabled = loading;
  $("replay-prev-turn").setAttribute("aria-disabled", String(loading || turn === 0));
  $("replay-next-turn").setAttribute("aria-disabled", String(loading || turn === last));
  $("replay-reveal-label").hidden = watching || !finished;
  $("replay-reveal").disabled = loading;
  $("watch-controls").hidden = !watching;
  if (watching) {
    $("watch-play").disabled = !frames;
    $("watch-play").textContent = playing ? "Pause" : frames && turn === last ? "Play again" : "Play";
    $("watch-new").disabled = loading;
  } else {
    renderReplayNote();
  }
}

async function seekReplay(turn, beforeNote = null) {
  const review = replay;
  if (!review || review.loading || !Number.isInteger(turn) || turn < 0 || turn > review.last) return;
  if (review.watching) {
    if (review.frames) {
      review.playing = false;
      showWatchTurn(review, turn);
    }
    return;
  }
  const reveal = $("replay-reveal").checked;
  const params = new URLSearchParams({ id: review.id, turn, reveal: reveal ? "1" : "0" });
  review.loading = true;
  const previousReveal = review.reveal;
  updateReplayControls();
  try {
    const frame = review.solo
      ? await askSolo("replay", { id: review.id, turn, reveal })
      : (await api(`${review.path}/replay?${params}`)).game;
    if (replay !== review) return;
    showReplayFrame(frame);
    review.turn = frame.turn;
    review.beforeNote = beforeNote;
    review.reveal = reveal;
  } catch (error) {
    if (replay !== review) return;
    $("replay-reveal").checked = previousReveal;
    $("replay-event").textContent = error instanceof ApiError || review.solo
      ? error.message : "Couldn’t load this turn. Try again.";
  } finally {
    review.loading = false;
    updateReplayControls();
  }
}

function scheduleWatch(review) {
  clearTimeout(review.timer);
  if (!review.playing) return;
  const delay = 1000 / Number($("watch-speed").value);
  review.timer = setTimeout(() => {
    if (replay === review && review.playing && $("replay-dialog").open) showWatchTurn(review, review.turn + 1);
  }, delay);
}

function showWatchTurn(review, turn) {
  review.turn = turn;
  if (turn === review.last) review.playing = false;
  showReplayFrame(review.frames[turn], true);
  updateReplayControls();
  scheduleWatch(review);
}

async function loadWatch(review) {
  review.loading = true;
  review.playing = false;
  clearTimeout(review.timer);
  review.frames = null;
  review.turn = review.last = 0;
  $("replay-board").hidden = true;
  $("replay-event").textContent = "Dealing a computer game…";
  updateReplayControls();
  try {
    const worker = review.worker ??= newSoloWorker();
    const { frames } = await askWorker(worker, "watch", { mode: $("play-style").value }, {
      signal: review.cancel.signal,
      onFailure() { review.worker = null; },
    });
    if (replay !== review || !$("replay-dialog").open) return;
    review.frames = frames;
    review.last = frames.length - 1;
    review.loading = false;
    review.playing = true;
    showWatchTurn(review, 0);
  } catch (error) {
    if (replay !== review || !$("replay-dialog").open) return;
    review.loading = false;
    $("replay-event").textContent = error.message;
    updateReplayControls();
  }
}

function openReplayDialog(watching) {
  $("replay-title").textContent = watching ? "Watch computers" : "Game replay";
  const close = watching ? "Close computer game" : "Back to table";
  $("close-replay").setAttribute("aria-label", close);
  $("close-replay").title = close;
  $("replay-board").setAttribute("aria-label", watching ? "Computer table" : "Historical table");
  $("replay-dialog").showModal();
}

$("watch-game").addEventListener("click", () => {
  replay = { watching: true, cancel: new AbortController() };
  $("replay-notes").hidden = true;
  openReplayDialog(true);
  void loadWatch(replay);
});
$("watch-new").addEventListener("click", () => {
  if (replay?.watching && !replay.loading) void loadWatch(replay);
});
$("watch-play").addEventListener("click", () => {
  if (!replay?.frames) return;
  replay.playing = !replay.playing;
  showWatchTurn(replay, replay.turn === replay.last ? 0 : replay.turn);
});
$("watch-speed").addEventListener("change", () => {
  if (replay?.watching) scheduleWatch(replay);
});

$("review-game").addEventListener("click", () => {
  if (!game?.turn) return;
  replay = {
    id: game.id, last: game.turn, turn: game.turn, finished: game.over, solo: soloActive, loading: false,
    path: roomClient ? `api/rooms/${encodeURIComponent(roomClient.code)}` : "api", history: game.history,
    reveal: false, beforeNote: null,
  };
  $("replay-notes").hidden = !replay.finished;
  $("replay-note-turns").replaceChildren();
  $("replay-reveal").checked = false;
  showReplayFrame(game);
  updateReplayControls();
  openReplayDialog(false);
  if (replay.finished) void loadReplayNotes(replay);
});
$("replay-dialog").addEventListener("close", () => {
  if ($("replay-dialog").open) return;
  if (replay?.watching) {
    clearTimeout(replay.timer);
    replay.cancel.abort();
    replay.worker?.terminate();
  }
  replay = null;
});
$("replay-slider").addEventListener("input", () => {
  if (!replay?.watching || !replay.playing) return;
  replay.playing = false;
  clearTimeout(replay.timer);
  $("watch-play").textContent = "Play";
});
$("replay-slider").addEventListener("change", (event) => void seekReplay(Number(event.target.value)));
$("replay-prev-turn").addEventListener("click", () => void seekReplay(replay?.turn - 1));
$("replay-next-turn").addEventListener("click", () => void seekReplay(replay?.turn + 1));
$("replay-reveal").addEventListener("change", () => void seekReplay(replay?.turn, replay?.beforeNote));
$("replay-note-compare").addEventListener("click", () => {
  if (replay?.beforeNote) void seekReplay(replay.beforeNote);
  else if (replay) void seekReplay(replay.turn - 1, replay.turn);
});

async function refresh() {
  if (soloActive) {
    await writeSolo("resume");
    return;
  }
  if (roomsEnabled) {
    if (roomClient) await roomClient.refresh();
    else window.location.reload();
    return;
  }
  if (busy) return;
  busy = true;
  updateControls();
  try {
    applyGame((await api("api/game")).game);
    notice();
  } catch {
    online = false;
    notice("Couldn’t reach the game server.");
  } finally {
    busy = false;
    render();
  }
}

async function write(path, body) {
  if (busy || !online) return;
  busy = true;
  const oldTurn = game?.turn ?? 0;
  const oldId = game?.id;
  updateControls();
  try {
    applyGame((await api(path, body)).game);
    notice();
    const summary = game.history.filter((event) => event.turn > oldTurn).map((event) => eventsText(event)).join(" ");
    $("announcement").textContent = path === "api/new"
      ? "A new game is dealt. Your turn." : `${summary} ${game.over ? "Game over." : "Your turn."}`;
  } catch (error) {
    // GET only: resync the current revision without applying a move twice.
    try {
      applyGame((await api("api/game")).game);
      const fallback = game === null
        ? "This table has expired. You can deal a new game."
        : "The server didn’t confirm your request. The latest table is shown below; no action was retried.";
      notice(error instanceof ApiError ? error.message : fallback);
    } catch {
      online = false;
      notice("The connection dropped. Refresh the table before making another move.");
    }
  } finally {
    busy = false;
    render();
    if (!$("error").hidden) $("retry").focus();
    else if (game?.over) $("outcome-title").focus();
    else if (game && oldId !== game.id) $("table-title").focus({ preventScroll: true });
    else if (!$("mobile-clue-panel").hidden && body.action?.type === "hint") {
      const choice = Array.from($("clue-choices").querySelectorAll("button")).find((button) =>
        button.dataset.kind === body.action.kind && button.dataset.value === String(body.action.value));
      (choice || mobileClueToggle).focus({ preventScroll: true });
    }
    else if (game) $("hand").querySelector("button:not(:disabled)")?.focus({ preventScroll: true });
  }
}

function submit(action) {
  if (!game || !action) return;
  const move = { id: game.id, turn: game.turn, action };
  if (soloActive) void writeSolo("move", move);
  else if (roomClient) void roomClient.move(move);
  else void write("api/action", move);
}

function newDeal() {
  if (roomClient) {
    void writeSolo("new", { mode: $("play-style").value });
    return;
  }
  const options = recordingEnabled ? { record: saveReplay.checked } : {};
  if (recordingEnabled) {
    try {
      localStorage.setItem("hanabi.save-replays", saveReplay.checked ? "on" : "off");
    } catch {
      // Keep the choice in memory for this page.
    }
  }
  void write("api/new", options);
}

$("deal").addEventListener("click", () => {
  if (roomClient && soloSaveAvailable) openNewGameDialog();
  else newDeal();
});
$("finish-deal").addEventListener("click", () => {
  if (soloActive && game?.can_finish) void writeSolo("finish", { id: game.id, turn: game.turn });
});
$("resume-solo").addEventListener("click", () => void writeSolo("resume"));
function updateStyleDetails() {
  $("style-details").textContent = $("play-style").value === "casual"
    ? "The computer plays it safe with one fuse left."
    : "The computer can risk a fuse to score more points.";
}
$("play-style").addEventListener("change", updateStyleDetails);
function openNewGameDialog() {
  $("restart-actions").before(roomsEnabled ? $("solo-style") : recordingSettings);
  $("restart-dialog").showModal();
}

$("restart").addEventListener("click", () => {
  if (roomsEnabled && !soloActive) {
    window.location.assign("./");
    return;
  }
  openNewGameDialog();
});
$("restart-dialog").addEventListener("close", () => {
  $("deal").before(roomsEnabled ? $("solo-style") : recordingSettings);
});
$("confirm-restart").addEventListener("click", () => {
  $("restart-dialog").close();
  newDeal();
});
for (const button of document.querySelectorAll("button[data-close]")) {
  button.addEventListener("click", () => $(button.dataset.close).close());
}
$("retry").addEventListener("click", () => void refresh());
$("rules").addEventListener("click", () => $("rules-dialog").showModal());
$("play").addEventListener("click", () => submit(game.legal.find((a) => a.type === "play" && a.index === selected)));
$("discard").addEventListener("click", () => submit(game.legal.find((a) => a.type === "discard" && a.index === selected)));
$("send-clue").addEventListener("click", () => submit(game.legal.find((a) => sameClue(clue, a))));
if (roomsEnabled) {
  navigator.serviceWorker?.register("./solo-offline.js").catch(() => {
    // Local play and saves can still run when offline page caching is unavailable.
  });
  import("./room-client.js").then(async ({ RoomClient }) => {
    roomClient = new RoomClient({
      api, notice,
      setBusy(value) { busy = value; updateControls(); },
      show(next) {
        if (soloActive) return;
        const oldGame = game;
        const human = next?.mode === "online";
        const style = next?.game?.play_style;
        const rules = style ? "This AI adapts its clues to patterns in your play."
          : "Adaptive looks for a clear play or an urgent save.";
        setTeammate(human ? "Teammate" : style ? "Trained AI" : botName,
          human ? "Online partner" : style ? "Hosted AI · " + cap(style) : "AI partner",
          next && !human ? rules : "");
        applyGame(next?.game ?? null);
        render();
        if (game) {
          const moves = game.history.filter((event) => event.turn > (oldGame?.turn ?? 0));
          const turnText = game.over ? "Game over." : game.current === game.seat ? "Your turn." : `${teammateName}’s turn.`;
          $("announcement").textContent = [...moves.map((event) => eventsText(event)), turnText].join(" ");
          if (game.over && oldGame?.over === false && game.id === oldGame.id) {
            $("outcome-title").focus({ preventScroll: true });
          } else if (!game.over && game.id !== oldGame?.id) {
            $("table-title").focus({ preventScroll: true });
          }
        } else if (next?.status === "waiting") {
          $("waiting-title").focus({ preventScroll: true });
        }
      },
    });
    updateStyleDetails();
    $("solo-style").hidden = false;
    await roomClient.start();
    const params = new URLSearchParams(location.search);
    if (params.has("room")) return;
    if (params.has("solo")) await writeSolo("resume");
    else {
      busy = true;
      updateControls();
      soloSaveAvailable = !!await askSolo("resume").catch(() => null);
      $("resume-solo").hidden = !soloSaveAvailable;
      busy = false;
      updateControls();
    }
  }).catch(() => {
    $("opening-table").hidden = true;
    notice("Couldn’t open the table. Refresh to try again.");
  });
} else {
  void refresh();
}
