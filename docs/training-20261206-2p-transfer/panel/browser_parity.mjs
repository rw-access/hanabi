import { readFileSync } from "node:fs";
import { recurrentPartner } from "../../../hanabi/static/solo-policy.js";
import { applyMove, createGame, viewGame } from "../../../hanabi/static/solo-worker.js";

const colors = ["red", "yellow", "green", "white", "blue"];
const fixtures = JSON.parse(readFileSync(0, "utf-8"));
const file = readFileSync(process.argv[2]);
const mode = process.argv[3] ?? "competitive";
const buffer = file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength);
const models = [recurrentPartner(buffer, mode), recurrentPartner(buffer, mode)];

function actionId(move) {
  if (move.type === "discard") return move.index;
  if (move.type === "play") return 5 + move.index;
  return move.kind === "color" ? 10 + colors.indexOf(move.value) : 14 + move.value;
}

let score = 0;
let agrees = 0;
let numMoves = 0;
let scoreMismatches = 0;
for (const { order, tape } of fixtures) {
  const game = createGame(order);
  for (const model of models) model.restoreState(new Float32Array(128));
  const expected = Buffer.from(tape.moves, "base64");
  const actions = [];
  while (!game.end) {
    const view = viewGame(game, game.current);
    // Keep the browser's exact hand beliefs and compare touch-required games.
    view.legal = view.legal.filter((move) => move.type !== "hint"
      || view.partner.some((card) => card[move.kind] === move.value));
    const move = models[game.current].choose(view);
    actions.push(actionId(move));
    applyMove(game, move);
  }
  score += viewGame(game, 0).score;
  numMoves += actions.length;
  agrees += Number(Buffer.from(actions).equals(expected));
  scoreMismatches += Number(viewGame(game, 0).score !== tape.score);
}
console.log(JSON.stringify({
  browser_weights_bytes: file.byteLength,
  mode,
  games: fixtures.length,
  actions: numMoves,
  matching_native_games: agrees,
  score_mismatches: scoreMismatches,
  mean: score / fixtures.length,
}));
