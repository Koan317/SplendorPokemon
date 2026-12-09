const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");
const sim = require("../game.simulation.cjs");
const {createRandomLegalScorer} = require("./random-legal.cjs");

const splits = {train: [20000, 32], development: [30000, 8]};
const maxActions = 1200;

function fingerprint() {
  const hash = createHash("sha256");
  for (const file of ["cards.json", "trainers.json", ...["constants","data","utils","init","state","rules",
    "market","engine","endgame","decision","value-model"].map(name => "game." + name + ".js")]) {
    hash.update(fs.readFileSync(path.join(__dirname, "..", file), "utf8").replace(/\r\n/g, "\n"));
  }
  return hash.digest("hex");
}

async function generateGame(players, seed) {
  const game = sim.createSimulation(players, seed);
  const randomPick = createRandomLegalScorer(seed * 19 + players);
  let state = (seed * 521 + players) >>> 0;
  const actions = [];
  const outcome = await sim.runSimulation(game, {levels: Array(players).fill(1), maxActions,
    scorer(input) {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      if (state / 4294967296 < 0.45) return randomPick(input);
      return input.actions.map((a, i) => ({id: a.id, value: Number(i === 0)}));
    },
    onDecision(input, result) {
      if (result.reason !== "scored") throw Error("Behavior scorer failed");
      actions.push(result.action.id);
    },
  });
  if (outcome.reason !== "terminal") throw Error("Incomplete training game " + seed);
  return {id: seed + "-" + players, seed, players, winner: outcome.winner, actions};
}

// The compact dataset stores a lossless trace; materialize both views before applying each action.
function* samples(record) {
  const game = sim.createSimulation(record.players, record.seed);
  for (const [step, id] of record.actions.entries()) {
    for (const difficulty of [1,2]) {
      const {input} = sim.prepareDecision(game, difficulty);
      if (!input.actions.some(a => a.id === id)) throw Error("Invalid trace action " + id);
      yield {gameId: record.id, seed: record.seed, seat: game.currentPlayerIndex, step, input,
        chosenId: id, label: Number(game.currentPlayerIndex === record.winner)};
    }
    sim.applyGameAction(game, id);
  }
  if (!game.victoryResolved || sim.rankPlayers(game)[0].index !== record.winner) throw Error("Invalid terminal label");
}

async function generate(split) {
  const [first, count] = splits[split];
  const games = [];
  for (let seed = first; seed < first + count; seed++) {
    for (const players of [2,3,4]) games.push(await generateGame(players, seed));
  }
  return {version: 1, rulesAndFeatures: fingerprint(), behavior: "first-legal-55-random-45-v1", split, games};
}

module.exports = {generate, generateGame, samples, fingerprint, splits, maxActions};
