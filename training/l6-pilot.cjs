const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const sim = require("../game.simulation.cjs");
const {fit, metrics} = require("./p4-fit.cjs");
const {budget, rankedActions, stateFeatures, createTeacher} = require("./l6-search.cjs");

const splits = {
  train: [931701,931702,931703,931704,931705,931706,931707,931708,931709,931710,931711,931712],
  validation: [932801,932802,932803,932804],
  matches: [933901,933902,933903,933904],
};

function play(n, seed, choose, observe) {
  const game = sim.createSimulation(n, seed);
  while (!game.victoryResolved && game.history.length < 600) {
    observe?.(game);
    sim.applyGameAction(game, choose(game));
  }
  assert.ok(game.victoryResolved, 'Game exceeded action budget at seed ' + seed);
  return {winner: sim.rankPlayers(game)[0].index, steps: game.history.length};
}

const baseline = game => rankedActions(game)[0];

function sample(seeds) {
  const rows = [];
  for (const seed of seeds) for (const n of [2,3,4]) {
    const snapshots = [];
    let lastTurn = 0;
    const {winner} = play(n, seed, baseline, game => {
      // Sample one rotating seat's decision time each round; retain all players' labels.
      if (game.turn === lastTurn || game.currentPlayerIndex !== (game.turn + seed) % n) return;
      lastTurn = game.turn;
      game.players.forEach((_, seat) => snapshots.push({seat, x: stateFeatures(game, seat)}));
    });
    for (const {seat, x} of snapshots) rows.push({playerCount: n, x, label: Number(seat === winner)});
  }
  return rows;
}

function main() {
  const train = sample(splits.train), validation = sample(splits.validation);
  const {model, report} = fit(train, validation, 5, sim.threatFeatureNames);
  const teacher = createTeacher(model);
  const matches = [];
  for (const seed of splits.matches) for (const n of [2,3,4]) {
    const reference = play(n, seed, baseline);
    for (let seat = 0; seat < n; seat++) {
      const result = play(n, seed, game => game.currentPlayerIndex === seat ? teacher(game) : baseline(game));
      matches.push({seed, n, seat, baselineWinner: reference.winner, ...result});
    }
  }
  const summary = [2,3,4].map(n => {
    const games = matches.filter(row => row.n === n);
    return {n, games: games.length, wins: games.filter(row => row.seat === row.winner).length,
      winsBySeat: Array.from({length:n}, (_,i) => games.filter(row => row.seat === i && row.winner === i).length)};
  });
  const dir = path.join(__dirname, "l6-pilot");
  fs.mkdirSync(dir, {recursive:true});
  const results = {splits, budget, training: report, chanceValidation: metrics(null, validation), summary, matches};
  for (const [file, data] of [["model", model], ["report", results]]) {
    fs.writeFileSync(path.join(dir, file + ".json"), JSON.stringify(data, null, 2) + "\n");
  }
  console.log(JSON.stringify({summary, train: train.length, validation: validation.length,
    bestEpoch: report.bestEpoch, brier: report.development.brier, chanceBrier: results.chanceValidation.brier}));
}
if (require.main === module) main();
module.exports = {play, baseline, sample};
