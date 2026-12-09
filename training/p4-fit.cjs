const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");
const sim = require("../game.simulation.cjs");
const {generate, samples, fingerprint} = require("./p4-data.cjs");

function rows(dataset, l3Rows = sim.valueActionRows) {
  if (dataset.rulesAndFeatures !== fingerprint()) throw Error("Replay version mismatch");
  const result = {1: [], 2: []};
  for (const game of dataset.games) {
    for (const sample of samples(game)) {
      const {input, chosenId, label} = sample;
      const action = input.actions.find(a => a.id === chosenId);
      const encode = input.difficulty === 2 ? l3Rows : sim.valueActionRows;
      const [row] = encode({...input, actions: [action]});
      if (!row.x.every(Number.isFinite)) throw Error("Nonfinite features in " + game.id);
      result[input.difficulty].push({x: row.x, label, playerCount: game.players});
    }
  }
  return result;
}

function metrics(weights, rows) {
  let loss = 0, brier = 0;
  const bins = Array.from({length: 10}, () => ({n: 0, predicted: 0, won: 0}));
  for (const {x, label, playerCount, prediction} of rows) {
    const p = prediction ?? (weights ? sim.valueProbability(weights, x) : 1/playerCount);
    loss -= Math.log(Math.max(1e-12, label ? p : 1-p));
    brier += (p-label)**2;
    const bin = bins[Math.min(9, Math.floor(p*10))];
    bin.n++; bin.predicted += p; bin.won += label;
  }
  const ece = bins.reduce((s,b) => s + Math.abs(b.predicted-b.won), 0) / rows.length;
  return {loss: loss/rows.length, brier: brier/rows.length, ece, bins};
}

function fit(train, development, difficulty, features = sim.valueFeatures, version = 1) {
  let weights = features.map(() => 0);
  let bestLoss = Infinity, best, bestEpoch;
  const curve = [];
  let randomState = 317;
  for (let epoch = 0; epoch < 30; epoch++) {
    // Shuffle only after assigning the complete deck-seed groups to the training split.
    for (let i = train.length-1; i > 0; i--) {
      randomState = (Math.imul(randomState,1664525) + 1013904223) >>> 0;
      const j = Math.floor(randomState/4294967296*(i+1));
      [train[i], train[j]] = [train[j], train[i]];
    }
    const rate = 0.04 / Math.sqrt(1 + epoch);
    for (const {x,label} of train) {
      const error = label - sim.valueProbability(weights, x);
      for (let i=0; i<weights.length; i++) weights[i] += rate * (error*x[i] - (i ? 0.0002*weights[i] : 0));
    }
    const {loss, brier} = metrics(weights, development);
    curve.push({epoch: epoch+1, loss, brier});
    if (loss < bestLoss) { bestLoss = loss; best = weights.slice(); bestEpoch = epoch+1; }
  }
  return {model: {version, difficulty, features, weights: best},
    report: {bestEpoch, curve, trainRows: train.length, devRows: development.length,
      development: metrics(best, development)}};
}

async function main() {
  const [, , datasetDir, outputDir] = process.argv;
  if (!datasetDir || !outputDir) throw Error("Usage: node training/p4-fit.cjs DATA_DIRECTORY MODEL_DIRECTORY");
  fs.mkdirSync(datasetDir, {recursive: true});
  fs.mkdirSync(outputDir, {recursive: true});
  const sets = {};
  const report = {rulesAndFeatures: fingerprint(), splits: {}, models: {}};
  for (const split of ["train","development"]) {
    const dataset = await generate(split);
    const serialized = JSON.stringify(dataset);
    fs.writeFileSync(path.join(datasetDir, split + ".json"), serialized);
    sets[split] = rows(dataset);
    const actionCounts = {};
    for (const game of dataset.games) {
      for (const action of game.actions) {
        const type = action.split(":")[0];
        actionCounts[type] = (actionCounts[type] || 0) + 1;
      }
    }
    report.splits[split] = {games: dataset.games.length, actionCounts,
      traceSha256: createHash("sha256").update(serialized).digest("hex"),
      seeds: [...new Set(dataset.games.map(g => g.seed))], actions: sets[split][1].length};
  }
  report.equalChance = metrics(null, sets.development[1]);
  for (const level of [1,2]) {
    const {model, report: training} = fit(sets.train[level], sets.development[level], level);
    fs.writeFileSync(path.join(outputDir, "l" + (level+1) + ".json"), JSON.stringify(model,null,2) + "\n");
    report.models[level+1] = training;
  }
  fs.writeFileSync(path.join(outputDir, "fit.json"), JSON.stringify(report,null,2) + "\n");
}
if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1; });
module.exports = {rows, metrics, fit};
