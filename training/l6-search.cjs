// Offline only. Branches contain the actual decks; rollout players see ordinary L3 observations.
const sim = require("../game.simulation.cjs");
const scoreL3 = sim.createValueScorer(require("./p4-paired/l3.json"), 2);
const budget = Object.freeze({width: 2, depth: 10});

function rankedActions(game) {
  const actions = sim.enumerateActions(game);
  if (actions.length <= 1) return actions.map(action => action.id);
  const {input} = sim.prepareDecision(game, 2);
  return scoreL3(input).sort((a, b) => b.value - a.value).map(row => row.id);
}

function stateFeatures(game, seat) {
  return sim.threatFeatures(game, seat, sim.rankPlayers(game));
}

function startBranch(game, id) {
  return {id, branch: sim.simulateGameAction(game, id), depth: 1};
}

function advanceBranch(line, targetDepth, seat, weights) {
  const {branch} = line;
  while (line.depth < targetDepth && !branch.victoryResolved) {
    sim.applyGameAction(branch, rankedActions(branch)[0]);
    line.depth++;
  }
  line.value = branch.victoryResolved ? Number(sim.rankPlayers(branch)[0].index === seat)
    : sim.valueProbability(weights, stateFeatures(branch, seat));
  return line;
}

function evaluateBranch(game, firstId, weights) {
  return advanceBranch(startBranch(game, firstId), budget.depth, game.currentPlayerIndex, weights);
}

function validateModel(model) {
  if (model.version !== 1 || model.difficulty !== 5 ||
      JSON.stringify(model.features) !== JSON.stringify(sim.threatFeatureNames) ||
      model.weights.length !== sim.threatFeatureNames.length || !model.weights.every(Number.isFinite)) {
    throw new Error("Incompatible offline L6 value model");
  }
}

function createTeacher(model, width = budget.width, trace) {
  if (!Number.isSafeInteger(width) || width < 1) throw new RangeError("Expected a positive search width");
  validateModel(model);
  return game => {
    const ids = rankedActions(game);
    if (ids.length <= 1) return ids[0] ?? null;
    let bestValue = -Infinity, bestId, nodes = 0;
    for (const id of ids.slice(0, width)) {
      const {value, depth} = evaluateBranch(game, id, model.weights);
      nodes += depth;
      if (value > bestValue) { bestValue = value; bestId = id; }
    }
    trace?.({nodes});
    return bestId;
  };
}

module.exports = {budget, rankedActions, stateFeatures, startBranch, advanceBranch, evaluateBranch, validateModel, createTeacher};
