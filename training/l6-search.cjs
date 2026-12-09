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

function evaluateBranch(game, firstId, weights) {
  const seat = game.currentPlayerIndex;
  const branch = sim.simulateGameAction(game, firstId);
  for (let step = 1; step < budget.depth && !branch.victoryResolved; step++) {
    sim.applyGameAction(branch, rankedActions(branch)[0]);
  }
  const value = branch.victoryResolved ? Number(sim.rankPlayers(branch)[0].index === seat)
    : sim.valueProbability(weights, stateFeatures(branch, seat));
  return {id: firstId, value, branch};
}

function createTeacher(model, width = budget.width) {
  if (!Number.isSafeInteger(width) || width < 1) throw new RangeError("Expected a positive search width");
  if (model.version !== 1 || model.difficulty !== 5 ||
      JSON.stringify(model.features) !== JSON.stringify(sim.threatFeatureNames) ||
      model.weights.length !== sim.threatFeatureNames.length || !model.weights.every(Number.isFinite)) {
    throw new Error("Incompatible offline L6 value model");
  }
  return game => {
    const ids = rankedActions(game);
    if (ids.length <= 1) return ids[0] ?? null;
    let bestValue = -Infinity, bestId;
    for (const id of ids.slice(0, width)) {
      const {value} = evaluateBranch(game, id, model.weights);
      if (value > bestValue) { bestValue = value; bestId = id; }
    }
    return bestId;
  };
}

module.exports = {budget, rankedActions, stateFeatures, evaluateBranch, createTeacher};
