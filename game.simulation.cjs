// Node entry point for replay and training. Load the same classic scripts as the browser.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const context = vm.createContext({ setTimeout, clearTimeout });
const modules = ["constants", "state", "utils", "data", "market", "init", "rules", "endgame", "engine", "storage", "features", "value-model", "race-value", "paired-value", "interference", "intervention-value", "intervention-outlook", "own-value", "own-paired", "own-capacity", "l1", "decision", "ai", "policy"];
for (const name of modules) {
  const file = path.join(__dirname, "game." + name + ".js");
  vm.runInContext(fs.readFileSync(file, "utf8"), context, { filename: file });
}

for (const policy of ["l3-adjust","l4-acceptance"]) {
  const file = path.join(__dirname,"training",policy,"candidate.js");
  vm.runInContext(fs.readFileSync(file,"utf8"),context,{filename:file});
}
const publishedModelPaths = vm.runInContext("PUBLISHED_MODEL_PATHS", context);
const runtimeScorer = context.createGameScorer(publishedModelPaths, file => require(path.join(__dirname,file)));

function createSimulation(playerCount, seed) {
  if (![2,3,4].includes(playerCount) || !Number.isInteger(seed)) throw new RangeError("Expected 2–4 players and an integer seed");
  let value = seed >>> 0;
  function random() {
    value = (Math.imul(value, 1664525) + 1013904223) >>> 0;
    return value / 4294967296;
  }
  const game = context.createGameState(playerCount, require("./cards.json"), require("./trainers.json"), random);
  game.createdAt = new Date(0).toISOString();
  return game;
}

// Caller supplies the budget and may save each observation/decision as a training sample.
async function runSimulation(game, { levels, scorer = runtimeScorer, maxActions, signal, onDecision }) {
  if (levels?.length !== game.players.length || !Number.isInteger(maxActions) || maxActions < 1) {
    throw new RangeError("Expected one difficulty per player and a positive action budget");
  }
  for (let step = 0; step < maxActions && !game.victoryResolved; step++) {
    if (signal?.aborted) return { reason: "cancelled" };
    const level = levels[game.currentPlayerIndex];
    const ticket = context.prepareDecision(game, level);
    const result = await context.decideGameAction(ticket.input, scorer, signal);
    if (!result.action) return { reason: result.reason };
    if (!context.decisionIsCurrent(game, ticket)) continue;
    context.applyGameAction(game, result.action.id);
    onDecision?.(ticket.input, result);
  }
  if (!game.victoryResolved) return { reason: "budget" };
  return { reason: "terminal", winner: context.rankPlayers(game)[0].index };
}

module.exports = {
  buildDecksFromLibrary: context.buildDecksFromLibrary,
  capacityFeatures: vm.runInContext("CAPACITY_FEATURES.slice()",context),
  capacityChoices: context.capacityChoices,
  capacityUtility: context.capacityUtility,
  createCapacityScorer: context.createCapacityScorer,
  ownPairFeatures: vm.runInContext("OWN_PAIR_FEATURES.slice()",context),
  ownFinalists: context.ownFinalists,
  createOwnPairScorer: context.createOwnPairScorer,
  ownFeatures: vm.runInContext("OWN_FEATURES.slice()",context),
  ownActionRows: context.ownActionRows,
  createOwnValueScorer: context.createOwnValueScorer,
  publishedModelPaths,
  createGameScorer: context.createGameScorer,
  createSimulation,
  runSimulation,
  makeSavePayload: context.makeSavePayload,
  restoreGameState: context.restoreGameState,
  encodeDecisionInput: context.encodeDecisionInput,
  valueFeatures: vm.runInContext("VALUE_FEATURES.slice()", context),
  valueActionRows: context.valueActionRows,
  valueProbability: context.valueProbability,
  raceFeatures: vm.runInContext("RACE_FEATURES.slice()", context),
  raceActionRows: context.raceActionRows,
  pairFeatures: vm.runInContext("PAIR_FEATURES.slice()",context),
  threatFeatureNames: vm.runInContext("THREAT_FEATURES.slice()",context),
  threatFeatures: context.threatFeatures,
  createInterferenceScorer: context.createInterferenceScorer,
  createEvidenceScorer: context.createEvidenceScorer,
  interventionFeatureNames: vm.runInContext("INTERVENTION_FEATURES.slice()",context),
  interventionFeatures: context.interventionFeatures,
  interventionCohort: context.interventionCohort,
  interventionOutlook: context.interventionOutlook,
  visibleOptions: context.visibleOptions,
  outlookFeatures: vm.runInContext("OUTLOOK_FEATURES.slice()",context),
  scoreInterference: context.scoreInterference,
  selectThreat: context.selectThreat,
  publicCounterfactualBoard: context.publicCounterfactualBoard,
  selfOnlyView: context.selfOnlyView,
  compareRaceActions: context.compareRaceActions,
  createValueScorer: context.createPairedScorer,
  enumerateActions: context.enumerateActions,
  costDeficit: context.aiCostDeficit,
  canAfford: context.canAfford,
  applyGameAction: context.applyGameAction,
  simulateGameAction: context.simulateGameAction,
  prepareDecision: context.prepareDecision,
  scoreDecision: context.scoreDecision,
  decideGameAction: context.decideGameAction,
  decisionIsCurrent: context.decisionIsCurrent,
  scoreLegacyActions: context.scoreLegacyActions,
  rankPlayers: context.rankPlayers,
};
