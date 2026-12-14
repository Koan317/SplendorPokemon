// Exercise the exact core and policy scripts in browser order, without the DOM.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const context = vm.createContext({ setTimeout, clearTimeout });
const root = path.resolve(__dirname,"..");
const html = fs.readFileSync(path.join(root,"index.html"),"utf8");
for (const [,name] of html.matchAll(/<script src="(src\/(?:core|ai)\/[^"]+\.js)"/g)) {
  const file = path.join(root,name);
  vm.runInContext(fs.readFileSync(file,"utf8"),context,{filename:file});
}

const publishedModelPaths = vm.runInContext("PUBLISHED_MODEL_PATHS", context);
const runtimeScorer = context.createGameScorer(publishedModelPaths, file => require(path.join(root,file)));

function createSimulation(playerCount, seed) {
  if (![2,3,4].includes(playerCount) || !Number.isInteger(seed)) throw new RangeError("Expected 2–4 players and an integer seed");
  let value = seed >>> 0;
  function random() {
    value = (Math.imul(value, 1664525) + 1013904223) >>> 0;
    return value / 4294967296;
  }
  const game = context.createGameState(playerCount, require("../assets/data/cards.json"), require("../assets/data/trainers.json"), random);
  game.createdAt = new Date(0).toISOString();
  return game;
}

// Recheck the revision before committing an asynchronous decision.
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
  capacityFeatures: vm.runInContext("CAPACITY_FEATURES.slice()",context),
  createCapacityScorer: context.createCapacityScorer,
  createOwnPairScorer: context.createOwnPairScorer,
  createOwnValueScorer: context.createOwnValueScorer,
  publishedModelPaths, runtimeScorer,
  createGameScorer: context.createGameScorer,
  createSimulation,
  runSimulation,
  makeSavePayload: context.makeSavePayload,
  restoreGameState: context.restoreGameState,
  valueProbability: context.valueProbability,
  threatFeatureNames: vm.runInContext("THREAT_FEATURES.slice()",context),
  threatFeatures: context.threatFeatures,
  scoreInterference: context.scoreInterference,
  selectThreat: context.selectThreat,
  publicCounterfactualBoard: context.publicCounterfactualBoard,
  createValueScorer: context.createPairedScorer,
  enumerateActions: context.enumerateActions,
  applyGameAction: context.applyGameAction,
  simulateGameAction: context.simulateGameAction,
  prepareDecision: context.prepareDecision,
  scoreDecision: context.scoreDecision,
  decideGameAction: context.decideGameAction,
  decisionIsCurrent: context.decisionIsCurrent,
  rankPlayers: context.rankPlayers,
};
