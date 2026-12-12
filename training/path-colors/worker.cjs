const assert = require("node:assert/strict");
const {isMainThread,parentPort} = require("node:worker_threads");
const sim = require("../../game.simulation.cjs");
const {points} = require("../development-path/search.cjs");
const {opponentId} = require("../shallow-rules/worker.cjs");
const {opening} = require("../path-study/targets.cjs");
const {choose} = require("../path-study/worker.cjs");
const {variants,initialPrices} = require("./policy.cjs");

const arms = ["base","high","low"];
const maxActions = 600;

// Derive outcomes from the move log, independently of the policy's bookkeeping.
function replay(job,target,plan,moves) {
  const {n,seed,seat} = job, b = sim.createSimulation(n,seed);
  let first = null, stolen = null, six = null, reached = null;
  assert.ok(moves.length<=maxActions);
  for (const id of moves) {
    const e = sim.applyGameAction(b,id);
    if (e.seat!==seat) {
      if (!first && e.turn<=6 && e.cardId===target && !stolen) {
        stolen = {turn:e.turn,type:e.type,seat:e.seat};
      }
      continue;
    }
    if (!first && e.type==="buy") {
      first = {id:e.cardId,turn:e.turn,left:Array.from(b.players[seat].tokens)};
    }
    const score = points(b,seat);
    if (score>=6) six ??= e.turn;
    if (score>=18) reached ??= e.turn;
  }
  assert.ok(b.victoryResolved,"No official terminal in 600 actions");
  if (plan && !stolen) {
    const projected = plan.matched.find(a=>a.id===moves[plan.step]);
    assert.ok(projected);
    assert.deepEqual(first,{id:target,turn:plan.turn+1,left:projected.left});
  }
  return {first,stolen,six,reached,winner:sim.rankPlayers(b)[0].index,turn:b.turn,moves};
}

async function action(b,job,target) {
  if (b.currentPlayerIndex!==job.seat) return opponentId(job.opponent,b,job.seed);
  if (job.follow==="L3" && b.players[job.seat].hand.length) return opponentId("L3",b,job.seed);
  return choose(sim.prepareDecision(b,2).input,target);
}

async function compare(job,target,prices) {
  const {n,seed,seat} = job, b = sim.createSimulation(n,seed);
  const prefix = [];
  let plan = null;
  while (!b.victoryResolved && prefix.length<maxActions) {
    const id = await action(b,job,target);
    if (b.currentPlayerIndex===seat && b.turn<6 && id.startsWith("take") && !b.players[seat].hand.length) {
      plan = variants(sim.prepareDecision(b,2).input,prices,target,id);
      if (plan) {
        plan.step = prefix.length;
        break;
      }
    }
    sim.applyGameAction(b,id);
    prefix.push(id);
  }
  // With no opportunity all three policies coincide. Share the result but keep
  // the observation in every denominator, including early losses of the target.
  const choices = Object.fromEntries(arms.map(k=>[k,plan?.[k] ?? "unchanged"]));
  const games = {};
  for (const key of new Set(Object.values(choices))) {
    const board = plan ? sim.simulateGameAction(b,key) : b;
    const moves = plan ? [...prefix,key] : prefix;
    while (!board.victoryResolved && moves.length<maxActions) {
      const id = await action(board,job,target);
      sim.applyGameAction(board,id);
      moves.push(id);
    }
    const game = replay(job,target,plan,moves);
    assert.equal(game.winner,sim.rankPlayers(board)[0].index);
    assert.equal(game.turn,board.turn);
    games[key] = game;
  }
  return {plan,choices,games};
}

async function evaluate({job}) {
  const setup = sim.createSimulation(job.n,job.seed);
  const market = sim.prepareDecision(setup,2).input.observation.market;
  const {cheap,useful} = opening(market), targets = {};
  for (const target of new Set([cheap,useful])) {
    targets[target] = await compare(job,target,initialPrices(market,target));
  }
  return {...job,cheap,useful,targets};
}

if (!isMainThread && require.main===module) parentPort.on("message",async task=>{
  try {
    const row = await evaluate(task);
    parentPort.postMessage({count:1});
    parentPort.postMessage({row});
  }
  catch (error) { parentPort.postMessage({error:error.stack}); }
});
module.exports = {evaluate,replay,maxActions};
