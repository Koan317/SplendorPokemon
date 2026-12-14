const assert = require("node:assert/strict");
const {parentPort} = require("node:worker_threads");
const sim = require("../../game.simulation.cjs");

const maxActions = 600;
const paths = sim.publishedModelPaths;
const models = {l2:require("../../"+paths[1]),l3:require("../../"+paths[2])};
for (const [key,file] of Object.entries(paths[3])) {
  if (key!=="cards") models[key] = require("../../"+file);
}

// Default to the published runtime. Development can inject a candidate scorer.
async function evaluate(job,scorer) {
  const {n,seed,high,seat} = job;
  const levels = Array(n).fill(high-2);
  levels[seat] = high-1;
  const board = sim.createSimulation(n,seed);
  const moves = [], ms = [];
  let start = performance.now();
  const result = await sim.runSimulation(board,{levels,maxActions,scorer,onDecision(input,decision) {
    const now = performance.now();
    assert.equal(input.difficulty,levels[input.observation.seat]);
    if (input.difficulty===0) {
      assert.equal(decision.reason,"first-legal");
      assert.notEqual(decision.ruleId,"L1.default");
    } else assert.equal(decision.reason,"scored","Unexpected policy fallback");
    moves.push(decision.action.id);
    ms.push(now-start);
    start = performance.now();
  }});
  assert.equal(result.reason,"terminal");
  return {job,on:{moves,ms,winner:result.winner},peakRssKiB:process.resourceUsage().maxRSS};
}

function validate(row,job) {
  assert.deepEqual(row.job,job);
  const {moves,ms,winner} = row.on;
  assert.ok(Number.isSafeInteger(row.peakRssKiB) && row.peakRssKiB>0);
  assert.ok(Array.isArray(moves) && moves.length>0 && moves.length<=maxActions);
  assert.ok(ms.length===moves.length && ms.every(t=>Number.isFinite(t) && t>=0));
  const board = sim.createSimulation(job.n,job.seed);
  for (const id of moves) sim.applyGameAction(board,id);
  assert.ok(board.victoryResolved);
  assert.equal(sim.rankPlayers(board)[0].index,winner);
}

if (require.main===module && parentPort) parentPort.on("message",async job=>{
  try { parentPort.postMessage({row:await evaluate(job)}); }
  catch (error) { parentPort.postMessage({error:error.stack}); }
});
module.exports = {models,maxActions,evaluate,validate};
