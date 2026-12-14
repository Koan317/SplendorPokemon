const assert = require("node:assert/strict");
const {parentPort} = require("node:worker_threads");
const sim = require("../../game.simulation.cjs");
const calibration = require("../ai-calibration/game.cjs");
const {generateGame,maxActions:predictionLimit} = require("../p4-data.cjs");
const {models,scorerFor} = require("./game.cjs");

async function evaluate(job) {
  if (job.kind==="prediction") {
    const {actions,winner} = await generateGame(job.n,job.seed);
    return {job,on:{moves:actions,winner,ms:[]},peakRssKiB:process.resourceUsage().maxRSS};
  }
  const score = scorerFor(job);
  if (!job.timed) return calibration.evaluate(job,score);
  const scoreMs = [];
  const row = await calibration.evaluate(job,input=>{
    if (input.difficulty!==2) return score(input);
    const start = performance.now();
    const scores = score(input);
    scoreMs.push(performance.now()-start);
    return scores;
  });
  return {...row,scoreMs};
}

function validate(row,job) {
  if (!job?.timed && job?.kind!=="prediction") return calibration.validate(row,job);
  assert.deepEqual(row.job,job);
  const {moves,winner,ms} = row.on;
  assert.ok(Number.isSafeInteger(row.peakRssKiB) && row.peakRssKiB>0);
  assert.ok(Array.isArray(moves) && moves.length>0 &&
    moves.length<=(job.timed ? calibration.maxActions : predictionLimit));
  const game = sim.createSimulation(job.n,job.seed);
  let decisions = 0;
  for (const id of moves) {
    if (game.currentPlayerIndex===job.seat) decisions++;
    sim.applyGameAction(game,id);
  }
  assert.ok(game.victoryResolved);
  assert.equal(sim.rankPlayers(game)[0].index,winner);
  if (!job.timed) return assert.deepEqual(ms,[]);
  const times = (values,count)=>Array.isArray(values) && values.length===count &&
    values.every(t=>Number.isFinite(t) && t>=0);
  assert.ok(times(ms,moves.length) && times(row.scoreMs,decisions) && decisions>0);
}

if (require.main===module && parentPort) parentPort.on("message",async job=>{
  try { parentPort.postMessage({row:await evaluate(job)}); }
  catch (error) { parentPort.postMessage({error:error.stack}); }
});
module.exports = {models,validate};
