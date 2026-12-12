const {isMainThread,parentPort} = require("node:worker_threads");
const assert = require("node:assert/strict");
const sim = require("../../game.simulation.cjs");
const {hash} = require("../l4-oracle/protocol.cjs");
const planning = require("./replan.cjs");
const learning = require("./learning.cjs");

async function evaluate(task) {
  const started = Date.now(), start = performance.now(), {job,source} = task;
  const row = job.split==="planning" ? await planning.evaluate(task) : await learning.evaluate(task);
  if (source && job.seed===665349566 && job.seat===1) {
    const b = sim.createSimulation(2,job.seed), prefix = source.moves.slice(0,99);
    for (const id of prefix) sim.applyGameAction(b,id);
    const fingerprint = hash(JSON.stringify(b));
    assert.equal(fingerprint,"ecfec16b73bdfb26262b76f25a749b5f26d44a06bb1f8cc693a9d95b0fdce0a4");
    row.previousLoss = fingerprint===row.fingerprint ? {same:true} :
      {prefix,fingerprint,...await planning.auditRoot(b,"L3")};
    assert.equal((row.previousLoss.same ? row : row.previousLoss).base,0);
  }
  return {...row,started,finished:Date.now(),workerMs:performance.now()-start};
}

if (!isMainThread && require.main===module) parentPort.on("message",async task=>{
  try { parentPort.postMessage({row:await evaluate(task)}); }
  catch (error) { parentPort.postMessage({error:error.stack}); }
});
module.exports = {evaluate};
