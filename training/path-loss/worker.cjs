const assert = require("node:assert/strict");
const {isMainThread,parentPort} = require("node:worker_threads");
const sim = require("../../game.simulation.cjs");
const {hash} = require("../l4-oracle/protocol.cjs");
const {trace} = require("./trace.cjs");

function evaluate({job,prior,budget}) {
  const b=sim.createSimulation(2,job.seed);
  for (const id of prior.prefix) sim.applyGameAction(b,id);
  assert.equal(hash(JSON.stringify(b)),prior.fingerprint);
  assert.equal(b.currentPlayerIndex,prior.focalSeat);
  return {...job,fingerprint:prior.fingerprint,prefix:prior.prefix,focalSeat:prior.focalSeat,
    result:trace(b,prior.result,budget)};
}
if (!isMainThread && require.main===module) parentPort.on("message",task=>{
  try {parentPort.postMessage({row:evaluate(task)});}
  catch(error) {parentPort.postMessage({error:error.stack});}
});
module.exports={evaluate};
