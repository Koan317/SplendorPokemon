const assert=require("node:assert/strict");
const {isMainThread,parentPort}=require("node:worker_threads");
const sim=require("../../game.simulation.cjs");
const {hash}=require("../l4-oracle/protocol.cjs");
const {search}=require("./search.cjs");
async function evaluate({job,prefix,fingerprint,stationary,budget}) {
  const board=sim.createSimulation(2,job.seed);
  for (const id of prefix) sim.applyGameAction(board,id);
  assert.equal(hash(JSON.stringify(board)),fingerprint);
  return {...job,prefix,fingerprint,stationary,seat:board.currentPlayerIndex,result:await search(board,budget)};
}
if (!isMainThread && require.main===module) parentPort.on("message",async task=>{
  try {parentPort.postMessage({row:await evaluate(task)});}
  catch(error) {parentPort.postMessage({error:error.stack});}
});
module.exports={evaluate};
