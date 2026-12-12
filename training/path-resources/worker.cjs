const {isMainThread,parentPort} = require("node:worker_threads");
const {evaluate:resources,continuation,replay} = require("./resources.cjs");
const {middle,live} = require("./switch.cjs");
const sim = require("../../game.simulation.cjs");
const assert = require("node:assert/strict");

// Separate illustration, not an additional observation in any confidence interval.
async function example({job,budget,lines}) {
  const root = sim.createSimulation(2,job.seed), paths = [];
  for (const moves of lines) {
    const b = replay(root,moves), p = b.players[0];
    assert.equal(b.turn,6);
    assert.equal(p.hand.length,2);
    paths.push({moves,hand:Array.from(p.hand,c=>c.id),left:Array.from(p.tokens),
      market:Array.from(b.market.slotsByLevel[1],c=>c.id),...await continuation(root,moves,budget)});
  }
  assert.deepEqual(paths[0].hand,paths[1].hand);
  return {...job,paths};
}

const handlers = {resources,middle,live,example};
if (!isMainThread && require.main===module) parentPort.on("message",async task=>{
  try { parentPort.postMessage({row:await handlers[task.job.split](task)}); }
  catch (error) { parentPort.postMessage({error:error.stack}); }
});
module.exports = {example};
