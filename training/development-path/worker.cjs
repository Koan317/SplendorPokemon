const assert = require("node:assert/strict");
const {isMainThread,parentPort} = require("node:worker_threads");
const sim = require("../../game.simulation.cjs");
const {hash} = require("../l4-oracle/protocol.cjs");
const {points,solve} = require("./search.cjs");

async function evaluate({job,source,budget}) {
  const game = sim.createSimulation(2,job.seed);
  let root, prefix;
  for (const [step,id] of source.moves.entries()) {
    const p = game.perTurn, score = points(game,game.currentPlayerIndex);
    if (!root && !game.endTriggered && !p.primaryAction && !p.evolved && !p.returning && score>=12 && score<18) {
      root = structuredClone(game);
      prefix = source.moves.slice(0,step);
    }
    sim.applyGameAction(game,id);
  }
  assert.ok(game.victoryResolved);
  assert.equal(sim.rankPlayers(game)[0].index,source.winner);
  const originalGame = {index:source.index,ruleSeat:source.seat,winner:source.winner,
    ranking:source.ranking,triggerRound:game.endTriggerTurn,lastRound:game.turn};
  if (!root) return {...job,originalGame,missing:true};
  return {...job,originalGame,prefix,fingerprint:hash(JSON.stringify(root)),round:root.turn,
    focalSeat:root.currentPlayerIndex,trophies:points(root,root.currentPlayerIndex),result:await solve(root,budget)};
}

if (!isMainThread && require.main===module) parentPort.on("message",async task => {
  try { parentPort.postMessage({row:await evaluate(task)}); }
  catch (error) { parentPort.postMessage({error:error.stack}); }
});
module.exports = {evaluate};
