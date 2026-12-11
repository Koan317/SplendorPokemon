const assert = require("node:assert/strict");
const {isMainThread, parentPort} = require("node:worker_threads");
const sim = require("../../game.simulation.cjs");
const {hash} = require("../l4-oracle/protocol.cjs");
const {baseline} = require("../l6-pilot.cjs");
const {rankedActions} = require("../l6-search.cjs");
const {finish} = require("../../audit/l6-pruning-pairs.cjs");

function compareTrial(trial, seat, order, labels, labelMissing) {
  const children = trial.children;
  assert.deepEqual(children.map(c => c.id), order.slice(0,32));
  assert.ok(children.every(c => Number.isSafeInteger(c.visits) && c.visits > 0 &&
    c.mean.length === 2 && c.mean.every(v => Number.isFinite(v) && v >= 0 && v <= 1)));
  assert.equal(children.reduce((sum,c) => sum + c.visits, 0),32);
  const max = Math.max(...children.map(c => c.visits));
  const tied = children.filter(c => c.visits === max);
  const original = tied.reduce((a,b) => b.mean[seat] > a.mean[seat] ? b : a);
  assert.equal(original.id,trial.id);
  assert.equal(labels.get(original.id),trial.y);
  const alternative = tied[0].id;
  if (!labels.has(alternative)) labels.set(alternative,labelMissing(alternative));
  const y = labels.get(alternative);
  assert.ok([0,1].includes(y) && [0,1].includes(trial.y));
  return {rng:trial.rng, meanId:original.id, meanY:trial.y, l3Id:alternative, l3Y:y,
    maxVisits:max, tied:tied.length};
}

function evaluate({job, prior, source}, progress) {
  const board = sim.createSimulation(2,job.seed);
  for (const id of prior.prefix) sim.applyGameAction(board,id);
  assert.equal(hash(JSON.stringify(board)),source.fingerprint);
  assert.equal(board.currentPlayerIndex,job.seat);
  const order = Array.from(rankedActions(board));
  const labels = new Map(Object.entries(source.labels)), added = {};
  function labelMissing(id) {
    const winner = finish(board,id,job.seat,baseline);
    added[id] = Number(winner === job.seat);
    return added[id];
  }
  const compare = t => compareTrial(t,job.seat,order,labels,labelMissing);
  const original = compare(source.original), trials = source.trials.map(compare);
  assert.equal(hash(JSON.stringify(board)),source.fingerprint);
  progress?.(1);
  return {...job,fingerprint:source.fingerprint,original,trials,added};
}
if (!isMainThread && require.main === module) parentPort.on("message",task => {
  try { parentPort.postMessage({row:evaluate(task)}); }
  catch (error) { parentPort.postMessage({error:error.stack}); }
});
module.exports = {compareTrial,evaluate};
