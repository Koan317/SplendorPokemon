const assert = require("node:assert/strict");
const sim = require("../../game.simulation.cjs");
const {rankedActions,startBranch,advanceBranch,stateFeatures} = require("../l6-search.cjs");
const {nextAction} = require("../l6-review/replay.cjs");
const {sample,worldSeed} = require("../l4-oracle/position.cjs");
const {sampleWorld} = require("../l6-public-student.cjs");
const {weights} = require("../l6-local/model.json");
const {encode} = require("./encoder.cjs");

function rootAt({seed,n,seat,step}) {
  const board = sim.createSimulation(n,seed);
  while (board.history.length<step) sim.applyGameAction(board,nextAction(board,seat));
  assert.equal(board.currentPlayerIndex,seat);
  return board;
}
function extend(line,seat,depth) {
  const b = line.branch;
  while (line.depth<depth && !b.victoryResolved && b.history.length<600) {
    sim.applyGameAction(b,nextAction(b,seat));
    line.depth++;
  }
  return b;
}
function winner(b,seat) {
  assert.ok(b.victoryResolved,"Incomplete continuation");
  return Number(sim.rankPlayers(b)[0].index===seat);
}
function frozen(b,seat) {
  return b.victoryResolved ? winner(b,seat) : sim.valueProbability(weights,stateFeatures(b,seat));
}
function observe(board,ids,seat,prior) {
  return ids.map((id,i) => {
    const line = startBranch(board,id), ten = extend(line,seat,10);
    const x = encode(ten,seat), known = ten.victoryResolved ? winner(ten,seat) : null;
    const matched10 = frozen(ten,seat), matched20 = frozen(extend(line,seat,20),seat);
    let scores, y;
    if (prior) {
      const {l4d10,l4d20,l3d10,l3d20} = prior.scores[i];
      assert.equal(matched10,l4d10,"Ten-step replay differs from archive");
      assert.equal(matched20,l4d20,"Twenty-step replay differs from archive");
      scores = {matched10,matched20,original10:l3d10,original20:l3d20};
      y = Number(prior.outcomes[i][0]===seat);
    } else {
      const legacy = startBranch(board,id);
      scores = {matched10,matched20,original10:advanceBranch(legacy,10,seat,weights).value,
        original20:advanceBranch(legacy,20,seat,weights).value};
      y = winner(extend(line,seat,600),seat);
    }
    if (known!==null) assert.equal(known,y);
    return {x,known,y,scores};
  });
}
async function newRoot(job) {
  const levels = Array.from({length:job.n},(_,i) => i===job.seat ? 3 : 2);
  const {input,decks,phase} = await sample(job,levels);
  return {board:{...sim.publicCounterfactualBoard(input),decks,history:input.observation.history,
    historyComplete:input.observation.historyComplete},phase};
}
async function data(job,prior,progress) {
  if (!prior) {
    const {board,phase} = await newRoot(job);
    const ids = Array.from(rankedActions(board)).slice(0,4);
    return {...job,phase,step:board.history.length,ids,worlds:[observe(board,ids,job.seat)]};
  }
  const board = rootAt({...job,step:prior.step}), ids = Array.from(rankedActions(board)).slice(0,4);
  assert.deepEqual(ids,prior.ids);
  const input = sim.prepareDecision(board,3).input;
  const worlds = [observe(board,ids,job.seat,prior.source)];
  for (const [w,labels] of prior.sampled.entries()) {
    worlds.push(observe(sampleWorld(input,worldSeed({index:prior.oracleIndex},w)),ids,job.seat,labels));
    progress?.(1);
  }
  return {...job,phase:prior.phase,step:prior.step,ids,worlds};
}
const cases = [
  {seed:1729078340,n:2,seat:1,step:101,ids:["take3:0,1,4","take3:0,2,4"]},
  {seed:2118290638,n:2,seat:0,step:4,ids:["take3:0,1,2","take3:0,2,4"]}
];
function replayAlias(c) {
  const board = rootAt(c);
  const [a,b] = observe(board,c.ids,c.seat);
  assert.deepEqual([a.known,b.known],[null,null]);
  assert.deepEqual([a.y,b.y],[0,1]);
  assert.deepEqual(a.x.base,b.x.base);
  const changed = Object.fromEntries(Object.keys(a.x).map(k => [k,a.x[k].flatMap((v,i) => v===b.x[k][i] ? [] : [i])]));
  assert.ok(changed.color.length);
  return {...c,changed,branches:[a,b]};
}
module.exports = {data,newRoot,extend,frozen,rootAt,cases,replayAlias};
