const assert = require("node:assert/strict");
const {isMainThread,parentPort} = require("node:worker_threads");
const sim = require("../../game.simulation.cjs");
const {rootAt} = require("../l6-features/positions.cjs");
const {sampleWorld} = require("../l6-public-student.cjs");
const {compare} = require("./search.cjs");

const methods = ["A","Bworst","Bexpected","C"];
function picks(worlds) {
  return Object.fromEntries(methods.map(method=>{
    const sums = worlds[0].evidence.map((_,i)=>worlds.reduce((n,w)=>n+w.evidence[i].scores[method],0));
    return [method,sums.indexOf(Math.max(...sums))];
  }));
}
function evaluate(task,progress) {
  const {job,ids,sampled,checkSeeds,labelsByWorld} = task;
  assert.equal(new Set([...sampled.map(w=>w.seed),...checkSeeds]).size,sampled.length+checkSeeds.length);
  const board = rootAt(job), input = sim.prepareDecision(board,3).input;
  function inspect(world,ten,index) {
    const r = compare(world,index);
    assert.deepEqual(r.evidence.map(l=>l.id),ids);
    assert.deepEqual(r.evidence.map(l=>l.scores.A),ten,"Archived ten-step scores disagree");
    progress?.(1);
    return r;
  }
  const worlds = sampled.map((w,i)=>({seed:w.seed,...inspect(sampleWorld(input,w.seed),w.ten,job.index+i)}));
  const publicPicks = picks(worlds);
  const source = inspect(board,task.trueTen,job.index+worlds.length);
  return {...job,ids,source,worlds,known:{picks:picks([source]),labels:[task.trueY]},
    public:{picks:publicPicks,checkSeeds,labels:labelsByWorld}};
}
if (!isMainThread && require.main===module) parentPort.on("message",task=>{
  try {parentPort.postMessage({row:evaluate(task,count=>parentPort.postMessage({count}))});}
  catch(error) {parentPort.postMessage({error:error.stack});}
});
module.exports = {evaluate,picks};
