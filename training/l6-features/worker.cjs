const {parentPort,isMainThread} = require("node:worker_threads");
const {performance} = require("node:perf_hooks");
const {rankedActions,startBranch,advanceBranch} = require("../l6-search.cjs");
const {weights} = require("../l6-local/model.json");
const {arms,encode} = require("./encoder.cjs");
const {data,rootAt,extend,frozen,replayAlias} = require("./positions.cjs");
const {fit,predict,evaluate} = require("./models.cjs");
const assert = require("node:assert/strict");
function decide(board,seat,name,model) {
  const ids = Array.from(rankedActions(board)).slice(0,4);
  const scores = ids.map(id => {
    const line=startBranch(board,id);
    if (name.startsWith("original")) return advanceBranch(line,Number(name.slice(8)),seat,weights).value;
    const b=extend(line,seat,name==="matched20" ? 20 : 10);
    if (!model || b.victoryResolved) return frozen(b,seat);
    return predict(model,{x:encode(b,seat,arms[name])});
  });
  return ids[scores.indexOf(Math.max(...scores))];
}
function latency({job,models,positions},progress) {
  const entries = [["original10"],["original20"],["matched10"],["matched20"],...models.map(m=>[m.arm,m])];
  const samples=[];
  for (const [i,p] of positions.entries()) {
    const {picks,...position}=p, board=rootAt(position);
    for (let rep=-1;rep<job.repeats;rep++) {
      for (let j=0;j<entries.length;j++) {
        const [name,model]=entries[(j+i+rep+entries.length)%entries.length];
        const start=performance.now(),id=decide(board,p.seat,name,model);
        const ms=performance.now()-start;
        assert.equal(id,picks[name],"Timed decision disagrees with paired evaluation");
        if (rep>=0) samples.push({...position,name,ms,id});
      }
    }
    progress?.(1);
  }
  return {...job,samples};
}
async function processTask(t,progress) {
  const {job}=t;
  switch (job.split) {
    case "data": return data(job,t.prior,progress);
    case "alias": return {...job,...replayAlias(job)};
    case "fit": return fit(job,t.trainWorlds,t.tuneWorlds,t.fitting);
    case "fresh": {
      const {worlds,ids,phase,step}=await data(job);
      const world=worlds[0], scores=evaluate(world,t.models);
      return {...job,ids,phase,step,selected:t.selected,labels:world.map(r=>r.y),scores};
    }
    case "latency": return latency(t,progress);
    default: assert.fail("Unknown stage "+job.split);
  }
}
if (!isMainThread && require.main===module) parentPort.on("message",async t=>{
  try {parentPort.postMessage({row:await processTask(t,count=>parentPort.postMessage({count}))});}
  catch(e) {parentPort.postMessage({error:e.stack});}
});
module.exports = {processTask,decide};
