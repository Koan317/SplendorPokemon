const assert=require("node:assert/strict");
const sim=require("../../game.simulation.cjs");
const {rankedActions,startBranch,advanceBranch}=require("../l6-search.cjs");
const {weights}=require("../l6-local/model.json");
const {sampleWorld}=require("../l6-public-student.cjs");
const {newRoot,extend,frozen,rootAt}=require("../l6-features/positions.cjs");
const {encode}=require("../l6-features/encoder.cjs");
const {predict}=require("../l6-features/models.cjs");
const {decide}=require("../l6-features/worker.cjs");
const {top}=require("./fit.cjs");

function scoresFor(leaves,models) {
  const scores=Object.fromEntries(["matched10","original10"].map(k=>[k,leaves.map(l=>l.scores[k])]));
  for (const [k,m] of Object.entries(models)) scores[k]=leaves.map(l=>predict(m,l));
  return scores;
}
function meanScores(worlds) {
  assert.ok(worlds.length);
  return Object.fromEntries(Object.keys(worlds[0]).map(k=>[k,
    worlds[0][k].map((_,i)=>worlds.reduce((sum,w)=>sum+w[k][i],0)/worlds.length)]));
}
function development(task) {
  const {job,selected,models,tune}=task;
  const positions=tune.map(({seed,n,seat,step,ids,worlds})=>{
    const truth=worlds.map(w=>({labels:w.map(l=>l.y),scores:scoresFor(w,models)}));
    const selection=truth.slice(1,5).map(w=>w.scores);
    return {seed,n,seat,step,ids,truth,selection,publicScores:meanScores(selection),held:truth.slice(5).map(w=>w.labels)};
  });
  return {...job,models,selected,positions};
}
function simulate(board,ids,seat,models,{score,label}) {
  const leaves=[],labels=[];
  for (const id of ids) {
    const line=startBranch(board,id);
    if (score) {
      const b=extend(line,seat,10),matched10=frozen(b,seat);
      leaves.push({known:b.victoryResolved?matched10:null,x:encode(b,seat),
        scores:{matched10,original10:advanceBranch(startBranch(board,id),10,seat,weights).value}});
    }
    if (label) {
      const final=extend(line,seat,600);
      assert.ok(final.victoryResolved,"Incomplete terminal label");
      labels.push(Number(sim.rankPlayers(final)[0].index===seat));
    }
  }
  return {scores:score?scoresFor(leaves,models):undefined,labels:label?labels:undefined};
}
async function fresh(task,progress) {
  const {job,models,selected}=task;
  assert.ok(selected && models[selected]);
  const {board,phase}=await newRoot(job), ids=Array.from(rankedActions(board)).slice(0,4);
  const input=sim.prepareDecision(board,3).input;
  const truth=[simulate(board,ids,job.seat,models,{score:true,label:true})];
  const selection=[],held=[];
  const world=i=>sampleWorld(input,job.worldStart+i);
  for (let i=0;i<job.k;i++) {
    selection.push(simulate(world(i),ids,job.seat,models,{score:true}).scores);
    progress?.(1);
  }
  const publicScores=meanScores(selection);
  for (let i=0;i<job.k;i++) {
    held.push(simulate(world(job.k+i),ids,job.seat,models,{label:true}).labels);
    progress?.(1);
  }
  return {...job,selected,phase,step:board.history.length,ids,truth,selection,publicScores,held};
}
function latency({job,models,positions},progress) {
  const entries=[["original10"],["matched10"],...Object.entries(models)],samples=[];
  for (const [i,p] of positions.entries()) {
    const board=rootAt(p);
    for (let rep=-1;rep<job.repeats;rep++) for(let j=0;j<entries.length;j++) {
      const [key,model]=entries[(i+rep+j+entries.length)%entries.length];
      const start=performance.now(),id=decide(board,p.seat,model?.arm??key,model);
      const ms=performance.now()-start;
      assert.equal(id,p.ids[top(p.scores[key])]);
      if (rep>=0) samples.push({n:p.n,seed:p.seed,seat:p.seat,key,ms,id});
    }
    progress?.(1);
  }
  return {...job,samples};
}
module.exports={development,fresh,latency,meanScores};
