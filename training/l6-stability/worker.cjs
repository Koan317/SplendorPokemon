const assert=require("node:assert/strict");
const {parentPort,isMainThread}=require("node:worker_threads");
const sim=require("../../game.simulation.cjs");
const {hash}=require("../l4-oracle/protocol.cjs");
const {mcts}=require("../l6-mcts/search.cjs");
const {frozen}=require("../l6-mcts/game.cjs");
const {baseline}=require("../l6-pilot.cjs");
const {finish}=require("../../audit/l6-pruning-pairs.cjs");

function evaluate({job,prior,seeds},progress) {
  const board=sim.createSimulation(2,job.seed);
  for(const id of prior.prefix) {
    if(board.turn===job.round && board.currentPlayerIndex===job.seat)
      assert.equal(sim.enumerateActions(board).length,1,"Skipped an earlier eligible decision");
    sim.applyGameAction(board,id);
  }
  assert.equal(board.turn,job.round);assert.equal(board.currentPlayerIndex,job.seat);
  assert.equal(prior.rng,(job.seed^Math.imul(board.history.length+1,0x9e3779b1))>>>0);
  assert.equal(new Set([prior.rng,...seeds]).size,seeds.length+1);
  const fingerprint=hash(JSON.stringify(board));
  const original=mcts(board,32,prior.rng);
  assert.equal(original.id,prior.id);
  assert.equal(hash(JSON.stringify(original.children)),prior.childrenHash,"Original root search diverged");
  assert.equal(frozen(board).id,prior.baseline);
  const labels=new Map([[prior.id,prior.y],[prior.baseline,prior.baselineY]]);
  if(prior.id===prior.baseline) assert.equal(prior.y,prior.baselineY);
  const trials=seeds.map(rng=>{
    const {id,stats,children}=mcts(board,32,rng);
    assert.equal(stats.visits,32);
    assert.equal(children.reduce((n,c)=>n+c.visits,0),32);
    if(!labels.has(id)) labels.set(id,Number(finish(board,id,job.seat,baseline)===job.seat));
    progress?.(1);
    return {rng,id,y:labels.get(id),children};
  });
  assert.equal(hash(JSON.stringify(board)),fingerprint,"Search or labeling mutated the shared root");
  return {...job,step:board.history.length,fingerprint,original:{rng:prior.rng,id:prior.id,y:prior.y,children:original.children},
    frozen:{id:prior.baseline,y:prior.baselineY},trials,labels:Object.fromEntries(labels)};
}
if(!isMainThread && require.main===module) parentPort.on("message",task=>{
  try { parentPort.postMessage({row:evaluate(task,count=>parentPort.postMessage({count}))}); }
  catch(error) { parentPort.postMessage({error:error.stack}); }
});
module.exports={evaluate};
