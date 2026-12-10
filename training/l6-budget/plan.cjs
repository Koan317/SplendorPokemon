const assert=require("node:assert/strict");
const {manifest,hash}=require("../l4-oracle/protocol.cjs");
const {freshSeeds}=require("../../audit/l6-pruning-pairs.cjs");
const {limits}=require("./search.cjs");
const {pairs}=require("./games.cjs");

function plan(smoke) {
  let seeds,prefix=[],rounds=[2,8,16];
  if(smoke) {
    const game=require("../../audit/l6-endgame.json").games.find(g=>g.positions.some(p=>p.phase==="final"&&p.visited<100));
    const position=game.positions.find(p=>p.phase==="final"&&p.visited<100);
    seeds=[game.seed];prefix=game.trajectory.slice(0,position.step);rounds=[position.turn];
  } else {
    seeds=freshSeeds(620713,8192).filter(s=>s>=0xbd000000&&s<0xc0000000).slice(0,64);
    assert.equal(hash(JSON.stringify(seeds)),"eceaea195f36e3653fd062be15fcad0c33d85a1c465aa642464a4fab854afbd7");
  }
  const tasks=seeds.map((seed,index)=>({job:{index,split:"matches",n:2,seed},prefix}));
  tasks.push({job:{index:tasks.length,split:"timing",rounds,seeds:seeds.slice(0,8),repeats:smoke?1:3}});
  const base=manifest(smoke),file="training/l6-local/model.json";
  const config={profile:smoke?"smoke":"formal",seeds,prefix,limits,pairs,jobs:tasks.map(t=>t.job),
    primary:"Fork versus linear full-game wins across both seats; paired shuffle bootstrap vs 50%.",
    secondary:"Paired fork minus linear wins against the identical frozen10 opponent in the identical seat.",
    counter:"One simulated game action costs one node. Terminal leaves stop. Seat changes and forced actions follow engine rules.",
    branch:"At first opposing choice with >=2 actions before depth 10, branch on L3 top two; minimum focal leaf value; L3 top one thereafter.",
    stop:"All predeclared shuffles; no tuning, significance peeking or rollout-based labels."};
  const identity={config,sources:base.sources,models:{l3:base.models.l3,l6:{file,sha256:base.sources[file]}},node:base.node};
  return {tasks,identity:{...identity,signature:hash(JSON.stringify(identity)),hardware:base.hardware,commit:base.commit}};
}
function prepare(task,rows) {
  if(task.job.split!=="timing") return task;
  const sources=task.job.seeds.map(seed=>{
    const row=rows.find(r=>r.seed===seed);
    const g=row.games.find(g=>g.seats[0]==="fork"&&g.seats[1]==="linear");
    return {seed,prefix:row.prefix,moves:g.moves};
  });
  return {...task,sources};
}
module.exports={plan,prepare};
