const assert=require("node:assert/strict");
const {manifest,hash}=require("../l4-oracle/protocol.cjs");
const {settings}=require("../l6-mcts/search.cjs");
const development=require("./development.json");

function seedsFor(index,original,count) {
  const seeds=new Set();
  for(let counter=0;seeds.size<count;counter++) {
    const seed=parseInt(hash(`l6-stability-v1/${index}/${counter}`).slice(0,8),16);
    if(seed!==original) seeds.add(seed);
  }
  return [...seeds];
}
function plan(smoke) {
  const roots=development.roots;
  assert.equal(roots.length,16);
  assert.equal(new Set(roots.map(r=>r.seed)).size,8);
  assert.equal(new Set(roots.map(r=>[r.seed,r.seat].join("/"))).size,16);
  const tasks=(smoke?roots.slice(0,2):roots).map((prior,index)=>({
    job:{index,split:"development",seed:prior.seed,n:2,seat:prior.seat,round:prior.round,sourceIndex:prior.index},
    prior,seeds:seedsFor(prior.index,prior.rng,smoke?2:32)
  }));
  const config={profile:smoke?"smoke":"formal",budget:32,settings,sourcePositions:development.sourcePositions,
    selection:"All scheduled development probes from the two-seat 32-iteration MCTS vs frozen games.",
    comparison:"Pair disagreement among new RNGs only, plus directional changes relative to the archived decision. Fixed L3 continuation on the actual deck.",
    jobs:tasks.map(t=>({...t.job,seeds:t.seeds,original:t.prior.rng}))};
  const base=manifest(smoke),file="training/l6-local/model.json";
  const identity={config,sources:base.sources,models:{l3:base.models.l3,l6:{file,sha256:base.sources[file]}},node:base.node};
  return {tasks,identity:{...identity,signature:hash(JSON.stringify(identity)),hardware:base.hardware,commit:base.commit}};
}
module.exports={plan};
