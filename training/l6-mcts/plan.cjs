const assert=require("node:assert/strict");
const {manifest,hash}=require("../l4-oracle/protocol.cjs");
const {freshSeeds}=require("../../audit/l6-pruning-pairs.cjs");
const {settings}=require("./search.cjs");
const pairs=[["mcts","frozen"],["mcts","fixed"],["fixed","frozen"]];

function selectBudget(rows) {
  const totals=new Map();
  for(const row of rows) {
    if(row.split!=="development" || row.pair[0]!=="mcts") continue;
    const score=totals.get(row.budget)??{frozen:0,fixed:0};
    score[row.pair[1]]+=Number(row.winner===row.seat);
    totals.set(row.budget,score);
  }
  // Equal numbers of games against each opponent. Maximise the weaker matchup.
  return [...totals].sort(([a,x],[b,y])=>Math.min(y.fixed,y.frozen)-Math.min(x.fixed,x.frozen) ||
    (y.fixed+y.frozen)-(x.fixed+x.frozen) || a-b)[0][0];
}
function plan(smoke) {
  const base=manifest(smoke),budgets=smoke?[2,4]:[32,128,512],tasks=[];
  let development,fresh;
  const fixtures=new Map();
  if(smoke) {
    for(const g of require("../../audit/l6-endgame.json").games) {
      const p=g.positions.find(p=>p.phase==="final"&&p.visited<100);
      if(p) fixtures.set(g.seed,{prefix:g.trajectory.slice(0,p.step),round:p.turn});
      if(fixtures.size===2) break;
    }
    const seeds=[...fixtures.keys()];
    assert.equal(seeds.length,2);
    development=[seeds[0]];fresh=[seeds[1]];
  } else {
    development=base.config.sets.development.slice(0,8);
    fresh=freshSeeds(1211009,32768).filter(s=>s>=0xbc000000&&s<0xbd000000).slice(0,64);
    assert.equal(hash(JSON.stringify(fresh)),"94e3e034e4d98923697251d78d77bf7ab649e50d3b7d08cff3ed901642b2b332");
  }
  assert.equal(new Set([...development,...fresh]).size,development.length+fresh.length);
  for(const [split,seeds] of [["development",development],["fresh",fresh]]) {
    for(const [i,seed] of seeds.entries()) for(const budget of split==="fresh"?[null]:budgets)
      for(const pair of pairs) for(const seat of [0,1]) {
        const fixture=fixtures.get(seed),round=fixture?.round??[2,8,16][(i+seat)%3];
        tasks.push({job:{index:tasks.length,split,seed,n:2,seat,pair,budget,round},
          budget,prefix:fixture?.prefix??[]});
      }
  }
  // Load before fingerprinting so the smoke fixture is also covered.
  const sources=smoke?manifest(true).sources:base.sources,file="training/l6-local/model.json";
  const config={profile:smoke?"smoke":"formal",development,fresh,budgets,settings,pairs,jobs:tasks.map(t=>t.job),
    selection:"Maximise the smaller development win count vs frozen or fixed; then total wins; then smallest budget. Lock one budget for fresh.",
    fixed:"Root round-robin flat Monte Carlo with the same rollout and leaf. Per-position allowance from thread CPU of a shadow MCTS; record achieved CPU, RNG and actual visits.",
    freshCriterion:"Both direct shuffle-cluster 95% lower bounds above 50%; fixed/target aggregate searched CPU within 10% in each fixed matchup for cost parity.",
    probe:"At first eligible focal decision of the scheduled round vs frozen only, evaluate both root picks with fixed L3 continuation to terminal."};
  const identity={config,sources,models:{l3:base.models.l3,l6:{file,sha256:sources[file]}},node:base.node};
  return {tasks,identity:{...identity,signature:hash(JSON.stringify(identity)),hardware:base.hardware,commit:base.commit}};
}
function prepare(task,rows) {
  return task.job.split==="fresh"?{...task,budget:selectBudget(rows)}:task;
}
module.exports={plan,prepare,selectBudget,pairs};
