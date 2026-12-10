const {manifest,hash} = require("../l4-oracle/protocol.cjs");
const {plan:reviewPlan} = require("../l6-review/plan.cjs");
const {freshSeeds} = require("../../audit/l6-pruning-pairs.cjs");
const {arms,names} = require("./encoder.cjs");
const {cases} = require("./positions.cjs");
const {select} = require("./models.cjs");
const assert = require("node:assert/strict");

function priorFor(r,o,k) {
  const slate = r.scopes.l6;
  assert.deepEqual(o.ids,r.ids);
  assert.deepEqual([o.phase,o.step],[r.phase,r.step]);
  return {step:r.step,phase:r.phase,oracleIndex:o.job.index,ids:slate.map(i => r.ids[i]),
    source:{scores:r.trueScores,outcomes:slate.map(i => r.original[r.actualIndices.indexOf(i)])},
    sampled:r.scores.slice(0,k).map((scores,w) => {
      const outcomes = slate.map(i => r.selection[w][i]);
      assert.deepEqual(outcomes,slate.map(i => o.search[w][i]));
      return {scores,outcomes};
    })};
}
function plan(smoke) {
  const old = reviewPlan(smoke); // verified manifests, hashes, only old development outcomes
  const base = manifest(smoke), tasks=[];
  const add = (split,fields,payload={}) => tasks.push({job:{index:tasks.length,split,...fields},...payload});
  const ledger = old.tasks.filter(t => t.job.split==="ledger");
  const sourceSeeds = [...new Set(ledger.map(t => t.job.seed))];
  const train = smoke ? [1051] : sourceSeeds.filter(s => cases.some(c => c.seed===s))
    .concat(sourceSeeds.filter(s => cases.every(c => c.seed!==s))).slice(0,12);
  const tune = smoke ? [1052] : sourceSeeds.filter(s => !train.includes(s));
  assert.equal(tune.length,smoke ? 1 : 4);
  if (smoke) {
    for (const seed of [...train,...tune]) add("data",{seed,n:2,seat:0,stage:0,role:train.includes(seed)?"train":"tune"});
  } else {
    for (const {job,record,oracle} of ledger) {
      add("data",{n:job.n,seat:job.seat,seed:job.seed,role:train.includes(job.seed)?"train":"tune"},
        {prior:priorFor(record,oracle,8)});
    }
  }
  cases.forEach(c => add("alias",{...c}));
  const fitting={ridges:smoke?[0.02]:[0.002,0.02,0.2],epochs:smoke?2:120};
  for (const arm of Object.keys(arms)) add("fit",{arm},{fitting});
  const excluded = [...train,...tune,...old.tasks.map(t => t.job.seed).filter(Number.isInteger)];
  for (const file of ["../p5-own/seeds.json","../p5-own-paired/seeds.json","../p5-capacity/seeds.json",
    "../../audit/p5-own-fresh-seeds.json","../../audit/p5-adjacent-seeds.json"]) excluded.push(...Object.values(require(file)).flat());
  excluded.push(...Object.values(require("../l6-public-transfer/fit.json").splits).flat(),
    ...require("../../audit/l6-teacher-outcomes.json").groups.map(g=>g.seed));
  // This namespace is disjoint from all three preceding formal offline cohorts and sampled-world ranges.
  const fresh=freshSeeds(smoke?736184:736185,4096,excluded)
    .filter(s=>smoke ? s>=0xff000000 : s>=0x01000000 && s<0x10000000).slice(0,smoke?1:64);
  assert.equal(fresh.length,smoke?1:64);
  for (const [i,seed] of fresh.entries()) for (const n of smoke?[2]:[2,3,4]) {
    for (let seat=0;seat<(smoke?1:n);seat++) add("fresh",{seed,n,seat,stage:(i+seat)%3});
  }
  add("latency",{repeats:smoke?1:3,perTable:smoke?1:9});
  const config={profile:smoke?"smoke":"formal",train,tune,fresh,inputs:old.identity.config.inputs,
    fitting,names,arms,jobs:tasks.map(t=>t.job),width:4,depth:10,sampledWorlds:8,
    source:"Original development order plus first eight archived sampled orders; paired terminal labels, focal L4 vs L3.",
    endpoint:"True-order fresh position; first max; pointwise seed-cluster 95% bootstrap; no candidate refit on fresh.",
    selection:"Lowest tuning regret, then Brier, then fewer features, then arm index. Freeze before fresh."};
  const identity={config,sources:base.sources,models:old.identity.models,node:process.version};
  return {tasks,identity:{...identity,signature:hash(JSON.stringify(identity)),hardware:base.hardware,commit:base.commit}};
}
function prepare(t,rows) {
  if (t.job.split==="fit") {
    const worlds = role => rows.filter(r=>r.role===role).sort((a,b)=>a.index-b.index).flatMap(r=>r.worlds);
    return {...t,trainWorlds:worlds("train"),tuneWorlds:worlds("tune")};
  }
  if (["fresh","latency"].includes(t.job.split)) {
    const fits=rows.filter(r=>r.split==="fit").sort((a,b)=>a.index-b.index);
    const extra=t.job.split==="latency"
      ? {positions:[2,3,4].flatMap(n=>rows.filter(r=>r.split==="fresh"&&r.n===n)
        .sort((a,b)=>a.index-b.index).slice(0,t.job.perTable).map(({seed,n,seat,step,ids,scores})=>({seed,n,seat,step,
          picks:Object.fromEntries(Object.entries(scores).map(([name,s])=>[name,ids[s.indexOf(Math.max(...s))]]))})))}
      : {};
    return {...t,models:fits.map(f=>f.model),selected:select(fits),...extra};
  }
  return t;
}
module.exports = {plan,prepare,priorFor};
