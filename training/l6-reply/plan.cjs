const assert = require("node:assert/strict");
const {plan:reviewPlan} = require("../l6-review/plan.cjs");
const {priorFor} = require("../l6-features/plan.cjs");
const {manifest,hash} = require("../l4-oracle/protocol.cjs");
const {worldSeed} = require("../l4-oracle/position.cjs");
const {depth} = require("./search.cjs");

const inputs = {
    oracle:"912de33aa65d3a92e94cee4bc850cb48d48cfde6e9decf05037001bb15f6ef76",
    diagnostic:"89283b8f3e8db5f4d2c8a7141219afbd95c3ea9e7cf3e4a341807fc46ba74262"
};
function developmentTasks(old) {
  assert.deepEqual(old.identity.config.inputs,inputs);
  const roots = old.tasks.filter(t=>t.job.split==="ledger" && t.job.n===2);
  const eligible = roots.filter(t=>t.record.scopes.l6.length===4);
  assert.equal(roots.length,32); assert.equal(eligible.length,26);
  const k = 24;
  const tasks = eligible.map(({job,record,oracle},index)=>{
    const prior = priorFor(record,oracle,k);
    assert.equal(record.scores.length,24); assert.equal(oracle.search.length,48);
    const labels = result => {
      assert.ok(result && [0,1].includes(result[0]) && Number.isInteger(result[1]) && result[1]<=600);
      return Number(result[0]===job.seat);
    };
    const labelsByWorld = oracle.search.slice(24,24+k).map(w=>record.scopes.l6.map(i=>labels(w[i])));
    return {job:{index,split:"development",n:2,seed:job.seed,seat:job.seat,phase:prior.phase,step:prior.step},
      ids:prior.ids,trueY:prior.source.outcomes.map(labels),trueTen:prior.source.scores.map(s=>s.l3d10),
      sampled:prior.sampled.map(({scores},w)=>({seed:worldSeed(oracle.job,w),ten:scores.map(s=>s.l3d10)})),
      checkSeeds:labelsByWorld.map((_,w)=>worldSeed(oracle.job,24+w)),labelsByWorld};
  });
  return {tasks,excluded:roots.filter(t=>t.record.scopes.l6.length!==4).map(t=>[t.job.seed,t.job.seat])};
}
function plan(smoke) {
  const old = reviewPlan(smoke);
  const {tasks,excluded} = smoke ? {tasks:require("./smoke.json"),excluded:[]} : developmentTasks(old);
  const base = manifest(smoke);
  const config = {profile:smoke?"smoke":"formal",inputs,width:4,depth,jobs:tasks.map(t=>t.job),
    sampled:tasks[0].sampled.length,check:tasks[0].checkSeeds.length,excluded,
    primary:"True source order, paired focal L4/opponent L3 terminal labels. Public score means on worlds 0..23, check on 24..47.",
    comparison:"A fixed 10. B first real opponent choice, two paths at 10, minimum and opponent own L3 logit softmax T=1. C consumes B's measured per-candidate transitions along first path until terminal.",
    decision:"Either B variant versus A on source order: lower endpoint of its seed-cluster 95% percentile interval > 0 (two directional development screens). Public results diagnostic. No fresh jobs."};
  const identity = {config,sources:base.sources,models:old.identity.models,node:process.version};
  return {tasks,identity:{...identity,signature:hash(JSON.stringify(identity)),hardware:base.hardware,commit:base.commit}};
}
module.exports = {plan};
