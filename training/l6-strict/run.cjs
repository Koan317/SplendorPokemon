const assert = require("node:assert/strict");
const {manifest,hash} = require("../l4-oracle/protocol.cjs");
const {launch,verify:verifyBatch} = require("../l6-timing/run.cjs");
const {schedule:deals} = require("../l6-late/run.cjs");
const {opponents,visits} = require("../l6-late/worker.cjs");
const {replies} = require("../l6-robust/policy.cjs");
const {settings} = require("../l6-mcts/search.cjs");
const {limits} = require("../l6-budget/search.cjs");
const {arms} = require("./worker.cjs");
const {summarize,summary} = require("./report.cjs");

function schedule(smoke) {
  const dev = deals(smoke,"l6-strict-v1/development",16);
  const fresh = deals(smoke,"l6-strict-v1/validation",64);
  const jobs = [...dev,...fresh].map((j,index)=>({...j,index,split:index<dev.length?"development":j.opponent}));
  const streams = jobs.flatMap(j=>j.seat===0 || smoke?[j.seed,j.replySeed,j.rng]:[j.rng]);
  assert.equal(new Set(streams).size,streams.length);
  return jobs;
}

function plan(smoke) {
  const jobs = schedule(smoke), base = manifest(smoke), file = "training/l6-local/model.json";
  const config = {profile:smoke?"smoke":"formal",jobs,replies,opponents,limits,settings,
    development:arms("development"),validation:arms("validation"),mctsVisits:visits(smoke),
    threshold:smoke?17:12,selected:"strict",maxActions:600,
    source:"New deals only. No reused test positions. Rotate seats and share opponent randomness within each pair.",
    intervention:"Batch 24 risk pick only if strictly better than frozen on identical terminal tables. Otherwise keep frozen.",
    gate:"Dev pooled vs late >=5pp and lower 95% >0, no negative opponent point estimate. Smoke always exercises validation.",
    validationRule:"Each opponent >=5pp with lower 95% >0. Separate comparisons vs late, frozen and fixed.",
    control:"Flat receives current-state risk plus frozen CPU. Total allowance within 5% and total policy CPU within 10%.",
    bootstrap:{unit:"shuffle",samples:5000,rng:317}};
  const identity = {config,sources:base.sources,node:base.node,models:{...base.models,l6:{file,sha256:base.sources[file]}}};
  return {tasks:jobs.map(job=>({job})),identity:{...identity,signature:hash(JSON.stringify(identity)),
    hardware:base.hardware,commit:base.commit}};
}

function protocol(smoke) {
  return {plan,stages:["development",...opponents],summary,summarize,worker:require.resolve("./worker.cjs"),
    prepare:task=>({...task,smoke}),
    stopAfter(split,stats) {
      if (!smoke && split==="development" && !stats.development.advance) return "开发筛选未通过，已按计划提前结束。";
    }};
}
const batch = {schedule,protocol,summary};
const verify = (out,smoke=false)=>verifyBatch(out,smoke,batch);
if (require.main===module) launch("l6-strict",batch).catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {plan,schedule,protocol,verify};
