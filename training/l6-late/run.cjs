const {manifest,hash} = require("../l4-oracle/protocol.cjs");
const {launch,verify:verifyBatch} = require("../l6-timing/run.cjs");
const {settings} = require("../l6-mcts/search.cjs");
const {limits} = require("../l6-budget/search.cjs");
const {replies} = require("../l6-robust/policy.cjs");
const {arms,opponents,visits} = require("./worker.cjs");
const {summary,summarize} = require("./report.cjs");
const assert = require("node:assert/strict");

function schedule(smoke,namespace="l6-late-v1",deals=64) {
  const jobs = [], used = new Set();
  function take(key) {
    const n = parseInt(hash(namespace+"/"+(smoke?"smoke/":"")+key).slice(0,8),16);
    assert.ok(n && !used.has(n));
    used.add(n);
    return n;
  }
  for (const [i,opponent] of opponents.entries()) {
    for (let k=0;k<(smoke?1:deals);k++) {
      const key = opponent+"/"+k;
      const seed = take("deck/"+key), replySeed = take("reply/"+key);
      for (const seat of smoke?[i%2]:[0,1]) {
        jobs.push({index:jobs.length,n:2,seed,seat,split:opponent,opponent,
          replySeed,rng:take("flat/"+key+"/"+seat)});
      }
    }
  }
  return jobs;
}

function plan(smoke) {
  const jobs = schedule(smoke), base = manifest(smoke), file = "training/l6-local/model.json";
  const config = {profile:smoke?"smoke":"formal",jobs,arms,replies,opponents,
    threshold:smoke?17:12,selected:"late",maxActions:600,limits,settings,mctsVisits:visits(smoke),
    source:"New two-seat deals. No development, selection or reuse of historical positions",
    switchRule:"Frozen until first full focal turn with multiple actions and leader at threshold. Locked batch 22 risk policy",
    cost:"Same state CPU allowance as risk, matched within 5% of total allowance and 10% of aggregate policy CPU",
    rng:"MCTS uses replySeed XOR ((history length + 1) * 0x9e3779b1); flat uses independent rng with same step mix",
    failures:"Only where late loses and frozen wins: keep first different move once then revert to frozen. No feedback",
    gates:"Gain >= 5pp and lower 95% > 0 in each of two replication and two additional panels. Flat checks also require cost match",
    bootstrap:{unit:"shuffle",samples:5000,rng:317}};
  const identity = {config,sources:base.sources,node:base.node,models:{...base.models,l6:{file,sha256:base.sources[file]}}};
  return {tasks:jobs.map(job=>({job})),identity:{...identity,signature:hash(JSON.stringify(identity)),
    hardware:base.hardware,commit:base.commit}};
}

function protocol(smoke) {
  return {plan,stages:opponents,summary,summarize,worker:require.resolve("./worker.cjs"),
    prepare:task=>({...task,smoke})};
}
const batch = {schedule,protocol,summary};
const verify = (out,smoke=false)=>verifyBatch(out,smoke,batch);
if (require.main===module) launch("l6-late",batch).catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {plan,schedule,protocol,verify};
