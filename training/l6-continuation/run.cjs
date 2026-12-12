const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const {root,options,manifest,hash} = require("../l4-oracle/protocol.cjs");
const {lock} = require("../l4-oracle/run.cjs");
const {run} = require("../l6-diagnostic/run.cjs");
const {archiveHash,readBatch} = require("../../audit/l6-routes-return.cjs");
const {development,evaluate,summary} = require("./report.cjs");
const {arms} = require("./policy.cjs");
require("./worker.cjs");

function fresh(smoke) {
  const jobs = [];
  for (const [split,opponent] of [["replication","L4"],["transfer","L6"]]) {
    for (let k=0;k<(smoke?1:64);k++) {
      const seed = parseInt(hash("l6-continuation-v1/"+(smoke?"smoke/":"")+split+"/"+k).slice(0,8),16);
      for (const seat of smoke ? [0] : [0,1]) jobs.push({n:2,seed,seat,split,opponent});
    }
  }
  return jobs;
}

function plan(smoke) {
  const rows = readBatch();
  const tasks = rows.filter(r=>r.split==="planning" && (!smoke || r.index<2)).map(prior=>{
    const {index,seed,n,seat,opponent} = prior;
    return {job:{index,seed,n,seat,opponent,split:"development"},prior};
  });
  assert.equal(tasks.length,smoke?2:128);
  const used = new Set(rows.flatMap(r=>[r.seed,r.rng]));
  for (const job of fresh(smoke)) {
    if (job.seat===0) {
      assert.ok(job.seed && !used.has(job.seed));
      used.add(job.seed);
    }
    tasks.push({job:{index:tasks.length,...job}});
  }
  const base = manifest(smoke), file = "training/l6-local/model.json";
  const config = {profile:smoke?"smoke":"formal",archiveHash,jobs:tasks.map(t=>t.job),arms,
    trigger:"First complete focal turn with multiple actions and leader at 12+ from R4+ opening",
    history:"Match past nonforced observed actions against public L3 and L4; ties use L3",
    selection:"Pooled paired gain vs frozen >= .05 with lower 95% > 0 and neither opponent negative; highest gain then history, self, joint",
    replication:"Legacy replanning vs one action on L4, no selection from fresh results",
    transfer:"If selected on development, compare to frozen on L4 and unseen L6, require both panels",
    bootstrap:{clusters:"seed",samples:5000,rng:317},maxActions:600};
  const identity = {config,sources:base.sources,node:base.node,
    models:{...base.models,l6:{file,sha256:base.sources[file]}}};
  return {tasks,identity:{...identity,signature:hash(JSON.stringify(identity)),hardware:base.hardware,commit:base.commit}};
}

function protocol(smoke) {
  let selected = null;
  return {plan,stages:["development","replication","transfer"],summary,worker:require.resolve("./worker.cjs"),
    prepare:task=>({...task,selected}),
    summarize(split,rows) {
      if (split!=="development") return evaluate(rows,selected);
      const stats = development(rows);
      // Exercise the transfer plumbing in tiny tests even with a single cluster.
      selected = smoke ? "joint" : stats.selected;
      return stats;
    },
    stopAfter(split) {
      if (split==="replication" && !selected) return "开发筛选无合格候选，已跳过迁移面板。";
    }};
}
async function main() {
  const args = process.argv.slice(2), opt = options(args);
  if (opt.help) return console.log("node training/l6-continuation/run.cjs [--workers N] [--hours H] [--max-jobs N] [--out DIR] [--smoke]");
  opt.workers = Math.min(16,opt.workers);
  opt.hours = Math.min(1,opt.hours);
  if (!args.some(a=>a==="--out" || a.startsWith("--out="))) {
    opt.out = path.join(root,"offline-results",opt.smoke?"l6-continuation-smoke":"l6-continuation-v1");
  }
  fs.mkdirSync(opt.out,{recursive:true});
  const guard = await lock(fs.realpathSync(opt.out));
  try { await run(opt,protocol(opt.smoke)); } finally { guard.close(); }
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {protocol,fresh};
