const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const {root,options,manifest,hash} = require("../l4-oracle/protocol.cjs");
const {lock} = require("../l4-oracle/run.cjs");
const {run} = require("../l6-diagnostic/run.cjs");
const {readVerified} = require("../../audit/l6-continuation-return.cjs");
const {archiveHash} = require("../../audit/l6-routes-return.cjs");
const {replies,candidates} = require("./policy.cjs");
const {summary,summarize} = require("./report.cjs");
require("./worker.cjs");

function fresh(smoke) {
  const jobs = [];
  for (const [split,opponent] of [["replication","L4"],["transfer","L6"]]) {
    for (let k=0;k<(smoke?1:64);k++) {
      const seed = parseInt(hash("l6-robust-v1/"+(smoke?"smoke/":"")+split+"/"+k).slice(0,8),16);
      for (const seat of smoke?[1]:[0,1]) jobs.push({n:2,seed,seat,split,opponent});
    }
  }
  return jobs;
}

function plan(smoke) {
  // Integrity checks may read prior manifests. Only the original development
  // positions and their forecasts are passed into the experiment.
  const archive = readVerified();
  const tasks = archive.filter(r=>r.split==="development" && (!smoke || [31,98].includes(r.index)))
    .map((prior,index)=>{
      const {seed,n,seat,opponent,split} = prior;
      return {job:{index,seed,n,seat,opponent,split,source:prior.index},prior};
    });
  assert.equal(tasks.length,smoke?2:128);
  const used = new Set(archive.map(r=>r.seed));
  for (const job of fresh(smoke)) {
    if (job.seat===0 || smoke) {
      assert.ok(job.seed && !used.has(job.seed));
      used.add(job.seed);
    }
    tasks.push({job:{index:tasks.length,...job}});
  }
  const base = manifest(smoke), file = "training/l6-local/model.json";
  const config = {profile:smoke?"smoke":"formal",jobs:tasks.map(t=>t.job),archiveHash,
    continuationHash:hash(fs.readFileSync(path.join(root,"offline-results","l6-continuation-v1","RETURN.tar.gz"))),
    replies,candidates,trigger:"Two players. R4+ opening until first full focal turn with leader >=12 and multiple choices",
    search:"True deck, all legal actions, L3 self vs each reply to official terminal. Original R4+ breaks ties then legal order",
    risk:"20% per reply, remaining 40% shared between L3 and L4 inversely to 1 + past nonforced errors",
    selection:"Max pooled development gain vs frozen >= .05 with lower 95% > 0 and neither opponent negative; ties in candidate order. Joint is a control only",
    validation:"Only locked candidate vs frozen and joint. Both L4 and L6 gains vs frozen >= .05 with lower 95% > 0",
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
      const stats = summarize(split,rows,selected);
      if (split==="development") selected = smoke?"risk":stats.selected;
      return stats;
    },
    stopAfter(split) {
      if (split==="development" && !selected) return "开发筛选无合格候选，跳过两个独立面板。";
    }};
}

// Read-only verification so the same command can also check an old return.
function verify(out,smoke) {
  const archive = path.join(out,"RETURN.tar.gz");
  function read(name) {
    const original = fs.readFileSync(path.join(out,"handoff",name));
    if (fs.existsSync(archive)) {
      const copy = execFileSync("tar",["-xOzf",archive,"./"+name],{maxBuffer:original.length+65536});
      assert.ok(original.equals(copy),name);
    }
    return original;
  }
  const saved = JSON.parse(read("MANIFEST.json")), result = JSON.parse(read("RESULTS.json"));
  const bytes = read("POSITIONS.jsonl.gz"), text = read("SUMMARY.md").toString();
  const {config,sources,node,models} = saved;
  assert.equal(saved.signature,hash(JSON.stringify({config,sources,node,models})));
  assert.equal(result.signature,saved.signature);
  assert.equal(result.profile,smoke?"smoke":"formal");
  assert.equal(result.positionsSha256,hash(bytes));
  const rows = gunzipSync(bytes).toString().trimEnd().split("\n").filter(Boolean).map(JSON.parse);
  const indices = new Set();
  for (const r of rows) {
    assert.ok(!indices.has(r.index));
    indices.add(r.index);
    for (const [k,v] of Object.entries(config.jobs[r.index])) assert.equal(r[k],v);
  }
  assert.equal(rows.length,result.completed);
  const last = JSON.parse(read("RUN.jsonl").toString().trimEnd().split("\n").at(-1));
  assert.equal(last.event,result.status);
  if (result.status==="complete") {
    const p = protocol(smoke), stats = {};
    let expected = 0;
    for (const split of p.stages) {
      const panel = rows.filter(r=>r.split===split);
      assert.equal(panel.length,config.jobs.filter(j=>j.split===split).length);
      expected+=panel.length;
      stats[split] = p.summarize(split,panel);
      if (p.stopAfter(split)) break;
    }
    assert.equal(rows.length,expected);
    assert.equal(result.planned,expected);
    assert.deepEqual(result.stats,stats);
    assert.equal(text,summary(result.status,result.reason,rows,expected,stats,smoke)+"\n");
  }
  return result.status;
}

async function main() {
  const args = process.argv.slice(2), opt = options(args);
  if (opt.help) return console.log("node training/l6-robust/run.cjs [--workers N] [--hours H] [--max-jobs N] [--out DIR] [--smoke]");
  opt.workers = Math.min(16,opt.workers);
  opt.hours = Math.min(3,opt.hours);
  if (!args.some(a=>a==="--out" || a.startsWith("--out="))) {
    opt.out = path.join(root,"offline-results",opt.smoke?"l6-robust-smoke":"l6-robust-v1");
  }
  fs.mkdirSync(opt.out,{recursive:true});
  const guard = await lock(fs.realpathSync(opt.out));
  try {
    await run(opt,protocol(opt.smoke));
    console.log("核对完成",verify(opt.out,opt.smoke));
  } finally { guard.close(); }
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {plan,protocol,fresh,verify};
