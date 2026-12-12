const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const {gunzipSync} = require("node:zlib");
const {execFileSync} = require("node:child_process");
const {root,options,manifest,hash} = require("../l4-oracle/protocol.cjs");
const {lock} = require("../l4-oracle/run.cjs");
const {run} = require("../l6-diagnostic/run.cjs");
const {summary,summarize} = require("./report.cjs");
const {maxActions} = require("./worker.cjs");

// Every comparison is fixed up front. No outcome changes the later schedule.
const panels = [
  ["primary",2,"R4+","L3"],
  ["follow",2,"L3","L3"],
  ["opponent",2,"R4+","L4"],
  ["three",3,"R4+","L3"],
  ["four",4,"R4+","L3"]
];
function plan(smoke) {
  const profile = smoke ? "smoke" : "formal", tasks = [];
  const seedFor = (n,i)=>parseInt(hash(["path-colors-v1",profile,n,i].join("/")).slice(0,8),16);
  const count = smoke?1:64, seeds = {};
  for (const n of [2,3,4]) seeds[n] = Array.from({length:count},(_,i)=>seedFor(n,i));
  assert.equal(new Set(Object.values(seeds).flat()).size,3*count);
  for (const [split,n,follow,opponent] of panels) {
    const firstSeat = smoke && split!=="primary" ? n-1 : 0;
    for (const seed of seeds[n]) for (let seat=firstSeat;seat<n;seat++) {
      tasks.push({job:{index:tasks.length,split,n,seed,seat,follow,opponent}});
    }
  }
  const base = manifest(smoke);
  const config = {profile,seeds,jobs:tasks.map(t=>t.job),maxActions,
    source:"Official seeded engine. Fresh shuffles per table size, paired across all seats and policies",
    opening:"Equal weights for cheap/useful. Existing public targeting through turn 6",
    intervention:"Last affordable take before first capture, same type/count, equal leftover count. Initial display only",
    primary:"Two-player R4+ vs L3. High fit minus unchanged, all pairs. Research signal >=5pp and CI lower >0",
    diagnostic:"High minus low, L3 continuation, L4 opponent, 3/4 players. No selection or deployment",
    bootstrap:{unit:"shuffle",samples:5000,rng:317},censor:{lastTurn:36,missing:37}};
  const identity = {config,sources:base.sources,node:base.node,models:base.models};
  return {tasks,identity:{...identity,signature:hash(JSON.stringify(identity)),hardware:base.hardware,commit:base.commit}};
}

function verify(out) {
  const read = name=>fs.readFileSync(path.join(out,"handoff",name));
  const result = JSON.parse(read("RESULTS.json")), saved = JSON.parse(read("MANIFEST.json"));
  const {config,sources,node,models} = saved;
  assert.equal(hash(JSON.stringify({config,sources,node,models})),saved.signature);
  const bytes = read("POSITIONS.jsonl.gz");
  assert.equal(result.signature,saved.signature);
  assert.equal(hash(bytes),result.positionsSha256);
  const lines = gunzipSync(bytes).toString().split("\n").filter(Boolean);
  assert.equal(lines.length,result.completed);
  const indices = new Set();
  for (const line of lines) {
    const row = JSON.parse(line), job = saved.config.jobs[row.index];
    assert.ok(job && !indices.has(row.index));
    indices.add(row.index);
    for (const [k,v] of Object.entries(job)) assert.equal(row[k],v);
  }
  if (result.status==="complete") {
    assert.equal(indices.size,saved.config.jobs.length);
    assert.equal(result.planned,indices.size);
    for (const [name] of panels) assert.ok(result.stats[name]);
  }
  const archive = path.join(out,"RETURN.tar.gz");
  if (fs.existsSync(archive)) {
    const names = execFileSync("tar",["-tzf",archive],{encoding:"utf8"}).split(/\r?\n/);
    for (const name of ["SUMMARY.md","RESULTS.json","MANIFEST.json","RUN.jsonl","POSITIONS.jsonl.gz"]) {
      const entries = names.filter(f=>f===name || f==="./"+name);
      assert.equal(entries.length,1,"Missing or duplicate entry: "+name);
      const expected = read(name);
      const actual = execFileSync("tar",["-xOzf",archive,entries[0]],{maxBuffer:expected.length+65536});
      assert.ok(actual.equals(expected),"Archive mismatch: "+name);
    }
    console.log("RETURN.tar.gz 内五份文件均与原件一致");
  }
  return result.status;
}

async function main() {
  const args = process.argv.slice(2), opt = options(args);
  if (opt.help) return console.log("node training/path-colors/run.cjs [--workers N] [--hours H] [--max-jobs N] [--out DIR] [--smoke]");
  opt.workers = Math.min(16,opt.workers);
  opt.hours = Math.min(1,opt.hours);
  if (!args.some(a=>a==="--out" || a.startsWith("--out="))) {
    opt.out = path.join(root,"offline-results",opt.smoke?"path-colors-smoke":"path-colors-v1");
  }
  fs.mkdirSync(opt.out,{recursive:true});
  const guard = await lock(fs.realpathSync(opt.out));
  try {
    await run(opt,{plan,stages:panels.map(p=>p[0]),worker:require.resolve("./worker.cjs"),summary,summarize});
    console.log("已核对任务编号、配置及逐局文件摘要",verify(opt.out));
  } finally { guard.close(); }
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {plan,verify};
