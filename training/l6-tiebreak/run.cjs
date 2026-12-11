const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const {root, hash, options, manifest} = require("../l4-oracle/protocol.cjs");
const {lock} = require("../l4-oracle/run.cjs");
const {run} = require("../l6-diagnostic/run.cjs");
const development = require("../l6-stability/development.json");
const {summarize, summary} = require("./report.cjs");
require("./worker.cjs"); // Include the offline worker and its dependencies in the manifest.

const archive = path.join(root,"offline-results","l6-stability-v1","RETURN.tar.gz");
const archiveHash = "185f92946dc857b855562200c52b5daba40e0544736fce4b49bfa6375a03defe";

function plan(smoke) {
  assert.equal(hash(fs.readFileSync(archive)),archiveHash,"第十批输入包与已核验版本不同");
  const member = name => execFileSync("tar",["-xOzf",archive,"./"+name]);
  const previous = JSON.parse(member("MANIFEST.json"));
  const result = JSON.parse(member("RESULTS.json"));
  const raw = member("POSITIONS.jsonl.gz");
  assert.equal(hash(raw),result.positionsSha256);
  assert.equal(result.signature,previous.signature);
  assert.deepEqual([result.status,result.profile,result.completed],["complete","formal",16]);
  const rows = gunzipSync(raw).toString().trimEnd().split("\n").map(JSON.parse);
  assert.equal(rows.length,16);
  const tasks = rows.slice(0,smoke ? 2 : 16).map(row => {
    const {index,seed,n,seat,split,round} = row;
    const prior = development.roots[index];
    assert.deepEqual([index,seed,n,seat,split,round,row.trials.length,row.sourceIndex],
      [rows.indexOf(row),prior.seed,2,prior.seat,"development",prior.round,32,prior.index]);
    return {job:{index,seed,n,seat,split,round},prior,
      source:{fingerprint:row.fingerprint,original:row.original,labels:row.labels,
        trials:smoke ? row.trials.slice(0,2) : row.trials}};
  });
  const base = manifest(smoke);
  // Archived outcomes and newly filled labels must use identical rules and continuation code.
  for (const [file,digest] of Object.entries(previous.sources)) {
    if (base.sources[file]) assert.equal(base.sources[file],digest,"历史续局依赖已变更 "+file);
  }
  const config = {profile:smoke ? "smoke":"formal",archiveHash,positionsHash:hash(raw),
    sourceSignature:previous.signature,selection:"max visits then acting-seat mean vs first in L3 order",
    continuation:"actual deck, both seats fixed L3",jobs:tasks.map(t => ({...t.job,
      historical:t.source.original.rng,trials:t.source.trials.map(s => s.rng)}))};
  const identity = {config,sources:base.sources,models:previous.models,node:base.node};
  return {tasks,identity:{...identity,signature:hash(JSON.stringify(identity)),hardware:base.hardware,commit:base.commit}};
}

async function main() {
  const args = process.argv.slice(2), opt = options(args);
  if (opt.help) return console.log("node training/l6-tiebreak/run.cjs [--workers N] [--hours H] [--max-jobs N] [--out DIR] [--smoke]");
  opt.workers = Math.min(4,opt.workers);
  opt.hours = Math.min(0.5,opt.hours);
  if (!args.some(a => a === "--out" || a.startsWith("--out="))) {
    opt.out = path.join(root,"offline-results",opt.smoke ? "l6-tiebreak-smoke" : "l6-tiebreak-v1");
  }
  fs.mkdirSync(opt.out,{recursive:true});
  const guard = await lock(fs.realpathSync(opt.out));
  try { await run(opt,{plan,summary,summarize,stages:["development"],worker:require.resolve("./worker.cjs")}); }
  finally { guard.close(); }
}
if (require.main === module) main().catch(error => {console.error(error);process.exitCode=1;});
