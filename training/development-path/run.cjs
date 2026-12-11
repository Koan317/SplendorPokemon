const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const {root,options,manifest,hash} = require("../l4-oracle/protocol.cjs");
const {lock} = require("../l4-oracle/run.cjs");
const {run} = require("../l6-diagnostic/run.cjs");
const {limits} = require("./search.cjs");
const {summary,summarize} = require("./report.cjs");
require("./worker.cjs");
const archiveHash = "481fe82b334c9405dd5f7fa343e9b37acadab23229225d9369ec1b0bb18a384a";

function plan(smoke) {
  const archive = path.join(root,"offline-results","shallow-rules-v1","RETURN.tar.gz");
  assert.equal(hash(fs.readFileSync(archive)),archiveHash,"第 12 批输入包与已核验版本不同");
  const member = name => execFileSync("tar",["-xOzf",archive,"./"+name],{maxBuffer:16*2**20});
  const previous = JSON.parse(member("MANIFEST.json")), result = JSON.parse(member("RESULTS.json"));
  const data = member("POSITIONS.jsonl.gz");
  assert.equal(hash(data),result.positionsSha256);
  assert.deepEqual([result.profile,result.status,result.completed,previous.signature],["formal","complete",1152,result.signature]);
  const seeds = require("../../audit/p5-adjacent-seeds.json").slice(0,smoke ? 2 : 8);
  const games = gunzipSync(data).toString().trimEnd().split("\n").map(JSON.parse)
    .filter(r => r.n===2 && r.category==="R4");
  const budget = smoke ? {...limits,nodes:12,horizon:1,shallowTurns:1} : limits;
  const tasks = seeds.map((seed,index) => {
    const matches = games.filter(g => g.seed===seed && g.seat===index%2);
    assert.equal(matches.length,1);
    const {index:gameIndex,seat,winner,ranking,moves} = matches[0];
    return {job:{index,seed,n:2,split:"development"},source:{index:gameIndex,seat,winner,ranking,moves},budget};
  });
  const base = manifest(smoke);
  for (const [f,digest] of Object.entries(previous.sources)) {
    if (base.sources[f]) assert.equal(base.sources[f],digest,"历史版本不符 "+f);
  }
  const config = {profile:smoke ? "smoke":"formal",archiveHash,positionsHash:hash(data),budget,
    cohort:"First eight development shuffles, R4 seat alternating 0/1, first complete turn of either seat at 12-17 trophies before trigger",
    criterion:"at least four of eight roots with exact unconstrained distance",
    sources:tasks.map(t => ({...t.job,sourceIndex:t.source.index,ruleSeat:t.source.seat}))};
  const identity = {config,sources:base.sources,models:{sourceL3:previous.models.l3},node:base.node};
  return {tasks,identity:{...identity,signature:hash(JSON.stringify(identity)),hardware:base.hardware,commit:base.commit}};
}
async function main() {
  const args = process.argv.slice(2),opt = options(args);
  if (opt.help) return console.log("node training/development-path/run.cjs [--workers N] [--hours H] [--max-jobs N] [--out DIR] [--smoke]");
  opt.workers = Math.min(4,opt.workers);
  opt.hours = Math.min(.5,opt.hours);
  if (!args.some(a => a==="--out" || a.startsWith("--out="))) {
    opt.out = path.join(root,"offline-results",opt.smoke ? "development-path-smoke" : "development-path-v1");
  }
  fs.mkdirSync(opt.out,{recursive:true});
  const guard = await lock(fs.realpathSync(opt.out));
  try { await run(opt,{plan,summary,summarize,stages:["development"],worker:require.resolve("./worker.cjs")}); }
  finally { guard.close(); }
}
if (require.main===module) main().catch(error => {console.error(error);process.exitCode=1;});
