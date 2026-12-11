const fs=require("node:fs");
const path=require("node:path");
const assert=require("node:assert/strict");
const {execFileSync}=require("node:child_process");
const {gunzipSync}=require("node:zlib");
const {root,options,manifest,hash}=require("../l4-oracle/protocol.cjs");
const {lock}=require("../l4-oracle/run.cjs");
const {run}=require("../l6-diagnostic/run.cjs");
const {summary,summarize}=require("./report.cjs");
require("./worker.cjs");

function plan(smoke) {
  const archive=path.join(root,"offline-results","development-path-v1","RETURN.tar.gz");
  const archiveHash=hash(fs.readFileSync(archive));
  assert.equal(archiveHash,"10b1a149d031fb14e635b14e36989522f5b870981d675429029667864107e979","第 13 批回传包不匹配");
  const member=name=>execFileSync("tar",["-xOzf",archive,"./"+name],{maxBuffer:8*2**20});
  const previous=JSON.parse(member("MANIFEST.json")),result=JSON.parse(member("RESULTS.json"));
  const raw=member("POSITIONS.jsonl.gz");
  assert.equal(hash(raw),result.positionsSha256);
  assert.deepEqual([result.profile,result.status,result.completed,result.signature],["formal","complete",8,previous.signature]);
  const records=gunzipSync(raw).toString().trimEnd().split("\n").map(JSON.parse);
  assert.equal(records.length,8);
  const budget={nodes:smoke ? 12 : 180000, seconds:170, cacheEntries:8000};
  const tasks=records.slice(0,smoke ? 2 : 8).map((prior,index)=>{
    assert.equal(prior.index,index);assert.equal(prior.result.stop,"proved");
    return {job:{index,n:2,seed:prior.seed,split:"development"},budget,prior};
  });
  const base=manifest(smoke);
  for (const [file,digest] of Object.entries(previous.sources)) {
    if (base.sources[file]) assert.equal(base.sources[file],digest,"历史实现已变更 "+file);
  }
  const config={profile:smoke ? "smoke":"formal",archiveHash,positionsHash:hash(raw),
    metric:"Earliest goal turn from original root conditional on each successive R4 action prefix",
    budget,jobs:tasks.map(t=>t.job)};
  const identity={config,sources:base.sources,models:previous.models,node:base.node};
  return {tasks,identity:{...identity,signature:hash(JSON.stringify(identity)),hardware:base.hardware,commit:base.commit}};
}
async function main() {
  const args=process.argv.slice(2),opt=options(args);
  if (opt.help) return console.log("node training/path-loss/run.cjs [--workers N] [--hours H] [--max-jobs N] [--out DIR] [--smoke]");
  opt.workers=Math.min(4,opt.workers);opt.hours=Math.min(.5,opt.hours);
  if (!args.some(a=>a==="--out" || a.startsWith("--out="))) {
    opt.out=path.join(root,"offline-results",opt.smoke ? "path-loss-smoke" : "path-loss-v1");
  }
  fs.mkdirSync(opt.out,{recursive:true});
  const guard=await lock(fs.realpathSync(opt.out));
  try {await run(opt,{plan,summary,summarize,stages:["development"],worker:require.resolve("./worker.cjs")});}
  finally {guard.close();}
}
if (require.main===module) main().catch(error=>{console.error(error);process.exitCode=1;});
