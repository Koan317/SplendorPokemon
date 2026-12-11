const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const {execFileSync}=require("node:child_process");
const {gunzipSync}=require("node:zlib");
const {root,options,manifest,hash}=require("../l4-oracle/protocol.cjs");
const {lock}=require("../l4-oracle/run.cjs");
const {run}=require("../l6-diagnostic/run.cjs");
const {summary,summarize}=require("./report.cjs");
require("./worker.cjs");

function seedsFor(smoke) {
  if (smoke) return [317];
  return Array.from({length:64},(_,i)=>parseInt(hash("splendor-same-turn-fresh-v1/"+i).slice(0,8),16));
}
function plan(smoke) {
  const archive=path.join(root,"offline-results","path-loss-v1","RETURN.tar.gz");
  const archiveHash=hash(fs.readFileSync(archive));
  assert.equal(archiveHash,"105ede5cb27a6218e9c4bdde1fab6e399827749edb5c2b00a105da8867deaf70");
  const read=name=>execFileSync("tar",["-xOzf",archive,"./"+name],{maxBuffer:8*2**20});
  const previous=JSON.parse(read("MANIFEST.json")),result=JSON.parse(read("RESULTS.json")),raw=read("POSITIONS.jsonl.gz");
  assert.equal(hash(raw),result.positionsSha256);
  assert.deepEqual([result.profile,result.status,result.completed,result.signature],["formal","complete",8,previous.signature]);
  const records=gunzipSync(raw).toString().trimEnd().split("\n").map(JSON.parse);
  const tasks=(smoke ? records.filter(r=>r.seed===1170979880) : records).map((prior,index)=>
    ({job:{index,seed:prior.seed,n:2,seat:prior.focalSeat,split:"cases"},prior}));
  const seeds=seedsFor(smoke);
  assert.equal(new Set(seeds).size,seeds.length);
  for (const seed of seeds) for (const n of smoke ? [2] : [2,3,4]) {
    for (let seat=0;seat<(smoke ? 1 : n);seat++) tasks.push({job:{index:tasks.length,seed,n,seat,split:"fresh"}});
  }
  const base=manifest(smoke);
  for (const [f,d] of Object.entries(previous.sources)) if (base.sources[f]) assert.equal(base.sources[f],d,f);
  const config={profile:smoke ? "smoke":"formal",archiveHash,positionsHash:hash(raw),seeds,
    jobs:tasks.map(t=>t.job),opponents:"published L3, all other seats",maxActions:600,
    primary:"equal-table paired official win difference",speed:"first18 round, cap/nonreach=31",
    decision:"Positive win evidence requires lower 95% > 0; practical point target +0.05. No automatic promotion."};
  const identity={config,sources:base.sources,models:{l3:base.models.l3},node:base.node};
  return {tasks,identity:{...identity,signature:hash(JSON.stringify(identity)),hardware:base.hardware,commit:base.commit}};
}
async function main() {
  const args=process.argv.slice(2),opt=options(args);
  if (opt.help) return console.log("node training/same-turn/run.cjs [--workers N] [--hours H] [--max-jobs N] [--out DIR] [--smoke]");
  opt.workers=Math.min(opt.workers,16);opt.hours=Math.min(opt.hours,1);
  if (!args.some(a=>a==="--out" || a.startsWith("--out="))) opt.out=path.join(root,"offline-results",opt.smoke?"same-turn-smoke":"same-turn-v1");
  fs.mkdirSync(opt.out,{recursive:true});
  const guard=await lock(fs.realpathSync(opt.out));
  try {await run(opt,{plan,summary,summarize,stages:["cases","fresh"],worker:require.resolve("./worker.cjs")});}
  finally {guard.close();}
}
if (require.main===module) main().catch(error=>{console.error(error);process.exitCode=1;});
module.exports={seedsFor};
