const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const {execFileSync}=require("node:child_process");
const {gunzipSync}=require("node:zlib");
const {root,options,manifest,hash}=require("../l4-oracle/protocol.cjs");
const {lock}=require("../l4-oracle/run.cjs");
const {run}=require("../l6-diagnostic/run.cjs");
const {limits}=require("./search.cjs");
require("./worker.cjs");

function plan(smoke) {
  const file=path.join(root,"offline-results","development-path-v1","RETURN.tar.gz");
  const archiveHash=hash(fs.readFileSync(file));
  assert.equal(archiveHash,"10b1a149d031fb14e635b14e36989522f5b870981d675429029667864107e979");
  const read=n=>execFileSync("tar",["-xOzf",file,"./"+n]);
  const raw=read("POSITIONS.jsonl.gz"),result=JSON.parse(read("RESULTS.json"));
  assert.deepEqual([result.profile,result.status,result.completed,result.positionsSha256],["formal","complete",8,hash(raw)]);
  const previous=JSON.parse(read("MANIFEST.json"));assert.equal(previous.signature,result.signature);
  const budget=smoke ? {...limits,nodes:8,horizon:1} : limits;
  const tasks=gunzipSync(raw).toString().trimEnd().split("\n").map(JSON.parse).slice(0,smoke?2:8)
    .map(r=>({job:{index:r.index,seed:r.seed,n:2,split:"development"},prefix:r.prefix,fingerprint:r.fingerprint,
      stationary:r.result.free.upper,budget}));
  const base=manifest(smoke);
  for (const [f,d] of Object.entries(previous.sources)) if(base.sources[f]) assert.equal(base.sources[f],d,f);
  const config={profile:smoke?"smoke":"formal",archiveHash,budget,jobs:tasks.map(t=>t.job),
    objective:"First focal turn reaching 18 before official closure, fixed released L3 replies",
    continuation:"public same-turn R4 after the omniscient witness reaches 18; L3 on every opponent move"};
  const identity={config,sources:base.sources,models:{l3:base.models.l3},node:base.node};
  return {tasks,identity:{...identity,signature:hash(JSON.stringify(identity)),hardware:base.hardware,commit:base.commit}};
}
function summarize(_,rows) {
  const exact=rows.filter(r=>r.result.exact);
  return {exact:exact.length,impossible:rows.filter(r=>r.result.impossible).length,
    unknown:rows.filter(r=>!r.result.impossible && !r.result.exact).length,
    exactDifferent:exact.filter(r=>r.result.upper!==r.stationary).length,
    visiblySlowerPolicy:rows.filter(r=>r.result.best && (r.result.original.first18?.turns ?? Infinity)>r.result.upper).length};
}
function summary(status,reason,rows,total,stats,smoke) {
  const lines=["# 固定 L3 对手的最短发展路线","",`状态 ${status}，已完成 ${rows.length}/${total} 项。${reason}`];
  if (smoke || status!=="complete") return lines.concat("","正式诊断待完整批次。").join("\n");
  lines.push("","|种子|静止对手距离|固定 L3 的距离|R4 达标回合|R4 赢家座位|见证路线赢家座位|焦点座位|",
    "|---|---:|---|---|---:|---|---:|");
  for (const r of rows) {
    const s=r.result, dist=s.impossible?"已证不可达":s.exact?s.upper:`${s.lower} 至 ${s.upper ?? "未知"}`;
    lines.push(`| ${r.seed} | ${r.stationary} | ${dist} | ${s.original.first18?.turns ?? "关局前未达"} | ${s.original.winner} | ${s.best?.winner ?? "无见证"} | ${r.seat} |`);
  }
  const s=stats.development;
  lines.push("",`已证最短 ${s.exact}，已证不可达 ${s.impossible}，未定 ${s.unknown}。已证最短的局面中，${s.exactDifferent} 个与静止环境距离不同。`,
    "",s.exact+s.impossible<4?"覆盖有限，先检查节点预算与截断原因，建议在此停下。":"工具覆盖达到 4/8；结果仅涉及这组开发残局及固定 L3。");
  lines.push(`全知路线在 ${s.visiblySlowerPolicy} 个局面能更早达标或在 R4 未达标时达标。赢家由正式排名决定。若要声称实战提升，还需新洗牌、同视野整局验证。`);
  return lines.join("\n");
}
async function main(){
  const args=process.argv.slice(2),opt=options(args);
  if(opt.help) return console.log("node training/fixed-path/run.cjs [--workers N] [--hours H] [--max-jobs N] [--out DIR] [--smoke]");
  opt.workers=Math.min(opt.workers,4);opt.hours=Math.min(opt.hours,.5);
  if(!args.some(a=>a==="--out"||a.startsWith("--out="))) opt.out=path.join(root,"offline-results",opt.smoke?"fixed-path-smoke":"fixed-path-v1");
  fs.mkdirSync(opt.out,{recursive:true});
  const guard=await lock(fs.realpathSync(opt.out));
  try {await run(opt,{plan,summary,summarize,stages:["development"],worker:require.resolve("./worker.cjs")});}
  finally {guard.close();}
}
if(require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
