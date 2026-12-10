const fs=require("node:fs");
const path=require("node:path");
const {root,options}=require("../l4-oracle/protocol.cjs");
const {lock}=require("../l4-oracle/run.cjs");
const {run}=require("../l6-diagnostic/run.cjs");
const {plan,prepare}=require("./plan.cjs");
const {summary,summarize,stopAfter}=require("./report.cjs");
require("./worker.cjs"); // Include worker and simulation dependencies in the manifest.
async function main() {
  const args=process.argv.slice(2),opt=options(args);
  if (opt.help) return console.log("node training/l6-ranking/run.cjs [--workers N] [--hours H] [--max-jobs N] [--smoke] [--out DIR]");
  if (!args.some(a=>a==="--out"||a.startsWith("--out="))) opt.out=path.join(root,"offline-results",opt.smoke?"l6-ranking-smoke":"l6-ranking-v1");
  fs.mkdirSync(opt.out,{recursive:true});
  const guard=await lock(fs.realpathSync(opt.out));
  try {
    await run(opt,{plan,prepare,summarize,summary,stopAfter,stages:["fit","development","fresh","latency"],
      worker:require.resolve("./worker.cjs"),artifacts:(rows,stats)=>stats.development?
        {"MODELS.json":{selected:stats.development.selected,models:rows.find(r=>r.split==="development").models}}:{}});
  } finally {guard.close();}
}
if(require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
