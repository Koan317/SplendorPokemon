const fs=require("node:fs");
const path=require("node:path");
const {root,options}=require("../l4-oracle/protocol.cjs");
const {lock}=require("../l4-oracle/run.cjs");
const {run}=require("../l6-diagnostic/run.cjs");
const {plan}=require("./plan.cjs");
const {summary,summarize,artifacts}=require("./report.cjs");
require("./worker.cjs");
async function main() {
  const args=process.argv.slice(2),opt=options(args);
  if(opt.help) return console.log("node training/l6-search-audit/run.cjs [--workers N] [--hours H] [--max-jobs N] [--out DIR] [--smoke]");
  if(!args.some(a=>a==="--out"||a.startsWith("--out="))) opt.out=path.join(root,"offline-results",opt.smoke?"l6-search-audit-smoke":"l6-search-audit-v1");
  fs.mkdirSync(opt.out,{recursive:true});
  const guard=await lock(fs.realpathSync(opt.out));
  try {await run(opt,{plan,summary,summarize,artifacts,stages:["inventory"],worker:require.resolve("./worker.cjs")});}
  finally {guard.close();}
}
if(require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
