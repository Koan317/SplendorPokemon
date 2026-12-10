const fs=require("node:fs");
const path=require("node:path");
const {root,options}=require("../l4-oracle/protocol.cjs");
const {lock}=require("../l4-oracle/run.cjs");
const {run}=require("../l6-diagnostic/run.cjs");
const {plan,prepare}=require("./plan.cjs");
const {summarize,summary}=require("./report.cjs");
require("./worker.cjs"); // Include worker and trace dependencies in the pre-run fingerprint.
async function main() {
  const argv=process.argv.slice(2),opt=options(argv);
  if(opt.help) return console.log("node training/l6-review/run.cjs [--workers N] [--hours H] [--max-jobs N] [--out DIR] [--smoke]");
  if(!argv.some(a=>a==="--out"||a.startsWith("--out="))) opt.out=path.join(root,"offline-results",opt.smoke?"l6-review-smoke":"l6-review-v1");
  fs.mkdirSync(opt.out,{recursive:true});
  const guard=await lock(fs.realpathSync(opt.out));
  try {await run(opt,{plan,prepare,summarize,summary,stages:["ledger","cases","fixed"],worker:require.resolve("./worker.cjs")});}
  finally {guard.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
