const fs = require("node:fs");
const path = require("node:path");
const {options,root} = require("../l4-oracle/protocol.cjs");
const {lock} = require("../l4-oracle/run.cjs");
const {run} = require("../l6-diagnostic/run.cjs");
const {plan,prepare} = require("./plan.cjs");
const {summary,summarize} = require("./report.cjs");
const {names,arms} = require("./encoder.cjs");
const {evaluate} = require("./models.cjs");
require("./worker.cjs"); // fingerprint worker code before dispatch
async function main() {
  const args=process.argv.slice(2),opt=options(args);
  if (opt.help) return console.log("node training/l6-features/run.cjs [--workers N] [--hours H] [--max-jobs N] [--out DIR] [--smoke]");
  if (!args.some(a=>a==="--out" || a.startsWith("--out="))) opt.out=path.join(root,"offline-results",opt.smoke?"l6-features-smoke":"l6-features-v1");
  fs.mkdirSync(opt.out,{recursive:true});
  const guard=await lock(fs.realpathSync(opt.out));
  try {
    await run(opt,{plan,prepare,summarize,summary,worker:require.resolve("./worker.cjs"),
      stages:["alias","data","fit","fresh","latency"],artifacts:(rows,stats)=>stats.fit ? {
        "MODELS.json":{names,arms,selected:stats.fit.selected,models:rows.filter(r=>r.split==="fit").map(r=>r.model)},
        "CASES.json":rows.filter(r=>r.split==="alias").map(r=>({seed:r.seed,ids:r.ids,
          labels:r.branches.map(b=>b.y),scores:evaluate(r.branches,rows.filter(f=>f.split==="fit").map(f=>f.model))}))
      } : {}});
  } finally {guard.close();}
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
