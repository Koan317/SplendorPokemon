const fs=require("node:fs");
const path=require("node:path");
const assert=require("node:assert/strict");
const {root,options,hash}=require("../l4-oracle/protocol.cjs");
const {lock,atomic}=require("../l4-oracle/run.cjs");
const {run}=require("../l6-diagnostic/run.cjs");
const {plan,prepare}=require("./plan.cjs");
const {summarize,summary}=require("./report.cjs");
require("./worker.cjs");

async function main() {
  const args=process.argv.slice(2),opt=options(args);
  if(opt.help) return console.log("node training/l6-mcts/run.cjs [--workers N] [--hours H] [--max-jobs N] [--out DIR] [--smoke]");
  if(!args.some(a=>a==="--out" || a.startsWith("--out="))) opt.out=path.join(root,"offline-results",opt.smoke?"l6-mcts-smoke":"l6-mcts-v1");
  fs.mkdirSync(opt.out,{recursive:true});
  const guard=await lock(fs.realpathSync(opt.out));
  const file=path.join(opt.out,"handoff","SELECTION.json");
  function verifySelection(split,rows) {
    const stats=summarize(split,rows);
    if(split==="development") {
      const selection={budget:stats.selected,developmentWinsSha256:hash(JSON.stringify(rows.map(r=>[r.index,r.winner])))};
      if(fs.existsSync(file)) assert.deepEqual(JSON.parse(fs.readFileSync(file)),selection,
        "开发选择与已封存记录不一致，请保留旧结果并使用新目录");
      else atomic(file,JSON.stringify(selection,null,2)+"\n");
    } else assert.equal(stats.selected,JSON.parse(fs.readFileSync(file)).budget);
    return stats;
  }
  try {await run(opt,{plan,prepare,summary,summarize:verifySelection,stages:["development","fresh"],worker:require.resolve("./worker.cjs")});}
  finally {guard.close();}
}
if(require.main===module) main().catch(error=>{console.error(error);process.exitCode=1;});
