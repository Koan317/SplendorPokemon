const fs = require("node:fs");
const path = require("node:path");
const {root,options,manifest,hash} = require("../l4-oracle/protocol.cjs");
const {run} = require("../l6-diagnostic/run.cjs");
const {lock} = require("../l4-oracle/run.cjs");
const {summary,summarize} = require("./report.cjs");
const development = require("../../audit/p5-adjacent-seeds.json");
require("./worker.cjs"); // Fingerprint policies and frozen opponents before scheduling games.

function plan(smoke) {
  const tasks = [];
  for (const seed of smoke ? [317] : development.slice(0,32)) {
    for (const n of smoke ? [2] : [2,3,4]) {
      for (let seat=0;seat<(smoke ? 1 : n);seat++) {
        for (const category of smoke ? ["R3","R4"] : ["R1","R2","R3","R4"]) {
          tasks.push({job:{index:tasks.length,split:"development",n,seat,seed,category,opponent:"L3"}});
        }
      }
    }
  }
  const base = manifest(smoke);
  const models = {...base.models};
  for (const [name,file] of Object.entries({l2:"training/p4-baseline/l2.json",l6:"training/l6-local/model.json"})) {
    models[name] = {file,sha256:base.sources[file]};
  }
  const config = {profile:smoke ? "smoke":"formal",source:"First 32 adjacent development shuffles, all seats",
    panel:{L2:"published",L3:"published",L4:"Oracle reference by table size",L6:"frozen ten-step, two seats",
      MCTS32:"two seats, 32 iterations, archived RNG formula"},opponent:"L3",maxActions:600,
    selection:"highest equal-table mean win rate among R2-R4, simpler on exact ties",jobs:tasks.map(t => t.job)};
  const identity = {config,sources:base.sources,models,node:base.node};
  return {tasks,identity:{...identity,signature:hash(JSON.stringify(identity)),hardware:base.hardware,commit:base.commit}};
}

async function main() {
  const args = process.argv.slice(2), opt = options(args);
  if (opt.help) return console.log("node training/shallow-rules/run.cjs [--workers N] [--hours H] [--max-jobs N] [--out DIR] [--smoke]");
  opt.workers = Math.min(16,opt.workers);
  opt.hours = Math.min(1,opt.hours);
  if (!args.some(a => a === "--out" || a.startsWith("--out="))) {
    opt.out = path.join(root,"offline-results",opt.smoke ? "shallow-rules-smoke" : "shallow-rules-v1");
  }
  fs.mkdirSync(opt.out,{recursive:true});
  const guard = await lock(fs.realpathSync(opt.out));
  try { await run(opt,{plan,summary,summarize,stages:["development"],worker:require.resolve("./worker.cjs")}); }
  finally { guard.close(); }
}
if (require.main === module) main().catch(error => {console.error(error);process.exitCode=1;});
module.exports = {plan};
