const fs = require("node:fs"), path = require("node:path");
const {root,options,manifest,hash} = require("../l4-oracle/protocol.cjs");
const {lock} = require("../l4-oracle/run.cjs");
const {run} = require("../l6-diagnostic/run.cjs");
const {summary,summarize} = require("./report.cjs");
const development = require("../../audit/p5-adjacent-seeds.json");
require("./worker.cjs");

function plan(smoke) {
  const seeds = smoke ? [317] : development.slice(0,16);
  const budget = smoke ? {width:1,turns:4,nodes:180,seconds:10,referenceTurns:32} :
    {width:6,turns:36,nodes:18000,seconds:90,referenceTurns:36};
  const tasks = [];
  function add(seed,split,extra) {
    tasks.push({job:{index:tasks.length,n:2,seed,split,seat:0,...extra},budget});
  }
  for (const seed of seeds) for (const slot of [null,0,1,2,3]) add(seed,"opening",{slot});
  for (const seed of seeds) add(seed,"middle",{});
  for (const seed of seeds) for (const seat of [0,1]) add(seed,"duels",{seat});
  const base = manifest(smoke);
  const config = {profile:smoke?"smoke":"formal",jobs:tasks.map(t=>t.job),budget,
    role:"Development only. No training or final validation",
    solo:"Fixed decks, idle seat. Compare first purchases, then separate 6-11 point R4+ roots",
    duel:"Initial public cheapest and highest demand vs R4+, target until turn six, L3 opponent",
    maxActions:600,bootstrap:{unit:"shuffle",samples:5000,rng:317}};
  const identity = {config,sources:base.sources,node:base.node,models:{l3:base.models.l3}};
  return {tasks,identity:{...identity,signature:hash(JSON.stringify(identity)),hardware:base.hardware,commit:base.commit}};
}
async function main() {
  const args = process.argv.slice(2), opt = options(args);
  if (opt.help) return console.log("node training/path-study/run.cjs [--workers N] [--hours H] [--max-jobs N] [--out DIR] [--smoke]");
  opt.workers = Math.min(12,opt.workers);
  opt.hours = Math.min(1,opt.hours);
  if (!args.some(a=>a==="--out" || a.startsWith("--out="))) {
    opt.out = path.join(root,"offline-results",opt.smoke?"path-study-smoke":"path-study-v1");
  }
  fs.mkdirSync(opt.out,{recursive:true});
  const guard = await lock(fs.realpathSync(opt.out));
  try {
    await run(opt,{plan,stages:["opening","middle","duels"],worker:require.resolve("./worker.cjs"),
      summary,summarize});
  } finally { guard.close(); }
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {plan};
