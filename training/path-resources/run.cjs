const fs = require("node:fs"), path = require("node:path"), assert = require("node:assert/strict");
const {root,options,manifest,hash} = require("../l4-oracle/protocol.cjs");
const {lock} = require("../l4-oracle/run.cjs");
const {run} = require("../l6-diagnostic/run.cjs");
const {readBatch} = require("../../audit/path-study-return.cjs");
const {summary,summarize} = require("./report.cjs");
require("./worker.cjs");

function plan(smoke) {
  const rows = readBatch(), tasks = [];
  const budget = smoke ? {width:1,nodes:35,seconds:10,endTurn:7} :
    {width:6,nodes:18000,seconds:90,endTurn:36};
  const starts = rows.filter(r=>r.split==="opening"), roots = starts.filter(r=>r.target);
  assert.equal(roots.length,64);
  function add(split,r,data={},extra={}) {
    const job = {index:tasks.length,split,seed:r.seed,n:2,seat:r.seat,...extra};
    tasks.push({job,budget,...data});
  }
  const through = (r,k)=>r.route.moves.slice(0,r.route.acquisitions[k].step+1);
  for (const r of smoke ? roots.slice(0,1) : roots) {
    const turn = r.route.first.turn, target = r.target;
    assert.ok([3,4].includes(turn) && r.route.first.id===target);
    const alt = r.goals.targets.filter(c=>c.id!==target).sort((a,b)=>a.price-b.price)[0];
    const match = starts.find(x=>x.seed===r.seed && !x.target && x.route.first.id===target && x.route.first.turn===turn);
    add("resources",r,{original:through(r,0),free:match?through(match,0):null,other:alt.id},{turn,target});
  }
  const free = starts.find(x=>x.seed===1458132428 && !x.target);
  const forced = roots.find(x=>x.seed===free.seed && x.target===free.route.first.id);
  const lines = [free,forced].map(r=>{
    assert.deepEqual(r.route.acquisitions.slice(0,2).map(c=>c.turn),[4,6]);
    return through(r,1);
  });
  add("example",free,{lines});
  for (const split of ["middle","duels"]) {
    const data = rows.filter(r=>r.split===split);
    for (const prior of smoke ? data.slice(0,1) : data) add(split==="middle"?split:"live",prior,{prior});
  }
  const base = manifest(smoke);
  const config = {profile:smoke?"smoke":"formal",jobs:tasks.map(t=>t.job),budget,
    archiveHash:hash(fs.readFileSync(path.join(root,"offline-results","path-study-v1","RETURN.tar.gz"))),
    role:"Development only. Fixed first card and timing from batch 19. No independent validation",
    prefixes:"Takes and optionally one reservation: target or cheapest other initial level-one card",
    control:"Post-payment state, beam and public R4+ under stationary opponent",
    middle:"First fresh turn after acquisition on original guided path, keep remaining vs recompute once",
    live:"First public disappearance or smaller deficit in rounds 2-6 (disappearance also on round 1)",
    maxActions:600,bootstrap:{unit:"shuffle",samples:5000,rng:317}};
  const identity = {config,sources:base.sources,node:base.node,models:{l3:base.models.l3}};
  return {tasks,identity:{...identity,signature:hash(JSON.stringify(identity)),hardware:base.hardware,commit:base.commit}};
}
async function main() {
  const args = process.argv.slice(2), opt = options(args);
  if (opt.help) return console.log("node training/path-resources/run.cjs [--workers N] [--hours H] [--max-jobs N] [--out DIR] [--smoke]");
  opt.workers = Math.min(12,opt.workers);
  opt.hours = Math.min(1,opt.hours);
  if (!args.some(a=>a==="--out" || a.startsWith("--out="))) {
    opt.out = path.join(root,"offline-results",opt.smoke?"path-resources-smoke":"path-resources-v1");
  }
  fs.mkdirSync(opt.out,{recursive:true});
  const guard = await lock(fs.realpathSync(opt.out));
  try { await run(opt,{plan,stages:["resources","example","middle","live"],worker:require.resolve("./worker.cjs"),summary,summarize}); }
  finally { guard.close(); }
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {plan};
