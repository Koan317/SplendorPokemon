const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const {root,options,manifest,hash} = require("../l4-oracle/protocol.cjs");
const {lock} = require("../l4-oracle/run.cjs");
const {run} = require("../l6-diagnostic/run.cjs");
const {settings} = require("../l6-mcts/search.cjs");
const {thresholds,order} = require("./game.cjs");
const {summary,develop,panel} = require("./report.cjs");

function schedule(smoke) {
  const jobs = [], used = new Set();
  const number = key=>parseInt(hash("l6-timing-v1/"+(smoke?"smoke/":"")+key).slice(0,8),16);
  function add(split,k,opponents) {
    const seed = number(split+"/"+k);
    assert.ok(seed && !used.has(seed));
    used.add(seed);
    for (const opponent of opponents) for (const seat of smoke?[k%2]:[0,1]) {
      const index = jobs.length;
      jobs.push({index,n:2,seed,opponent,seat,split,rng:number("rollout/"+index)});
    }
  }
  add("pilot",0,smoke?["L3"]:["L3","L4"]);
  for (let i=1;i<(smoke?2:16);i++) add("development",i,smoke?["L4"]:["L3","L4"]);
  for (const [split,name] of [["replication","L4"],["transfer","L6"]]) {
    for (let k=0;k<(smoke?1:64);k++) add(split,k,[name]);
  }
  return jobs;
}

function plan(smoke) {
  const jobs = schedule(smoke);
  const base = manifest(smoke), file = "training/l6-local/model.json";
  const config = {profile:smoke?"smoke":"formal",jobs,thresholds,order,maxActions:600,
    source:"New seeded two-player games. Shared deals, mirrored seats. No historical holdout positions.",
    opening:"Frozen from setup, permanently switch at first complete focal turn with multiple actions and leader at threshold",
    risk:"Batch 22 risk weights. L3 self, public L3, L4 and R4+ replies on real decks. All legal actions to terminal.",
    timing:"Per-decision thread CPU. Flat search receives risk CPU measured on its own state only. RNG and actual visits recorded.",
    flat:settings,control:"Opening in development, locked schedule on independent panels. Total CPU ratio within 10%, matched allowance within 5%.",
    screening:"Pilot pooled once with development, require gain vs frozen >= .05 with CI low >0 and no opponent negative. Max gain then late, middle, opening",
    holdout:"No winner means stop. Otherwise lock once for both independent panels. Test vs frozen, opening vs late, locked vs flat separately",
    smokeOverride:smoke?"Switch at 17, force middle to exercise plumbing, no quality conclusions":null,
    bootstrap:{unit:"shuffle",samples:5000,rng:317}};
  const identity = {config,sources:base.sources,node:base.node,models:{...base.models,l6:{file,sha256:base.sources[file]}}};
  return {tasks:jobs.map(job=>({job})),identity:{...identity,signature:hash(JSON.stringify(identity)),hardware:base.hardware,commit:base.commit}};
}

function protocol(smoke,workers=0) {
  let pilot, selected = null;
  return {plan,stages:["pilot","development","replication","transfer"],summary,worker:require.resolve("./game.cjs"),
    prepare:task=>({...task,selected,smoke}),
    summarize(split,rows) {
      assert.ok(rows.every(r=>r.selected===selected),"Checkpoint schedule mismatch");
      if (split==="pilot") {
        pilot = rows;
        const seconds = rows.reduce((a,r)=>a+r.seconds,0)/rows.length;
        if (workers && !smoke) console.log("试测平均每项 "+seconds.toFixed(1)+" 秒。按当前并发粗估开发共 "+
          Math.ceil(seconds*64/workers/60)+" 分钟，含两组验证约 "+Math.ceil(seconds*320/workers/60)+" 分钟。实际受负载及入选时点影响。");
        return {tasks:rows.length,seconds};
      }
      if (split==="development") {
        const d = develop([...pilot,...rows]);
        selected = smoke?"middle":d.selected;
        return d;
      }
      assert.ok(order.includes(selected));
      return panel(rows,selected);
    },
    stopAfter(split) {
      if (split==="development" && !selected) return "开发筛选无合格候选，跳过独立验证。";
    }};
}

// Read the compressed return directly. A second verification needs neither
// the checkpoint directory nor any additional simulation.
function verify(out,smoke,batch={schedule,protocol,summary}) {
  const archive = path.join(out,"RETURN.tar.gz");
  function read(name) {
    const file = path.join(out,"handoff",name);
    if (!fs.existsSync(archive)) return fs.readFileSync(file);
    const copy = execFileSync("tar",["-xOzf",archive,"./"+name],{maxBuffer:256*2**20});
    if (fs.existsSync(file)) assert.ok(fs.readFileSync(file).equals(copy),name);
    return copy;
  }
  const saved = JSON.parse(read("MANIFEST.json")), result = JSON.parse(read("RESULTS.json"));
  const bytes = read("POSITIONS.jsonl.gz"), text = read("SUMMARY.md").toString();
  const {config,sources,node,models} = saved;
  assert.equal(saved.signature,hash(JSON.stringify({config,sources,node,models})));
  assert.equal(result.signature,saved.signature);
  assert.equal(config.profile,smoke?"smoke":"formal");
  assert.equal(result.profile,config.profile);
  assert.deepEqual(config.jobs,batch.schedule(smoke));
  assert.equal(result.positionsSha256,hash(bytes));
  const rows = gunzipSync(bytes).toString().trimEnd().split("\n").filter(Boolean).map(JSON.parse);
  const indices = new Set();
  for (const r of rows) {
    assert.ok(!indices.has(r.index));
    indices.add(r.index);
    for (const [k,v] of Object.entries(config.jobs[r.index])) assert.equal(r[k],v);
  }
  assert.equal(rows.length,result.completed);
  assert.equal(JSON.parse(read("RUN.jsonl").toString().trimEnd().split("\n").at(-1)).event,result.status);
  if (result.status==="complete") {
    const p = batch.protocol(smoke), stats = {};
    let expected = 0;
    for (const split of p.stages) {
      const group = rows.filter(r=>r.split===split);
      assert.equal(group.length,config.jobs.filter(j=>j.split===split).length);
      expected+=group.length;
      stats[split] = p.summarize(split,group);
      // Re-evaluate the same gate as the runner using recomputed statistics.
      const stop = p.stopAfter?.(split,stats);
      if (stop) {
        assert.equal(result.reason,stop);
        break;
      }
    }
    assert.equal(rows.length,expected);
    assert.equal(result.planned,expected);
    assert.deepEqual(result.stats,stats);
    assert.equal(text,batch.summary(result.status,result.reason,rows,expected,stats,smoke)+"\n");
  }
  return result.status;
}

async function launch(name,batch) {
  const args = process.argv.slice(2), opt = options(args);
  if (opt.help) return console.log("node training/"+name+"/run.cjs [--workers N] [--hours H] [--max-jobs N] [--out DIR] [--smoke]");
  if (typeof process.threadCpuUsage!=="function") throw Error("此实验需要支持 process.threadCpuUsage 的 Node.js");
  opt.workers = Math.min(16,opt.workers);
  opt.hours = Math.min(5,opt.hours);
  if (!args.some(a=>a==="--out" || a.startsWith("--out="))) {
    opt.out = path.join(root,"offline-results",name+(opt.smoke?"-smoke":"-v1"));
  }
  fs.mkdirSync(opt.out,{recursive:true});
  const guard = await lock(fs.realpathSync(opt.out));
  try {
    await run(opt,batch.protocol(opt.smoke,opt.workers));
    console.log("核对完成",verify(opt.out,opt.smoke,batch));
  } finally { guard.close(); }
}
if (require.main===module) launch("l6-timing",{schedule,protocol,summary}).catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {plan,protocol,schedule,verify,launch};
