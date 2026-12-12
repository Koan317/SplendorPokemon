const fs = require("node:fs"), path = require("node:path"), assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const {root,options,manifest,hash} = require("../l4-oracle/protocol.cjs");
const {lock} = require("../l4-oracle/run.cjs");
const {run} = require("../l6-diagnostic/run.cjs");
const {initial,digest,update} = require("./learning.cjs");
const {opponents,planning,panel,summary} = require("./report.cjs");
const development = require("../../audit/p5-adjacent-seeds.json");
require("./worker.cjs");

const archiveHash = "481fe82b334c9405dd5f7fa343e9b37acadab23229225d9369ec1b0bb18a384a";
const stages = ["planning","train1","panel1","train2","panel2"];
function sourceGames() {
  const file = path.join(root,"offline-results","shallow-rules-v1","RETURN.tar.gz");
  assert.equal(hash(fs.readFileSync(file)),archiveHash,"第 12 批输入包不符");
  const raw = execFileSync("tar",["-xOzf",file,"./POSITIONS.jsonl.gz"],{maxBuffer:16*2**20});
  const games = gunzipSync(raw).toString().trimEnd().split("\n").map(JSON.parse);
  assert.equal(games.length,1152);
  return games.filter(r=>r.category==="R4" && r.n===2);
}

function schedule(smoke) {
  const jobs = [], used = new Set(development);
  const add = (split,seed,seat,opponent,extra={})=>
    jobs.push({index:jobs.length,n:2,split,seed,seat,opponent,...extra});
  function fresh(key) {
    const seed = parseInt(hash("l6-routes-v1/"+(smoke?"smoke/":"")+key).slice(0,8),16);
    assert.ok(seed && !used.has(seed));
    used.add(seed);
    return seed;
  }
  for (const seed of smoke ? [317] : development.slice(0,32)) {
    for (const seat of smoke ? [0] : [0,1]) {
      for (const opp of smoke ? ["L3"] : ["L3","L4"]) add("planning",seed,seat,opp);
    }
  }
  for (const gen of [1,2]) {
    for (let i=0;i<(smoke?1:32);i++) {
      const opp = i<16 ? "mirror" : i<24 ? "history" : opponents[Math.floor((i-24)/2)];
      add("train"+gen,fresh("train/"+gen+"/"+i),i%2,opp,{rng:fresh("rng/"+gen+"/"+i)});
    }
    for (let i=0;i<(smoke?1:8);i++) {
      const seed = fresh("panel/"+gen+"/"+i);
      for (const seat of smoke ? [1] : [0,1]) {
        for (const opp of smoke ? ["L3"] : opponents) {
          add("panel"+gen,seed,seat,opp,{search:!smoke && opp==="L3"});
        }
      }
    }
  }
  return jobs;
}

function plan(smoke) {
  const games = smoke ? [] : sourceGames(), jobs = schedule(smoke);
  const tasks = jobs.map(job=>{
    if (smoke || job.split!=="planning" || job.opponent!=="L3") return {job};
    const source = games.find(r=>r.seed===job.seed && r.seat===job.seat);
    assert.ok(source);
    return {job,source:{moves:source.moves,winner:source.winner}};
  });
  const base = manifest(smoke), file = "training/l6-local/model.json";
  const config = {profile:smoke?"smoke":"formal",jobs,archiveHash:smoke?null:archiveHash,
    role:"Development and engineering only, no held-out validation or deployment",
    trigger:"First focal fresh turn with leader >=12, multiple legal moves, including final round",
    forecast:"R4+ vs public L3, actual deck, all first actions, keep original on ties then legal order",
    pilot:"Two generation attempts, L3 logit residual, 1.0 step on per-game mean gradients, frozen L6 value initialization",
    promotion:"Mean direct gain >= .03, each opponent >= -.05. Search not used for promotion",
    maxActions:600,initial:initial()};
  const identity = {config,sources:base.sources,node:base.node,
    models:{...base.models,l6:{file,sha256:base.sources[file]}}};
  return {tasks,identity:{...identity,signature:hash(JSON.stringify(identity)),hardware:base.hardware,commit:base.commit}};
}

function protocol() {
  let model = initial(), candidate, history = model;
  const snapshots = [{model,hash:digest(model)}];
  return {plan,stages,summary,worker:require.resolve("./worker.cjs"),
    prepare(task) {
      if (task.job.split==="planning") return task;
      return {...task,model,history,candidate};
    },
    summarize(split,rows) {
      const workerSeconds = rows.reduce((a,r)=>a+r.workerMs/1000,0);
      const spanSeconds = (Math.max(...rows.map(r=>r.finished))-Math.min(...rows.map(r=>r.started)))/1000;
      if (split==="planning") return {...planning(rows),workerSeconds,spanSeconds};
      const parent = digest(model);
      assert.ok(rows.every(r=>r.parent===parent));
      if (split.startsWith("train")) {
        assert.ok(rows.every(r=>r.history===digest(history)));
        candidate = update(model,rows);
        snapshots.push({split,model:candidate,hash:digest(candidate),parent});
        return {parent,candidate:digest(candidate),games:rows.length,workerSeconds,spanSeconds,
          samples:rows.reduce((a,r)=>a+r.traces.length,0)};
      }
      const id = digest(candidate);
      assert.ok(rows.every(r=>r.candidate===id));
      const stats = panel(rows);
      history = model;
      if (stats.promote) model = candidate;
      candidate = undefined;
      return {...stats,workerSeconds,spanSeconds,parent,candidate:id,incumbent:digest(model)};
    },
    artifacts:()=>({"MODELS.json":{snapshots,incumbent:digest(model)}})};
}

async function main() {
  const args = process.argv.slice(2), opt = options(args);
  if (opt.help) return console.log("node training/l6-routes/run.cjs [--workers N] [--hours H] [--max-jobs N] [--out DIR] [--smoke]");
  opt.workers = Math.min(16,opt.workers);
  opt.hours = Math.min(1,opt.hours);
  if (!args.some(a=>a==="--out" || a.startsWith("--out="))) {
    opt.out = path.join(root,"offline-results",opt.smoke?"l6-routes-smoke":"l6-routes-v1");
  }
  fs.mkdirSync(opt.out,{recursive:true});
  const guard = await lock(fs.realpathSync(opt.out));
  try { await run(opt,protocol()); } finally { guard.close(); }
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {schedule,protocol};
