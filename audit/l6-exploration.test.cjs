const test = require("node:test"), assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {settings,reference} = require("../training/l6-exploration/run.cjs");
const {pick,generate} = require("../training/l6-exploration/policy.cjs");
const {controls,checkTrace} = require("../training/l6-exploration/report.cjs");
const {initial,digest,evaluate} = require("../training/l6-routes/learning.cjs");
const {schedule,createCycle} = require("../training/l6-selfplay/cycle.cjs");
const {groups,verify} = require("../training/l6-selfplay/archive.cjs");
const {evaluate:play} = require("../training/l6-selfplay/worker.cjs");
const {summary} = require("../training/l6-selfplay/report.cjs");
const {hash,root} = require("../training/l4-oracle/protocol.cjs");
const {runJobs} = require("../training/l4-oracle/workers.cjs");

test("exploration workers finish every fixed matchup, including R4+ in both seats",async()=>{
  const {cfg} = settings(["--smoke"]);
  const games = schedule(cfg).filter(j=>j.kind==="train");
  const tasks = ["R4+","R4+","L3","L4","L6"].map((opponent,i)=>({
    job:{...games[i],opponent,seat:i%2},model:initial(),history:initial()
  }));
  const saved = new Set(), failures = [];
  await runJobs(tasks,2,new AbortController().signal,{
    progress:()=>{},log:e=>failures.push(e),
    save(row,{job}) {
      assert.equal(row.opponent,job.opponent);
      assert.ok(row.moves.every(id=>typeof id==="string"));
      assert.ok(row.traces.every(t=>t.seat===job.seat));
      checkTrace(row);
      saved.add(row.index);
    }
  },require.resolve("../training/l6-selfplay/worker.cjs"));
  assert.deepEqual(failures,[]);
  assert.deepEqual(saved,new Set(tasks.map(t=>t.job.index)));
});

test("the original command starts separately from failed v1 checkpoints",()=>{
  assert.equal(path.basename(settings([]).opt.out),"l6-exploration-v2");
  assert.equal(path.basename(settings(["--smoke"]).opt.out),"l6-exploration-smoke-v2");
  assert.equal(settings(["--out","custom"]).opt.out,path.resolve("custom"));
});

test("mixture is normalized, keeps first tie, and differentiates the sampled probability",()=>{
  function rows(w) {
    const p = 1/(1+Math.exp(-w));
    return [{id:"A",x:[1],logit:w,p},{id:"B",x:[0],logit:0,p:1-p}];
  }
  assert.equal(pick(rows(0),.89,.8).id,"A");
  assert.equal(pick(rows(0),.91,.8).id,"B");
  const a = pick(rows(.3),0,.8), b = pick(rows(.3),.999,.8);
  assert.equal(a.p+b.p,1);
  for (const u of [0,.999]) {
    const log = w=>Math.log(pick(rows(w),u,.8).p);
    const numeric = (log(.300001)-log(.299999))/2e-6;
    assert.ok(Math.abs(numeric-pick(rows(.3),u,.8).g[0])<1e-8);
  }
  assert.throws(()=>pick(rows(1),0,1));
});

test("zero mix reproduces full recorded choices and both gradients of the original learner",async()=>{
  for (const job of schedule(settings(["--smoke"]).cfg).slice(0,2)) {
    const task = {job:{...job,mix:0},model:initial(),history:initial()};
    const old = await evaluate(task), next = await generate(task);
    assert.deepEqual(next.moves,old.moves);
    assert.deepEqual(next.gradient,old.gradient);
    assert.deepEqual(next.traces.map(({first,original,...t})=>t),old.traces);
  }
});

test("development reads only frozen controls and computes both candidate lines",async()=>{
  const {cfg} = settings(["--smoke"]);
  const job = schedule(cfg).find(j=>j.kind==="dev");
  const model = initial();
  const task = {job,model,parent:model};
  const {results} = await play(task);
  const cached = {...controls(results),next:null,searched:null};
  const paired = await play({...task,controls:cached});
  for (const name of job.arms) {
    assert.deepEqual(paired.results[name].moves,results[name].moves);
    if (cached[name]) assert.equal(paired.results[name],cached[name]);
  }
});

test("pinned archive matches every original job, controls are isolated from new holdout",{
  skip:!fs.existsSync(path.join(root,"offline-results","l6-selfplay-v1","RETURN.tar.gz"))
},()=>{
  const {cfg} = settings([]), ref = reference(cfg);
  cfg.reference = ref.labels;
  const jobs = schedule(cfg), seeds = new Set();
  assert.equal(jobs.length,3072);
  assert.equal(cfg.reference.length,2560);
  for (const job of jobs) {
    const task = ref.prepare({job});
    if (job.kind==="dev") {
      assert.equal(hash(JSON.stringify(task.controls)),job.reference.controls);
      assert.equal(job.reference.winner,undefined);
    } else {
      assert.equal(task.controls,undefined);
      assert.equal(job.reference,undefined);
    }
    if (job.kind==="holdout") seeds.add(job.seed);
  }
  assert.equal(seeds.size,64);
});

function trial(wins) {
  const {cfg} = settings([]);
  Object.assign(cfg,{batches:1,batchSize:32,devDeals:2,holdoutDeals:1});
  const line = winner=>({winner,moves:[winner],ms:[1],cpu:1});
  const original = j=>Object.fromEntries(["parent","initial","initialSearch","frozen"].map(k=>[k,line(1-j.seat)]));
  cfg.reference = schedule({...cfg,exploration:null}).map(j=>j.kind==="train"?{winner:1}:
    {controls:hash(JSON.stringify(controls(original(j)))),next:1-j.seat,searched:1-j.seat});
  const cycle = createCycle(cfg);
  for (const jobs of groups(schedule(cfg)).values()) {
    if (jobs[0].kind==="holdout") {
      if (cycle.lockCandidate()) assert.equal(digest(cycle.task(jobs[0]).model),cycle.stats().incumbent);
      break;
    }
    const rows = jobs.map((j,i)=>{
      const task = cycle.task(j);
      assert.equal(digest(task.history??task.parent),digest(initial()));
      if (j.kind==="train") {
        assert.equal(digest(task.model),digest(initial()));
        const gradient = initial();
        gradient.policy[0] = j.round;
        return {...j,parent:digest(task.model),history:digest(task.history),gradient,dictionary:["a","b"],
          moves:["a"],winner:0,traces:[{step:0,p:.9,original:.5,first:"a",legal:[0,1]}]};
      }
      const result = line(i<wins[j.round-1]?j.seat:1-j.seat);
      const results = Object.fromEntries(j.arms.map(k=>[k,original(j)[k]??result]));
      return {...j,parent:digest(task.parent),candidate:digest(task.model),results};
    });
    if (jobs[0].kind==="train") {
      const bad = structuredClone(rows[0]);
      bad.traces[0].p=.8;
      assert.throws(()=>checkTrace(bad));
    } else {
      const bad = structuredClone(rows[0]);
      bad.results.frozen.winner=bad.seat;
      assert.throws(()=>cycle.validate(bad,jobs[0]));
    }
    cycle.complete(jobs,rows,100);
  }
  return cycle.stats();
}

test("both replicas restart at G0 and select one eligible candidate with stable ties",()=>{
  for (const [wins,want] of [[[0,0],null],[[8,7],1],[[7,8],2],[[8,8],1]]) {
    const stats = trial(wins);
    assert.equal(stats.selected,want);
    assert.equal(stats.incumbent,want?stats.curve[want-1].candidate:digest(initial()));
    assert.equal(stats.curve[0].stats.paired.pooled.search.rescued,wins[0]);
    const report = summary("formal",{...stats,status:"paused",reason:"test",completed:96,planned:104,trainMs:100});
    assert.match(report,/探索对照/);
    assert.doesNotMatch(report,/NaN|undefined/);
  }
});

test("offline smoke resumes, restarts from G0, locks the first snapshot and verifies the archive",t=>{
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"l6-exploration-"));
  t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
  const run = (...args)=>execFileSync(process.execPath,[require.resolve("../training/l6-exploration/run.cjs"),
    "--smoke","--workers","2","--out",out,...args],{timeout:180000});
  run("--max-jobs","5");
  assert.equal(verify(out),"paused");
  run();
  assert.equal(verify(out),"complete");
  const result = JSON.parse(fs.readFileSync(path.join(out,"handoff","RESULTS.json")));
  assert.equal(result.completed,11);
  assert.equal(result.curve[1].parent,digest(initial()));
  assert.equal(result.selected,1);
  assert.equal(result.incumbent,result.curve[0].candidate);
  assert.ok(result.holdout);
});
