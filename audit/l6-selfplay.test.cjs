const test = require("node:test"), assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const {initial,digest} = require("../training/l6-routes/learning.cjs");
const {schedule,createCycle} = require("../training/l6-selfplay/cycle.cjs");
const {replay,evaluate} = require("../training/l6-selfplay/worker.cjs");
const {groups,verify} = require("../training/l6-selfplay/archive.cjs");
const {smokeConfig,settings} = require("../training/l6-selfplay/run.cjs");
const {assess} = require("../training/l6-selfplay/report.cjs");

test("manual entry fixes the approved protocol, independent of restart limits",()=>{
  const {cfg,opt} = settings([]);
  assert.equal(path.basename(opt.out),"l6-selfplay-v1");
  assert.ok(opt.workers<=16);
  assert.equal(opt.hours,Infinity);
  assert.deepEqual(cfg,{profile:"formal",rounds:8,batches:16,batchSize:64,devDeals:32,
    holdoutDeals:64,patience:2,trainMs:7200000,promote:.03,regress:.05,gain:.05});
  assert.deepEqual(settings(["--hours","0.1","--workers","1"]).cfg,cfg);
  const smoke = settings(["--smoke"]);
  assert.notEqual(smoke.opt.out,opt.out);
  const jobs = schedule(cfg), seeds = new Set(jobs.map(j=>j.seed));
  assert.ok(schedule(smoke.cfg).every(j=>!seeds.has(j.seed)));
  assert.equal(seeds.size,8512);
  for (const [kind,count] of [["train",8192],["dev",2048],["holdout",512]]) {
    assert.equal(jobs.filter(j=>j.kind===kind).length,count);
  }
});

test("development requires eight net wins and allows at most three losses per opponent",()=>{
  const {cfg} = settings([]);
  const dev = schedule(cfg).filter(j=>j.split==="dev1");
  function promoted(margins) {
    const seen = {};
    return assess(dev.map(j=>{
      const d = margins[j.opponent], i = seen[j.opponent] ?? 0;
      seen[j.opponent] = i+1;
      return {...j,results:Object.fromEntries(j.arms.map(k=>{
        const won = k===(d>0?"next":"parent") && i<Math.abs(d);
        return [k,{winner:won?j.seat:1-j.seat,ms:[],cpu:0,moves:[k]}];
      }))};
    }),cfg).promote;
  }
  assert.ok(promoted({L3:11,L4:-3,L6:0,"R4+":0}));
  assert.ok(!promoted({L3:10,L4:-3,L6:0,"R4+":0}));
  assert.ok(!promoted({L3:12,L4:-4,L6:0,"R4+":0}));
});

test("fixed opponents use the game engine without contributing training decisions",async()=>{
  const cfg = {...smokeConfig(),profile:"fixture",batchSize:32};
  const cycle = createCycle(cfg);
  for (const job of schedule(cfg).filter(j=>[24,27,28,31].includes(j.index))) {
    const row = await evaluate(cycle.task(job));
    cycle.validate(row,job);
    assert.ok(row.traces.length && row.traces.every(t=>t.seat===job.seat));
  }
});

test("disjoint streams and paired seats, equal counts in the opponent pool",()=>{
  const cfg = {...smokeConfig(),profile:"fixture",batchSize:32,devDeals:2};
  const jobs = schedule(cfg), seeds = new Set();
  for (const [split,rows] of groups(jobs)) {
    const training = split.startsWith("train");
    const deck = new Set(rows.map(j=>j.seed));
    assert.equal(deck.size,training?32:split.startsWith("dev")?2:1);
    for (const seed of deck) {
      assert.ok(!seeds.has(seed));
      seeds.add(seed);
      if (!training) {
        const panel = rows.filter(j=>j.seed===seed);
        assert.equal(panel.length,8);
        for (const opp of ["L3","L4","R4+","L6"]) {
          assert.deepEqual(panel.filter(j=>j.opponent===opp).map(j=>j.seat),[0,1]);
        }
      }
    }
    if (training) {
      assert.equal(rows.filter(j=>j.opponent==="mirror").length,16);
      assert.equal(rows.filter(j=>j.opponent==="history").length,8);
    }
  }
});

test("on-policy updates advance the next mini-batch, and the legal mask replays by actor",async()=>{
  const cfg = smokeConfig(), cycle = createCycle(cfg);
  const [a,b] = [...groups(schedule(cfg)).values()];
  const rows = await Promise.all(a.map(j=>evaluate(cycle.task(j))));
  const before = digest(cycle.task(a[0]).model);
  cycle.complete(a,rows,100);
  assert.notEqual(digest(cycle.task(b[0]).model),before);
  assert.equal(digest(cycle.task(b[1]).history),before);
  assert.throws(()=>cycle.validate(rows[0],a[0]));
  const mirror = rows[0], history = rows[1];
  assert.equal(new Set(mirror.traces.map(t=>t.seat)).size,2);
  assert.ok(history.traces.every(t=>t.seat===history.seat));
  mirror.traces[0].legal.pop();
  assert.throws(()=>replay(a[0],mirror));
});

function fixtures(jobs,cycle,win) {
  return jobs.map(j=>{
    const t = cycle.task(j);
    if (j.kind==="train") {
      const gradient = initial();
      gradient.policy[0] = 1;
      return {...j,parent:digest(t.model),history:digest(t.history),gradient,traces:[]};
    }
    const results = Object.fromEntries(j.arms.map(k=>[k,{winner:k==="next" && win?j.seat:1-j.seat,
      moves:[k],ms:[1],cpu:1000}]));
    return {...j,parent:digest(t.parent),candidate:digest(t.model),results};
  });
}

test("rejected models do not enter the pool, two misses stop and leave the holdout unused",()=>{
  const cfg = {...smokeConfig(),profile:"fixture",rounds:3,batches:1,batchSize:32};
  const cycle = createCycle(cfg);
  for (const jobs of groups(schedule(cfg)).values()) {
    if (jobs[0].round>2) break;
    cycle.complete(jobs,fixtures(jobs,cycle,false),200);
  }
  assert.match(cycle.stopReason(200),/未晋级/);
  assert.equal(cycle.lockCandidate(),false);
  assert.deepEqual(cycle.models().promoted,[digest(initial())]);
  assert.equal(cycle.stats().holdout,null);
});

test("a budget boundary locks the promoted parent, never an unfinished challenger",()=>{
  const cfg = {...smokeConfig(),profile:"fixture",batches:1,batchSize:32};
  const [a,b,c,,end] = [...groups(schedule(cfg)).values()], cycle = createCycle(cfg);
  cycle.complete(a,fixtures(a,cycle),10);
  cycle.complete(b,fixtures(b,cycle,true),20);
  const winner = cycle.stats().incumbent;
  assert.notEqual(winner,digest(initial()));
  assert.equal(winner,digest(cycle.task(c[0]).model));
  cycle.complete(c,fixtures(c,cycle),30);
  assert.match(cycle.stopReason(cfg.trainMs),/时间/);
  assert.ok(cycle.lockCandidate());
  assert.equal(winner,digest(cycle.task(end[0]).model));
  const rows = fixtures(end,cycle,true);
  assert.ok(!assess(rows,cfg).passed);
});

test("paired wins cluster by shuffle, and a single failing search control blocks success",()=>{
  const cfg = {...smokeConfig(),profile:"fixture",batchSize:32,holdoutDeals:2};
  const jobs = schedule(cfg).filter(j=>j.kind==="holdout");
  const rows = jobs.map(j=>({...j,results:Object.fromEntries(j.arms.map(k=>[k,{
    winner:k==="searched"?j.seat:1-j.seat,ms:[1],cpu:1000
  }]))}));
  const stats = assess(rows,cfg);
  assert.ok(stats.passed);
  const result = stats.pooled["searched-initialSearch"];
  assert.equal(result.rescued,16);
  assert.equal(result.gain.seeds,2);
  assert.deepEqual(result.gain.ci95,[1,1]);
  for (const r of rows) r.results.frozen.winner=r.seat;
  assert.equal(assess(rows,cfg).passed,false);
});

test("offline smoke survives restart, rebuilds all gradients and verifies archived model provenance",t=>{
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"l6-selfplay-"));
  t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
  const read = n=>fs.readFileSync(path.join(out,"handoff",n));
  const run = (...args)=>execFileSync(process.execPath,[require.resolve("../training/l6-selfplay/run.cjs"),
    "--smoke","--workers","2","--out",out,...args],{timeout:180000});
  run("--max-jobs","3");
  assert.equal(verify(out),"paused");
  const file = n=>path.join(out,"checkpoints",n+".json"), zero = fs.readFileSync(file(0));
  fs.writeFileSync(file(1),"invalid");
  run();
  assert.deepEqual(fs.readFileSync(file(0)),zero);
  assert.match(read("RUN.jsonl").toString(),/bad-checkpoint/);
  assert.equal(verify(out),"complete");
  const r = JSON.parse(read("RESULTS.json")), saved = JSON.parse(read("MODELS.json"));
  assert.equal(r.completed,11);
  assert.equal(r.trainingGames,8);
  assert.equal(saved.snapshots.length,5);
  assert.equal(r.curve[1].parent,r.curve[0].candidate);
  assert.equal(r.incumbent,r.curve[0].candidate);
  assert.ok(r.holdout.pooled["searched-initialSearch"]);
  assert.ok(r.holdout.pooled["searched-frozen"]);
  const rows = gunzipSync(read("POSITIONS.jsonl.gz")).toString().trimEnd().split("\n").map(JSON.parse);
  for (const row of rows) {
    if (row.kind==="train") replay(row,row);
    else for (const line of Object.values(row.results)) replay(row,line);
  }
  assert.match(read("SUMMARY.md").toString(),/冒烟/);
  const mirror = path.join(out,"mirror");
  fs.mkdirSync(mirror);
  fs.copyFileSync(path.join(out,"RETURN.tar.gz"),path.join(mirror,"RETURN.tar.gz"));
  assert.equal(verify(mirror),"complete");
  fs.appendFileSync(path.join(out,"handoff","MODELS.json"),"x");
  assert.throws(()=>verify(out));
});
