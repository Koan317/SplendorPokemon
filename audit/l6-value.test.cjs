const test = require("node:test"), assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {initial,digest} = require("../training/l6-routes/learning.cjs");
const {schedule,createCycle,update} = require("../training/l6-value/cycle.cjs");
const {validate,evaluate} = require("../training/l6-value/worker.cjs");
const {checkSeeds,summary} = require("../training/l6-value/archive.cjs");
const {settings} = require("../training/l6-value/run.cjs");

test("full plan separates all random streams, reserves holdout and balances every batch",()=>{
  const cfg = schedule("formal"), streams = new Set();
  assert.throws(()=>settings([]));
  assert.throws(()=>settings(["--smoke","--full"]));
  assert.throws(()=>settings(["--full","--workers","25"]));
  assert.notEqual(settings(["--smoke"]).out,settings(["--full"]).out);
  assert.deepEqual(schedule("formal"),cfg);
  assert.equal(checkSeeds(cfg).shuffles,1216);
  assert.equal(cfg.stages.length,37);
  const reserve = n=>{assert.ok(!streams.has(n));streams.add(n);};
  for (const stage of cfg.stages) {
    if (stage.kind==="train") {
      const counts = {};
      for (const g of stage.games) {
        (counts[g.opponent]??=[0,0])[g.seat]++;
        [g.seed,g.rng,g.draw].forEach(reserve);
      }
      assert.deepEqual(counts,{mirror:[8,8],history:[4,4],L3:[1,1],L4:[1,1],"R4+":[1,1],L6:[1,1]});
    } else {
      assert.equal(stage.seeds.length,stage.kind==="dev"?32:64);
      stage.seeds.forEach(reserve);
    }
  }
  for (const s of schedule("smoke").stages) {
    if (s.games) for (const g of s.games) [g.seed,g.rng,g.draw].forEach(reserve);
    else s.seeds.forEach(reserve);
  }
  assert.equal(cfg.stages.at(-1).offset,2048);
});

const zero = initial();
zero.value.fill(0);
const x = zero.value.map((_,i)=>Number(i===0));
function sample(labels,won=0) {
  return {sample:{seat:0,x,branches:labels.map(target=>({target,x:target===null?null:x}))},
    winner:won,mainCpuUs:7,extraCpuUs:11};
}

test("unit logistic update averages within root then across games, ignores terminal leaves and skips empty games",()=>{
  const models = {candidate:zero,shadow:zero};
  const empty = {sample:null,mainCpuUs:3,extraCpuUs:0};
  const result = update(models,[sample([1,1,1,null]),sample([0]),empty]);
  assert.equal(result.candidate.value[0],0);
  assert.equal(result.shadow.value[0],.5);
  assert.deepEqual(result.shadow.policy,initial().policy);
  assert.equal(result.stats.valid,2);
  assert.equal(result.stats.skipped,1);
  assert.equal(result.stats.leaves,4);
  assert.equal(result.stats.extraCpuUs,22);
  assert.equal(result.stats.leafLoss,Math.log(2));
  assert.throws(()=>update(models,[empty]));
  assert.equal(zero.value[0],0);
  const different = update(models,[sample([1,1,1,0]),sample([0])]);
  assert.equal(different.candidate.value[0],-.125);
});

// Only synthetic outcomes exercise formal gates. No calls to the simulator.
function fixture() {
  const cfg = schedule("formal");
  cfg.stages = cfg.stages.filter(s=>!s.batch || s.batch===1);
  return createCycle(cfg);
}
function round(cycle,net) {
  const training = cycle.next();
  assert.equal(training.s.kind,"train");
  const source = training.tasks[0].job.source;
  cycle.complete(training,training.tasks.map(()=>sample([1],1)));
  const dev = cycle.next();
  assert.equal(dev.s.kind,"dev");
  const {candidate,parent} = dev.panel.models;
  // Spread wins and losses evenly across opponents regardless of seat.
  const rows = dev.tasks.map(({job:j},i)=>{
    const line = win=>({winner:win?j.seat:1-j.seat,moves:[String(win)],ms:[1],cpu:1});
    return {...j,results:{searched:line(i<net),parentSearch:line(i< -net),
      next:line(false),initial:line(false),shadow:line(true)}};
  });
  cycle.complete(dev,rows);
  return {source,main:digest(candidate),parent:digest(parent)};
}

test("misses preserve training progress and severe rollback locks only the last promotion",()=>{
  const cycle = fixture();
  const first = round(cycle,7), second = round(cycle,8);
  assert.equal(second.source,first.main);
  assert.equal(second.parent,digest(initial()));
  assert.equal(cycle.state().misses,0);
  assert.deepEqual(cycle.state().pool,[digest(initial()),second.main]);
  for (const t of cycle.next().tasks.filter(t=>t.job.opponent==="history")) {
    assert.equal(t.job.history,cycle.state().pool[Math.floor(t.job.draw/2**31)]);
  }
  const third = round(cycle,-13), fourth = round(cycle,-15);
  assert.equal(third.parent,second.main);
  assert.equal(fourth.source,third.main);
  assert.equal(cycle.stats().reason,"连续两轮严重退步");
  const holdout = cycle.next();
  assert.equal(holdout.tasks.length,512);
  assert.equal(holdout.tasks[0].job.model,second.main);
  assert.equal(cycle.stats().locked.round,2);
  const rows = holdout.tasks.map(({job:j},i)=>{
    const line = flag=>({winner:flag?j.seat:1-j.seat,moves:[flag],ms:[1],cpu:1});
    return {...j,results:{searched:line(i<26),initialSearch:line(false),frozen:line(i===0)}};
  });
  cycle.complete(holdout,rows);
  assert.equal(cycle.stats().quality,"FAIL"); // 26 and 25 net wins
  assert.equal(cycle.next(),null);
  assert.match(summary({...cycle.stats(),profile:"formal",status:"complete",completed:1}),/冻结十步/);
});

test("no promoted candidate means no holdout even when shadow wins every game",()=>{
  const cycle = fixture();
  for (const n of [-13,-12,-13]) round(cycle,n);
  assert.equal(cycle.state().severe,1);
  assert.equal(cycle.stats().reason,"连续三轮未晋级");
  assert.equal(cycle.next(),null);
  assert.equal(cycle.stats().quality,"NOT RUN");
  assert.deepEqual(cycle.state().pool,[digest(initial())]);
  const early = fixture();
  round(early,-13);
  round(early,-13);
  assert.equal(early.next(),null);
  assert.equal(early.stats().reason,"连续两轮严重退步");
});

test("four-round cap locks latest winner, never the incomplete next generation",()=>{
  const cycle = fixture();
  for (const n of [8,-13,9,0]) round(cycle,n);
  assert.equal(cycle.stats().reason,"达到四轮上限");
  assert.equal(cycle.stats().locked.round,3);
  assert.equal(cycle.next().s.kind,"holdout");
  assert.equal(cycle.stats().quality,"NOT RUN");
  const panel = cycle.next();
  cycle.complete(panel,panel.tasks.map(({job:j},i)=>{
    const line = win=>({winner:win?j.seat:1-j.seat,moves:[win],ms:[1],cpu:1});
    return {...j,results:{searched:line(i%20===0),initialSearch:line(false),frozen:line(false)}};
  }));
  assert.equal(cycle.stats().quality,"PASS");
  assert.equal(cycle.stats().holdout.tracks.search.identicalControls,512);
  assert.equal(cycle.next(),null);
});

test("async fixed opponent, reservoir and individual branch labels replay",async()=>{
  const task = createCycle(schedule("formal")).next().tasks.find(t=>t.job.opponent==="R4+");
  // Use only an engineering seed and no formal training data.
  const smoke = schedule("smoke").stages[0].games[0];
  Object.assign(task.job,{seed:smoke.seed,rng:smoke.rng,draw:smoke.draw});
  const row = await evaluate(task);
  validate(row,task);
  assert.ok(row.sample);
  assert.equal(row.sample.seat,task.job.seat);
  const z = row.sample.branches.find(b=>b.x);
  z.target = 1-z.target;
  assert.throws(()=>validate(row,task));
});

test("offline smoke recovers across workers, rebuilds both models and rejects checkpoint corruption",t=>{
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"l6-value-"));
  t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
  const cli = (...args)=>execFileSync(process.execPath,[require.resolve("../training/l6-value/run.cjs"),
    "--smoke","--out",out,...args],{encoding:"utf8",stdio:"pipe",timeout:180000});
  const read = name=>JSON.parse(fs.readFileSync(path.join(out,name)));
  assert.match(cli("--workers","1","--max-jobs","1"),/paused 1 NOT RUN/);
  assert.equal(read("handoff/MODELS.json").snapshots.length,1);
  assert.match(cli("--workers","2","--max-jobs","2"),/paused 3 NOT RUN/);
  const middle = read("handoff/MODELS.json");
  assert.equal(middle.snapshots.length,2);
  assert.notEqual(middle.training,middle.shadow);
  assert.equal(middle.locked,null);
  assert.match(cli("--workers","2"),/complete 6 NOT RUN/);
  assert.match(cli("--verify"),/complete 6 NOT RUN/);
  const result = read("handoff/RESULTS.json");
  assert.equal(result.locked.smokeOnly,true);
  assert.equal(result.quality,"NOT RUN");
  assert.equal(result.curve[0].control.pooled.games,2);
  assert.equal(result.holdout.completed,2);
  const dev = read("checkpoints/2.json").row;
  const task = {job:{index:2,kind:"dev",arms:Object.keys(dev.results)},models:{}};
  dev.results.next.moves = [];
  assert.throws(()=>validate(dev,task));
  const saved = read("checkpoints/0.json");
  saved.row.winner = 1-saved.row.winner;
  fs.writeFileSync(path.join(out,"checkpoints/0.json"),JSON.stringify(saved));
  assert.throws(()=>cli("--workers","1"),/损坏的断点/);
});
