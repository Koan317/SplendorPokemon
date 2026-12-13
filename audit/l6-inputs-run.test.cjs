const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {initial,digest} = require("../training/l6-routes/learning.cjs");
const {expandedInitial,names} = require("../training/l6-inputs/features.cjs");
const {settings} = require("../training/l6-value/run.cjs");
const {manifest,checkSeeds,summary,verify} = require("../training/l6-value/archive.cjs");
const {schedule,createCycle,update} = require("../training/l6-value/cycle.cjs");
const {validate,evaluate} = require("../training/l6-value/worker.cjs");

test("different seed namespaces, identical budgets and explicit input schema",()=>{
  const cfg = manifest("formal",true).spec.config;
  assert.equal(checkSeeds(cfg).shuffles,1216);
  assert.equal(cfg.inputs.length,54);
  assert.deepEqual(cfg.inputs.slice(0,17),cfg.controlInputs);
  assert.match(settings(["--full"],true).out,/l6-inputs-formal-v1$/);
  assert.notEqual(settings(["--smoke"],true).out,settings(["--full"],true).out);
  for (const k of ["features","search","panel","run"]) assert.ok(cfg.sources["../l6-inputs/"+k+".cjs"]);
  const streams = new Set();
  for (const inputs of [false,true]) for (const p of ["formal","smoke"]) {
    const s = schedule(p,inputs);
    for (const t of s.stages) {
      for (const seed of t.seeds??t.games.flatMap(g=>[g.seed,g.draw,g.rng])) {
        assert.ok(!streams.has(seed));
        streams.add(seed);
      }
    }
  }
  assert.equal(cfg.stages.at(-1).offset,2048);
  assert.equal(cfg.stages.at(-1).seeds.length,64);
});

const x = names.map((_,i)=>Number(i===0 || i===20));
const sample = {seat:0,x:initial().value,branches:[{x,target:1},{x:null,target:0}]};
const row = {sample,winner:1,mainCpuUs:2,extraCpuUs:9};
test("both gradients use identical leaf labels, not the opposite real outcome",()=>{
  const models = {candidate:expandedInitial(),shadow:initial()};
  const first = update(models,[row],true);
  assert.equal(first.stats.leaves,1);
  assert.equal(first.stats.controlLabels,1);
  assert.equal(first.stats.leafLoss,first.stats.controlLeafLoss);
  assert.deepEqual(first.candidate.value.slice(0,17),first.shadow.value);
  assert.ok(first.shadow.value[0]>models.shadow.value[0]);
  assert.ok(first.candidate.value[20]>0);
  assert.equal(first.shadow.value.length,17);
  assert.deepEqual(first,update(models,[{...row,winner:0}],true));
  const second = update(first,[row],true);
  assert.notEqual(second.candidate.value[0],second.shadow.value[0]);
  assert.throws(()=>update(models,[{...row,sample:{...sample,branches:[{x:x.slice(0,17),target:1}]}}],true));
});

// Exercise locks with fabricated wins, without playing any formal schedule.
function dev(cycle,net) {
  const train = cycle.next();
  cycle.complete(train,train.tasks.map(()=>row));
  const panel = cycle.next();
  cycle.complete(panel,panel.tasks.map(({job:j},i)=>{
    const line = win=>({winner:win?j.seat:1-j.seat,moves:[win],ms:[1],cpu:1});
    return {...j,results:{searched:line(i<net),parentSearch:line(i< -net),
      next:line(false),initial:line(false),shadow:line(true)}};
  }));
}
test("a stronger control cannot displace the promoted candidate or enter the history pool",()=>{
  const config = schedule("formal",true);
  config.stages = config.stages.filter(s=>!s.batch || s.batch===1);
  const c = createCycle(config);
  dev(c,8);
  const saved = c.state();
  assert.equal(saved.pool.length,2);
  assert.ok(!saved.pool.includes(saved.shadow));
  for (const t of c.next().tasks) {
    if (t.job.opponent==="history") assert.equal(t.models.history.value.length,54);
  }
  dev(c,-13);
  dev(c,-13);
  assert.equal(c.stats().locked.hash,saved.training);
  const holdout = c.next();
  assert.deepEqual(holdout.tasks[0].job.arms,["searched","initialSearch","frozen"]);
  assert.equal(holdout.panel.models.candidate.value.length,54);
  assert.equal(holdout.panel.models.initial.value.length,17);
  assert.equal(holdout.panel.models.shadow,undefined);
  assert.equal(holdout.tasks.length,512);
  const other = createCycle(config);
  for (const n of [7,0,0]) dev(other,n);
  assert.equal(other.next(),null);
  const text = summary({...other.stats(),profile:"formal",inputs:true,status:"complete",
    games:96,leaves:96,valid:96,completed:864});
  assert.match(text,/54 项对 17 项/);
  assert.doesNotMatch(text,/实战根|undefined|NaN/);
});

test("extended search changes real choices when weights change and frozen direct play stays identical",async()=>{
  const c = createCycle(schedule("smoke",true)), train = c.next();
  c.complete(train,train.tasks.map(()=>row));
  const {job,models} = c.next().tasks[0];
  const high = expandedInitial();
  high.value[names.indexOf("self.held.poke")] = 100;
  const task = {job:{...job,model:digest(high)},models:{...models,candidate:high}};
  const r = await evaluate(task);
  validate(r,task);
  assert.notDeepEqual(r.results.searched.moves,r.results.parentSearch.moves);
  assert.deepEqual(r.results.next.moves,r.results.initial.moves);
});

test("isolated smoke pauses, resumes, verifies both snapshots and rejects cross-protocol replay",t=>{
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"l6-inputs-"));
  t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
  const cli = (...args)=>execFileSync(process.execPath,[require.resolve("../training/l6-inputs/run.cjs"),
    "--smoke","--out",out,...args],{encoding:"utf8",stdio:"pipe",timeout:180000});
  const read = file=>JSON.parse(fs.readFileSync(path.join(out,file)));
  assert.match(cli("--workers","1","--max-jobs","1"),/paused 1 NOT RUN/);
  const record = read("checkpoints/0.json").row;
  const task = createCycle(schedule("smoke",true)).next().tasks[0];
  validate(record,task);
  const z = record.sample.branches.find(z=>z.x);
  z.x[52]+=.1;
  assert.throws(()=>validate(record,task));
  assert.match(cli("--workers","2","--max-jobs","2"),/paused 3 NOT RUN/);
  const before = read("handoff/MODELS.json");
  assert.equal(before.locked,null);
  assert.equal(before.snapshots[1].candidate.value.length,54);
  assert.deepEqual(before.snapshots[1].candidate.value.slice(0,17),before.snapshots[1].shadow.value);
  assert.match(cli("--workers","2"),/complete 6 NOT RUN/);
  assert.match(cli("--verify"),/complete 6 NOT RUN/);
  const r = read("handoff/RESULTS.json");
  assert.equal(r.inputs,true);
  assert.equal(r.locked.smokeOnly,true);
  assert.equal(r.batches[0].controlLabels,r.leaves);
  assert.equal(r.quality,"NOT RUN");
  assert.ok(r.curve[0].stats.costs.shadow.multi>0);
  assert.equal(r.holdout.completed,2);
  assert.throws(()=>verify(path.join(out,"RETURN.tar.gz"),"smoke",false),/Different schedule/);
});
