const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const sim = require("../game.simulation.cjs");
const {createAdjustedL3} = require("../training/l3-adjust/candidate.js");
const {scorerFor,models} = require("../training/l3-adjust/game.cjs");
const {schedule,checkSeeds,report,summary,selection} = require("../training/l3-adjust/run.cjs");

test("mix only L3, respect each model's visibility and the first highest score",async()=>{
  const board = sim.createSimulation(3,317);
  sim.applyGameAction(board,"take2:0");
  sim.applyGameAction(board,"end");
  const input = sim.prepareDecision(board,2).input;
  const before = JSON.stringify(input);
  const a = input.actions.map(({id},i)=>({id,value:Number(i===0)}));
  const b = input.actions.map(({id},i)=>({id,value:Number(i===1)}));
  const score = createAdjustedL3(view=>{
    assert.equal(view,input);
    assert.ok(view.observation.history.length && view.observation.players.length===3);
    return a;
  },view=>{
    assert.deepEqual(JSON.parse(JSON.stringify(view)),JSON.parse(JSON.stringify(sim.prepareDecision(board,1).input)));
    return b;
  },50);
  assert.deepEqual(Array.from(score(input).slice(0,2),s=>s.value),[.5,.5]);
  assert.equal((await sim.decideGameAction(input,score)).action.id,a[0].id);
  assert.equal(JSON.stringify(input),before);
  assert.throws(()=>createAdjustedL3(()=>a,()=>b,100),/share/);
  assert.throws(()=>createAdjustedL3(()=>a,()=>b.slice().reverse(),20)(input),/scores/);
  assert.throws(()=>score(sim.prepareDecision(board,1).input),/L3/);
});

test("control matches release, masked arm hides rivals and neither arm reads hidden order",async()=>{
  const board = sim.createSimulation(4,817258);
  const input = sim.prepareDecision(board,2).input;
  const released = sim.createGameScorer(sim.publishedModelPaths,file=>require("../"+file));
  assert.deepEqual(scorerFor({percent:0})(input),await released(input));
  const score = scorerFor({percent:40});
  const masked = scorerFor({percent:40,masked:true});
  assert.deepEqual(masked(input),score(sim.selfOnlyView(input)));
  const standard = sim.createValueScorer(models.l3,2)(input);
  const simple = sim.createValueScorer(models.l2,1)(sim.prepareDecision(board,1).input);
  const mixed = score(input);
  assert.equal(mixed.length,input.actions.length);
  for (const [i,row] of mixed.entries()) {
    assert.equal(row.id,input.actions[i].id);
    assert.equal(row.value,(60*standard[i].value+40*simple[i].value)/100);
  }
  for (const deck of Object.values(board.decks)) deck.reverse();
  assert.deepEqual(score(sim.prepareDecision(board,2).input),mixed);
  for (const d of [1,3]) {
    const other = sim.prepareDecision(board,d).input;
    assert.deepEqual(await masked(other),await released(other));
  }
});

test("fresh paired schedule, single L2 baseline and development-only selection",()=>{
  const stage = schedule(false);
  assert.equal(checkSeeds(stage.config).shuffles,48);
  assert.equal(stage.jobs.length,6912);
  assert.equal(stage.jobs.filter(j=>j.high===2).length,432);
  const keys = new Set(stage.jobs.map(j=>[j.seed,j.high,j.n,j.seat,j.percent,j.masked].join("/")));
  assert.equal(keys.size,stage.jobs.length);
  const rows = stage.jobs.map(job=>({job,peakRssKiB:1,on:{moves:[job.masked?"off":"on"],ms:[1],
    winner:job.masked ? (job.seat+1)%job.n : job.seat}}));
  assert.equal(report(stage,rows.slice(1)).recommendation,undefined);
  assert.throws(()=>report(stage,[rows[0],rows[0]]));
  const r = report(stage,rows);
  assert.equal(r.quality,"NOT RUN");
  assert.equal(r.candidates.length,5);
  assert.deepEqual(r.recommendation.percentBySize,{2:20,3:20,4:20});
  assert.equal(r.recommendation.gain,1);
  assert.doesNotMatch(summary(r),/undefined|NaN/);
  for (const c of r.candidates) for (const t of c.tables) {
    assert.equal(t.visibility.changed,48*t.n);
    assert.ok(t.pairs.every(p=>p.games===48*t.n));
    t.passed = c.percent===0 || c.percent===20*t.n;
  }
  assert.deepEqual(selection(r.candidates).percentBySize,{2:40,3:60,4:80});
  for (const c of r.candidates) for (const t of c.tables) t.visibility.bySeed.fill(-1);
  assert.equal(selection(r.candidates),null);
  for (const c of r.candidates) for (const t of c.tables) {
    t.visibility.bySeed.fill(0);
    t.visibility.changed=0;
  }
  assert.equal(selection(r.candidates),null);
});

test("four-game development smoke resumes, verifies both views and never selects a model",t=>{
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"l3-adjust-"));
  t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
  const cli = (...args)=>execFileSync(process.execPath,[require.resolve("../training/l3-adjust/run.cjs"),
    "--smoke","--out",out,...args],{encoding:"utf8",stdio:"pipe",timeout:120000});
  const read = file=>JSON.parse(fs.readFileSync(path.join(out,file)));
  assert.match(cli("--workers","1","--max-jobs","1"),/paused 1 NOT RUN/);
  assert.match(cli("--workers","2"),/complete 4 NOT RUN/);
  assert.match(cli("--verify"),/complete 4 NOT RUN/);
  assert.equal(read("handoff/RESULTS.json").recommendation,undefined);
  assert.ok(read("handoff/MANIFEST.json").spec.sources["training/l3-adjust/candidate.js"]);
  const saved = read("checkpoints/2.json");
  assert.equal(saved.row.job.masked,true);
  saved.row.job.masked=false;
  fs.writeFileSync(path.join(out,"checkpoints/2.json"),JSON.stringify(saved));
  assert.throws(()=>cli("--workers","1"),/损坏的断点/);
});
