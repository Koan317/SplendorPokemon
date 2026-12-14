const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const sim = require("../game.simulation.cjs");
const {createAdjustedL3} = require("../training/l3-adjust/candidate.js");
const {scorerFor,models} = require("../training/l3-adjust/game.cjs");
const {schedule,checkSeeds,report,summary,selection} = require("../training/l3-adjust/run.cjs");
const three = require("../training/l3-adjust/three.cjs");
const formal = require("../training/l3-adjust/formal.cjs");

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

test("control matches the original model, masked arm hides rivals and neither arm reads hidden order",async()=>{
  const board = sim.createSimulation(4,817258);
  const input = sim.prepareDecision(board,2).input;
  const released = sim.createGameScorer(sim.publishedModelPaths,file=>require("../"+file));
  assert.deepEqual(scorerFor({percent:0})(input),sim.createValueScorer(models.l3,2)(input));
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

test("published L3 switches frozen v2 weights by table size, including after a failed L2 load",async()=>{
  const paths = sim.publishedModelPaths;
  let l2Loads = 0;
  const score = sim.createGameScorer(paths,file=>{
    if (file===paths[1] && ++l2Loads===1) throw Error("unavailable");
    return require("../"+file);
  });
  const first = sim.prepareDecision(sim.createSimulation(2,317),2).input;
  const fallback = await sim.decideGameAction(first,score);
  assert.equal(fallback.reason,"policy-error");
  assert.equal(fallback.action.id,first.actions[0].id);
  for (const n of [2,3,4,2]) {
    const b = sim.createSimulation(n,317);
    sim.applyGameAction(b,"take2:0");
    sim.applyGameAction(b,"end");
    const input = sim.prepareDecision(b,2).input;
    const expected = scorerFor({percent:({2:80,3:75,4:60})[n]})(input);
    const [scores,simple] = await Promise.all([score(input),score(sim.prepareDecision(b,1).input)]);
    assert.equal(JSON.stringify(scores),JSON.stringify(expected));
    assert.deepEqual(simple,sim.createValueScorer(models.l2,1)(sim.prepareDecision(b,1).input));
    for (const deck of Object.values(b.decks)) deck.reverse();
    assert.deepEqual(await score(sim.prepareDecision(b,2).input),scores);
  }
  assert.equal(l2Loads,2);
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

test("three-seat extension locks the parent shuffles, baselines and all 1296 jobs",()=>{
  const {jobs,config} = three.schedule(false);
  assert.deepEqual(config.seeds,schedule(false).config.seeds);
  assert.equal(three.checkSeeds(config).shuffles,48);
  assert.equal(config.reference.baseline.wins,121);
  assert.equal(config.reference.baseline.games,144);
  assert.deepEqual(config.reference.frozen.map(t=>[t.n,t.percent]),[[2,80],[4,60]]);
  const keys = new Set(jobs.map(j=>[j.seed,j.n,j.seat,j.percent,j.high,j.masked].join("/")));
  assert.equal(jobs.length,1296);
  assert.equal(keys.size,jobs.length);
  for (const seed of config.seeds.adjacent) for (const seat of [0,1,2]) for (const share of [65,70,75]) {
    for (const suffix of ["3/false","3/true","4/false"]) {
      assert.ok(keys.has([seed,3,seat,share,suffix].join("/")));
    }
  }
});

test("three-seat screening holds the other tables fixed and stops without a qualifying share",()=>{
  const stage = three.schedule(false);
  const rows = stage.jobs.map(job=>({job,peakRssKiB:1,on:{moves:[job.masked?"off":"on"],ms:[1],
    winner:(job.seat+1)%3}}));
  const result = ()=>three.report(stage,rows);
  const setWins = (percent,high,wins)=>{
    const group = rows.filter(r=>r.job.percent===percent && r.job.high===high && !r.job.masked);
    group.forEach(({on,job},i)=>{on.winner=i<wins ? job.seat : (job.seat+1)%3;});
  };
  for (const share of [65,70,75]) {
    setWins(share,3,99);
    setWins(share,4,121);
  }
  assert.equal(three.report(stage,rows.slice(1)).recommendation,undefined);
  assert.equal(result().recommendation,null); // 22 wins apart exceeds 15 pp.
  setWins(65,3,100);
  assert.equal(result().recommendation.percentBySize[3],65); // 21 wins apart.
  for (const share of [70,75]) setWins(share,3,117);
  const r = result();
  assert.equal(r.quality,"NOT RUN");
  assert.equal(r.games,1296);
  assert.deepEqual(r.recommendation.percentBySize,{2:80,3:70,4:60});
  assert.equal(r.recommendation.worstSpread,9/96);
  assert.match(three.summary(r),/80%、70%、60%/);
  for (const row of rows) row.on.moves=["same"];
  assert.equal(result().recommendation,null);
});

test("three-seat smoke uses a separate directory and resumes to a verified development archive",t=>{
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"l3-three-"));
  t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
  const cli = (...args)=>execFileSync(process.execPath,[require.resolve("../training/l3-adjust/three.cjs"),
    "--smoke","--out",out,...args],{encoding:"utf8",stdio:"pipe",timeout:120000});
  assert.match(cli("--workers","1","--max-jobs","1"),/paused 1 NOT RUN/);
  assert.match(cli("--workers","2"),/complete 3 NOT RUN/);
  assert.match(cli("--verify"),/complete 3 NOT RUN/);
  const read = name=>JSON.parse(fs.readFileSync(path.join(out,"handoff",name)));
  assert.equal(read("RESULTS.json").recommendation,undefined);
  const {spec} = read("MANIFEST.json");
  assert.equal(spec.config.reference.frozen.length,2);
  assert.deepEqual(spec.snapshots,spec.config.reference.snapshots);
  assert.ok(spec.sources["training/l3-adjust/three-reference.json"]);
});

test("retest freezes the selected shares and reuses only the first 64 new rotations for P4",()=>{
  const stage = formal.schedule(false);
  const {jobs,config} = stage;
  assert.equal(formal.checkSeeds(config).shuffles,128);
  assert.deepEqual(config.percentBySize,{2:80,3:75,4:60});
  assert.equal(jobs.length,4224);
  const byKind = kind=>jobs.filter(j=>j.kind===kind);
  assert.equal(byKind("adjacent").length,3456);
  assert.equal(byKind("masked").length,576);
  assert.equal(byKind("prediction").length,192);
  const keys = new Set(jobs.map(j=>[j.kind,j.seed,j.n,j.high,j.seat].join("/")));
  assert.equal(keys.size,jobs.length);
  for (const [i,j] of jobs.entries()) {
    assert.equal(j.index,i);
    assert.equal(j.percent,config.percentBySize[j.n]);
    const paired = config.seeds.adjacent.slice(0,64).includes(j.seed);
    if (j.kind!=="adjacent") assert.ok(paired);
    if (j.kind==="prediction") continue;
    assert.equal(j.masked,j.kind==="masked");
    assert.equal(j.timed,paired && j.high===3 && !j.masked);
    if (j.timed) assert.ok(keys.has(["masked",j.seed,j.n,3,j.seat].join("/")));
  }
  const synthetic = jobs.map(job=>({job,on:{moves:["end"],ms:[1],winner:0}}));
  assert.equal(formal.report(stage,synthetic.slice(1)).quality,"NOT RUN");
  assert.throws(()=>formal.report(stage,[synthetic[0],synthetic[0]]));
});

test("paired information gain weights table sizes equally, and all original gates are mandatory",()=>{
  const {config,jobs} = formal.schedule(false);
  const rows = jobs.filter(j=>j.timed || j.masked).map(job=>({job,on:{
    winner:job.masked ? (job.seat+1)%job.n : job.seat,moves:[job.masked?"off":"on"]
  }}));
  const visibility = formal.visibilityReport(config,rows);
  assert.equal(visibility.gain,1);
  for (const {job,on} of rows) {
    if (job.n===4) on.winner=job.masked ? job.seat : (job.seat+1)%4;
    if (job.n===3) on.winner=job.seat;
  }
  const equal = formal.visibilityReport(config,rows);
  assert.equal(equal.gain,0);
  assert.deepEqual(equal.ci95,[0,0]);
  const r = {visibility:equal,tables:[{uniform:true,pairs:[{passed:true}]}],
    prediction:{model:{loss:.5,brier:.19,ece:.06},chance:{loss:.6,brier:.2}},latency:{p95Ms:5}};
  const checks = ()=>formal.gates(config,r);
  assert.ok(Object.values(checks()).every(Boolean));
  r.prediction.model.loss=.6;
  assert.equal(checks().prediction,false);
  r.prediction.model.loss=.5;
  r.prediction.model.brier=.2;
  assert.equal(checks().prediction,false);
  r.prediction.model.brier=.19;
  r.prediction.model.ece=.06001;
  r.latency.p95Ms=5.001;
  r.visibility.gain=-.0001;
  r.tables[0].uniform=false;
  r.tables[0].pairs[0].passed=false;
  assert.ok(Object.values(checks()).every(x=>!x));
});

test("retest smoke replays prediction labels, verifies masked matches and rejects missing L3 times",t=>{
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"l3-formal-"));
  t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
  const cli = (...args)=>execFileSync(process.execPath,[require.resolve("../training/l3-adjust/formal.cjs"),
    "--smoke","--out",out,...args],{encoding:"utf8",stdio:"pipe",timeout:120000});
  const read = file=>JSON.parse(fs.readFileSync(path.join(out,file)));
  assert.match(cli("--workers","1","--max-jobs","2"),/paused 2 NOT RUN/);
  assert.match(cli("--workers","2"),/complete 5 NOT RUN/);
  assert.match(cli("--verify"),/complete 5 NOT RUN/);
  const r = read("handoff/RESULTS.json");
  assert.deepEqual(r.counts,{adjacent:3,masked:1,prediction:1});
  assert.equal(r.gates,undefined);
  assert.ok(r.prediction.samples>0 && Number.isFinite(r.prediction.model.ece));
  const {validate} = require("../training/l3-adjust/formal-game.cjs");
  const {jobs} = formal.schedule(true);
  for (const job of jobs.filter(j=>j.timed || j.kind==="prediction")) {
    const {row} = read("checkpoints/"+job.index+".json");
    validate(row,job);
    if (job.timed) row.scoreMs.pop();
    else row.on.winner=(row.on.winner+1)%job.n;
    assert.throws(()=>validate(row,job));
  }
});
