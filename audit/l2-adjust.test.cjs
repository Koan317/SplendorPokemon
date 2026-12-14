const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const sim = require("../game.simulation.cjs");
const {createAdjustedL2} = require("../training/l2-adjust/candidate.js");
const {scorerFor} = require("../training/l2-adjust/game.cjs");
const frozen = require("../training/l3-adjust/game.cjs");
const {schedule,checkSeeds,report,summary,selection} = require("../training/l2-adjust/run.cjs");

test("round every L2 probability before exact ties, without changing order or original scores",async()=>{
  const input = sim.prepareDecision(sim.createSimulation(2,317),1).input;
  const raw = input.actions.map(({id},i)=>({id,value:i===0?.501:i===2?.504:0}));
  const adjusted = createAdjustedL2(()=>raw,100);
  const scores = adjusted(input);
  assert.deepEqual(Array.from(scores,s=>s.id),Array.from(input.actions,a=>a.id));
  assert.deepEqual(Array.from(scores.slice(0,3),s=>s.value),[.5,0,.5]);
  assert.equal((await sim.decideGameAction(input,adjusted)).action.id,raw[0].id);
  assert.equal((await sim.decideGameAction(input,createAdjustedL2(()=>raw,0))).action.id,raw[2].id);
  assert.throws(()=>createAdjustedL2(()=>raw,13),/step/);
  assert.throws(()=>createAdjustedL2(()=>raw.slice(1),100)(input),/Missing/);
  assert.throws(()=>createAdjustedL2(()=>raw.slice().reverse(),100)(input),/Invalid/);
  assert.throws(()=>adjusted({...input,difficulty:2}),/L2/);
});

test("only playing L2 changes, frozen L3 retains full precision in both views",async()=>{
  for (const n of [2,3,4]) {
    const board = sim.createSimulation(n,317);
    const percent = {2:80,3:75,4:60}[n];
    const l2 = sim.prepareDecision(board,1).input;
    const original = await frozen.scorerFor({percent})(l2);
    assert.deepEqual(await scorerFor({percent,stepBP:0})(l2),original);
    const adjusted = await scorerFor({percent,stepBP:400})(l2);
    if (n===4) assert.deepEqual(adjusted,original);
    else assert.notDeepEqual(adjusted,original);
    for (const difficulty of [2,3]) for (const masked of [true,false]) {
      const input = sim.prepareDecision(board,difficulty).input;
      const job = {percent,masked,stepBP:400};
      assert.deepEqual(await scorerFor(job)(input),await frozen.scorerFor(job)(input));
    }
  }
});

test("paired fresh schedule shares L4, requires both sizes and lower L2 wins, then minimizes spread and step",()=>{
  const stage = schedule(false);
  const {jobs,config} = stage;
  assert.equal(checkSeeds(config).shuffles,48);
  assert.equal(jobs.length,4560);
  assert.equal(jobs.filter(j=>j.high===4).length,240);
  assert.ok(jobs.every(j=>j.percent===({2:80,3:75})[j.n] && j.seat<j.n));
  assert.equal(new Set(jobs.map(j=>[j.seed,j.high,j.n,j.seat,j.stepBP,j.masked].join("/"))).size,jobs.length);
  const rows = jobs.map(job=>{
    const i = config.seeds.adjacent.indexOf(job.seed);
    const limit = job.high!==2 ? 36 : job.stepBP===0 ? 46 : job.stepBP>=25*job.n ? 36 : 39;
    return {job,peakRssKiB:1,on:{moves:[job.masked?"off":"on"],ms:[1],
      winner:i<limit && !job.masked ? job.seat : (job.seat+1)%job.n}};
  });
  assert.equal(report(stage,rows.slice(1)).recommendation,undefined);
  assert.throws(()=>report(stage,[rows[0],rows[0]]));
  const result = report(stage,rows);
  assert.equal(result.quality,"NOT RUN");
  assert.deepEqual(result.recommendation.stepBySize,{2:50,3:100});
  assert.doesNotMatch(summary(result),/undefined|NaN/);
  assert.equal(result.tables.length,12);
  for (const t of result.tables) {
    assert.equal(t.visibility.gain,.75);
    assert.ok(t.pairs.every(p=>p.games===48*t.n));
    if (t.n===3 && t.stepBP) t.passed=false;
  }
  assert.equal(selection(result.tables),null);
  for (const t of result.tables) {
    t.passed=true;
    t.pairs[0].wins=36*t.n;
  }
  assert.equal(selection(result.tables),null);
});

test("six-game smoke resumes, verifies both scorer sources, never selects",t=>{
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"l2-adjust-"));
  t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
  const cli = (...args)=>execFileSync(process.execPath,[require.resolve("../training/l2-adjust/run.cjs"),
    "--smoke","--out",out,...args],{encoding:"utf8",stdio:"pipe",timeout:120000});
  const read = file=>JSON.parse(fs.readFileSync(path.join(out,"handoff",file)));
  assert.match(cli("--workers","1","--max-jobs","1"),/paused 1 NOT RUN/);
  assert.match(cli("--workers","2"),/complete 6 NOT RUN/);
  assert.match(cli("--verify"),/complete 6 NOT RUN/);
  assert.equal(read("RESULTS.json").recommendation,undefined);
  const {sources} = read("MANIFEST.json").spec;
  for (const n of [2,3]) assert.ok(sources["training/l"+n+"-adjust/candidate.js"]);
});
