const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const sim = require("../game.simulation.cjs");
const {schedule,plan,verify} = require("../training/l6-late/run.cjs");
const {arms,opponents,reply,inspect,once,checkDiagnostic} = require("../training/l6-late/worker.cjs");
const {summary,verdict} = require("../training/l6-late/report.cjs");
const timing = require("../training/l6-timing/game.cjs");

test("locked holdout uses new mirrored shuffles, separate RNG streams and no opening selection",()=>{
  const {config} = plan(false).identity;
  assert.equal(config.jobs.length,512);
  assert.equal(config.threshold,12);
  assert.equal(config.mctsVisits,128);
  assert.deepEqual(config.arms,["frozen","late","fixed"]);
  assert.deepEqual(config.replies,["L3","L4","R4+"]);
  assert.deepEqual(opponents.filter(k=>config.replies.includes(k)),["L4"]);
  const used = new Set(require("../training/l6-timing/run.cjs").schedule(false).map(j=>j.seed));
  for (const j of schedule(true)) used.add(j.seed);
  for (let i=0;i<512;i+=2) {
    const [a,b] = config.jobs.slice(i,i+2);
    assert.deepEqual([a.seat,b.seat],[0,1]);
    assert.deepEqual([a.seed,a.opponent,a.replySeed],[b.seed,b.opponent,b.replySeed]);
    for (const v of [a.seed,a.replySeed,a.rng,b.rng]) {
      assert.ok(!used.has(v));
      used.add(v);
    }
  }
});

test("off-model opponents are legal and use no control RNG or future match results",async()=>{
  for (const job of schedule(true).slice(2)) {
    const b = sim.createSimulation(2,job.seed);
    const id = await reply(job,b,false);
    assert.ok(sim.enumerateActions(b).some(a=>a.id===id));
    assert.equal(await reply({...job,rng:42},b,false),id);
    assert.equal(b.history.length,0);
  }
});

test("loss diagnostic distinguishes unchanged decisions and first disagreement",async()=>{
  const job = schedule(true)[0], b = sim.createSimulation(2,job.seed);
  const [a,c] = sim.enumerateActions(b);
  const row = {...job,records:[{ids:[a.id,c.id],tables:[{winners:"10"},{winners:"00"},{winners:"11"}]}],
    results:{frozen:{moves:[a.id],winner:0},
      late:{moves:[c.id],winner:1,choices:[{id:c.id,method:"risk",ref:0,step:0}]},
      fixed:{moves:[c.id],choices:[{method:"fixed",step:0}]}}};
  const d = row.diagnostic = inspect(row);
  assert.deepEqual([d.change.step,d.change.oldVotes,d.change.votes,d.firstVotes],[0,1,2,2]);
  assert.throws(()=>checkDiagnostic(row));
  row.once = await once(job,[c.id],true);
  checkDiagnostic(row);
  row.once.winner=1-row.once.winner;
  assert.throws(()=>checkDiagnostic(row));
  const game = {moves:[a.id],choices:[],winner:0};
  const unchanged = inspect({...job,results:{frozen:game,late:game,fixed:game}});
  assert.equal(unchanged.change,null);
  assert.equal(unchanged.firstVotes,null);
});

test("replication, extra opponents, and matched compute have separate gates",()=>{
  const gain = ()=>({gain:{mean:.05,ci95:[.001,.10]}});
  const stats = Object.fromEntries(opponents.map(k=>[k,{comparable:true,vsFrozen:{late:gain()},vsFixed:gain()}]));
  assert.deepEqual(verdict(stats),{replicated:true,transfer:true,matched:true,vsFixed:true});
  stats.mcts.vsFrozen.late.gain.ci95[0]=0;
  stats.L4.comparable=false;
  assert.deepEqual(verdict(stats),{replicated:true,transfer:false,matched:false,vsFixed:false});
  stats.L4.comparable=true;
  stats.L6.vsFixed.gain.mean=.049;
  assert.equal(verdict(stats).vsFixed,false);
});

test("one command resumes and replays all opponents, restores bad checkpoints and rechecks the tar alone",async t=>{
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"l6-late-"));
  t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
  const read = n=>fs.readFileSync(path.join(out,"handoff",n));
  const run = (...args)=>execFileSync(process.execPath,[require.resolve("../training/l6-late/run.cjs"),
    "--smoke","--workers","2","--out",out,...args],{timeout:180000});
  run("--max-jobs","2");
  assert.equal(verify(out,true),"paused");
  const file = n=>path.join(out,"checkpoints",n+".json"), saved = fs.readFileSync(file(0));
  fs.writeFileSync(file(1),"invalid");
  run();
  assert.equal(verify(out,true),"complete");
  assert.deepEqual(fs.readFileSync(file(0)),saved);
  assert.match(read("RUN.jsonl").toString(),/bad-checkpoint/);
  const rows = gunzipSync(read("POSITIONS.jsonl.gz")).toString().trimEnd().split("\n").map(JSON.parse);
  assert.equal(rows.length,4);
  const {stats} = JSON.parse(read("RESULTS.json"));
  assert.doesNotMatch(summary("complete","",rows,4,stats,false),/undefined|NaN/);
  assert.match(read("SUMMARY.md").toString(),/冒烟/);
  for (const r of rows) {
    assert.equal(r.selected,"late");
    assert.deepEqual(Object.keys(r.results),arms);
    await timing.check(r,true,arms);
    checkDiagnostic(r);
    const c = r.results.fixed.choices.find(x=>x.method==="fixed");
    if (c) {
      const b = sim.createSimulation(2,r.seed);
      for (const id of r.results.fixed.moves.slice(0,c.step)) sim.applyGameAction(b,id);
      assert.equal(timing.control(b,c.allowance,c.rng,c.visits).id,c.id);
    }
  }
  assert.ok(rows.some(r=>r.records.length));
  const mirror = path.join(out,"mirror");
  fs.mkdirSync(mirror);
  fs.copyFileSync(path.join(out,"RETURN.tar.gz"),path.join(mirror,"RETURN.tar.gz"));
  assert.equal(verify(mirror,true),"complete");
  assert.throws(()=>verify(mirror,false));
  fs.appendFileSync(path.join(out,"handoff","SUMMARY.md"),"x");
  assert.throws(()=>verify(out,true));
});
