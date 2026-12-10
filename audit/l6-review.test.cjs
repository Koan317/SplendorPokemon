const test=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const os=require("node:os");
const path=require("node:path");
const {gunzipSync}=require("node:zlib");
const {execFileSync}=require("node:child_process");
const sim=require("../game.simulation.cjs");
const {compare}=require("../training/l6-review/ledger.cjs");
const {trace,replay}=require("../training/l6-review/replay.cjs");
const {estimates}=require("../training/l6-diagnostic/position.cjs");
const {fixedReview}=require("../training/l6-review/fixed.cjs");
const {fixedStats}=require("../training/l6-review/report.cjs");

test("separates ranking, calibration, equal terminal outcomes and new mistakes",()=>{
  const y=[1,0,0], ids=["buy:x","take3:0","reserve:x"];
  const metric=(a,b)=>compare(a,b,y,ids);
  const corrected=metric([0.3,0.6,0.3],[0.6,0.3,0.3]);
  assert.equal(corrected.category,"corrected");
  assert.equal(corrected.ten.inverted,1);assert.equal(corrected.ten.scoreTies,1);
  assert.equal(corrected.ten.labelTies,1);assert.equal(corrected.gain,1);
  assert.equal(metric([1,0,0],[0,1,0]).category,"introduced");
  assert.equal(metric([0,1,0],[0,0,1]).category,"persistent");
  assert.equal(metric([1,0,0],[1,0,0]).category,"bothCorrect");
  assert.equal(compare([0.1],[0.9],[0.5],["end"]).category,"indistinguishable");
  assert.ok(Math.abs(compare([0.5],[0.9],[0.5],["end"]).ten.brier-0.25)<1e-12);
});

test("case evidence replays horizon scores, feature snapshots and the official winner",()=>{
  const seed=103,seat=0,n=2,b=sim.createSimulation(n,seed);
  const id=sim.enumerateActions(b)[0].id;
  const branch=trace(b,seat,id), scores=estimates(b,id,seat);
  const record={seed,seat,n,step:0,phase:0,slate:[id],sourceLabels:[Number(branch.winner===seat)],sourceScores:[scores],
    observations:{l4:{source:{id10:id,id20:id,bestId:id}}}};
  const c=replay({split:"cases",category:"fixture"},record);
  assert.equal(c.branches[0].ten.score,scores.l4d10);
  assert.equal(c.branches[0].twenty.score,scores.l4d20);
  assert.deepEqual(c.branches[0].events.at(-1).state.ranking[0].seat,branch.winner);
});

test("early termination does not trigger a replacement for the scheduled position",async()=>{
  const r=await fixedReview({index:0,split:"fixed",n:3,seed:907,seat:0,round:601,phase:2,k:1,worldStart:0xd0000000});
  assert.equal(r.primary.status,"unreached");assert.ok(r.endRound<601);
  const g=fixedStats([r]).all;
  assert.equal(g.primary.observed,0);assert.equal(g.primary.gap,null);
  assert.equal(g.primary.gapPerScheduledGame.mean,0);
});

test("one command freezes the fixed-time schedule before ledger completion, resumes and exports one package",t=>{
  const out=fs.mkdtempSync(path.join(os.tmpdir(),"splendor-review-"));
  t.after(()=>fs.rmSync(out,{recursive:true,force:true}));
  const run=(...args)=>execFileSync(process.execPath,[require.resolve("../training/l6-review/run.cjs"),
    "--smoke","--workers","2","--out",out,...args],{encoding:"utf8"});
  const file=name=>fs.readFileSync(path.join(out,"handoff",name));
  run("--max-jobs","1");
  const manifest=file("MANIFEST.json");
  const schedule=JSON.parse(manifest).config.jobs.filter(j=>j.split==="fixed");
  assert.equal(schedule.length,1);assert.equal(schedule[0].round,2);
  assert.equal(JSON.parse(file("RESULTS.json")).status,"paused");
  run();
  const result=JSON.parse(file("RESULTS.json"));
  assert.equal(result.status,"complete");assert.equal(result.completed,5);
  assert.deepEqual(file("MANIFEST.json"),manifest);
  const rows=gunzipSync(file("POSITIONS.jsonl.gz")).toString().trim().split("\n").map(JSON.parse);
  const r=rows.find(x=>x.split==="fixed");
  assert.equal(r.primary.status,"compared");
  assert.equal(r.primary.sampledGain,r.primary.validation.reduce((sum,[a,b])=>sum+Number(b[0]===r.seat)-Number(a[0]===r.seat),0)/r.k);
  assert.equal(result.stats.ledger["l4/public/2/all"].observations,1);
  assert.ok(fs.existsSync(path.join(out,"RETURN.tar.gz")));
  run();
  assert.deepEqual(JSON.parse(file("RESULTS.json")),result);
});
