const test=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const os=require("node:os");
const {gunzipSync}=require("node:zlib");
const {execFileSync}=require("node:child_process");
const sim=require("../game.simulation.cjs");
const {rankedActions,evaluateBranch,createTeacher}=require("../training/l6-search.cjs");
const model=require("../training/l6-local/model.json");
const {sampleWorld}=require("../training/l6-public-student.cjs");
const {estimates,inspectDecks}=require("../training/l6-diagnostic/position.cjs");
const {estimate}=require("../training/l6-diagnostic/statistics.cjs");

test("true-order ten-step reference agrees with the fixed four-candidate L6",()=>{
  const game=sim.createSimulation(4,135), ids=Array.from(rankedActions(game)).slice(0,4);
  const values=ids.map(id=>estimates(game,id,0).l3d10);
  assert.deepEqual(values,ids.map(id=>evaluateBranch(game,id,model.weights).value));
  assert.equal(ids[values.indexOf(Math.max(...values))],createTeacher(model,4)(game));
  const input=sim.prepareDecision(game,3).input, world=sampleWorld(input,131);
  inspectDecks(game,world,input);
  world.decks.lv1[0]=world.decks.lv1[1];
  assert.throws(()=>inspectDecks(game,world,input));
});

test("uncertainty resamples source shuffles while weighting observed positions",()=>{
  const rows=[{seed:1,v:1},{seed:1,v:1},{seed:2,v:-1}];
  const r=estimate(rows,x=>x.v);
  assert.deepEqual(r,{positions:3,seeds:2,mean:1/3,ci95:[-1,1]});
  assert.equal(estimate(rows.slice(0,2),x=>x.v).ci95,null);
});

test("tiny archived-label and fresh jobs resume into one reproducible handoff",t=>{
  const out=fs.mkdtempSync(path.join(os.tmpdir(),"splendor-l6-diag-"));
  t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
  const run=(...args)=>execFileSync(process.execPath,[require.resolve("../training/l6-diagnostic/run.cjs"),
    "--smoke","--workers","1","--out",out,...args],{encoding:"utf8"});
  const read=name=>fs.readFileSync(path.join(out,"handoff",name));
  run("--max-jobs","1");
  assert.equal(JSON.parse(read("RESULTS.json")).status,"paused");
  run();
  const result=JSON.parse(read("RESULTS.json"));
  assert.equal(result.status,"complete");assert.equal(result.completed,2);
  const rows=gunzipSync(read("POSITIONS.jsonl.gz")).toString().trim().split("\n").map(JSON.parse);
  for (const r of rows) {
    assert.equal(r.scopes.l6.length,Math.min(4,r.ids.length));
    const s=result.stats[r.split][r.n].all;
    for (const [name,i] of Object.entries(r.choices)) {
      const expected=r.validation.reduce((sum,w)=>sum+Number(w[r.indices.indexOf(i)][0]===r.seat)-Number(w[0][0]===r.seat),0);
      assert.equal(s.gain[name].netWins,expected);
    }
    assert.equal(s.restrictionLoss.all.mean,0);
    assert.equal(s.gain.reference.original.mean,0);
  }
  assert.ok(Object.keys(rows[0].priorGaps).length);
  assert.equal(Object.keys(rows[1].priorGaps).length,0);
  fs.writeFileSync(path.join(out,"checkpoints","1.json"),"interrupted");
  run();
  assert.deepEqual(JSON.parse(read("RESULTS.json")),result);
  assert.match(read("RUN.jsonl").toString(),/bad-checkpoint/);
});
