const test=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const os=require("node:os");
const {gunzipSync}=require("node:zlib");
const {execFileSync}=require("node:child_process");
const {root,hash}=require("../training/l4-oracle/protocol.cjs");
const {plan}=require("../training/l6-stability/plan.cjs");
const {rootStats,summarize}=require("../training/l6-stability/report.cjs");
const slice=require("../training/l6-stability/development.json");

test("formal cohort and independent search seeds are fixed before evaluation",()=>{
  const {tasks,identity}=plan(false);
  assert.equal(identity.config.budget,32);assert.equal(tasks.length,16);
  assert.equal(new Set(tasks.map(t=>t.job.seed)).size,8);
  assert.equal(new Set(tasks.flatMap(t=>t.seeds)).size,512);
  for(const t of tasks) {
    assert.equal(t.seeds.length,32);assert.ok(!t.seeds.includes(t.prior.rng));
    assert.equal(t.job.split,"development");
  }
  assert.deepEqual(tasks,plan(false).tasks);
});
const source=path.join(root,"offline-results","l6-mcts-v1","handoff","POSITIONS.jsonl.gz");
test("included roots reproduce every eligible archived development probe", {skip:!fs.existsSync(source)},()=>{
  const raw=fs.readFileSync(source);
  assert.equal(hash(raw),slice.sourcePositions);
  const records=gunzipSync(raw).toString().trimEnd().split("\n")
    .filter(l=>/^\{"index":\d+,"split":"development",/.test(l)).map(JSON.parse)
    .filter(r=>r.budget===32 && r.pair.join("/")==="mcts/frozen");
  assert.deepEqual(records.map(r=>r.index),slice.roots.map(r=>r.index));
  for(const [i,r] of records.entries()) {
    const p=slice.roots[i],a=r.audit;
    assert.deepEqual(p.prefix,r.moves.slice(0,a.step).map(m=>m.id));
    assert.deepEqual([p.rng,p.seed,p.round,p.seat,p.id,p.y,p.baseline,p.baselineY,p.childrenHash],
      [r.moves[a.step].rng,r.seed,a.turn,a.seat,a.id,a.treeY,a.baseline,a.baselineY,hash(JSON.stringify(a.children))]);
  }
});
test("pair sensitivity separates changed choices with the same winner from actual flips",()=>{
  const trials=["a","a","b","c"].map(id=>({id,y:Number(id!=="c"),children:[{visits:2},{visits:2}]}));
  const row={seed:7,original:{id:"a",y:1},trials};
  const s=rootStats(row);
  assert.deepEqual([s.pairs,s.different,s.flips,s.changed,s.rescued,s.lost,s.ties],[6,5,3,2,0,1,4]);
  const report=summarize("development",[row,row,{...row,seed:8}]);
  assert.equal(report.disagreement.seeds,2);assert.equal(report.changedSameOutcome,6);
  assert.equal(report.outcomeFlip.mean,0.5);
});
test("tiny archived replay resumes and exports picks, fixed outcomes and reproducible evidence",t=>{
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),"l6-stability-"));
  t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));
  const run=(...extra)=>execFileSync(process.execPath,[require.resolve("../training/l6-stability/run.cjs"),
    "--smoke","--workers","1","--out",dir,...extra]);
  const read=n=>fs.readFileSync(path.join(dir,"handoff",n));
  run("--max-jobs","1");assert.equal(JSON.parse(read("RESULTS.json")).status,"paused");
  const saved=fs.readFileSync(path.join(dir,"checkpoints","0.json"));
  run();assert.deepEqual(saved,fs.readFileSync(path.join(dir,"checkpoints","0.json")));
  const result=JSON.parse(read("RESULTS.json")),raw=read("POSITIONS.jsonl.gz");
  assert.equal(result.status,"complete");assert.equal(result.completed,2);
  assert.equal(hash(raw),result.positionsSha256);
  const rows=gunzipSync(raw).toString().trimEnd().split("\n").map(JSON.parse);
  for(const row of rows) {
    assert.equal(row.trials.length,2);
    for(const trial of row.trials) {
      assert.equal(trial.y,row.labels[trial.id]);
      assert.equal(trial.children.reduce((s,c)=>s+c.visits,0),32);
    }
  }
  assert.deepEqual(summarize("development",rows),result.stats.development);
  assert.ok(fs.existsSync(path.join(dir,"RETURN.tar.gz")));
});
