const test=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const os=require("node:os");
const path=require("node:path");
const {execFileSync}=require("node:child_process");
const {gunzipSync}=require("node:zlib");
const {examples,fitGrid,gate,features}=require("../training/l6-ranking/fit.cjs");
const {fixture,prepare,plan}=require("../training/l6-ranking/plan.cjs");
const {evaluate}=require("../training/l6-ranking/worker.cjs");
const {measure,summarize,summary}=require("../training/l6-ranking/report.cjs");
const {names}=require("../training/l6-features/encoder.cjs");
const {hash}=require("../training/l4-oracle/protocol.cjs");
const leaf=(v,y,known=null)=>({x:Object.fromEntries(Object.entries(names).map(([k,cols])=>[k,cols.map((_,j)=>j===1?v:0)])),
  y,known,scores:{matched10:0.5,original10:0.5}});
const near=(a,b)=>assert.ok(Math.abs(a-b)<1e-10);
test("equal root, world and pair weights; known terminal leaves have no pair gradient",()=>{
  const roots=[{worlds:[[leaf(1,1),leaf(0,0),leaf(0,0),leaf(0,0)],[leaf(4,1),leaf(0,0)]]},
    {worlds:[[leaf(8,1),leaf(0,0)],[leaf(9,1,1),leaf(0,0)]]}];
  const set=examples(roots,"base","pair");
  assert.equal(set.activeRoots,2);assert.equal(set.activeWorlds,3);
  const mass=v=>set.rows.filter(r=>r.x[1]===v).reduce((s,r)=>s+r.weight,0);
  near(mass(1),0.25);near(mass(4),0.25);near(mass(8),0.5);near(mass(9),0);
});
test("held-world outcomes grade the public pick without influencing it",()=>{
  const r={seed:9,publicScores:{pair:[0.6,0.4],matched10:[0.2,0.8]},held:[[0,1],[0,1],[1,0]]};
  const m=measure(r,"pair","matched10","public");
  assert.deepEqual([m.correct,m.pairs,m.rescued,m.lost,m.switched],[0,1,1,2,1]);
  near(m.regret,1/3);near(m.gain,-1/3);near(m.switchLoss,1/3);assert.equal(m.worseSwitches,1);
});
test("synthetic informative objective opens gate and both evaluation paths and timing agree on legal picks",async()=>{
  const src=fixture(),cfg=plan(true),models=cfg.tasks.find(t=>t.job.split==="development").historical;
  const lows=[leaf(-11,0),leaf(-10,1),leaf(-10,1),leaf(-10,1)];
  const highs=[leaf(10,0),leaf(10,0),leaf(10,0),leaf(11,1)];
  const train=[{worlds:[lows]},{worlds:[highs]}];
  const fits=cfg.tasks.filter(t=>t.job.split==="fit").map(t=>fitGrid(t.job,train,src.tune,t.fitting));
  assert.equal(gate(fits),"pair/base");
  const dev=await evaluate(prepare(cfg.tasks.find(t=>t.job.split==="development"),fits));
  assert.deepEqual(Object.keys(dev.models).length,Object.keys(models).length+4);
  for (const f of fits) {
    const wins=dev.positions.reduce((s,p)=>s+measure(p,f.key,"matched10","truth").wins,0);
    assert.equal(wins,f.wins);
  }
  const freshTask=cfg.tasks.find(t=>t.job.split==="fresh");
  const fresh=await evaluate(prepare(freshTask,[...fits,dev]));
  assert.equal(fresh.held.length,1);assert.equal(fresh.selection.length,1);
  assert.deepEqual(fresh.publicScores,fresh.selection[0]);
  assert.equal(fresh.truth[0].labels.length,fresh.ids.length);
  const latency=await evaluate(prepare(cfg.tasks.at(-1),[...fits,dev,fresh]));
  assert.equal(latency.samples.length,8);
  const stats={development:summarize("development",[dev]),fresh:summarize("fresh",[fresh]),latency:summarize("latency",[latency])};
  assert.ok(summary("complete","",[fresh],1,stats,false).includes("样本不足"));
  const cmp=stats.fresh.tables[2].truth["pair/base"].comparisons["point/base"];
  assert.equal(cmp.net,cmp.rescued-cmp.lost);
});
test("micro CLI resumes and exits before consuming any fresh seed on a tied objective",t=>{
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),"l6-ranking-"));
  t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));
  const run=(...extra)=>execFileSync(process.execPath,[require.resolve("../training/l6-ranking/run.cjs"),
    "--smoke","--workers","2","--out",dir,...extra]);
  const read=f=>fs.readFileSync(path.join(dir,"handoff",f));
  run("--max-jobs","1");assert.equal(JSON.parse(read("RESULTS.json")).status,"paused");
  run();const result=JSON.parse(read("RESULTS.json")),manifest=read("MANIFEST.json");
  assert.equal(result.status,"complete");assert.equal(result.completed,5);
  assert.equal(result.planned,5);assert.equal(result.stats.development.selected,null);
  assert.equal(result.stats.fresh,undefined);assert.equal(result.stats.fit.length,2*features.length);
  const details=read("POSITIONS.jsonl.gz");
  assert.equal(result.positionsSha256,hash(details));
  assert.ok(gunzipSync(details).toString().trim().split("\n").map(JSON.parse).every(r=>["fit","development"].includes(r.split)));
  assert.ok(fs.existsSync(path.join(dir,"RETURN.tar.gz")));
  run();assert.deepEqual(JSON.parse(read("RESULTS.json")),result);assert.deepEqual(read("MANIFEST.json"),manifest);
});
