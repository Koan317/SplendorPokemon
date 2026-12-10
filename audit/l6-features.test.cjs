const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const sim = require("../game.simulation.cjs");
const {encode,names,target} = require("../training/l6-features/encoder.cjs");
const {metrics,predict} = require("../training/l6-features/models.cjs");
const {data} = require("../training/l6-features/positions.cjs");
const {hash} = require("../training/l4-oracle/protocol.cjs");

test("public inputs, wild resource accounting and legal first-base evolution",()=>{
  const b=sim.createSimulation(2,18), p=b.players[0];
  const card={...b.market.slotsByLevel[1][0],point:4,cost:[{ball_color:0,number:4},{ball_color:5,number:1}]};
  b.market.slotsByLevel={1:[card]};
  p.tokens=[1,0,0,0,0,1];
  const base=(id,point,amount)=>({...card,id,point,evolution:{name:card.name,cost:{ball_color:0,number:amount}},
    reward:{ball_color:0,number:1}});
  p.hand=[base("first",2,4),base("second",0,1)];
  const bonus=[2,0,0,0,0,0];
  const gap=target(card.cost,4,p,bonus);
  assert.deepEqual(gap,[1,4,1,1,0,0,0,0,0]);
  assert.equal(sim.canAfford(p,card),false);
  const x=encode(b,0);
  assert.deepEqual(x.action,[0,0,0,1,2,1]);
  assert.equal(x.gap[names.gap.indexOf("evolution.gain")],2);
  p.tokens[5]++;
  assert.equal(sim.canAfford(p,card),true);
  assert.equal(encode(b,0).gap[names.gap.indexOf("capture.distance")],0);
  b.perTurn.evolved=true;
  assert.deepEqual(encode(b,0).action,[1,4,1,0,0,0]);
  b.perTurn.primaryAction="buy";
  assert.deepEqual(encode(b,0).action,[0,0,0,0,0,0]);
  assert.deepEqual(encode(b,1).action,[0,0,0,0,0,0]);
  const pub=sim.publicCounterfactualBoard(sim.prepareDecision(b,3).input);
  assert.deepEqual(encode(b,0),encode(pub,0));
  assert.deepEqual(encode(b,0),encode({...b,decks:null,history:null},0));
});
test("ranking excludes equal-outcome pairs, counts predicted ties and honors terminal labels",()=>{
  assert.deepEqual(metrics([0.5,0.5,0.5],[0,1,1]),{pick:0,win:0,loss:1,brier:0.25,correct:0,ties:2,pairs:2});
  assert.equal(predict({}, {known:0}),0);
});
test("rehydrate a sampled world and bind archive outcomes to the same four actions",async()=>{
  const {evaluate}=require("../training/l6-diagnostic/position.cjs");
  const {priorFor}=require("../training/l6-features/plan.cjs");
  const {evaluate:oracle}=require("../training/l4-oracle/position.cjs");
  const job={index:0,seed:1051,n:2,seat:0,stage:2,k:1,split:"development"};
  const o=await oracle({...job,rules:["full"],worlds:2,checkWorlds:1});
  const r=await evaluate({job,prior:o}), prior=priorFor(r,o,1);
  const row=await data(job,prior);
  assert.equal(row.worlds.length,2);
  assert.deepEqual(row.worlds[1].map(a=>a.y),prior.sampled[0].outcomes.map(([winner])=>Number(winner===job.seat)));
  prior.sampled[0].scores[0].l4d10=-1;
  await assert.rejects(data(job,prior),/Ten-step replay/);
});
test("pause, resume, reproduce both known aliases and archive the complete micro pipeline",t=>{
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),"l6-features-"));
  t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));
  const run=(...extra)=>execFileSync(process.execPath,[require.resolve("../training/l6-features/run.cjs"),
    "--smoke","--workers","2","--out",dir,...extra]);
  const bytes=f=>fs.readFileSync(path.join(dir,"handoff",f));
  const json=f=>JSON.parse(bytes(f));
  run("--max-jobs","1");
  assert.equal(json("RESULTS.json").status,"paused");
  run();
  const result=json("RESULTS.json"),models=json("MODELS.json");
  assert.equal(result.status,"complete");
  assert.equal(models.models.length,8);
  assert.equal(models.selected,result.stats.fresh.selected);
  assert.equal(json("CASES.json").length,2);
  assert.deepEqual(result.stats.alias.map(c=>[c.seed,c.changed.base.length,c.changed.color.length,c.changed.gap.length]),
    [[1729078340,0,4,0],[2118290638,0,10,3]]);
  const raw=bytes("POSITIONS.jsonl.gz");
  assert.equal(hash(raw),result.positionsSha256);
  const rows=gunzipSync(raw).toString().trim().split("\n").map(JSON.parse);
  assert.ok(rows.some(r=>r.split==="latency" && r.samples.length===12));
  assert.ok(fs.existsSync(path.join(dir,"RETURN.tar.gz")));
  run();
  assert.deepEqual(json("RESULTS.json"),result);
});
