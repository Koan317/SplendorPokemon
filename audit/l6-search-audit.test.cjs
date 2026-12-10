const test=require("node:test");
const assert=require("node:assert/strict");
const os=require("node:os");
const path=require("node:path");
const fs=require("node:fs");
const {gunzipSync}=require("node:zlib");
const {execFileSync}=require("node:child_process");
const sim=require("../game.simulation.cjs");
const {classify}=require("../training/l6-search-audit/inspect.cjs");
const {stateKey,createProfile}=require("../training/l6-search-audit/profile.cjs");
const {plan}=require("../training/l6-search-audit/plan.cjs");
const {describe,summarize}=require("../training/l6-search-audit/report.cjs");
const {hash}=require("../training/l4-oracle/protocol.cjs");

test("known excluded wins, unknown slate and recoverable errors have separate denominators",()=>{
  const actions=[1,null,0,1].map((winner,i)=>({winner,id:String(i)}));
  const probe=(slate,pick)=>classify(actions,slate,pick,0);
  assert.ok(probe(["0","3"],"3").allWinsExcluded);
  const uncertain=probe(["0","1"],"0");
  assert.equal(uncertain.allWinsExcluded,false);assert.equal(uncertain.exclusionUnresolved,true);
  const missed=probe(["0","2"],"0"),correct=probe(["0","2"],"2");
  assert.equal(missed.canRescue,true);assert.equal(correct.canSpoil,true);
  const table=describe([missed,missed,correct].map(coverage=>({coverage,seed:3})));
  assert.deepEqual([table.mixed,table.mixedSeeds,table.rescueSeeds,table.spoilSeeds],[3,1,1,1]);
});
test("rule-state key preserves deck order and turn rights; identical horizons count within root only",()=>{
  const b=sim.createSimulation(2,7),c=structuredClone(b);
  c.history=[{id:"different history"}];c.revision++;
  assert.equal(stateKey(b),stateKey(c));
  const deck=Object.values(c.decks).find(cards=>cards.length>1);
  deck.reverse();assert.notEqual(stateKey(b),stateKey(c));
  deck.reverse();c.perTurn.evolved=true;assert.notEqual(stateKey(b),stateKey(c));
  c.perTurn.evolved=false;
  const p=createProfile();p.visit(b,4,0,1);p.visit(c,3,0,1);p.visit(c,4,0,1);
  assert.deepEqual(p.result(),{visits:3,terminal:0,uniqueStates:1,uniqueContexts:2,repeatedLiveContext:1});
});
test("formal plan schedules only old training trajectories, profiles selected in advance",()=>{
  const {tasks,identity}=plan(false);
  assert.equal(tasks.length,192);
  assert.equal(new Set(tasks.map(t=>t.job.seed)).size,128);
  assert.equal(tasks.filter(t=>t.extendEarlier).length,64);
  assert.equal(tasks.reduce((s,t)=>s+t.profileSteps.length,0),32);
  assert.deepEqual(identity.config.jobs.map(t=>t.index),Array.from({length:192},(_,i)=>i));
});
test("tiny archived replay and capped earlier proof resume into a reproducible handoff",t=>{
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),"l6-search-audit-"));
  t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));
  const run=(...extra)=>execFileSync(process.execPath,[require.resolve("../training/l6-search-audit/run.cjs"),
    "--smoke","--workers","1","--out",dir,...extra]);
  const read=f=>fs.readFileSync(path.join(dir,"handoff",f));
  run("--max-jobs","1");assert.equal(JSON.parse(read("RESULTS.json")).status,"paused");
  const first=fs.readFileSync(path.join(dir,"checkpoints","0.json"));
  run();const result=JSON.parse(read("RESULTS.json")),raw=read("POSITIONS.jsonl.gz");
  const rows=gunzipSync(raw).toString().trim().split("\n").map(JSON.parse);
  assert.equal(result.status,"complete");assert.equal(result.completed,2);
  assert.deepEqual(fs.readFileSync(path.join(dir,"checkpoints","0.json")),first);
  assert.equal(hash(raw),result.positionsSha256);
  assert.deepEqual(summarize("inventory",rows),result.stats.inventory);
  const positions=rows.flatMap(r=>r.positions),earlier=positions.find(p=>p.phase==="earlier");
  assert.ok(earlier && earlier.visited<=8 && earlier.profile.visits===earlier.visited);
  assert.ok(positions.some(p=>p.phase==="final"&&p.profile && p.actions.some(a=>a.winner!==null)));
  assert.equal(JSON.parse(read("ROOTS.json")).roots.length,positions.length);
  assert.ok(fs.existsSync(path.join(dir,"RETURN.tar.gz")));
});
