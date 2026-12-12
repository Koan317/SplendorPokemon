const test = require("node:test"), assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const sim = require("../game.simulation.cjs");
const {weights,replies,select,cacheFor} = require("../training/l6-robust/policy.cjs");
const {selectCandidate,summary} = require("../training/l6-robust/report.cjs");
const {protocol,fresh,verify} = require("../training/l6-robust/run.cjs");
const {root} = require("../training/l4-oracle/protocol.cjs");

const slates = replies.map((reply,i)=>({reply,self:"L3",original:"a",options:[
  {id:"a",winner:i===0?0:1},{id:"b",winner:i===0?1:0},{id:"c",winner:1}]}));
const counts = {seen:10,L3:10,L4:0};

test("equal votes, strict worst outcome and bounded history weighting differ on the same board",()=>{
  assert.equal(select("mean",slates,0,counts),"b");
  assert.equal(select("worst",slates,0,counts),"a");
  assert.equal(select("risk",slates,0,counts),"a");
  assert.equal(select("risk",slates,0,{seen:0,L3:0,L4:0}),"b");
  assert.equal(select("worst",slates,1,counts),"c");
  assert.deepEqual(weights(counts),[34,14,12]);
  const wrong = structuredClone(slates);
  wrong[2].options.reverse();
  assert.throws(()=>select("mean",wrong,0,counts));
  assert.throws(()=>select("mean",[...slates.slice(0,2),{...slates[2],reply:"L6"}],0,counts));
});

test("archived slate 0 reused only on the matching prefix and reply",async()=>{
  const self = {moves:["end"],choices:[{ref:0,step:0}]};
  const cache = cacheFor({results:{self,joint:self},forecasts:[{...slates[0],step:0}]});
  assert.equal(await cache.get(null,[],"L3","L3"),0);
  assert.equal(await cache.get(null,[],"L3","L3"),0);
  assert.equal(cache.forecasts[0].archive,0);
  await assert.rejects(cache.get(null,["end"],"L3","L3"));
  await assert.rejects(cache.get(null,[],"L3","L4"));
  await assert.rejects(cache.get(null,[],"L3","L6"));
  assert.equal(cache.forecasts.length,1);
});

test("selection gates exclude the historical control, weak gains and negative opponent panels",()=>{
  const c = (mean,lo=.01)=>({gain:{mean,ci95:[lo,1]}});
  const pooled = {mean:c(.05),worst:c(.06),risk:c(.06),joint:c(1)};
  const by = {L3:{vsFrozen:pooled},L4:{vsFrozen:{...pooled}}};
  assert.equal(selectCandidate(pooled,by),"worst");
  by.L4.vsFrozen.worst=c(-.01);
  assert.equal(selectCandidate(pooled,by),"risk");
  pooled.risk=c(.1,0);
  assert.equal(selectCandidate(pooled,by),"mean");
  pooled.mean=c(.049);
  assert.equal(selectCandidate(pooled,by),null);
  const p = protocol(false);
  const rows = ["L3","L4"].flatMap(opponent=>[1,2].map(seed=>
    ({seed,opponent,seat:0,selected:null,missing:true,unchanged:1})));
  const d = p.summarize("development",rows);
  assert.equal(d.selected,null);
  assert.ok(p.stopAfter("development"));
  assert.match(summary("complete","",rows,4,{development:d},false),/没有动用新洗牌/);
  assert.throws(()=>p.summarize("transfer",[{selected:"risk"}]));
});

test("separate validation seeds, mirrored seats and no holdout opponent inside forecasts",()=>{
  const jobs = fresh(false), seeds = new Set(jobs.map(j=>j.seed));
  assert.equal(seeds.size,128);
  assert.equal(jobs.length,256);
  for (const j of fresh(true)) assert.ok(!seeds.has(j.seed));
  for (const seed of seeds) assert.deepEqual(jobs.filter(j=>j.seed===seed).map(j=>j.seat),[0,1]);
  assert.ok(!replies.includes("L6"));
});

const available = ["l6-routes-v1","l6-continuation-v1"].every(dir=>
  fs.existsSync(path.join(root,"offline-results",dir,"RETURN.tar.gz")));
test("four-job offline smoke resumes, reuses forecasts, locks one strategy and replays all arms",
  {skip:!available},t=>{
    const out = fs.mkdtempSync(path.join(os.tmpdir(),"robust-"));
    t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
    const read = n=>fs.readFileSync(path.join(out,"handoff",n));
    const run = (...args)=>execFileSync(process.execPath,[require.resolve("../training/l6-robust/run.cjs"),
      "--smoke","--workers","2","--out",out,...args],{timeout:180000});
    run("--max-jobs","2");
    assert.equal(verify(out,true),"paused");
    const checkpoint = fs.readFileSync(path.join(out,"checkpoints","0.json"));
    run();
    assert.equal(verify(out,true),"complete");
    assert.deepEqual(fs.readFileSync(path.join(out,"checkpoints","0.json")),checkpoint);
    assert.ok(fs.existsSync(path.join(out,"RETURN.tar.gz")));
    const rows = gunzipSync(read("POSITIONS.jsonl.gz")).toString().trimEnd().split("\n").map(JSON.parse);
    assert.equal(rows.length,4);
    for (const r of rows) {
      const dev = r.split==="development";
      assert.equal(r.selected,dev?null:"risk");
      assert.equal(r.forecasts.some(f=>f.archive!==undefined),dev);
      assert.ok(r.forecasts.every(f=>replies.includes(f.reply)));
      assert.equal(Object.keys(r.results).length,dev?5:3);
      for (const line of Object.values(r.results)) {
        const b = sim.createSimulation(2,r.seed);
        for (const id of [...r.prefix,...line.moves]) sim.applyGameAction(b,id);
        assert.ok(b.victoryResolved);
        assert.equal(sim.rankPlayers(b)[0].index,line.winner);
      }
    }
    const {stats} = JSON.parse(read("RESULTS.json"));
    stats.development.selected="risk";
    assert.doesNotMatch(summary("complete","",rows,4,stats,false),/undefined|NaN/);
    fs.appendFileSync(path.join(out,"handoff","SUMMARY.md"),"x");
    assert.throws(()=>verify(out,true));
  });
