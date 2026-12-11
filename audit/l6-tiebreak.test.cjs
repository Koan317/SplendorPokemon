const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const os = require("node:os");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const {compareTrial} = require("../training/l6-tiebreak/worker.cjs");
const {summarize} = require("../training/l6-tiebreak/report.cjs");
const {root,hash} = require("../training/l4-oracle/protocol.cjs");

test("highest visits before acting-seat mean, L3 order on ties, one continuation per missing label",() => {
  const children = [{id:"a",visits:13,mean:[.8,.2]},{id:"b",visits:13,mean:[.2,.8]},
    {id:"c",visits:6,mean:[0,1]}];
  const order = children.map(c => c.id), labels = new Map([["b",0]]);
  let fills = 0;
  const trial = {rng:12,id:"b",y:0,children};
  function fill(id) { assert.equal(id,"a"); fills++; return 1; }
  for (let i=0;i<2;i++) {
    const r = compareTrial(trial,1,order,labels,fill);
    assert.deepEqual([r.meanId,r.l3Id,r.meanY,r.l3Y],["b","a",0,1]);
  }
  assert.equal(fills,1);
  assert.throws(() => compareTrial(trial,0,order,labels,fill));
  assert.throws(() => compareTrial(trial,1,order.slice().reverse(),labels,fill));
  children[1].mean = children[0].mean;
  assert.equal(compareTrial({...trial,id:"a",y:1},1,order,labels,fill).meanId,"a");
});

test("report separates archived RNGs, change, fixed outcomes and within-root pairs",() => {
  const trial = {meanId:"a",meanY:0,l3Id:"b",l3Y:1};
  const other = {meanId:"b",meanY:1,l3Id:"b",l3Y:1};
  const row = {seed:2,trials:[trial,other],original:{...trial,meanY:1,l3Y:0},added:{}};
  const s = summarize("development",[row,row,{...row,seed:3}]);
  assert.equal(s.pairs,3);assert.equal(s.trials.rescued,3);assert.equal(s.historical.lost,3);
  assert.equal(s.stability.disagreementReduction.mean,1);assert.equal(s.trials.netRate.seeds,2);
  assert.equal(s.keepForDevelopment,true);
});

const archive = path.join(root,"offline-results","l6-stability-v1","RETURN.tar.gz");
test("archived two-root smoke resumes signed checkpoints and exports reproducible pairs",
  {skip:!fs.existsSync(archive)},t => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(),"l6-tiebreak-"));
    t.after(() => fs.rmSync(dir,{recursive:true,force:true}));
    const run = (...args) => execFileSync(process.execPath,[require.resolve("../training/l6-tiebreak/run.cjs"),
      "--smoke","--workers","1","--out",dir,...args]);
    const read = name => fs.readFileSync(path.join(dir,"handoff",name));
    run("--max-jobs","1");assert.equal(JSON.parse(read("RESULTS.json")).status,"paused");
    const first = fs.readFileSync(path.join(dir,"checkpoints","0.json"));
    run();assert.deepEqual(first,fs.readFileSync(path.join(dir,"checkpoints","0.json")));
    const result = JSON.parse(read("RESULTS.json")), raw = read("POSITIONS.jsonl.gz");
    const rows = gunzipSync(raw).toString().trimEnd().split("\n").map(JSON.parse);
    assert.equal(result.status,"complete");assert.equal(result.completed,2);
    assert.equal(result.positionsSha256,hash(raw));assert.equal(result.stats.development.trials.n,4);
    assert.deepEqual(result.stats.development,summarize("development",rows));
    assert.ok(fs.existsSync(path.join(dir,"RETURN.tar.gz")));
  });
