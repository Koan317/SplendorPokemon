const fs=require("node:fs");
const path=require("node:path");
const assert=require("node:assert/strict");
const {gunzipSync}=require("node:zlib");
const {root,manifest,hash}=require("../l4-oracle/protocol.cjs");
const {freshSeeds}=require("../../audit/l6-pruning-pairs.cjs");
const {categories}=require("./ledger.cjs");

function development(folder) {
  const dir=path.join(root,"offline-results",folder,"handoff");
  const read=f=>fs.readFileSync(path.join(dir,f));
  const m=JSON.parse(read("MANIFEST.json")),r=JSON.parse(read("RESULTS.json"));
  const bytes=read("POSITIONS.jsonl.gz");
  assert.equal(r.status,"complete");assert.equal(r.profile,"formal");
  assert.equal(m.signature,r.signature);assert.equal(hash(bytes),r.positionsSha256);
  const rows=[];
  for(const line of gunzipSync(bytes).toString().trimEnd().split("\n")) {
    if(line.slice(0,120).includes('"split":"development"')) rows.push(JSON.parse(line));
  }
  assert.equal(rows.length,144);
  return {m,rows,digest:r.positionsSha256};
}

function plan(smoke) {
  const base=manifest(smoke),tasks=[],inputs={},exclude=[];
  const add=(split,fields,payload={})=>{
    const job={split,index:tasks.length,...fields};tasks.push({job,...payload});
  };
  if(smoke) add("ledger",{n:2,seed:1051,seat:0,stage:2},{fixture:true});
  else {
    const oracle=development("l4-oracle-v1"), diagnostic=development("l6-diagnostic-v1");
    assert.equal(diagnostic.m.config.source.positionsSha256,oracle.digest);
    for(const src of [oracle,diagnostic]) {
      for(const {file,sha256} of Object.values(src.m.models)) assert.equal(hash(fs.readFileSync(path.join(root,file))),sha256);
      for(const [file,digest] of Object.entries(src.m.sources)) {
        if(file.startsWith("game.") || ["cards.json","trainers.json","training/l6-public-student.cjs","training/l6-search.cjs"].includes(file))
          assert.equal(hash(fs.readFileSync(path.join(root,file))),digest);
      }
    }
    inputs.oracle=oracle.digest;inputs.diagnostic=diagnostic.digest;
    exclude.push(...Object.values(oracle.m.config.sets).flat(),...diagnostic.m.config.fresh,...diagnostic.m.config.development);
    const key=r=>[r.seed,r.n,r.seat].join("/");
    const prior=new Map(oracle.rows.map(r=>[key(r.job),r]));
    assert.equal(prior.size,144);assert.equal(new Set(diagnostic.rows.map(key)).size,144);
    for(const r of diagnostic.rows) {
      const o=prior.get(key(r));assert.ok(o);
      add("ledger",{n:r.n,seat:r.seat,seed:r.seed,stage:o.job.stage},{record:r,oracle:o});
    }
  }
  for(const n of smoke?[2]:[2,3,4]) for(const category of categories) add("cases",{n,category});
  for(const file of ["../p5-own/seeds.json","../p5-own-paired/seeds.json","../p5-capacity/seeds.json",
    "../../audit/p5-own-fresh-seeds.json","../../audit/p5-adjacent-seeds.json"])
    exclude.push(...Object.values(require(file)).flat());
  exclude.push(...Object.values(require("../l6-public-transfer/fit.json").splits).flat(),
    ...require("../../audit/l6-teacher-outcomes.json").groups.map(g=>g.seed));
  const seeds=freshSeeds(19385611,4096,exclude).filter(s=>s>=0xe0000000&&s<0xf0000000).slice(0,smoke?1:128);
  assert.equal(seeds.length,smoke?1:128);
  for(const [i,seed] of seeds.entries()) for(let seat=0;seat<(smoke?1:3);seat++) {
    const phase=(i+seat)%3;
    add("fixed",{n:3,seed,seat,phase,round:[2,8,16][phase],k:smoke?1:24,worldStart:0xd0000000+(3*i+seat)*64});
  }
  const config={profile:smoke?"smoke":"formal",inputs,jobs:tasks.map(t=>t.job),
    selection:"First decision of assigned seat on preassigned round 2/8/16. Forced gain=0. Unreached recorded; never replace.",
    comparison:"Same source game and same phase reservoir of multi-action decisions, no phase fallback.",
    caseSelection:"Lowest SHA256(seed/seat) in each player count and matched-policy source error category. One per cell.",
    worldSeeds:"worldStart+[0,k) for selection; worldStart+[k,2k) for independent confirmation; same seeds in companion reservoir"};
  const modelFile="training/l6-local/model.json";
  const models={...base.models,l6:{file:modelFile,sha256:hash(fs.readFileSync(path.join(root,modelFile)))}};
  const identity={config,sources:base.sources,models,node:process.version};
  return {tasks,identity:{...identity,signature:hash(JSON.stringify(identity)),commit:base.commit,hardware:base.hardware}};
}
function prepare(t,rows) {
  if(t.job.split!=="cases") return t;
  const order=r=>hash(r.seed+"/"+r.seat);
  const eligible=rows.filter(r=>r.split==="ledger"&&r.n===t.job.n&&r.observations.l4.source.category===t.job.category);
  eligible.sort((a,b)=>order(a).localeCompare(order(b)));
  return {...t,record:eligible[0]};
}
module.exports={plan,prepare};
