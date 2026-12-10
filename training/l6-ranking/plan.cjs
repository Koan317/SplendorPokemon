const fs=require("node:fs");
const path=require("node:path");
const assert=require("node:assert/strict");
const {gunzipSync}=require("node:zlib");
const {root,hash,manifest}=require("../l4-oracle/protocol.cjs");
const {freshSeeds}=require("../../audit/l6-pruning-pairs.cjs");
const {names,arms}=require("../l6-features/encoder.cjs");
const {features,gate}=require("./fit.cjs");

const digests={
  "POSITIONS.jsonl.gz":"3d46bf5c4857580c7ec881fe9f09a8c045e3266211230ddecb71b8525f41857c",
  "MODELS.json":"959f2b18d105cbf909c290987262c0aa398f6cf5962985ebc532a93cf15f72a5",
  "MANIFEST.json":"8934683056650dfa410c39799baeb9fe711f4bfed0f128c39eb9794a167a7b1e"
};
function archive() {
  const dir=path.join(root,"offline-results","l6-features-v1","handoff");
  function read(name) {
    const bytes=fs.readFileSync(path.join(dir,name));
    assert.equal(hash(bytes),digests[name],"Incorrect prior archive: "+name);
    return bytes;
  }
  const m=JSON.parse(read("MANIFEST.json")),models=JSON.parse(read("MODELS.json")).models;
  for (const [file,digest] of Object.entries(m.sources)) {
    // The shared batch runner gained an optional early-stop hook. Every other
    // dependency of the verified dataset, including all policy code, is frozen.
    if (file!=="training/l6-diagnostic/run.cjs") assert.equal(hash(fs.readFileSync(path.join(root,file))),digest,file);
  }
  for (const {file,sha256} of Object.values(m.models)) assert.equal(hash(fs.readFileSync(path.join(root,file))),sha256,file);
  const roots=gunzipSync(read("POSITIONS.jsonl.gz")).toString().trimEnd().split("\n")
    .filter(line=>/^\{"index":\d+,"split":"data",/.test(line)).map(JSON.parse);
  assert.equal(roots.length,144);
  assert.equal(new Set(roots.map(r=>[r.seed,r.n,r.seat].join("/"))).size,144);
  for (const r of roots) {
    assert.ok(m.config[r.role].includes(r.seed));
    assert.equal(r.worlds.length,9);
    assert.ok(r.worlds.every(w=>w.length===r.ids.length));
  }
  const train=roots.filter(r=>r.role==="train"),tune=roots.filter(r=>r.role==="tune");
  assert.equal(train.length,108); assert.equal(tune.length,36);
  assert.equal(train.flatMap(r=>r.worlds).filter(w=>new Set(w.map(l=>l.y)).size>1).length,524);
  return {train,tune,models,config:m.config};
}
function fixture() {
  // Two synthetic roots per split; a tie at the development gate exercises early exit.
  const train=[],tune=[];
  for (const [index,seed] of [41,42,43,44].entries()) {
    const leaf=(v,y)=>({x:Object.fromEntries(Object.entries(names).map(([k,cols])=>[k,cols.map((_,j)=>j===1?v:0)])),
      y,known:null,scores:{matched10:0.5,original10:0.5}});
    const r={n:2,seed,seat:0,step:0,ids:["A","B"],worlds:Array.from({length:9},()=>[leaf(0,0),leaf(1,1)])};
    (index<2?train:tune).push(r);
  }
  return {train,tune,config:{train:[41,42],tune:[43,44],fresh:[]},
    models:features.map(arm=>({arm,offset:0,weights:Array(arms[arm].flatMap(k=>names[k]).length).fill(0)}))};
}
function plan(smoke) {
  const source=smoke?fixture():archive(),base=manifest(smoke),tasks=[];
  const add=(split,fields,payload={})=>tasks.push({job:{index:tasks.length,split,...fields},...payload});
  const fitting={epochs:smoke?2:120,ridges:smoke?[0.02]:[0.002,0.02,0.2]};
  for (const arm of features) for (const objective of ["point","pair"])
    add("fit",{key:objective+"/"+arm,arm,objective},{train:source.train,tune:source.tune,fitting});
  const historical=Object.fromEntries(source.models.filter(m=>features.includes(m.arm)).map(m=>["prior/"+m.arm,m]));
  assert.equal(Object.keys(historical).length,2);
  add("development",{},{tune:source.tune,historical});
  const exclude=[...source.config.train,...source.config.tune,...source.config.fresh];
  // The formal source and world ranges are outside those of the four offline batches.
  const fresh=freshSeeds(157913,4096,exclude).filter(s=>s>=0xf1000000 && s<0xfa000000).slice(0,64);
  assert.equal(fresh.length,64);
  const seeds=smoke?[781001]:fresh;
  for (const [i,seed] of seeds.entries()) for (const n of smoke?[2]:[2,3,4]) {
    for (let seat=0;seat<(smoke?1:n);seat++) {
      const worldStart=(smoke?0x00800000:0xfa000000)+tasks.length*32;
      add("fresh",{seed,n,seat,stage:(i+seat)%3,worldStart,k:smoke?1:8});
    }
  }
  add("latency",{perTable:smoke?1:9,repeats:smoke?1:3});
  const config={profile:smoke?"smoke":"formal",train:source.config.train,tune:source.config.tune,fresh:seeds,
    previousTest:source.config.fresh,inputs:smoke?{}:digests,features,names,fitting,jobs:tasks.map(t=>t.job),
    primary:"Omniscient fixed four, ten steps. Development: compare in each of nine known worlds; fresh: actual source order.",
    public:"Mean scores on common sampled orders; terminal labels on disjoint common orders. Never include the source order.",
    selection:"First grid maximum on development chosen terminal wins; strict pair > matched feature point, highest eligible wins then base.",
    weighting:"Equal informative roots; equal usable worlds within root; equal observations within world. Train-only shared scaling."};
  const file="training/l6-local/model.json";
  const identity={config,sources:base.sources,models:{...base.models,l6:{file,sha256:hash(fs.readFileSync(path.join(root,file)))}},node:base.node};
  return {tasks,identity:{...identity,signature:hash(JSON.stringify(identity)),hardware:base.hardware,commit:base.commit}};
}
function prepare(t,rows) {
  if (t.job.split==="fit") return t;
  const fits=rows.filter(r=>r.split==="fit").sort((a,b)=>a.index-b.index);
  if (t.job.split==="development") return {...t,selected:gate(fits),
    models:{...t.historical,...Object.fromEntries(fits.map(f=>[f.key,f.model]))}};
  const dev=rows.find(r=>r.split==="development");
  if (t.job.split==="fresh") return {...t,models:dev.models,selected:dev.selected};
  const positions=[2,3,4].flatMap(n=>rows.filter(r=>r.split==="fresh"&&r.n===n)
    .sort((a,b)=>a.index-b.index).slice(0,t.job.perTable)
    .map(({seed,n,seat,step,truth,ids})=>({seed,n,seat,step,scores:truth[0].scores,ids})));
  return {...t,models:dev.models,positions};
}
module.exports={plan,prepare,fixture,archive};
