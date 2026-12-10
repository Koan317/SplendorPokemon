const fs=require("node:fs");
const path=require("node:path");
const {gunzipSync}=require("node:zlib");
const assert=require("node:assert/strict");
const {root,manifest,hash}=require("../l4-oracle/protocol.cjs");
const {freshSeeds}=require("../../audit/l6-pruning-pairs.cjs");
const {verify}=require("../l4-oracle/report.cjs");

function plan(smoke) {
  const baseline=manifest(smoke);
  const tasks=[];
  let source=null,development=[],excluded=Object.values(baseline.config.sets).flat();
  if (!smoke) {
    const dir=path.join(root,"offline-results","l4-oracle-v1","handoff");
    const read=name=>fs.readFileSync(path.join(dir,name));
    const m=JSON.parse(read("MANIFEST.json")), result=JSON.parse(read("RESULTS.json"));
    const file=read("POSITIONS.jsonl.gz");
    assert.equal(result.status,"complete"); assert.equal(result.signature,m.signature);
    assert.equal(m.config.profile,"formal"); assert.deepEqual(m.models,baseline.models);
    assert.equal(hash(file),result.positionsSha256);
    for (const [file,digest] of Object.entries(m.sources)) {
      if (file.startsWith("game.") || ["cards.json","trainers.json","training/l6-public-student.cjs"].includes(file))
        assert.equal(hash(fs.readFileSync(path.join(root,file))),digest,"Oracle source mismatch: "+file);
    }
    source={signature:m.signature,positionsSha256:result.positionsSha256,commit:m.commit};
    excluded=excluded.concat(Object.values(m.config.sets).flat());
    development=m.config.sets.development;
    for (const line of gunzipSync(file).toString().trimEnd().split("\n")) {
      // The Oracle exported the job header first. Never parse outcome columns from the old holdout.
      if (!line.slice(0,line.indexOf(',"rules"')).includes('"split":"development"')) continue;
      const prior=JSON.parse(line), j=prior.job;
      assert.equal(j.split,"development"); assert.ok(development.includes(j.seed));
      verify(prior,j);
      tasks.push({job:{index:tasks.length,split:"development",n:j.n,seat:j.seat,seed:j.seed,stage:j.stage,k:24},prior});
    }
    assert.equal(development.length,16);
    for (const seed of development) for (const n of [2,3,4]) {
      const seats=tasks.filter(t=>t.job.seed===seed && t.job.n===n).map(t=>t.job.seat);
      assert.deepEqual(seats.sort(),Array.from({length:n},(_,i)=>i));
    }
  } else {
    development=[1051];
    tasks.push({job:{index:0,split:"development",seed:1051,n:2,seat:0,stage:2,k:1},fixture:true});
  }
  for (const file of ["../p5-own/seeds.json","../p5-own-paired/seeds.json","../p5-capacity/seeds.json",
    "../../audit/p5-own-fresh-seeds.json","../../audit/p5-adjacent-seeds.json"])
    excluded.push(...Object.values(require(file)).flat());
  excluded.push(...Object.values(require("../l6-public-transfer/fit.json").splits).flat(),
    ...require("../../audit/l6-teacher-outcomes.json").groups.map(g=>g.seed));
  const fresh=freshSeeds(0x98135,1536,excluded).filter(s=>s>=0x80000000 && s<0xa0000000).slice(0,smoke?1:64);
  assert.equal(fresh.length,smoke?1:64);
  fresh.forEach((seed,i)=>{
    for (const n of smoke?[2]:[2,3,4]) for (let seat=0;seat<(smoke?1:n);seat++) {
      tasks.push({job:{index:tasks.length,split:"fresh",seed,n,seat,stage:smoke?2:(i+seat)%3,k:smoke?1:24}});
    }
  });
  const config={profile:smoke?"smoke":"formal",development,fresh,source,jobs:tasks.map(t=>t.job),
    l6:"frozen width 4; L3 ranking; true order control separately",sourceWorlds:"development uses prior job index and prior 48 search worlds; first half for scoring, second half for evaluation",
    freshWorlds:"0xa0000000 + 128*index + w; w=0..23 scoring, 24..47 evaluation",
    frozenComparisons:"all six scopes; L3/L4 x 10/20 and matched terminal on the identical L6 slate"};
  const models={...baseline.models,l6:{file:"training/l6-local/model.json",sha256:hash(fs.readFileSync(path.join(root,"training/l6-local/model.json")))}};
  const identity={config,sources:baseline.sources,models,node:process.version};
  return {tasks,identity:{...identity,signature:hash(JSON.stringify(identity)),commit:baseline.commit,hardware:baseline.hardware}};
}
module.exports={plan};
