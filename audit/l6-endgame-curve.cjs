const fs=require("node:fs");
const os=require("node:os");
const path=require("node:path");
const assert=require("node:assert/strict");
const {createHash}=require("node:crypto");
const {isMainThread,parentPort,workerData}=require("node:worker_threads");
const {inspect}=require("./l6-endgame.cjs");
const {extract,fit,evaluate}=require("../training/l6-endgame-fit.cjs");
const {runSeedShards}=require("../training/seed-workers.cjs");
const {freshSeeds}=require("./l6-pruning-pairs.cjs");
const {randomSource}=require("../training/random-legal.cjs");
const reference=require("../training/l6-endgame-student/report.json");
const original=require("./l6-endgame.json");
const hash=obj=>createHash("sha256").update(JSON.stringify(obj)).digest("hex");

function mixed(record) {
  const positions=record.positions.filter(p=>p.actions.some(a=>a.winner===0) && p.actions.some(a=>a.winner===1));
  return positions.length ? extract({...record,positions}) : [];
}

function shuffledSeeds(cases,order) {
  const list=[...new Set(cases.map(p=>p.seed))], random=randomSource(order);
  for (let i=list.length-1;i>0;i--) {
    const j=Math.floor(random()*(i+1));
    [list[i],list[j]]=[list[j],list[i]];
  }
  return list;
}

function metrics(cases,model) {
  const r=evaluate(cases,model);
  const early=r.positions.filter(p=>p.phase!=="final");
  return {top:r.student,pairs:r.positions.reduce((s,p)=>s+p.pairs,0),
    pairAccuracy:r.knownPairAccuracy,early:[1,0,null].map(label=>early.filter(p=>p.label===label).length)};
}

async function main() {
  const originalTrain=original.games.flatMap(mixed);
  const knownSeeds=(result,list)=>list.filter(s=>result.positions.some(p=>p.seed===s && p.mixed));
  const oldTrain=knownSeeds(reference.training,reference.splits.extraTrain);
  const oldTest=knownSeeds(reference.test,reference.splits.test);
  const extraRound=require("./l6-extra-round.json");
  const seeds=freshSeeds(1260912,224,[...Object.values(reference.splits).flat(),...reference.priorTrainingSeeds,
    ...require("./l6-best-response.json").seeds,...extraRound.fresh,...require("./l6-opening-matches.json").groups.map(g=>g.seed),
    ...require("./l6-lower-ranks.json").seeds,...require("./l6-third-matches.json").groups.map(g=>g.seed),
    ...require("./l6-pruning-pairs.json").ordinarySeeds]);
  const trainSeeds=seeds.slice(0,128),testSeeds=seeds.slice(128);
  const jobs=[...oldTrain,...oldTest,...trainSeeds,...testSeeds];
  assert.equal(new Set(jobs).size,jobs.length);
  const results=await runSeedShards(__filename,jobs,Math.min(24,os.availableParallelism()));
  const bySeed=new Map(jobs.map((s,i)=>[s,results[i]]));
  const get=seeds=>seeds.flatMap(s=>bySeed.get(s));
  const train=originalTrain.concat(get(oldTrain)), test=get(oldTest), fresh=get(testSeeds);
  const prior=fit(train);
  assert.equal(hash(prior),reference.modelHash);
  assert.deepEqual(evaluate(test,prior).student,reference.test.student);
  const grouped=[];
  function run(stage,order,cases) {
    const model=fit(cases);
    grouped.push({stage,order,trainSeeds:[...new Set(cases.map(p=>p.seed))],positions:cases.length,
      train:metrics(cases,model),previousTest:metrics(test,model),freshTest:metrics(fresh,model),modelHash:hash(model)});
  }
  for (const order of [301,302,303,304,305]) {
    const shuffled=shuffledSeeds(train,order);
    for (const size of [8,16]) {
      const selected=new Set(shuffled.slice(0,size));
      run("subset-"+size,order,train.filter(p=>selected.has(p.seed)));
    }
  }
  run("original",null,train);
  run("expanded",null,train.concat(get(trainSeeds)));
  const report={trainSeeds,testSeeds,previousMixed:test.length,freshMixed:fresh.length,
    freshPhases:fresh.map(p=>({seed:p.seed,step:p.step,phase:p.phase})),runs:grouped};
  const file=path.join(__dirname,"l6-endgame-curve.json");
  fs.writeFileSync(file+"."+process.pid,JSON.stringify(report)+"\n");
  fs.renameSync(file+"."+process.pid,file);
  console.table(grouped.map(r=>({stage:r.stage,n:r.positions,prior:r.previousTest.top.join("/"),
    fresh:r.freshTest.top.join("/"),beforeFinal:r.freshTest.early.join("/"),pairs:r.freshTest.pairAccuracy})));
}
if (require.main===module) {
  if (isMainThread) main().catch(err=>{console.error(err);process.exitCode=1;});
  else parentPort.postMessage(workerData.map(s=>mixed(inspect(s,null))));
}
