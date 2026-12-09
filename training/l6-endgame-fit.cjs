const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const assert = require("node:assert/strict");
const {createHash} = require("node:crypto");
const {isMainThread,parentPort,workerData} = require("node:worker_threads");
const sim = require("../game.simulation.cjs");
const {inspect} = require("../audit/l6-endgame.cjs");
const {freshSeeds} = require("../audit/l6-pruning-pairs.cjs");
const {interval} = require("../audit/seed-interval.cjs");
const {fitAdvantage} = require("./paired-regression.cjs");
const {runSeedShards} = require("./seed-workers.cjs");
const {createTeacher} = require("./l6-search.cjs");
const {play} = require("./l6-pilot.cjs");
const {features,actionRows,score,pick,createEndgameStudent} = require("./l6-endgame-policy.cjs");
const oracle = require("../audit/l6-endgame.json");

function extract(record) {
  const game=sim.createSimulation(2,record.seed);
  const positions=new Map(record.positions.map(p=>[p.step,p]));
  const cases=[];
  for (const id of record.trajectory) {
    const position=positions.get(game.history.length);
    if (position) {
      const {seat,phase,step,reference,actions}=position;
      const labels=new Map(actions.map(a=>[a.id,a.winner===null ? null : Number(a.winner===seat)]));
      const rows=actionRows(game).map(r=>({...r,label:labels.get(r.id)}));
      for (const r of rows) assert.ok([0,1,null].includes(r.label) && r.x.every(Number.isFinite));
      cases.push({seed:record.seed,sourceSeat:record.l6Seat,step,phase,reference,
        referenceLabel:labels.get(reference),eligible:rows.length>0,rows,
        mixed:actions.some(a=>a.winner===seat) && actions.some(a=>a.winner===1-seat)});
    }
    sim.applyGameAction(game,id);
  }
  return cases;
}

function fit(cases) {
  const pairs=[];
  for (const p of cases.filter(p=>p.eligible && p.mixed)) {
    const wins=p.rows.filter(r=>r.label===1), losses=p.rows.filter(r=>r.label===0);
    // Same weight per position, deterministic coverage of the Cartesian product.
    for (let i=0;i<32;i++) {
      const index=Math.floor((i+0.5)*wins.length*losses.length/32);
      const win=wins[Math.floor(index/losses.length)], loss=losses[index%losses.length];
      const diff=win.x.map((v,j)=>v-loss.x[j]);
      pairs.push({x:[1,...diff],fullWin:1,blindWin:0},
        {x:[1,...diff.map(v=>-v)],fullWin:0,blindWin:1});
    }
  }
  assert.ok(pairs.length);
  return {version:1,features,weights:fitAdvantage(pairs).slice(1)};
}

function evaluate(cases,model) {
  const positions=cases.map(p=>{
    const id=p.eligible ? pick(p.rows,model.weights) : p.reference;
    const label=p.eligible ? p.rows.find(r=>r.id===id).label : p.referenceLabel;
    let pairs=0,credit=0;
    for (const w of p.rows.filter(r=>r.label===1)) for (const l of p.rows.filter(r=>r.label===0)) {
      pairs++;
      credit+=(Math.sign(score(w,model.weights)-score(l,model.weights))+1)/2;
    }
    return {seed:p.seed,sourceSeat:p.sourceSeat,step:p.step,phase:p.phase,mixed:p.mixed,eligible:p.eligible,
      reference:p.reference,referenceLabel:p.referenceLabel,id,label,pairs,credit};
  });
  const mixed=positions.filter(p=>p.mixed);
  const counts=key=>[1,0,null].map(label=>mixed.filter(p=>p[key]===label).length);
  return {positions,mixed:mixed.length,eligibleMixed:mixed.filter(p=>p.eligible).length,
    reference:counts("referenceLabel"),student:counts("label"),knownPairAccuracy:
      mixed.reduce((s,p)=>s+p.credit,0)/mixed.reduce((s,p)=>s+p.pairs,0)};
}

function matches(seed,model) {
  const student=createEndgameStudent(model), fixed=createTeacher(require("./l6-local/model.json"),4);
  return [0,1].map(seat=>({seat,...play(2,seed,g=>g.currentPlayerIndex===seat ? student(g) : fixed(g))}));
}

function work(job) {
  if (job.model) return matches(job.seed,job.model);
  return extract(inspect(job.seed,null));
}

async function main() {
  const used=[...oracle.seeds,...oracle.mirrorSeeds,...require("../audit/l6-opening-matches.json").groups.map(g=>g.seed),
    ...require("../audit/l6-lower-ranks.json").seeds,...require("../audit/l6-third-matches.json").groups.map(g=>g.seed),
    ...require("../audit/l6-pruning-pairs.json").ordinarySeeds];
  const seeds=freshSeeds(1260909,320,used);
  const splits={extraTrain:seeds.slice(0,128),test:seeds.slice(128,256),matches:seeds.slice(256)};
  const workers=Math.min(24,os.availableParallelism());
  const generate=async list=>(await runSeedShards(__filename,list.map(seed=>({seed})),workers)).flat();
  const train=oracle.games.flatMap(extract).concat(await generate(splits.extraTrain));
  const model=fit(train);
  const training=evaluate(train,model);
  console.log("Fit on %d mixed positions (%d within policy scope); weights frozen",training.mixed,training.eligibleMixed);
  const test=evaluate(await generate(splits.test),model);
  console.log("Held-out mixed positions: %d; fixed %j, student %j [win, loss, unknown]",
    test.mixed,test.reference,test.student);
  const groups=await runSeedShards(__filename,splits.matches.map(seed=>({seed,model})),workers);
  const rates=groups.map(g=>g.filter(r=>r.winner===r.seat).length/2);
  const games=groups.map((games,i)=>({seed:splits.matches[i],games}));
  const duel={wins:rates.reduce((s,v)=>s+2*v,0),total:2*groups.length,ci95:interval(rates),games};
  const dir=path.join(__dirname,"l6-endgame-student");
  fs.mkdirSync(dir,{recursive:true});
  const hash=v=>createHash("sha256").update(JSON.stringify(v)).digest("hex");
  const report={splits,priorTrainingSeeds:[...oracle.seeds,...oracle.mirrorSeeds],modelHash:hash(model),
    sourceHash:hash(oracle),training,test,duel};
  for (const [file,data] of [["model",model],["report",report]]) {
    const name=path.join(dir,file+".json");
    fs.writeFileSync(name+"."+process.pid,JSON.stringify(data)+"\n");
    fs.renameSync(name+"."+process.pid,name);
  }
  console.log("Student vs fixed: %d/%d, interval %j",duel.wins,duel.total,duel.ci95);
}
if (require.main===module) {
  if (isMainThread) main().catch(error=>{console.error(error);process.exitCode=1;});
  else parentPort.postMessage(workerData.map(work));
}
module.exports={fit,evaluate,extract};
