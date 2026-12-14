const assert = require("node:assert/strict");
const {hash} = require("../l4-oracle/protocol.cjs");
const {createRunner} = require("../acceptance-runner.cjs");
const {interval} = require("../../audit/seed-interval.cjs");
const {samples,maxActions:predictionLimit} = require("../p4-data.cjs");
const {metrics} = require("../p4-fit.cjs");
const calibration = require("../ai-calibration/run.cjs");
const prior = require("../l4-acceptance/protocol.cjs");
const development = require("./run.cjs");
const extension = require("./three.cjs");
const {scorerFor} = require("./game.cjs");

const percentBySize = Object.freeze({2:80,3:75,4:60});

function schedule(smoke) {
  // Check the schedule and model snapshots. Full runs also verify the original sources.
  extension.schedule(false);
  const {floor,maxSpread,bootstrap,maxActions} = calibration.schedule(true).config;
  const profile = smoke ? "smoke" : "formal", jobs = [];
  const adjacent = Array.from({length:smoke?1:128},(_,i)=>
    parseInt(hash("four-level-calibration-v2/"+profile+"/"+i).slice(0,8),16));
  assert.equal(new Set(adjacent).size,adjacent.length);
  assert.ok(adjacent.every(s=>s>1000000));
  const pairedSeeds = smoke ? 1 : 64;
  for (const [i,seed] of adjacent.entries()) for (const n of [2,3,4]) {
    const percent = percentBySize[n];
    const add = fields=>jobs.push({index:jobs.length,n,seed,percent,...fields});
    for (let seat=0;seat<(smoke?1:n);seat++) {
      for (const high of [2,3,4]) {
        if (smoke && high!==n) continue;
        const timed = high===3 && i<pairedSeeds;
        add({kind:"adjacent",seat,high,masked:false,timed});
        if (timed) add({kind:"masked",seat,high,masked:true,timed:false});
      }
    }
    if (i<pairedSeeds && (!smoke || n===3)) add({kind:"prediction"});
  }
  return {jobs,config:{version:2,profile,seeds:{adjacent},floor,maxSpread,bootstrap,maxActions,
    percentBySize,pairedSeeds,predictionLimit,eceMax:.06,p95MaxMs:5,
    developmentArchive:"7e703d69cd76d41548f445789b05dd065d5e2bd7ac3cbef99b9af77c6056e3b6"}};
}

function checkSeeds(config) {
  const excluded = [schedule(config.profile==="formal").config.seeds];
  for (const smoke of [true,false]) excluded.push(prior.schedule(smoke).config.seeds,
    development.schedule(smoke).config.seeds,extension.schedule(smoke).config.seeds);
  return development.checkSeeds(config,excluded);
}

// As in P4, predict the recorded action from the complete legal list, including
// the paired model's context. Never use the behavior policy's winner as input.
function predictionReport(rows) {
  const estimates = [];
  for (const {job,on} of rows) {
    const score = scorerFor(job);
    const game = {players:job.n,seed:job.seed,actions:on.moves,winner:on.winner};
    for (const {input,chosenId,label} of samples(game)) {
      if (input.difficulty!==2) continue;
      const prediction = score(input).find(s=>s.id===chosenId)?.value;
      assert.ok(Number.isFinite(prediction) && prediction>=0 && prediction<=1);
      estimates.push({prediction,label,playerCount:job.n});
    }
  }
  assert.ok(estimates.length>0);
  return {games:rows.length,samples:estimates.length,model:metrics(null,estimates),
    chance:metrics(null,estimates.map(({label,playerCount})=>({label,playerCount})))};
}

function visibilityReport(config,rows) {
  const seeds = config.seeds.adjacent.slice(0,config.pairedSeeds);
  const viewConfig = {seeds:{adjacent:seeds}};
  const tables = [2,3,4].map(n=>({n,...development.visibility(viewConfig,rows,n,config.percentBySize[n])}));
  const delta = seeds.map((_,i)=>tables.reduce((s,t)=>s+t.bySeed[i]*(12/t.n),0));
  return {tables,gain:delta.reduce((a,b)=>a+b,0)/(36*seeds.length),ci95:interval(delta).map(d=>d/36)};
}

function gates(config,{tables,visibility,prediction,latency}) {
  const {model,chance} = prediction;
  return {strength:tables.every(t=>t.pairs.every(p=>p.passed)),uniform:tables.every(t=>t.uniform),
    visibility:visibility.tables.every(t=>t.changed>0) && visibility.gain>=0,
    prediction:model.loss<chance.loss && model.brier<chance.brier && model.ece<=config.eceMax,
    latency:latency.p95Ms<=config.p95MaxMs};
}

function report(stage,rows) {
  const r = calibration.progress(stage,rows);
  if (r.status!=="complete") return r;
  const {config} = stage;
  const matches = rows.filter(r=>r.job.kind==="adjacent");
  const controls = rows.filter(r=>r.job.kind==="masked");
  const prediction = rows.filter(r=>r.job.kind==="prediction");
  r.counts = {adjacent:matches.length,masked:controls.length,prediction:prediction.length};
  r.prediction = predictionReport(prediction);
  if (r.profile==="smoke") return r;
  r.tables = calibration.tableResults(config,matches);
  r.visibility = visibilityReport(config,rows.filter(r=>r.job.timed || r.job.masked));
  const ms = matches.filter(r=>r.job.timed).flatMap(r=>r.scoreMs).sort((a,b)=>a-b);
  r.latency = {decisions:ms.length,p95Ms:ms[Math.ceil(.95*ms.length)-1]};
  r.gates = gates(config,r);
  r.quality = Object.values(r.gates).every(Boolean) ? "PASS" : "FAIL";
  return r;
}

function summary(r) {
  const lines = [calibration.summary(r).trimEnd(),"","冻结 L3 的 L2 评分占比为双人 80%、三人 75%、四人 60%。"];
  if (r.gates) {
    const {adjacent,masked,prediction} = r.counts;
    const {model,chance} = r.prediction;
    lines.push("","相邻标定 "+adjacent+" 局，屏蔽对照 "+masked+" 局，预测复核 "+prediction+" 局。",
      "公开信息等权收益 "+(100*r.visibility.gain).toFixed(2)+" 个百分点，评分 P95 "+r.latency.p95Ms.toFixed(3)+" ms。",
      "对数损失 "+model.loss.toFixed(4)+"（均势 "+chance.loss.toFixed(4)+"），Brier "+model.brier.toFixed(4)+
      "（均势 "+chance.brier.toFixed(4)+"），校准误差 "+model.ece.toFixed(4)+"。",
      ...Object.entries(r.gates).map(([k,v])=>"- "+k+" · "+(v?"PASS":"FAIL")));
  }
  lines.push("","不自动部署。","");
  return lines.join("\n");
}

const runner = createRunner({entry:module,worker:require.resolve("./formal-game.cjs"),name:"ai-calibration",verifySources:extension.verifySources,
  description:"冻结 L3 后复验，3456 局标定、576 局屏蔽对照、192 局预测复核。",schedule,checkSeeds,report,summary});
if (require.main===module) runner.main(process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {schedule,checkSeeds,report,summary,gates,visibilityReport};
