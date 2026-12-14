const assert = require("node:assert/strict");
const {hash} = require("../l4-oracle/protocol.cjs");
const {createRunner} = require("../acceptance-runner.cjs");
const {adjacentResults} = require("../l4-acceptance/protocol.cjs");
const {progress,judgeTable} = require("../ai-calibration/run.cjs");
const development = require("../l3-adjust/run.cjs");
const three = require("../l3-adjust/three.cjs");
const formal = require("../l3-adjust/formal.cjs");
const {l2StepsBP} = require("./candidate.js");

function schedule(smoke) {
  const profile = smoke ? "smoke" : "development";
  const adjacent = Array.from({length:smoke?1:48},(_,i)=>
    parseInt(hash("l2-adjust-v1/"+profile+"/"+i).slice(0,8),16));
  assert.equal(new Set(adjacent).size,adjacent.length);
  assert.ok(adjacent.every(s=>s>1000000));
  const {percentBySize,floor,maxSpread,bootstrap,maxActions} = formal.schedule(true).config;
  const stepsBP = smoke ? [100] : l2StepsBP;
  const jobs = [];
  for (const seed of adjacent) for (const n of [2,3]) {
    for (let seat=0;seat<(smoke?1:n);seat++) {
      const add = (high,stepBP,masked=false)=>jobs.push({
        index:jobs.length,n,seed,seat,high,stepBP,masked,percent:percentBySize[n]
      });
      // No L2 player in this pairing. Share it across all steps.
      if (!smoke || n===3) add(4,0);
      for (const step of stepsBP) {
        add(2,step);
        add(3,step);
        if (!smoke || n===3) add(3,step,true);
      }
    }
  }
  return {jobs,config:{version:1,profile,seeds:{adjacent},percentBySize,floor,maxSpread,bootstrap,
    maxActions,stepsBP,policy:"Round playing L2 only to nearest step in basis points. Zero is control.",
    selection:"Each size must pass and lower L2 wins vs L1. Minimize spread then step. Masked diagnostic only."}};
}

function checkSeeds(config) {
  const excluded = [schedule(config.profile!=="smoke").config.seeds];
  for (const smoke of [true,false]) for (const prior of [development,three,formal]) {
    excluded.push(prior.schedule(smoke).config.seeds);
  }
  return development.checkSeeds(config,excluded);
}

function selection(tables) {
  const stepBySize = {};
  for (const n of [2,3]) {
    const group = tables.filter(t=>t.n===n);
    const control = group.find(t=>t.stepBP===0);
    const best = group.filter(t=>t.stepBP>0 && t.passed && t.pairs[0].wins<control.pairs[0].wins)
      .sort((a,b)=>a.spread-b.spread || a.stepBP-b.stepBP)[0];
    if (!best) return null;
    stepBySize[n] = best.stepBP;
  }
  return {stepBySize};
}

function report(stage,rows) {
  const r = progress(stage,rows);
  if (r.status!=="complete" || r.profile==="smoke") return r;
  const {config} = stage;
  const sizes = [2,3];
  const shared = adjacentResults(config,rows.filter(r=>r.job.high===4),sizes);
  r.tables = config.stepsBP.flatMap(stepBP=>{
    const active = rows.filter(r=>r.job.stepBP===stepBP && r.job.high!==4);
    const groups = [2,3].map(high=>adjacentResults(config,
      active.filter(r=>r.job.high===high && !r.job.masked),sizes));
    return sizes.map(n=>{
      const pairs = [...groups,shared].map((g,i)=>({high:i+2,...g[n]}));
      return {...judgeTable(config,n,pairs),stepBP,
        visibility:development.visibility(config,active,n,config.percentBySize[n])};
    });
  });
  r.recommendation = selection(r.tables);
  return r;
}

function summary(r) {
  const lines = ["# L2 调档开发集",r.profile+" · "+r.status+" · "+r.completed+"/"+r.planned+" 局 · 正式验收 NOT RUN"];
  const pct = x=>(100*x).toFixed(2);
  if (r.tables) {
    lines.push("","胜率依次为 L2 对 L1、L3 对 L2、L4 对 L3。步长、极差和信息收益均以百分点计。信息收益仅供诊断。");
    for (const t of r.tables) lines.push("- "+t.n+" 人 · "+(t.stepBP?"步长 "+t.stepBP/100:"原版 L2")+
      " · "+t.pairs.map(p=>pct(p.rate)+"%").join(" / ")+" · 极差 "+pct(t.spread)+
      " · L3 信息收益 "+pct(t.visibility.gain)+" · "+(t.passed?"实力和极差达标":"实力或极差未达标"));
    const best = r.recommendation?.stepBySize;
    lines.push("",best ? "建议双人、三人桌步长分别为 "+best[2]/100+"、"+best[3]/100+" 个百分点。" :
      "未选出完整组合，停止。","仅供开发筛选，游戏策略不变。");
  }
  return lines.join("\n")+"\n";
}

const runner = createRunner({entry:module,worker:require.resolve("./game.cjs"),name:"l2-adjust",verifySources:three.verifySources,
  description:"仅开发筛选，48 次洗牌，共 4560 局。",schedule,checkSeeds,report,summary});
if (require.main===module) runner.main(process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {schedule,checkSeeds,report,summary,selection};
