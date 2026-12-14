const assert = require("node:assert/strict");
const {hash} = require("../l4-oracle/protocol.cjs");
const {createRunner} = require("../acceptance-runner.cjs");
const prior = require("../l4-acceptance/protocol.cjs");
const {maxActions} = require("./game.cjs");

function schedule(smoke) {
  const profile = smoke ? "smoke" : "formal", jobs = [];
  const adjacent = Array.from({length:smoke?1:128},(_,i)=>
    parseInt(hash("four-level-calibration-v1/"+profile+"/"+i).slice(0,8),16));
  assert.equal(new Set(adjacent).size,adjacent.length);
  assert.ok(adjacent.every(s=>s>1000000));
  for (const seed of adjacent) for (const n of [2,3,4]) for (const high of [2,3,4]) {
    if (smoke && high!==n) continue;
    for (let seat=0;seat<(smoke?1:n);seat++) jobs.push({index:jobs.length,seed,n,high,seat});
  }
  return {jobs,config:{version:1,profile,seeds:{adjacent},maxActions,floor:{2:.60,3:.45,4:.35},
    maxSpread:.15,bootstrap:{unit:"shuffle",samples:5000,seed:317},policies:"published L1-L4"}};
}

function checkSeeds(config) {
  const smoke = config.profile==="smoke";
  return prior.checkSeeds(config,[schedule(!smoke).config.seeds,prior.schedule(smoke).config.seeds,
    prior.adjacentSchedule(false).config.seeds,prior.adjacentSchedule(true).config.seeds]);
}

function progress({jobs,config},rows) {
  let prev = -1;
  for (const {job} of rows) {
    assert.ok(job.index>prev && jobs[job.index]);
    assert.deepEqual(job,jobs[job.index]);
    prev = job.index;
  }
  const done = rows.length===jobs.length;
  const result = {profile:config.profile,status:done?"complete":"paused",quality:"NOT RUN",
    completed:rows.length,planned:jobs.length,games:rows.length};
  if (!done) return result;
  const ms = rows.flatMap(r=>r.on.ms).sort((a,b)=>a-b);
  result.performance = {steps:ms.length,p50p95p99Ms:[.5,.95,.99].map(q=>ms[Math.ceil(ms.length*q)-1]),
    maxProcessRssKiB:Math.max(...rows.map(r=>r.peakRssKiB)),maxMoves:Math.max(...rows.map(r=>r.on.moves.length)),
    fallbacks:0,illegal:0};
  return result;
}

function judgeTable(config,n,pairs) {
  const wins = pairs.map(p=>p.wins);
  const spread = (Math.max(...wins)-Math.min(...wins))/pairs[0].games;
  const uniform = spread<=config.maxSpread;
  return {n,pairs,spread,uniform,passed:uniform && pairs.every(p=>p.passed)};
}

function tableResults(config,rows) {
  const groups = [2,3,4].map(high=>({high,results:prior.adjacentResults(config,rows.filter(r=>r.job.high===high))}));
  return [2,3,4].map(n=>{
    const pairs = groups.map(({high,results})=>({high,...results[n]}));
    return judgeTable(config,n,pairs);
  });
}

function report(stage,rows) {
  const result = progress(stage,rows);
  if (result.status!=="complete" || result.profile==="smoke") return result;
  result.tables = tableResults(stage.config,rows);
  result.quality = result.tables.every(t=>t.passed) ? "PASS" : "FAIL";
  return result;
}

function summary(r) {
  const lines = ["# 四档难度标定",r.profile+" · "+r.status+" · "+r.completed+"/"+r.planned+" 局 · "+r.quality];
  const pct = x=>(100*x).toFixed(2);
  for (const t of r.tables || []) {
    lines.push("","## "+t.n+" 人桌 · "+(t.passed?"PASS":"FAIL"),
      "相邻胜率极差 "+pct(t.spread)+" 个百分点，均匀性 "+(t.uniform?"PASS":"FAIL"),"");
    for (const p of t.pairs) lines.push("- L"+p.high+" 对 L"+(p.high-1)+" · "+p.wins+"/"+p.games+
      " · "+pct(p.rate)+"% · 95% 区间 ["+p.ci95.map(x=>pct(x)+"%").join(", ")+"] · "+(p.passed?"PASS":"FAIL"));
  }
  return lines.join("\n")+"\n";
}

const runner = createRunner({entry:module,worker:require.resolve("./game.cjs"),name:"ai-calibration",
  description:"三组相邻难度，共用 128 次洗牌，共 3456 局。",schedule,checkSeeds,report,summary});
if (require.main===module) runner.main(process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {schedule,checkSeeds,progress,judgeTable,tableResults,report,summary};
