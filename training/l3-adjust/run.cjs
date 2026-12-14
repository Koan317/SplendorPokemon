const assert = require("node:assert/strict");
const {hash} = require("../l4-oracle/protocol.cjs");
const {createRunner} = require("../acceptance-runner.cjs");
const prior = require("../l4-acceptance/protocol.cjs");
const calibration = require("../ai-calibration/run.cjs");
const {interval} = require("../../audit/seed-interval.cjs");

function schedule(smoke) {
  const profile = smoke ? "smoke" : "development";
  const adjacent = Array.from({length:smoke?1:48},(_,i)=>
    parseInt(hash("l3-adjust-v1/"+profile+"/"+i).slice(0,8),16));
  assert.equal(new Set(adjacent).size,adjacent.length);
  assert.ok(adjacent.every(s=>s>1000000));
  const {floor,maxSpread,bootstrap,maxActions} = calibration.schedule(true).config;
  const shares = smoke ? [40] : [0,20,40,60,80];
  const jobs = [];
  for (const seed of adjacent) for (const n of [2,3,4]) {
    for (let seat=0;seat<(smoke?1:n);seat++) {
      const add = (high,percent,masked=false)=>jobs.push({index:jobs.length,seed,n,high,seat,percent,masked});
      // L2 vs L1 is identical for every candidate. Run it only once.
      if (!smoke || n===2) add(2,0);
      for (const share of shares) {
        if (!smoke || n===3) {
          add(3,share);
          add(3,share,true);
        }
        if (!smoke || n===4) add(4,share);
      }
    }
  }
  return {jobs,config:{version:1,profile,seeds:{adjacent},maxActions,floor,maxSpread,bootstrap,
    shares,policy:"L3 and L2 action scores, percent L2; 0 is published control",
    selection:"Common share first, then per size. Require nonnegative mean visibility gain."}};
}

function checkSeeds(config,additional=[],parentSignature=null) {
  const excluded = [schedule(config.profile!=="smoke").config.seeds,...additional];
  for (const smoke of [true,false]) excluded.push(prior.schedule(smoke).config.seeds,
    prior.adjacentSchedule(smoke).config.seeds,calibration.schedule(smoke).config.seeds);
  return prior.checkSeeds(config,excluded,parentSignature);
}

function visibility(config,rows,n,percent) {
  const visible = rows.filter(r=>r.job.n===n && r.job.high===3 && !r.job.masked && r.job.percent===percent);
  const masked = rows.filter(r=>r.job.n===n && r.job.high===3 && r.job.masked && r.job.percent===percent);
  assert.equal(visible.length,config.seeds.adjacent.length*n);
  assert.equal(masked.length,visible.length);
  let changed = 0, maskedWins = 0;
  const net = new Map(config.seeds.adjacent.map(seed=>[seed,0]));
  for (const [i,{job,on}] of visible.entries()) {
    const off = masked[i];
    assert.equal(off.job.seed,job.seed);
    assert.equal(off.job.seat,job.seat);
    const won = Number(off.on.winner===job.seat);
    maskedWins+=won;
    if (on.moves.length!==off.on.moves.length || on.moves.some((id,j)=>id!==off.on.moves[j])) changed++;
    net.set(job.seed,net.get(job.seed)+Number(on.winner===job.seat)-won);
  }
  const bySeed = [...net.values()];
  return {maskedWins,changed,bySeed,gain:bySeed.reduce((a,b)=>a+b,0)/visible.length};
}

// Compare only development rows. Integer seat weights preserve an exact zero gain.
function selection(candidates,fixed=[]) {
  const options = candidates.filter(c=>c.percent>0);
  function assess(tables) {
    if (!tables.every(t=>t.passed && t.visibility.changed>0)) return null;
    const differences = tables[0].visibility.bySeed.map((_,i)=>
      tables.reduce((sum,t)=>sum+t.visibility.bySeed[i]*(12/t.n),0));
    const total = differences.reduce((a,b)=>a+b,0);
    if (total<0) return null;
    return {percentBySize:Object.fromEntries(tables.map(t=>[t.n,t.percent])),
      worstSpread:Math.max(...tables.map(t=>t.spread)),gain:total/(36*differences.length),
      gainCI95:interval(differences).map(x=>x/36)};
  }
  const common = fixed.length ? [] : options.map(c=>assess(c.tables)).filter(Boolean);
  if (common.length) return common.sort((a,b)=>a.worstSpread-b.worstSpread ||
    a.percentBySize[2]-b.percentBySize[2])[0];
  const pool = [...fixed,...options.flatMap(c=>c.tables)];
  const best = [2,3,4].map(n=>pool
    .filter(t=>t.n===n && t.passed && t.visibility.changed>0)
    .sort((a,b)=>a.spread-b.spread || a.percent-b.percent)[0]);
  return best.every(Boolean) ? assess(best) : null;
}

function report(stage,rows) {
  const r = calibration.progress(stage,rows);
  if (r.status!=="complete" || r.profile==="smoke") return r;
  const {config} = stage;
  r.candidates = config.shares.map(percent=>{
    const active = rows.filter(r=>!r.job.masked && (r.job.high===2 || r.job.percent===percent));
    const tables = calibration.tableResults(config,active).map(t=>({...t,percent,
      visibility:visibility(config,rows,t.n,percent)}));
    return {percent,tables};
  });
  r.recommendation = selection(r.candidates);
  return r;
}

function summary(r) {
  const lines = ["# L3 调档开发集",r.profile+" · "+r.status+" · "+r.completed+"/"+r.planned+" 局 · 正式验收 NOT RUN"];
  const pct = x=>(100*x).toFixed(2);
  if (r.candidates) {
    lines.push("","胜率按 L2 对 L1、L3 对 L2、L4 对 L3 排列。极差、公开信息收益单位为百分点。");
    for (const c of r.candidates) {
      lines.push("","## L2 评分占 "+c.percent+"%"+(c.percent===0?"（现行对照）":""));
      for (const t of c.tables) lines.push("- "+t.n+" 人 · "+t.pairs.map(p=>pct(p.rate)+"%").join(" / ")+
        " · 极差 "+pct(t.spread)+" · 信息收益 "+pct(t.visibility.gain)+" · "+(t.passed?"开发门槛满足":"开发门槛未满足"));
    }
    const best = r.recommendation;
    lines.push("",best ? "建议双人、三人、四人分别使用 "+[2,3,4].map(n=>best.percentBySize[n]+"%").join("、")+
      " 的 L2 评分。等权信息收益 "+pct(best.gain)+" 个百分点。" : "未选出候选，停止。");
    lines.push("仅供开发筛选。保留正式游戏策略。");
  }
  return lines.join("\n")+"\n";
}

const runner = createRunner({entry:module,worker:require.resolve("./game.cjs"),name:"l3-adjust",
  description:"仅开发筛选，48 次洗牌，共 6912 局。",schedule,checkSeeds,report,summary});
if (require.main===module) runner.main(process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {schedule,checkSeeds,visibility,selection,report,summary};
