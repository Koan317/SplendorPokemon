const {estimate} = require("../l6-diagnostic/statistics.cjs");
const sum = a=>a.reduce((s,x)=>s+x,0);
const opponents = ["L3","L4","R4+","L6"];
function timing(ms) {
  if (!ms.length) return null;
  ms.sort((a,b)=>a-b);
  return {count:ms.length,meanMs:sum(ms)/ms.length,p95Ms:ms[Math.ceil(ms.length*.95)-1]};
}

function compare(rows,after,before) {
  const win = (r,f)=>Number(f(r)===r.seat);
  const delta = r=>win(r,after)-win(r,before);
  return {games:rows.length,wins:sum(rows.map(r=>win(r,after))),baseWins:sum(rows.map(r=>win(r,before))),
    rescued:rows.filter(r=>delta(r)>0).length,lost:rows.filter(r=>delta(r)<0).length,
    gain:estimate(rows,delta),rate:estimate(rows,r=>win(r,after)),
    seats:[0,1].map(s=>estimate(rows.filter(r=>r.seat===s),delta))};
}

function planning(rows) {
  const out = {};
  const base = r=>r.base, once = r=>r.missing?r.base:r.once;
  const dynamic = r=>r.missing?r.base:r.dynamic.winner;
  const frozen = r=>r.missing?r.base:r.frozen10.winner;
  for (const opponent of ["L3","L4"]) {
    const all = rows.filter(r=>r.opponent===opponent);
    if (!all.length) continue;
    const roots = all.filter(r=>!r.missing);
    out[opponent] = {roots:roots.length,missing:all.length-roots.length,
      legal:sum(roots.map(r=>r.first.lines.length)),
      firstRecoverable:roots.filter(r=>r.base!==r.seat && r.possible).length,
      single:compare(all,once,base),dynamic:compare(all,dynamic,base),
      extra:compare(all,dynamic,once),frozen10:compare(all,frozen,base),
      versusFrozen:compare(all,dynamic,frozen),
      dynamicTime:timing(roots.flatMap(r=>r.dynamic.choices.map(c=>c.ms))),
      frozenTime:timing(roots.flatMap(r=>r.frozen10.choices.map(c=>c.ms)))};
  }
  const old = rows.find(r=>r.previousLoss);
  if (old) {
    const r = old.previousLoss.same ? old : old.previousLoss;
    out.case16 = {possible:r.possible,dynamicWin:r.dynamic.winner===old.seat};
  }
  return out;
}

function panel(rows) {
  const base = r=>r.base.winner, next = r=>r.next.winner;
  const byOpponent = {};
  for (const key of opponents) {
    const subset = rows.filter(r=>r.opponent===key);
    if (subset.length) byOpponent[key] = compare(subset,next,base);
  }
  const total = compare(rows,next,base), searched = rows.filter(r=>r.search);
  const promote = Object.keys(byOpponent).length===opponents.length && total.gain.mean>=.03 &&
    Object.values(byOpponent).every(p=>p.gain.mean>=-.05);
  return {total,byOpponent,promote,search:searched.length ? compare(searched,r=>r.search.winner,next) : null,
    directTime:timing(rows.flatMap(r=>r.next.ms)),searchTime:timing(searched.flatMap(r=>r.search.ms))};
}

function summary(status,reason,rows,total,stats,smoke) {
  const lines = ["# 双人残局重规划与自博弈吞吐试验","",
    `工程进度 ${rows.length}/${total}，${status}。${reason}`];
  if (smoke || status!=="complete") return lines.concat("","仅供工程检查，不能判断强度。").join("\n");
  const fmt = e=>(100*e.mean).toFixed(2)+" ["+e.ci95.map(v=>(100*v).toFixed(2)).join(", ")+"]";
  lines.push("","## 质量诊断","",
    "同一开局、同一座位，从指定残局开始替换策略。未触发时各版沿用对照结果。区间按洗牌聚类，单位为百分点。",
    "","|实际对手|对照|挽回|丢胜|净差及 95% 区间|","|---|---|---:|---:|---|");
  for (const key of ["L3","L4"]) {
    const g = stats.planning[key];
    for (const [label,p] of [["仅换首步 − R4+",g.single],["重规划 − R4+",g.dynamic],
      ["重规划 − 仅换首步",g.extra],["冻结十步 − R4+",g.frozen10],["重规划 − 冻结十步",g.versusFrozen]]) {
      lines.push(`| ${key} | ${label} | ${p.rescued} | ${p.lost} | ${fmt(p.gain)} |`);
    }
  }
  for (const key of ["L3","L4"]) {
    const g = stats.planning[key];
    lines.push("",`对 ${key} 触发 ${g.roots} 局，未触发 ${g.missing} 局。事后单步可挽回 ${g.firstRecoverable} 局。`);
  }
  const c = stats.planning.case16;
  lines.push("",`第 16 批的未解败局，单步可挽回 ${c.possible?"是":"否"}，重规划获胜 ${c.dynamicWin?"是":"否"}。未胜仍不能排除其他多步解。`,
    "","## 更新闭环","", "直推晋级仅用于开发筛选。搜索对照仅对 L3。");
  for (const gen of [1,2]) {
    const train = stats["train"+gen], d = stats["panel"+gen];
    lines.push("",`第 ${gen} 轮生成 ${train.games} 局，${train.samples} 个决策。直推对父代 ${fmt(d.total.gain)}，${d.promote?"开发晋级":"保留父代"}。加搜索对直推 ${fmt(d.search.gain)}。`);
    lines.push("",`生成阶段跨度 ${train.spanSeconds.toFixed(2)} 秒，评测阶段跨度 ${d.spanSeconds.toFixed(2)} 秒。累计工作线程时间 ${(train.workerSeconds+d.workerSeconds).toFixed(2)} 秒。`);
  }
  lines.push("","阶段跨度包含同一阶段中间的关机与暂停。中断后应结合 RUN.jsonl 检查吞吐。");
  const extra = stats.planning.L4.extra.gain;
  lines.push("","## 结论与限制","",extra.mean>=.05 && extra.ci95[0]>0 ?
    "对 L4 候选的反复规划相对只换首步达到开发信号，值得另做独立验证。" :
    "对 L4 候选未见达到预定幅度且区间排除零的重规划增益，暂不扩大搜索。",
    "本批只用双人开发数据。单步可挽回依赖指定续局，无法推出最优解。小样本自博弈只测工程吞吐，尚不能批准换模或蒸馏。");
  return lines.join("\n");
}
module.exports = {opponents,planning,panel,summary};
