const assert = require("node:assert/strict");
const {estimate} = require("../l6-diagnostic/statistics.cjs");
const {opponents} = require("../l6-routes/report.cjs");

const win = (r,k)=>Number(r.results[k].winner===r.seat);
const sum = a=>a.reduce((s,n)=>s+n,0);
function compare(rows,after,before) {
  const delta = r=>win(r,after)-win(r,before);
  return {after,before,games:rows.length,wins:sum(rows.map(r=>win(r,after))),
    baseWins:sum(rows.map(r=>win(r,before))),gain:estimate(rows,delta),
    rescued:rows.filter(r=>delta(r)>0).length,lost:rows.filter(r=>delta(r)<0).length,
    bySeat:[0,1].map(s=>estimate(rows.filter(r=>r.seat===s),delta))};
}

function table(rows) {
  const panel = {};
  for (const [a,b] of [["next","parent"],["next","initial"],["searched","initialSearch"],
    ["searched","frozen"],["searched","next"],["initialSearch","initial"]]) {
    if (rows[0].results[b]) panel[a+"-"+b] = compare(rows,a,b);
  }
  return panel;
}
function performanceOf(rows) {
  const costs = {};
  for (const k of Object.keys(rows[0].results)) {
    const times = rows.flatMap(r=>r.results[k].ms).sort((a,b)=>a-b);
    costs[k] = {multi:times.length,cpuSeconds:sum(rows.map(r=>r.results[k].cpu))/1e6,
      meanMs:times.length?sum(times)/times.length:null,p95Ms:times[Math.ceil(times.length*.95)-1]??null};
  }
  return costs;
}

function assess(rows,limits) {
  const byOpponent = {};
  for (const name of opponents) {
    const group = rows.filter(r=>r.opponent===name);
    if (group.length) byOpponent[name] = table(group);
  }
  const pooled = table(rows), costs = performanceOf(rows);
  const stats = {pooled,byOpponent,costs};
  if (rows[0].kind==="dev") {
    const main = pooled["next-parent"];
    stats.promote = Object.keys(byOpponent).length===opponents.length &&
      main.gain.mean>=limits.promote &&
      Object.values(byOpponent).every(t=>t["next-parent"].gain.mean>=-limits.regress);
    stats.changedGames = rows.filter(r=>r.results.parent.moves.some((id,i)=>r.results.next.moves[i]!==id)).length;
  } else {
    assert.equal(rows[0].kind,"holdout");
    const pass = x=>x.gain.mean>=limits.gain && x.gain.ci95?.[0]>0;
    stats.passed = pass(pooled["searched-initialSearch"]) && pass(pooled["searched-frozen"]);
  }
  return stats;
}

const fmt = g=>g?(100*g.mean).toFixed(2)+" ["+(g.ci95?.map(x=>(100*x).toFixed(2)).join(", ")??"样本不足")+"]":"无数据";
function summary(profile,result) {
  const {status,completed,planned,reason,curve,holdout,trainMs,trainingGames} = result;
  const lines = [result.exploration?"# 第 27 批 · 探索强度对照":"# 第 26 批 · 双人迭代自博弈","",
    "已保存 "+completed+"/"+planned+" 个任务，状态 "+status+"。"+reason,
    "训练阶段累计用时 "+(trainMs/60000).toFixed(2)+" 分钟，生成 "+trainingGames+" 局。每局核对合法动作和正式赢家。"];
  if (profile==="smoke") return lines.concat("","工程冒烟，不评价模型质量。").join("\n");
  if (result.exploration) lines.push(...require("../l6-exploration/report.cjs").details(result));
  lines.push("","## 开发曲线","",
    "| 轮次 | 累计生成局 | 累计分钟 | 直推对父代 | 直推对初始 | 同搜索对初始 | 加搜索对冻结 L6 | 晋级 |",
    "|---:|---:|---:|---|---|---|---|---|");
  for (const c of curve) {
    const p = c.stats.pooled;
    lines.push("| "+[c.round,c.games,(c.elapsedMs/60000).toFixed(2),...["next-parent","next-initial",
      "searched-initialSearch","searched-frozen"].map(k=>fmt(p[k].gain)),c.stats.promote?"是":"否"].join(" | ")+" |");
  }
  lines.push("","胜率差单位为百分点。按洗牌聚类给出逐项 95% 区间。开发集只用于筛选，晋级按直推对父代的配对胜率判断。");
  if (status!=="complete") return lines.concat("","批次尚未完成，不出具质量结论。").join("\n");
  if (!holdout) return lines.concat("","未进行独立验证，不据开发结果宣称模型变强。").join("\n");
  lines.push("","## 锁定快照的独立结果","",
    "| 对手 | 比较 | 胜 / 对照胜 / 总数 | 挽回 / 丢胜 | 胜率差及区间 |",
    "|---|---|---:|---:|---|");
  const names = {"next-initial":"直推对初始直推","searched-initialSearch":"同搜索对初始",
    "searched-frozen":"加搜索对冻结 L6","searched-next":"同快照加搜索对直推","initialSearch-initial":"初始加搜索对直推"};
  for (const [name,p] of Object.entries({"合并":holdout.pooled,...holdout.byOpponent})) {
    for (const [k,d] of Object.entries(p)) {
      lines.push("| "+[name,names[k],[d.wins,d.baseWins,d.games].join(" / "),d.rescued+" / "+d.lost,fmt(d.gain)].join(" | ")+" |");
    }
  }
  lines.push("","## 质量与边界","",holdout.passed?"两项预设的合并比较均达研究门槛，保留候选供复核。":"未同时达到两项研究门槛，保留冻结十步基准。",
    "同搜索比较固定候选宽度和深度，实际耗时另见 RESULTS.json。初始加搜索与冻结十步的决策可能重合。两项比较共享对局。",
    "只覆盖双人、指定对手和离线全知环境。未验证多人迁移，未部署模型。");
  return lines.join("\n");
}
module.exports = {assess,compare,summary};
