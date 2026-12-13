// Factorial contrasts on one common panel. Every row contains the four potential
// outcomes for one shuffle, focal seat and opponent. Bootstrap whole shuffles.
const {estimate} = require("../l6-diagnostic/statistics.cjs");
const {compare} = require("../l6-selfplay/report.cjs");

const win = (r,k)=>Number(r.results[k].winner===r.seat);
const interaction = r=>win(r,"both")-win(r,"rank")-win(r,"leaf")+win(r,"base");
const effects = {
  rankOnly:r=>win(r,"rank")-win(r,"base"),
  leafOnly:r=>win(r,"leaf")-win(r,"base"),
  interaction,
  total:r=>win(r,"both")-win(r,"base"),
  rankAverage:r=>effects.rankOnly(r)+interaction(r)/2,
  leafAverage:r=>effects.leafOnly(r)+interaction(r)/2,
  difference:r=>win(r,"rank")-win(r,"leaf")
};
function panel(rows) {
  const measures = Object.fromEntries(Object.entries(effects).map(([k,fn])=>[k,estimate(rows,fn)]));
  const contrasts = {};
  for (const [a,b] of [["both","base"],["rank","base"],["leaf","base"],["both","rank"],["both","leaf"],["rank","leaf"]]) {
    const changed = rows.filter(({results:r})=>r[a].moves.length!==r[b].moves.length ||
      r[a].moves.some((id,i)=>r[b].moves[i]!==id)).length;
    contrasts[a+"-"+b] = {...compare(rows,a,b),changed};
  }
  return {measures,contrasts};
}

function analyze(rows) {
  return [...new Set(rows.map(r=>r.round))].map(round=>{
    const group = rows.filter(r=>r.round===round);
    const byOpponent = {};
    for (const o of new Set(group.map(r=>r.opponent))) byOpponent[o] = panel(group.filter(r=>r.opponent===o));
    return {round,pooled:panel(group),byOpponent,
      bySeat:[0,1].map(s=>panel(group.filter(r=>r.seat===s)))};
  });
}

function describe(r) {
  const lines = ["","第 27 批双人开发集诊断。复用初始与全新两条路线，仅补算两条交叉路线。原裁定不变，未独立验收。",
    "耗时来源分列在 RESULTS.json，跨批耗时不作速度比较。"];
  if (!r.rounds) return lines.join("\n");
  const pct = n=>(100*n).toFixed(2);
  const fmt = g=>pct(g.mean)+(g.ci95?" ["+g.ci95.map(pct).join(", ")+"]":" [洗牌不足]");
  for (const {round,pooled,byOpponent} of r.rounds) {
    lines.push("","## 第 "+round+" 轮","",
      "配对胜率差以百分点计。方括号为按洗牌聚类的逐项 95% 区间。","","| 对手 | 仅换排序 | 仅换估值 | 交互 | 同时换 |",
      "|---|---:|---:|---:|---:|");
    for (const [name,{measures:m}] of Object.entries({"合并":pooled,...byOpponent})) {
      lines.push("| "+[name,m.rankOnly,m.leafOnly,m.interaction,m.total].map((x,i)=>i?fmt(x):x).join(" | ")+" |");
    }
    const m = pooled.measures;
    lines.push("","按两种替换顺序取平均，排序 "+fmt(m.rankAverage)+"，估值 "+fmt(m.leafAverage)+
      "，排序减估值 "+fmt(m.difference)+"。两项平均贡献已均分交互，不再加一次交互。");
  }
  return lines.join("\n");
}
module.exports = {analyze,describe};
