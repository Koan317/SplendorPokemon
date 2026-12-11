const {estimate} = require("../l6-diagnostic/statistics.cjs");
const win = (r,g)=>Number(g.winner===r.seat);
const capped = g=>Math.min(g.first18 ?? 31,31);

function describe(rows) {
  const won = r=>win(r,r.candidate)-win(r,r.original);
  const reached = g=>Number(g.first18!==null);
  return {pairs:rows.length,changed:rows.filter(r=>r.candidate.changes.length).length,
    rescued:rows.filter(r=>won(r)>0).length,lost:rows.filter(r=>won(r)<0).length,
    originalWins:rows.filter(r=>win(r,r.original)).length,candidateWins:rows.filter(r=>win(r,r.candidate)).length,
    originalReached:rows.filter(r=>reached(r.original)).length,candidateReached:rows.filter(r=>reached(r.candidate)).length,
    winGain:estimate(rows,won),reachGain:estimate(rows,r=>reached(r.candidate)-reached(r.original)),
    turnsSaved:estimate(rows,r=>capped(r.original)-capped(r.candidate)),
    bothReachedTurnsSaved:estimate(rows,r=>r.original.first18!==null && r.candidate.first18!==null ?
      r.original.first18-r.candidate.first18 : null)};
}
function summarize(split,rows) {
  if (split==="cases") {
    const choices=rows.flatMap(r=>r.choices);
    return {checked:choices.length,changed:choices.filter(c=>c.id!==c.original).length,
      changedAtLoss:choices.filter(c=>c.priorLoss>0 && c.id!==c.original).length};
  }
  const tables=Object.fromEntries([...new Set(rows.map(r=>r.n))].map(n=>[n,describe(rows.filter(r=>r.n===n))]));
  const bySeed=[...new Set(rows.map(r=>r.seed))].map(seed=>{
    const group=rows.filter(r=>r.seed===seed);
    function equalTables(metric) {
      const means=Object.keys(tables).map(n=>{
        const table=group.filter(r=>r.n===Number(n));
        return table.reduce((sum,r)=>sum+metric(r),0)/table.length;
      });
      return means.reduce((a,b)=>a+b)/means.length;
    }
    return {seed,win:equalTables(r=>win(r,r.candidate)-win(r,r.original)),
      turns:equalTables(r=>capped(r.original)-capped(r.candidate))};
  });
  return {tables,winGain:estimate(bySeed,r=>r.win),turnsSaved:estimate(bySeed,r=>r.turns)};
}
function summary(status,reason,rows,total,stats,smoke) {
  const lines=["# R4 公开牌面同回合达标试验","",`工程进度 ${rows.length}/${total}，状态 ${status}。${reason}`];
  if (status!=="complete" || smoke) return lines.concat("","正式强度待完整新洗牌评测。").join("\n");
  function fmt(e,scale) {return [e.mean,...e.ci95].map(x=>(scale*x).toFixed(2)).join(" / ");}
  lines.push("",`复盘旧局面 ${stats.cases.checked} 个动作，其中 ${stats.cases.changedAtLoss} 个已知慢招触发改选。`,
    "","|人数|改选局/配对|挽回/新增丢胜|正式胜率差（百分点）|节省回合|","|---|---|---|---|---|");
  for (const [n,t] of Object.entries(stats.fresh.tables)) {
    lines.push(`| ${n} | ${t.changed}/${t.pairs} | ${t.rescued}/${t.lost} | ${fmt(t.winGain,100)} | ${fmt(t.turnsSaved,1)} |`);
  }
  lines.push("",`分桌等权胜率差 ${fmt(stats.fresh.winGain,100)} 个百分点；节省回合 ${fmt(stats.fresh.turnsSaved,1)}。`,
    "",stats.fresh.winGain.ci95[0]>0 && stats.fresh.winGain.mean>=.05 ?
      "达到预定的正向实质提升研究门槛。" : "尚未达到预定的正向实质提升研究门槛。",
    "","数值顺序为点估计、洗牌聚类 95% 区间下界、上界。到第 30 回合仍未达标或关局前未达标按 31 计。双方均达标子集及达标率另见 RESULTS.json。开发案例仅用于机制复盘。");
  return lines.join("\n");
}
module.exports={summarize,summary};
