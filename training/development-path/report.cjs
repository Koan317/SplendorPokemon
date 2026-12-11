function summarize(_,rows) {
  const found = rows.filter(r => !r.missing).map(r => r.result);
  const exact = found.filter(r => r.free.exact).length;
  return {planned:rows.length,missing:rows.length-found.length,exact,
    firstMoveProvedSlower:found.filter(r => r.firstMoveLoss.lower>0).length,
    firstMoveProvedOptimal:found.filter(r => r.firstMoveLoss.upper===0).length,
    reviewExpansion:rows.length===8 && exact>=4};
}

function summary(status,reason,rows,total,stats,smoke) {
  const lines = ["# 最短发展路径 · 无干扰残局","",`工程进度 ${rows.length}/${total}，状态 ${status}。${reason}`];
  if (smoke || status!=="complete") return lines.concat("","正式开发结论待完整批次。").join("\n");
  const show = (lo,hi) => lo===hi ? String(lo) : lo+" 至 "+(hi ?? "未知");
  lines.push("","| 洗牌 | 起始奖杯 | 自由最短回合 | 强制 R4 首步 | 首步损失回合 | 全程 R4 回合 | 最短首步数范围 | 停止原因 |",
    "|---|---:|---|---|---|---|---|---|");
  for (const row of rows) {
    if (row.missing) {lines.push(`| ${row.seed} | 缺样 | | | | | | |`);continue;}
    const {free,constrained,firstMoveLoss,shallow,tied,stop} = row.result;
    lines.push(`| ${row.seed} | ${row.trophies} | ${show(free.lower,free.upper)} | ${show(constrained.lower,constrained.upper)} | ${show(firstMoveLoss.lower,firstMoveLoss.upper)} | ${shallow.witness?.turns ?? "预算内未达标"} | ${show(tied.lower,tied.upper)} | ${stop} |`);
  }
  const s = stats.development;
  lines.push("",`已证最短 ${s.exact}/8，缺样 ${s.missing}。已证 R4 首步损失回合的局面 ${s.firstMoveProvedSlower} 个，已证零损失 ${s.firstMoveProvedOptimal} 个。`,
    "",s.reviewExpansion ? "达到讨论扩展的工具覆盖门槛。" : "尚未达到扩展门槛，先检查缺样、搜索界与成本。",
    "","距离衡量首次达到 18 分。上界路线已经逐动作回放；正式赢家只记录于来源对局。冻结对手后的发展速度不能单独说明实战胜率。");
  return lines.join("\n");
}
module.exports = {summarize,summary};
