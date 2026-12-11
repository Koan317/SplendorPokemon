const {estimate} = require("../l6-diagnostic/statistics.cjs");

function counts(trials) {
  let changed = 0, rescued = 0, lost = 0;
  for (const t of trials) {
    changed += Number(t.meanId !== t.l3Id);
    rescued += Number(t.l3Y > t.meanY);
    lost += Number(t.l3Y < t.meanY);
  }
  return {n:trials.length,changed,rescued,lost,net:rescued-lost};
}

function pairCounts(trials) {
  const result = {pairs:0,meanDifferent:0,l3Different:0,meanFlip:0,l3Flip:0};
  for (const [i,a] of trials.entries()) for (const b of trials.slice(0,i)) {
    result.pairs++;
    result.meanDifferent += Number(a.meanId !== b.meanId);
    result.l3Different += Number(a.l3Id !== b.l3Id);
    result.meanFlip += Number(a.meanY !== b.meanY);
    result.l3Flip += Number(a.l3Y !== b.l3Y);
  }
  return result;
}

function selectionStats(rows) {
  const sum = key => rows.reduce((a,r) => a+r[key],0);
  return {n:sum("n"),changed:sum("changed"),rescued:sum("rescued"),lost:sum("lost"),net:sum("net"),
    changeRate:estimate(rows,r => r.changed/r.n),netRate:estimate(rows,r => r.net/r.n)};
}

function summarize(_,rows) {
  const roots = rows.map(r => ({seed:r.seed,...counts(r.trials),...pairCounts(r.trials)}));
  const historical = rows.map(r => ({seed:r.seed,...counts([r.original])}));
  const trials = selectionStats(roots);
  const stability = Object.fromEntries(["meanDifferent","l3Different","meanFlip","l3Flip"].map(k =>
    [k,estimate(roots,r => r[k]/r.pairs)]));
  stability.disagreementReduction = estimate(roots,r => (r.meanDifferent-r.l3Different)/r.pairs);
  return {trials,historical:selectionStats(historical),stability,
    pairs:roots.reduce((a,r) => a+r.pairs,0),
    addedLabels:rows.reduce((a,r) => a+Object.keys(r.added).length,0),
    keepForDevelopment:trials.netRate.ci95?.[0] > 0 && stability.disagreementReduction.mean > 0};
}

function summary(status,reason,rows,total,stats,smoke) {
  const lines = ["# MCTS 并列选招复核","",`工程进度 ${rows.length}/${total}，状态 ${status}。${reason}`];
  if (smoke || status !== "complete") return lines.concat("","正式质量结论待完整开发批次。").join("\n");
  const s = stats.development;
  const fmt = e => (100*e.mean).toFixed(2)+"%（洗牌聚类 95% 区间 "+
    e.ci95.map(v => (100*v).toFixed(2)+"%").join(" 至 ")+"）";
  lines.push("",`已复核历史首选、根状态和 L3 顺序，新增 ${s.addedLabels} 个同根动作标签。`,
    "",`新种子共 ${s.trials.n} 次。改选率 ${fmt(s.trials.changeRate)}，挽回 ${s.trials.rescued} 次，新增丢胜 ${s.trials.lost} 次，净收益 ${fmt(s.trials.netRate)}。`,
    "",`同一局面换随机数，${s.pairs} 个配对。首选分歧率从 ${fmt(s.stability.meanDifferent)} 变为 ${fmt(s.stability.l3Different)}；胜负翻转率从 ${fmt(s.stability.meanFlip)} 变为 ${fmt(s.stability.l3Flip)}。`,
    "",`历史原种子单列：改选 ${s.historical.changed}/${s.historical.n}，挽回 ${s.historical.rescued}，新增丢胜 ${s.historical.lost}，净收益 ${fmt(s.historical.netRate)}。`,
    "",s.keepForDevelopment ? "通过开发筛选，可保留为实验候选。" : "未通过开发筛选，本项并列选招研究结题。",
    "","收益仅针对这 8 次双人开发洗牌、给定真实牌序和固定 L3 续局。整局对战强度仍待独立证据。");
  return lines.join("\n");
}
module.exports = {summarize,summary};
