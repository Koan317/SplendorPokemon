const assert = require("node:assert/strict");
const {estimate} = require("../l6-diagnostic/statistics.cjs");
const {candidates} = require("./policy.cjs");

const win = (r,k)=>Number((r.missing?r.unchanged:r.results[k].winner)===r.seat);
const signal = g=>g?.mean>=0.05 && g.ci95?.[0]>0;

function compare(rows,arm,ref) {
  const delta = r=>win(r,arm)-win(r,ref);
  return {arm,ref,pairs:rows.length,wins:rows.filter(r=>win(r,arm)).length,
    referenceWins:rows.filter(r=>win(r,ref)).length,
    rescued:rows.filter(r=>delta(r)>0).length,lost:rows.filter(r=>delta(r)<0).length,
    gain:estimate(rows,delta),bySeat:[0,1].map(s=>estimate(rows.filter(r=>r.seat===s),delta))};
}

function selectCandidate(pooled,byOpponent) {
  return candidates.filter(k=>signal(pooled[k].gain) &&
    ["L3","L4"].every(o=>byOpponent[o].vsFrozen[k].gain.mean>=0))
    .sort((a,b)=>pooled[b].gain.mean-pooled[a].gain.mean)[0] ?? null;
}

function timing(ms) {
  ms.sort((a,b)=>a-b);
  return {count:ms.length,meanMs:ms.length?ms.reduce((a,b)=>a+b)/ms.length:null,
    p95Ms:ms[Math.ceil(ms.length*.95)-1] ?? null};
}

// Diagnose the same opening decision under three policies, not three
// independent games. Replanning can break even a unanimous first forecast.
function panel(rows,arms) {
  const active = rows.filter(r=>!r.missing);
  const vsFrozen = {}, vsJoint = {}, diagnostics = {};
  const slates = active.flatMap(r=>r.forecasts);
  const live = slates.filter(s=>s.archive===undefined);
  const work = {archived:slates.length-live.length,newSlates:live.length,
    simulatedActions:live.reduce((s,d)=>s+d.options.reduce((n,x)=>n+x.length,0),0),
    frozen:timing(active.flatMap(r=>r.results.frozen.choices?.map(c=>c.ms)??[]))};
  vsFrozen.joint = compare(rows,"joint","frozen");
  let disputed = 0, unanimousAvailable = 0, legal = 0;
  for (const arm of arms) {
    vsFrozen[arm] = compare(rows,arm,"frozen");
    vsJoint[arm] = compare(rows,arm,"joint");
    const counts = Array.from({length:4},()=>({roots:0,won:0}));
    let changed = 0, actions = 0;
    const ms = [];
    for (const r of active) {
      const line = r.results[arm], c = line.choices[0];
      assert.equal(c.step,0);
      if (c.id!==r.results.joint.moves[0]) changed++;
      const tables = c.refs.map(i=>r.forecasts[i].options);
      const votes = tables[0].map((_,j)=>tables.reduce((n,t)=>n+Number(t[j].winner===r.seat),0));
      if (arm===arms[0]) {
        disputed+=votes.filter(v=>v===1 || v===2).length;
        unanimousAvailable+=Number(votes.includes(3));
        legal+=votes.length;
      }
      const bucket = counts[votes[tables[0].findIndex(x=>x.id===c.id)]];
      bucket.roots++;
      bucket.won+=win(r,arm);
      for (const choice of line.choices) {
        const d = choice.refs.map(i=>r.forecasts[i]);
        actions+=d.reduce((s,f)=>s+f.options.reduce((n,x)=>n+x.length,0),0);
        if (d.every(f=>f.archive===undefined)) ms.push(d.reduce((s,f)=>s+f.ms,0));
      }
    }
    diagnostics[arm] = {changed,counts,actions,forecastTime:timing(ms)};
  }
  return {triggered:active.length,missing:rows.length-active.length,vsFrozen,vsJoint,work,
    first:{legal,disputed,unanimousAvailable},diagnostics};
}

function summarize(split,rows,selected) {
  assert.ok(rows.every(r=>r.selected===selected),"Checkpoint selection mismatch");
  if (split!=="development") {
    assert.ok(candidates.includes(selected));
    return panel(rows,[selected]);
  }
  const byOpponent = {};
  for (const o of ["L3","L4"]) byOpponent[o] = panel(rows.filter(r=>r.opponent===o),candidates);
  const pooled = Object.fromEntries([...candidates,"joint"].map(k=>[k,compare(rows,k,"frozen")]));
  return {pooled,byOpponent,selected:selectCandidate(pooled,byOpponent)};
}

function summary(status,reason,rows,planned,stats,smoke) {
  const lines = ["# 第 22 批 · 多种对手下的决策稳定性","",
    "已保存 "+rows.length+"/"+planned+" 项，状态 "+status+"。"+reason,
    "已保存轨迹经过合法性、决策前历史、选招和终局回放检查。"];
  if (smoke || status!=="complete") return lines.concat("","冒烟或未完成，暂无研究结论。").join("\n");
  const names = {mean:"均值",worst:"最坏情况",risk:"风险加权",joint:"历史预测",frozen:"冻结十步"};
  const fmt = g=>g?(100*g.mean).toFixed(2)+" ["+(g.ci95?.map(x=>(100*x).toFixed(2)).join(", ")??"样本不足")+"]":"无数据";
  const {pooled,byOpponent,selected} = stats.development;
  lines.push("","开发集锁定结果为"+(names[selected]??"无合格候选")+"。","",
    "| 分组 | 方案 | 对照 | 胜场 / 对照胜场 / 配对 | 挽回 / 丢胜 | 胜率差及 95% 区间（百分点） |",
    "|---|---|---|---:|---:|---|");
  function show(label,d) {
    lines.push("| "+[label,names[d.arm],names[d.ref],[d.wins,d.referenceWins,d.pairs].join(" / "),
      d.rescued+" / "+d.lost,fmt(d.gain)].join(" | ")+" |");
  }
  for (const d of Object.values(pooled)) show("开发合并",d);
  const groups = [["开发 L3",byOpponent.L3],["开发 L4",byOpponent.L4]];
  if (selected) groups.push(["新洗牌 L4",stats.replication],["新洗牌 L6",stats.transfer]);
  for (const [label,p] of groups) {
    for (const d of [...Object.values(p.vsFrozen),...Object.values(p.vsJoint)]) show(label,d);
  }
  lines.push("","## 预测分歧与成本","");
  for (const [label,p] of groups) {
    const {legal,disputed,unanimousAvailable} = p.first;
    lines.push("- "+label+" 的首步有 "+disputed+"/"+legal+" 个动作因对手策略改变预测胜负。"+
      unanimousAvailable+"/"+p.triggered+" 个局面存在三种预测全胜的动作。复用 "+p.work.archived+
      " 张候选表，新增 "+p.work.newSlates+" 张，共模拟 "+p.work.simulatedActions+" 步。");
    if (selected && p===stats.transfer || selected && p===stats.replication) {
      const d = p.diagnostics[selected], t = d.forecastTime, all = d.counts[3];
      lines.push("  首步预测全胜后实际赢 "+all.won+"/"+all.roots+"。三种对手推演耗时均值和 P95 约 "+
        (t.meanMs?.toFixed(1)??"无数据")+" / "+(t.p95Ms?.toFixed(1)??"无数据")+" 毫秒。");
    }
  }
  lines.push("","## 研究判断","");
  if (!selected) lines.push("停止筛选，保留原基线。没有动用新洗牌。");
  else {
    const tests = [stats.replication,stats.transfer];
    const hit = tests.every(p=>signal(p.vsFrozen[selected].gain));
    lines.push(hit?"两组独立对照均达到相对冻结十步的研究参考线，可讨论全程验证。":
      "两组独立对照未同时达到研究参考线，保留冻结十步。");
    lines.push(tests.every(p=>p.vsJoint[selected].gain.ci95?.[0]>0)?
      "两组对历史预测的胜率差区间下界均为正。":"尚无跨两组稳定优于历史预测的证据。");
  }
  lines.push("","按洗牌聚类给出逐项区间。仅验证双人全知残局切换，未做等算力或开局到终局的全程替换测试。",
    "耗时为各次新算候选表耗时之和，不含缓存、历史更新或调度。既有动态预测仅作参照。未训练模型，未改动正式 AI。");
  return lines.join("\n");
}
module.exports = {summarize,summary,selectCandidate};
