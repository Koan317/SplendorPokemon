const assert = require("node:assert/strict");
const {estimate} = require("../l6-diagnostic/statistics.cjs");
const candidates = ["history","self","joint"];

function win(r,arm) {
  return Number((r.missing ? r.unchanged : r.results[arm].winner)===r.seat);
}
function compare(rows,arm,ref) {
  const delta = r=>win(r,arm)-win(r,ref);
  return {arm,ref,pairs:rows.length,wins:rows.filter(r=>win(r,arm)).length,
    referenceWins:rows.filter(r=>win(r,ref)).length,
    rescued:rows.filter(r=>delta(r)>0).length,lost:rows.filter(r=>delta(r)<0).length,
    gain:estimate(rows,delta),bySeat:[0,1].map(s=>estimate(rows.filter(r=>r.seat===s),delta))};
}

function table(rows,arms) {
  const active = rows.filter(r=>!r.missing);
  const comparisons = [compare(rows,"legacy","once"),compare(rows,"legacy","frozen")];
  for (const arm of arms) {
    comparisons.push(compare(rows,arm,"legacy"),compare(rows,arm,"frozen"));
  }
  const out = {triggered:active.length,missing:rows.length-active.length,comparisons};
  if (arms.length===3) {
    comparisons.push(compare(rows,"joint","history"),compare(rows,"joint","self"));
    out.interaction = estimate(rows,r=>win(r,"joint")-win(r,"history")-win(r,"self")+win(r,"legacy"));
  }
  const costs = {}, accuracy = {};
  for (const arm of arms) {
    const calls = active.flatMap(r=>r.results[arm].choices.map(c=>r.forecasts[c.ref]));
    const times = calls.filter(c=>!c.archive).map(c=>c.ms).sort((a,b)=>a-b);
    costs[arm] = {choices:calls.length,usingL4:calls.filter(c=>c.reply==="L4").length,
      simulatedActions:calls.reduce((s,c)=>s+c.options.reduce((n,x)=>n+x.length,0),0),
      archived:calls.length-times.length,meanMs:times.length?times.reduce((a,b)=>a+b)/times.length:null,
      p95Ms:times[Math.ceil(times.length*.95)-1] ?? null};
    const followed = active.map(r=>r.results[arm].following).filter(Boolean);
    if (followed.length) {
      accuracy[arm] = Object.fromEntries(["seen","correct","L3","L4"].map(key=>
        [key,followed.reduce((n,f)=>n+f[key],0)]));
    }
  }
  return {...out,costs,accuracy};
}

function signal(gain) {
  return gain.mean>=.05 && gain.ci95?.[0]>0;
}

function development(rows) {
  const byOpponent = {};
  for (const opponent of ["L3","L4"]) {
    byOpponent[opponent] = table(rows.filter(r=>r.opponent===opponent),candidates);
  }
  const pooled = candidates.map(arm=>compare(rows,arm,"frozen"));
  const eligible = pooled.filter(c=>signal(c.gain) && Object.values(byOpponent).every(t=>
    t.comparisons.find(d=>d.arm===c.arm && d.ref==="frozen").gain.mean>=0));
  // Stable order on ties. Both opponents and seats share the same shuffle cluster.
  const selected = eligible.sort((a,b)=>b.gain.mean-a.gain.mean)[0]?.arm ?? null;
  return {byOpponent,pooled,selected};
}

function evaluate(rows,selected) {
  assert.ok(rows.every(r=>r.selected===selected),"Checkpoint references a different development selection");
  return table(rows,selected?[selected]:[]);
}

function summary(status,reason,rows,planned,stats,smoke) {
  const lines = ["# 己方续局与对手预测","",`工程进度 ${rows.length}/${planned}，${status}。${reason}`];
  if (smoke || status!=="complete") return lines.concat("","尚无完整离线结果。").join("\n");
  const labels = {legacy:"旧重规划",once:"只换首步",frozen:"冻结十步",history:"历史预测",self:"己方 L3",joint:"两项结合"};
  const selected = stats.development.selected;
  const fmt = g=>[g.mean,...g.ci95].map(x=>(100*x).toFixed(2)).join(" / ");
  lines.push("","## 开发筛选","",selected?`锁定候选为${labels[selected]}。`:"无候选通过开发筛选。");
  for (const d of stats.development.pooled) {
    lines.push("",`${labels[d.arm]} 对冻结十步合并差值、下界、上界（百分点）为 ${fmt(d.gain)}。`);
  }
  function show(name,t) {
    lines.push("",`## ${name}`,"",`触发 ${t.triggered} 局，未触发 ${t.missing} 局。未触发按共同结果计入。`,
      "","|方案|对照|胜场|对照胜场|挽回|新增丢胜|差值 / 95% 下界 / 上界（百分点）|",
      "|---|---|---:|---:|---:|---:|---:|");
    for (const d of t.comparisons) {
      lines.push(`| ${labels[d.arm]} | ${labels[d.ref]} | ${d.wins} | ${d.referenceWins} | ${d.rescued} | ${d.lost} | ${fmt(d.gain)} |`);
    }
    for (const [arm,x] of Object.entries(t.accuracy)) if (x.seen) {
      lines.push("",`${labels[arm]} 触发后逐步预测对手的可选动作，按历史预测命中 ${x.correct}/${x.seen}，同一轨迹固定预测 L3 命中 ${x.L3}，固定预测 L4 命中 ${x.L4}。`);
    }
  }
  for (const key of ["L3","L4"]) show("开发对手 "+key,stats.development.byOpponent[key]);
  show("独立复核 L4 候选",stats.replication);
  if (stats.transfer) show("独立迁移 冻结 L6 对手",stats.transfer);
  const replicated = signal(stats.replication.comparisons[0].gain);
  lines.push("","## 结果与边界","",replicated?"在 L4 候选面板复现了重规划相对仅换首步的正向信号。":
    "在 L4 候选面板上，重规划相对仅换首步未复现预设幅度且下界为正的信号。");
  if (selected) {
    const passes = [stats.replication,stats.transfer].every(t=>signal(
      t.comparisons.find(d=>d.arm===selected && d.ref==="frozen").gain));
    lines.push("",passes?"候选在两个独立对手面板均达到对冻结十步的研究门槛，建议另行整局验收。":
      "候选未在两个独立对手面板同时达到对冻结十步的研究门槛，保留原基线。");
  }
  lines.push("","按来源洗牌聚类给出逐项区间。仅验证双人、指定 R4+ 前缀及终局切换，未做等算力或开局到终局的全程替换测试。不得据此部署。");
  return lines.join("\n");
}
module.exports = {development,evaluate,summary};
