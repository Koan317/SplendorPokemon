const assert = require("node:assert/strict");
const {estimate} = require("../l6-diagnostic/statistics.cjs");
const {order,armsFor} = require("./game.cjs");

const sum = a=>a.reduce((s,n)=>s+n,0);
const win = (r,k)=>Number(r.results[k].winner===r.seat);
const signal = e=>e?.mean>=.05 && e.ci95?.[0]>0;

function compare(rows,arm,ref) {
  const delta = r=>win(r,arm)-win(r,ref);
  const bySeat = [0,1].map(s=>estimate(rows.filter(r=>r.seat===s),delta));
  const first = new Map(rows.filter(r=>r.seat===0).map(r=>[r.seed,r]));
  const seconds = rows.filter(r=>r.seat===1 && first.has(r.seed));
  return {arm,ref,pairs:rows.length,wins:sum(rows.map(r=>win(r,arm))),
    referenceWins:sum(rows.map(r=>win(r,ref))),
    rescued:rows.filter(r=>delta(r)>0).length,lost:rows.filter(r=>delta(r)<0).length,
    gain:estimate(rows,delta),bySeat,seatGap:estimate(seconds,r=>delta(r)-delta(first.get(r.seed)))};
}

function cost(rows,arm) {
  const times = [];
  let cpu = 0, allowance = 0, actions = 0, copies = 0, active = 0, zero = 0;
  let triggered = 0, overrun = 0;
  for (const r of rows) {
    const choices = r.results[arm].choices;
    triggered+=Number(choices.some(c=>c.method!=="frozen"));
    for (const c of choices) {
      const d = c.method==="risk"?r.records[c.ref]:c;
      cpu+=d.us+(c.base?.us??0);
      times.push(d.ms+(c.base?.ms??0));
      if (c.method==="risk") {
        actions+=sum(d.tables.map(t=>sum(t.lengths)))+(c.base?.actions??0);
        copies+=d.tables.length*d.ids.length+(c.base?.copies??0);
      } else {
        actions+=c.actions;
        copies+=c.copies;
      }
      if (c.method==="fixed") {
        allowance+=c.allowance;
        active+=c.us;
        zero+=Number(r.records[c.ref].us+(c.extra??0)===0);
        overrun+=Number(c.us>c.allowance*1.05);
      }
    }
  }
  times.sort((a,b)=>a-b);
  return {triggered,actions,copies,cpu,decisions:times.length,
    meanMs:times.length?sum(times)/times.length:null,p95Ms:times[Math.ceil(times.length*.95)-1]??null,
    ...(arm==="fixed"?{allowance,active,zero,overrun,ratio:allowance?active/allowance:null}:{})};
}

function panel(rows,selected,arms=armsFor(selected)) {
  const against = selected??"opening";
  const costs = Object.fromEntries(arms.map(arm=>[arm,cost(rows,arm)]));
  const vsFrozen = Object.fromEntries(arms.slice(1).map(arm=>[arm,compare(rows,arm,"frozen")]));
  const f = costs.fixed, risk = costs[against];
  const totalRatio = risk.cpu?f.cpu/risk.cpu:null;
  // A matched allowance is local to the same decision. Game lengths and
  // numbers of available actions can differ after the trajectories fork.
  const comparable = f.ratio!==null && Math.abs(f.ratio-1)<=.05 && totalRatio!==null &&
    Math.abs(totalRatio-1)<=.10 && f.triggered>0 && risk.triggered>0;
  const early = arms.includes("opening") ? compare(rows,"opening","late") : null;
  const extra = arms.includes("middle") ? [compare(rows,"middle","late"),compare(rows,"opening","middle")] : [];
  return {vsFrozen,early,extra,vsFixed:compare(rows,against,"fixed"),costs,totalRatio,comparable,
    measuredPositions:sum(rows.map(r=>r.records.length)),
    workerSeconds:sum(rows.map(r=>r.seconds))};
}

function selectCandidate(pooled,byOpponent) {
  const eligible = order.filter(arm=>signal(pooled[arm].gain) &&
    ["L3","L4"].every(k=>byOpponent[k].vsFrozen[arm].gain.mean>=0));
  return eligible.sort((a,b)=>pooled[b].gain.mean-pooled[a].gain.mean)[0]??null;
}

function develop(rows) {
  const byOpponent = {};
  for (const k of ["L3","L4"]) byOpponent[k] = panel(rows.filter(r=>r.opponent===k),null);
  const pooled = Object.fromEntries(order.map(arm=>[arm,compare(rows,arm,"frozen")]));
  return {byOpponent,pooled,selected:selectCandidate(pooled,byOpponent)};
}

function conclusion(stats,selected) {
  const tests = [stats.replication,stats.transfer];
  return {vsFrozen:tests.every(t=>signal(t.vsFrozen[selected].gain)),
    early:tests.every(t=>signal(t.early.gain)),matched:tests.every(t=>t.comparable),
    vsFixed:tests.every(t=>t.comparable && signal(t.vsFixed.gain))};
}

const names = {opening:"开局",middle:"6 分",late:"12 分",frozen:"冻结十步",fixed:"固定搜索"};
const fmt = g=>g?(100*g.mean).toFixed(2)+" ["+(g.ci95?.map(x=>(100*x).toFixed(2)).join(", ")??"样本不足")+"]":"无数据";
const ratio = x=>x==null?"无数据":x.toFixed(3);
function summary(status,reason,rows,planned,stats,smoke) {
  const lines = ["# 第 23 批 · 双人全程搜索与介入时点","",
    "已保存 "+rows.length+"/"+planned+" 项，状态 "+status+"。"+reason,
    "已保存的行动轨迹经引擎重放，核对切换时点、合法动作、历史权重、搜索预算和正式赢家。"];
  if (smoke || status!=="complete") return lines.concat("","冒烟或尚未完成，不出具质量结论。").join("\n");
  const {selected,byOpponent,pooled} = stats.development;
  lines.push("","开发集锁定结果为"+(names[selected]??"无合格候选")+"。前四项成本试测计入开发集一次。",
    "","| 分组 | 方案 | 对照 | 胜 / 对照胜 / 总数 | 挽回 / 丢胜 | 胜率差及区间 | 先手差 | 后手差 |",
    "|---|---|---|---:|---:|---|---|---|");
  function show(label,d) {
    lines.push("| "+[label,names[d.arm],names[d.ref],[d.wins,d.referenceWins,d.pairs].join(" / "),
      d.rescued+" / "+d.lost,fmt(d.gain),...d.bySeat.map(fmt)].join(" | ")+" |");
  }
  for (const d of Object.values(pooled)) show("开发合并",d);
  const groups = [["开发 L3",byOpponent.L3],["开发 L4",byOpponent.L4]];
  if (selected) groups.push(["独立 L4",stats.replication],["独立 L6",stats.transfer]);
  for (const [label,p] of groups) {
    for (const d of [...Object.values(p.vsFrozen),p.early,...p.extra,p.vsFixed]) show(label,d);
  }
  lines.push("","胜率差单位为百分点。按洗牌聚类给出逐项 95% 区间，座位差的配对区间另见 RESULTS.json。",
    "","## 计算成本","","| 分组 | 方案 | 触发局 | 多选决策 | CPU 秒 | 平均 / P95 毫秒 | 模拟动作 | 复制 |",
    "|---|---|---:|---:|---:|---:|---:|---:|");
  for (const [label,p] of groups) for (const [arm,c] of Object.entries(p.costs)) {
    lines.push("| "+[label,names[arm],c.triggered,c.decisions,(c.cpu/1e6).toFixed(2),
      ratio(c.meanMs)+" / "+ratio(c.p95Ms),c.actions,c.copies].join(" | ")+" |");
  }
  for (const [label,p] of groups) {
    lines.push("",label+" 固定搜索实际 CPU / 同局面授权预算为 "+ratio(p.costs.fixed.ratio)+
      "，整组固定搜索 / "+names[p.vsFixed.arm]+"方案 CPU 为 "+ratio(p.totalRatio)+
      "，"+(p.comparable?"符合成本容差。":"超出容差或缺少数据，不能认定同算力。"));
  }
  lines.push("","## 研究判断","");
  if (!selected) lines.push("开发集无合格候选，停止，未动用两组独立洗牌。");
  else {
    const result = conclusion(stats,selected);
    lines.push(result.vsFrozen?"锁定时点在两组独立对照均达到相对冻结十步的研究线。":"锁定时点未在两组独立对照同时达到相对冻结十步的研究线。",
      result.early?"开局相对 12 分介入在两组均达到研究线。":"没有充分证据表明开局介入比 12 分介入稳定多赢至少 5 个百分点。",
      result.vsFixed?"锁定时点对固定搜索的两组成本和胜率均达标。":
        result.matched?"成本符合容差，尚无稳定优于固定搜索的证据。":"成本可比性未通过，不得据此宣称同算力优势。");
  }
  lines.push("","研究线为净增至少 5 个百分点且区间下界大于零。未触发仍计入。成本按可选动作的搜索计，复用项按原成本归属，监测及对手成本不计。固定搜索的计时会随硬件和负载波动。",
    "仅研究双人全知策略，不能直接外推多人、公开信息或正式难度。未训练模型，未部署。");
  return lines.join("\n");
}
module.exports = {compare,cost,panel,selectCandidate,develop,summary,conclusion};
