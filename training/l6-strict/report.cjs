const assert = require("node:assert/strict");
const {compare,cost,panel} = require("../l6-timing/report.cjs");
const {opponents} = require("../l6-late/worker.cjs");
const {inspect,arms} = require("./worker.cjs");

const names = {L4:"L4 候选",L6:"冻结 L6",linear20:"二十步",mcts:"MCTS 128"};
const signal = g=>g?.mean>=.05 && g.ci95?.[0]>0;
function advance(pooled,groups) {
  return signal(pooled.gain) && opponents.every(k=>groups[k].vsLate.gain.mean>=0);
}

function group(rows,development) {
  const count = key=>rows.reduce((n,r)=>n+r.audit[key],0);
  const changes = rows.filter(r=>r.audit.first);
  const differing = changes.map(r=>({index:r.index,seed:r.seed,seat:r.seat,...r.audit.first,
    delta:Number(r.results.strict.winner===r.seat)-Number(r.results.late.winner===r.seat)}));
  const vsLate = compare(rows,"strict","late");
  assert.equal(differing.filter(d=>d.delta>0).length,vsLate.rescued);
  assert.equal(differing.filter(d=>d.delta<0).length,vsLate.lost);
  const diagnostics = {decisions:count("decisions"),tiesKept:count("kept"),
    strictChanges:count("improved"),diverged:changes.length,differing};
  if (development) return {vsLate,diagnostics,vsFrozen:{strict:compare(rows,"strict","frozen"),
    late:compare(rows,"late","frozen")},costs:Object.fromEntries(arms("development").map(k=>[k,cost(rows,k)]))};
  const {early,extra,...stats} = panel(rows,"strict",arms("validation"));
  return {...stats,vsLate,diagnostics};
}

function summarize(split,rows) {
  assert.ok(rows.length && rows.every(r=>r.split===split && r.selected==="strict"));
  for (const r of rows) assert.deepEqual(inspect(r),r.audit);
  const dev = split==="development";
  if (!dev) {
    assert.ok(rows.every(r=>r.opponent===split));
    return group(rows,false);
  }
  const groups = Object.fromEntries(opponents.map(k=>[k,group(rows.filter(r=>r.opponent===k),true)]));
  const pooled = compare(rows,"strict","late");
  return {groups,pooled,advance:advance(pooled,groups)};
}

function verdict(stats) {
  const all = opponents.map(k=>stats[k]);
  return {vsLate:all.every(p=>signal(p.vsLate.gain)),
    vsFrozen:all.every(p=>signal(p.vsFrozen.strict.gain)),
    comparable:all.every(p=>p.comparable),vsFixed:all.every(p=>p.comparable && signal(p.vsFixed.gain))};
}

const fmt = g=>g?(100*g.mean).toFixed(2)+" ["+(g.ci95?.map(x=>(100*x).toFixed(2)).join(", ")??"样本不足")+"]":"无数据";
function summary(status,reason,rows,planned,stats,smoke) {
  const lines = ["# 第 25 批 · 同分保留冻结十步","",
    "已保存 "+rows.length+"/"+planned+" 项，状态 "+status+"。"+reason,
    "已保存的对局经引擎重放，核对首处分歧的共同候选表、当前局面冻结动作、同分选择和正式赢家。"];
  if (smoke || status!=="complete") return lines.concat("","冒烟或尚未完成，不出具质量结论。").join("\n");
  const dev = stats.development;
  lines.push("","开发合并相对原 12 分方案净差为 "+fmt(dev.pooled.gain)+" 个百分点。所有未触发或未分歧局保留。",
    "","| 阶段 / 对手 | 实际分歧 / 配对 | 同分保留次数 | 新 / 旧 / 冻结胜场 | 对旧挽回 / 丢胜 | 对旧净差 | 对冻结净差 |",
    "|---|---:|---:|---:|---:|---|---|");
  const groups = opponents.map(k=>["开发 "+names[k],dev.groups[k]]);
  if (dev.advance) groups.push(...opponents.map(k=>["独立 "+names[k],stats[k]]));
  for (const [label,p] of groups) {
    const d = p.vsLate, b = p.vsFrozen.strict;
    lines.push("| "+[label,p.diagnostics.diverged+" / "+d.pairs,p.diagnostics.tiesKept,
      [d.wins,d.referenceWins,b.referenceWins].join(" / "),d.rescued+" / "+d.lost,fmt(d.gain),fmt(b.gain)].join(" | ")+" |");
  }
  lines.push("","差值单位为百分点。按洗牌聚类给出逐项 95% 区间。分座位结果、增益差、首次分歧动作及耗时见 RESULTS.json。");
  if (dev.advance) {
    const v = verdict(stats);
    lines.push("","| 独立对手 | 新方案对固定搜索净差 | 固定搜索 / 授权 CPU | 固定搜索 / 新方案 CPU | 成本可比 |",
      "|---|---|---:|---:|---|");
    for (const k of opponents) {
      const p = stats[k];
      lines.push("| "+[names[k],fmt(p.vsFixed.gain),p.costs.fixed.ratio?.toFixed(3)??"无数据",
        p.totalRatio?.toFixed(3)??"无数据",p.comparable?"是":"否"].join(" | ")+" |");
    }
    lines.push("",v.vsLate?"同分改动对原方案在四组均达研究线。":"同分改动未对原方案在四组同时达标。",
      v.vsFrozen?"相对冻结十步在四组均达研究线。":"相对冻结十步未在四组同时达标。",
      v.vsFixed?"四组对固定搜索的成本和胜率均达标。":v.comparable?"成本可比，未证实跨组同算力优势。":"成本可比性未全部通过。");
  } else lines.push("","开发筛选未通过，独立洗牌未使用。不能据此认定两种策略等效。");
  lines.push("","本轮局部整改到此结束。结果只适用于双人全知研究，未部署或启动训练。");
  return lines.join("\n");
}
module.exports = {summarize,advance,verdict,summary};
