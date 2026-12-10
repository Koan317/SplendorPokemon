const {grade}=require("../l6-review/ledger.cjs");
const {estimate}=require("../l6-diagnostic/statistics.cjs");
const {top}=require("./fit.cjs");

function measure(root,key,baseline,view) {
  const observations=view==="truth" ? root.truth.map(w=>({scores:w.scores,held:[w.labels]}))
    : [{scores:root.publicScores,held:root.held}];
  let correct=0,pairs=0,ties=0,wins=0,rescued=0,lost=0,comparisons=0,regret=0,switched=0;
  let worseSwitches=0,switchLoss=0;
  for (const {scores,held} of observations) {
    const labels=held[0].map((_,i)=>held.reduce((s,y)=>s+y[i],0)/held.length);
    const g=grade(scores[key],labels),previous=top(scores[baseline]);
    correct+=g.ordered-g.inverted-g.scoreTies;
    pairs+=g.ordered; ties+=g.scoreTies;
    regret+=g.loss; switched+=Number(g.pick!==previous);
    const decrease=labels[previous]-labels[g.pick];
    if (decrease>0) {worseSwitches++;switchLoss+=decrease;}
    for (const y of held) {
      const gain=y[g.pick]-y[previous];
      wins+=y[g.pick]; rescued+=Number(gain>0); lost+=Number(gain<0); comparisons++;
    }
  }
  return {seed:root.seed,wins,rescued,lost,comparisons,correct,pairs,ties,switched,
    worseSwitches,switchLoss:switchLoss/observations.length,
    gain:(rescued-lost)/comparisons,regret:regret/observations.length};
}
function tables(roots,view) {
  const out={};
  for (const key of Object.keys(roots[0].truth[0].scores)) {
    const controls=["matched10","original10"];
    if (key.startsWith("pair/")) controls.push(key.replace("pair/","point/"));
    const comparisons={};
    for (const control of controls) {
      const records=roots.map(r=>measure(r,key,control,view));
      const sum=k=>records.reduce((s,r)=>s+r[k],0);
      comparisons[control]={switched:sum("switched"),worseSwitches:sum("worseSwitches"),
        meanWrongSwitchLoss:sum("switchLoss")/roots.length,rescued:sum("rescued"),lost:sum("lost"),
        net:sum("rescued")-sum("lost"),pairedGain:estimate(records,r=>r.gain)};
      if (control==="matched10") {
        const pairs=sum("pairs");
        out[key]={roots:roots.length,outcomes:sum("comparisons"),wins:sum("wins"),
          winRate:sum("wins")/sum("comparisons"),pairs,correct:sum("correct"),ties:sum("ties"),
          accuracy:pairs?(sum("correct")+sum("ties")/2)/pairs:null,
          meanTopLoss:records.reduce((s,r)=>s+r.regret,0)/records.length,comparisons};
      }
    }
  }
  return out;
}
function summarize(split,rows) {
  if (split==="fit") return rows.map(({key,grid,model,activeRoots,activeWorlds,examples})=>
    ({key,grid,ridge:model.ridge,activeRoots,activeWorlds,examples}));
  if (split==="latency") {
    const out={};
    for (const s of rows[0].samples) ((out[s.n]??={})[s.key]??=[]).push(s.ms);
    for (const table of Object.values(out)) for (const [k,v] of Object.entries(table)) {
      v.sort((a,b)=>a-b);
      table[k]={count:v.length,p50Ms:v[Math.ceil(v.length*0.50)-1],p95Ms:v[Math.ceil(v.length*0.95)-1]};
    }
    return out;
  }
  const roots=split==="development"?rows[0].positions:rows;
  const groups={all:roots};
  for (const n of new Set(roots.map(r=>r.n))) groups[n]=roots.filter(r=>r.n===n);
  return {selected:rows[0].selected,tables:Object.fromEntries(Object.entries(groups).map(([k,rs])=>
    [k,{truth:tables(rs,"truth"),public:tables(rs,"public")}]))};
}
function stopAfter(split,stats) {
  if (split==="development" && !stats.development.selected) return "成对模型在开发集均未胜过同特征逐动作模型，按协议结束。";
}
function summary(status,reason,rows,total,stats,smoke) {
  const lines=["# P5 十步估值器训练目标对照","",`工程状态 ${status}，已核验 ${rows.length}/${total} 项。${reason}`];
  if (stats.development) lines.push("",`开发集锁定候选为 ${stats.development.selected??"无"}。开发集指标用于筛选。`);
  if (smoke || status!=="complete" || !stats.fresh) return lines.concat("","尚无本批完整独立验证结论。").join("\n");
  const key=stats.fresh.selected;
  lines.push("","同一真实未来，开发集锁定模型相对相同续局的冻结十步估值器。每个新局面只改一次首选。","",
    "| 人数 | 位置 | 挽回 / 新增丢失 | 净增益及逐项 95% 区间（百分点） | 决策 P95（ms） |",
    "|---|---:|---:|---|---:|");
  const pct=v=>(100*v).toFixed(2);
  for (const n of Object.keys(stats.latency)) {
    const r=stats.fresh.tables[n].truth[key],c=r.comparisons.matched10;
    const ci=c.pairedGain.ci95?.map(pct).join(", ")??"样本不足";
    lines.push(`| ${n} | ${r.roots} | ${c.rescued} / ${c.lost} | ${pct(c.pairedGain.mean)} [${ci}] | ${stats.latency[n][key].p95Ms.toFixed(2)} |`);
  }
  return lines.concat("","RESULTS.json 的 truth 和 public 分别报告全知首选与公开采样首选。请比较相同特征的两种目标，并同时对照原 L6。整局策略强度仍待独立检验。").join("\n");
}
module.exports={summarize,summary,measure,stopAfter};
