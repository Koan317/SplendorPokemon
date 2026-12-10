const {estimate}=require("../l6-diagnostic/statistics.cjs");
const {summarizeLedger}=require("./ledger.cjs");
const model=require("../l6-local/model.json");

function fixedStats(rows) {
  function group(items) {
    const result={scheduled:items.length};
    for(const arm of ["primary","reservoir"]) {
      const observed=items.filter(r=>r[arm].status!=="unreached");
      const gap=r=>r[arm].sampledGain-r[arm].actualGain;
      const tiers={};
      for(const tier of ["lv1","lv2","lv3","rare","legend"]) {
        const valid=observed.filter(r=>r[arm].decksAudit[tier]);
        const t=r=>r[arm].decksAudit[tier];
        tiers[tier]={source:estimate(valid,r=>t(r).actual-t(r).expected),
          sampled:estimate(valid,r=>t(r).lower/t(r).draws-t(r).expected)};
      }
      result[arm]={observed:observed.length,unreached:items.length-observed.length,
        forced:observed.filter(r=>r[arm].status==="forced").length,
        sampled:estimate(observed,r=>r[arm].sampledGain),source:estimate(observed,r=>r[arm].actualGain),
        gap:estimate(observed,gap),gapPerScheduledGame:estimate(items,r=>r[arm].status==="unreached"?0:gap(r)),tiers};
    }
    const both=items.filter(r=>r.primary.status!=="unreached"&&r.reservoir.status!=="unreached");
    result.matched=both.length;
    result.reservoirMinusFixedGap=estimate(both,r=>r.reservoir.sampledGain-r.reservoir.actualGain-r.primary.sampledGain+r.primary.actualGain);
    return result;
  }
  const out={all:group(rows)};
  for(const key of ["round","seat"]) for(const v of new Set(rows.map(r=>r[key]))) {
    out[key+"/"+v]=group(rows.filter(r=>r[key]===v));
  }
  return out;
}

function caseStats(rows) {
  return rows.map(r=>{
    if(!r.available) return {n:r.n,category:r.category,available:false};
    const paths=r.branches.map(b=>{
      const first=fn=>b.events.find(fn)?.depth??null;
      const changedRank=e=>e.rank.join()!==r.root.ranking.map(p=>p.seat).join();
      const combinations=b.events.filter(({event:e})=>e.type==="evolve" && e.seat===r.seat &&
        b.events.some(({event:q})=>q.seat===e.seat&&q.turn===e.turn&&["buy","reserve","take2","take3","reserveMaster"].includes(q.type)));
      return {id:b.first,winner:b.winner,steps:b.events.length,score10:b.ten.score,score20:b.twenty.score,
        firstPoints:first(e=>e.pointsDelta>0),firstRivalReadyRemoval:first(e=>e.rivalRemovedReadyCard),
        firstEvolutionCombo:combinations[0]?.depth??null,firstClosing:first(e=>e.triggered),firstOrderChange:first(changedRank),
        readyPoints10:b.ten.features.readyPoints,discounts10:b.ten.features.discounts,
        deficits10:b.ten.targets.map(c=>({id:c.id,short:c.shortageBeforeWild}))};
    });
    const mistakes=[];
    for (const [depth,id] of [["ten",r.decision.id10],["twenty",r.decision.id20]]) {
      const selected=r.branches.find(b=>b.first===id);
      if(selected.winner===r.seat) continue;
      const won=r.branches.find(b=>b.first===r.decision.bestId);
      const a=selected[depth],b=won[depth];
      const modelScoredBoth=!a.terminal&&!b.terminal;
      const terms=modelScoredBoth?model.features.map((feature,i)=>({feature,
        delta:a.features[feature]-b.features[feature],logOdds:model.weights[i]*(a.features[feature]-b.features[feature])})):null;
      mistakes.push({depth,id,winningAlternative:won.first,scoreDifference:a.score-b.score,
        modelScoredBoth,identicalFeatures:terms?terms.every(t=>t.delta===0):null,
        terms:terms?.sort((x,y)=>Math.abs(y.logOdds)-Math.abs(x.logOdds))});
    }
    return {n:r.n,category:r.category,available:true,seed:r.seed,seat:r.seat,step:r.step,phase:r.phase,
      ten:r.decision.id10,twenty:r.decision.id20,best:r.decision.bestId,paths,mistakes};
  });
}
const summarize=(split,rows)=>split==="ledger"?summarizeLedger(rows):split==="cases"?caseStats(rows):fixedStats(rows);
const pct=x=>(100*x).toFixed(2);
const format=e=>e ? pct(e.mean)+(e.ci95?" ["+e.ci95.map(pct).join(", ")+"]":" [单一种子]"):"无观察";
function summary(status,reason,rows,total,stats,smoke) {
  const lines=["# 深度排序复盘与三人桌固定时点复验","",`状态 ${status}，已核验 ${rows.length}/${total} 项。${reason}`,
    "","工程检查：每项结果绑定冻结协议；开发账本按同一组动作与牌序配对，案例重放核对保存的截断评分与终局赢家。"];
  if(smoke||status!=="complete") return lines.concat("","正式质量结论等待完整正式批次。").join("\n");
  lines.push("","## 十步与二十步的首选","",
    "以下用焦点 L4 续局。净增益为二十步所选动作减十步所选动作，单位为百分点。两两错序率排除终局平手；预测平手另计。",
    "","|人数/视野|观察数|二十步纠正 / 仍错 / 新错|十步 → 二十步错序率|净增益及逐项 95% 区间|",
    "|---|---:|---|---|---|");
  for(const n of [2,3,4]) for(const view of ["source","public"]) {
    const s=stats.ledger["l4/"+view+"/"+n+"/all"];
    if(!s) continue;
    const rate=d=>s.metrics[d].strictErrorRate===null?"—":pct(s.metrics[d].strictErrorRate)+"%";
    lines.push(`| ${n}/${view} | ${s.observations} | ${s.counts.corrected||0} / ${s.counts.persistent||0} / ${s.counts.introduced||0} | ${rate("ten")} → ${rate("twenty")} | ${format(s.gain)} |`);
  }
  lines.push("","## 配对案例","","步数从分歧动作开始计数。可支付的牌被对手移走仅表示可观察的机会变化。");
  for(const c of stats.cases) {
    if(!c.available) {lines.push("",`- ${c.n} 人 / ${c.category}：开发集中没有符合条件的真实牌序位置。`);continue;}
    lines.push("",`- ${c.n} 人 / ${c.category}，种子 ${c.seed}，座位 ${c.seat+1}。十步选 ${c.ten}，二十步选 ${c.twenty}。`);
    for(const b of c.paths) lines.push(`  - ${b.id}：评分 ${b.score10.toFixed(3)} → ${b.score20.toFixed(3)}，赢家座位 ${b.winner+1}；首次得分 / 对手移走可支付牌 / 进化组合 / 触发终局轮的步数分别为 ${[b.firstPoints,b.firstRivalReadyRemoval,b.firstEvolutionCombo,b.firstClosing].map(v=>v??"—").join(" / ")}。`);
    for(const m of c.mistakes) if(m.modelScoredBoth) lines.push(`  - ${m.depth==="ten"?"十":"二十"}步时，误选相对获胜走法的对数赔率差中，绝对贡献最大的三项：${m.terms.slice(0,3).map(t=>t.feature+" "+t.logOdds.toFixed(3)).join("，")}。正值偏向误选动作。`);
  }
  lines.push("","## 三人桌","",
    "|时点|计划 / 未到达 / 强制|固定时点：采样减来源|同局阶段抽样：采样减来源|同局配对：阶段抽样减固定时点|",
    "|---|---|---|---|---|");
  for(const [key,g] of Object.entries(stats.fixed).filter(([k])=>!k.startsWith("seat/"))) {
    lines.push(`| ${key} | ${g.scheduled} / ${g.primary.unreached} / ${g.primary.forced} | ${format(g.primary.gap)} | ${format(g.reservoir.gap)} | ${format(g.reservoirMinusFixedGap)} |`);
  }
  lines.push("","模型质量：本批衡量固定对手下改变一步的收益。条件加深需要十步当时可观察的触发条件。案例与分层结果只用于定位假设；尚未证明特征缺失的因果作用、全局最优或整局强度提升。");
  return lines.join("\n");
}
module.exports={summarize,summary,fixedStats};
