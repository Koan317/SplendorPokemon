const assert=require("node:assert/strict");
const {estimate}=require("../l6-diagnostic/statistics.cjs");
const {pairs,selectBudget}=require("./plan.cjs");
const sum=values=>values.reduce((a,b)=>a+b,0);

function distribution(values) {
  const sorted=[...values].sort((a,b)=>a-b);
  return {count:sorted.length,mean:sorted.length?sum(sorted)/sorted.length:null,
    p95:sorted[Math.ceil(0.95*sorted.length)-1]??null};
}
function compare(rows) {
  const seeds=[...new Set(rows.map(r=>r.seed))],wins={};
  const paired=[];
  for(const seed of seeds) {
    const same=rows.filter(r=>r.seed===seed);
    assert.equal(same.length,6);
    const entry={seed};
    for(const pair of pairs) {
      const key=pair.join("/");
      entry[key]=[0,1].map(seat=>{
        const match=same.filter(r=>r.pair.join("/")===key && r.seat===seat);
        assert.equal(match.length,1);
        return Number(match[0].winner===seat);
      });
    }
    paired.push(entry);
  }
  for(const pair of pairs) {
    const key=pair.join("/");
    wins[key]={games:2*seeds.length,wins:sum(paired.map(r=>sum(r[key]))),
      winsBySeat:[0,1].map(s=>sum(paired.map(r=>r[key][s]))),
      rate:estimate(paired,r=>sum(r[key])/2)};
  }
  const delta=r=>r["mcts/frozen"].map((v,i)=>v-r["fixed/frozen"][i]);
  const swaps=paired.flatMap(delta);
  const common={rescued:swaps.filter(v=>v>0).length,lost:swaps.filter(v=>v<0).length,
    net:sum(swaps),gain:estimate(paired,r=>sum(delta(r))/2)};
  const probes=rows.filter(r=>r.audit);
  const changed=probes.filter(({audit:a})=>a.id!==a.baseline);
  const chosen=probes.map(({audit:a})=>a.children.find(c=>c.id===a.id).mean[a.seat]);
  const cutoffs=probes.map(r=>r.audit.cutoff).filter(c=>!c.terminal);
  const diagnostics={scheduled:seeds.length*2,reached:probes.length,changed:changed.length,
    rescued:changed.filter(({audit:a})=>a.treeY>a.baselineY).length,
    lost:changed.filter(({audit:a})=>a.treeY<a.baselineY).length,
    gain:estimate(probes,r=>r.audit.treeY-r.audit.baselineY),
    chosenValueBrier:chosen.length?sum(chosen.map((v,i)=>(v-probes[i].audit.treeY)**2))/chosen.length:null,
    cutoffSamples:cutoffs.length,
    cutoffBrier:cutoffs.length?sum(cutoffs.map(c=>(c.predicted-c.y)**2))/cutoffs.length:null,
    cutoffBias:cutoffs.length?sum(cutoffs.map(c=>c.predicted-c.y))/cutoffs.length:null,
    outsideL3TopFour:probes.filter(({audit:a})=>a.children.findIndex(c=>c.id===a.id)>=4).length,
    visitedRootFraction:distribution(probes.map(({audit:a})=>a.children.length/a.legal))};
  const resources={};
  for(const arm of ["mcts","fixed","frozen"]) {
    const moves=rows.flatMap(r=>r.moves.filter(m=>r.seats[m.seat]===arm));
    const searched=moves.filter(m=>m.legal>1);
    const total=k=>sum(searched.map(m=>m[k]??0));
    resources[arm]={decisions:moves.length,searched:searched.length,allWallMs:distribution(moves.map(m=>m.ms)),
      wallMs:distribution(searched.map(m=>m.ms)),cpuMs:distribution(searched.map(m=>m.cpu/1000)),
      actions:total("actions"),copies:total("copies"),expanded:total("expanded"),visits:total("visits"),
      terminal:total("terminal"),treeDepth:distribution(searched.flatMap(m=>m.maxDepth===undefined?[]:[m.maxDepth]))};
    if(arm==="fixed") {
      const byMatch={};
      for(const pair of pairs.filter(p=>p.includes("fixed"))) {
        const key=pair.join("/");
        const sample=rows.filter(r=>r.pair.join("/")===key)
          .flatMap(r=>r.moves.filter(m=>r.seats[m.seat]==="fixed" && m.legal>1));
        const targetUs=sum(sample.map(m=>m.targetUs)), actualUs=sum(sample.map(m=>m.cpu));
        byMatch[key]={targetUs,actualUs,ratio:targetUs>0?actualUs/targetUs:null};
      }
      Object.assign(resources.fixed,{targetUs:total("targetUs"),actualUs:total("cpu"),byMatch,
        zeroTargets:searched.filter(m=>m.targetUs===0).length,
        actualToTarget:total("targetUs")?total("cpu")/total("targetUs"):null});
    }
  }
  return {wins,common,diagnostics,resources};
}
function summarize(split,rows) {
  const budgets=[...new Set(rows.map(r=>r.budget))].sort((a,b)=>a-b);
  const scores=Object.fromEntries(budgets.map(b=>[b,compare(rows.filter(r=>r.budget===b))]));
  if(split==="development") return {scores,selected:selectBudget(rows)};
  assert.equal(budgets.length,1);
  const data=scores[budgets[0]];
  const matched=Object.values(data.resources.fixed.byMatch).every(({ratio})=>ratio!==null && ratio>=0.9 && ratio<=1.1);
  const supported=matched && ["mcts/frozen","mcts/fixed"].every(k=>data.wins[k].rate.ci95?.[0]>0.5);
  return {scores,selected:budgets[0],matched,supported};
}
function summary(status,reason,rows,total,stats,smoke) {
  const lines=["# 双人全知 MCTS 可行性实验","",`工程进度 ${rows.length}/${total}，状态 ${status}。${reason}`];
  if(smoke || status!=="complete") return lines.concat("","正式质量结论待完整实验。").join("\n");
  for(const split of ["development","fresh"]) {
    lines.push("",split==="fresh"?"## 全新洗牌":"## 开发对照","");
    for(const [budget,data] of Object.entries(stats[split].scores)) {
      lines.push(`### 每次决策 ${budget} 次模拟`,"");
      for(const [key,w] of Object.entries(data.wins)) {
        const ci=w.rate.ci95.map(v=>(v*100).toFixed(1)).join(", ");
        lines.push(`- ${key} 赢 ${w.wins}/${w.games}，胜率 ${(w.rate.mean*100).toFixed(1)}%，95% 区间 [${ci}]%。先后手各赢 ${w.winsBySeat.join("、")} 局。`);
      }
      const {diagnostics:d,common:c,resources:r}=data;
      lines.push("",`对同一冻结对手，MCTS 相对固定分配挽回 ${c.rescued} 局、新丢 ${c.lost} 局。预定位置覆盖 ${d.reached}/${d.scheduled}，相对冻结首选改选 ${d.changed} 次，固定 L3 续局挽回 ${d.rescued} 胜、新丢 ${d.lost} 胜。`,
        "",`固定分配的实耗/目标 CPU 为 ${r.fixed.actualToTarget?.toFixed(3)??"无可用样本"}。搜索决策的平均/P95 墙钟毫秒如下。`,"");
      for(const [arm,s] of Object.entries(r)) lines.push(`- ${arm} 为 ${s.wallMs.mean?.toFixed(2)??"—"}/${s.wallMs.p95?.toFixed(2)??"—"} ms，模拟引擎动作 ${s.actions}，状态复制 ${s.copies}，新增树节点 ${s.expanded}。`);
      lines.push("",`在预定位置，根候选平均访问覆盖率为 ${d.visitedRootFraction.mean===null?"—":(100*d.visitedRootFraction.mean).toFixed(1)+"%"}，选中 L3 排名四名以外动作 ${d.outsideL3TopFour} 次。MCTS 的 ${r.mcts.visits} 次模拟中有 ${r.mcts.terminal} 次抵达终局。对 ${d.cutoffSamples} 个未终局叶子按相同续局策略继续至终局，截断估值 Brier 为 ${d.cutoffBrier?.toFixed(3)??"—"}，平均预测减实际为 ${d.cutoffBias?.toFixed(3)??"—"}。`);
      lines.push("");
    }
  }
  lines.push(`开发集锁定 ${stats.development.selected} 次模拟。独立可行性条件${stats.fresh.supported?"达到":"未达到"}。`,
    "","解释偏差时结合根动作访问覆盖、到达终局的模拟比例、树深、预定位置选招估值与固定续局标签的误差、CPU 匹配度及两种对手的胜率。固定续局标签的误差同时包含续局策略差异。后续决策等待回传核验。");
  return lines.join("\n");
}
module.exports={summarize,summary,compare};
