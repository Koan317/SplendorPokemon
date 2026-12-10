const {estimate} = require("../l6-diagnostic/statistics.cjs");

const pairs = [["Bworst","A"],["Bexpected","A"],["C","A"],["Bworst","C"],["Bexpected","C"],["Bexpected","Bworst"]];
function paired(rows,view,left,right) {
  let different=0,rescued=0,lost=0,outcomes=0;
  const differences = rows.map(row=>{
    const {picks,labels} = row[view], a=picks[left], b=picks[right];
    different+=Number(a!==b);
    let net=0;
    for (const y of labels) {
      const gap=y[a]-y[b];
      rescued+=Number(gap>0); lost+=Number(gap<0); net+=gap; outcomes++;
    }
    return {seed:row.seed,gain:net/labels.length};
  });
  return {roots:rows.length,different,outcomes,rescued,lost,net:rescued-lost,gain:estimate(differences,r=>r.gain)};
}

function resources(worlds) {
  const totals = {};
  for (const arm of ["A","B","C"]) {
    const costs=worlds.map(w=>w.costs[arm]);
    totals[arm]=Object.fromEntries(["actions","copies","cpuUs","userUs","systemUs","wallMs"].map(
      name=>[name,costs.reduce((n,c)=>n+c[name],0)]));
  }
  const lines=worlds.flatMap(w=>w.evidence);
  return {decisions:worlds.length,totals,candidates:lines.length,
    forked:lines.filter(l=>l.reply).length,
    equalActions:lines.filter(l=>l.path.length+l.extension.length===l.allowance).length,
    unusedC:totals.B.actions-totals.C.actions};
}

function summarize(_,rows) {
  const result={};
  for(const view of ["known","public"]) {
    const comparisons=Object.fromEntries(pairs.map(([a,b])=>[a+"-"+b,paired(rows,view,a,b)]));
    const defensive=rows.filter(r=>{
      const {A,Bworst,Bexpected}=r[view].picks;
      return Bworst!==A && Bexpected===A;
    });
    result[view]={comparisons,onlyWorstChanged:paired(defensive,view,"Bworst","A"),
      resources:resources(rows.flatMap(r=>view==="known"?[r.source]:r.worlds))};
  }
  result.supported=["Bworst","Bexpected"].filter(arm=>result.known.comparisons[arm+"-A"].gain.ci95?.[0]>0);
  return result;
}

function summary(status,reason,rows,total,stats,smoke) {
  const lines=["# 双人开发集上的第二种对手应对","",
    `工程进度为 ${rows.length}/${total}，状态为 ${status}。${reason}`];
  if(smoke || status!=="complete") return lines.concat("","正式开发结论待完整运行。").join("\n");
  const s=stats.development;
  lines.push("","各局面的根候选、十步基线和完整第一条动作序列已通过一致性检查。");
  for(const [view,title] of [["known","来源真实牌序"],["public","公开信息，多牌序平均选招"]]) {
    lines.push("","## "+title,"","| 比较（左减右） | 首选不同 / 局面 | 配对终局 | 挽回 | 丢胜 | 净胜 | 胜率差及 95% 区间（百分点） |",
      "|---|---:|---:|---:|---:|---:|---:|");
    for(const [name,c] of Object.entries(s[view].comparisons)) {
      const fmt=v=>(v*100).toFixed(2);
      lines.push(`| ${name} | ${c.different}/${c.roots} | ${c.outcomes} | ${c.rescued} | ${c.lost} | ${c.net} | ${fmt(c.gain.mean)} [${c.gain.ci95.map(fmt).join(", ")}] |`);
    }
    const r=s[view].resources;
    const defense=s[view].onlyWorstChanged;
    lines.push("",`在预期评分保留 A、仅最坏评分改选的 ${defense.roots} 个局面中，最坏评分挽回 ${defense.rescued} 胜、新丢 ${defense.lost} 胜。这是按选招划分的描述性复盘。`);
    lines.push("","| 搜索 | 实际动作数 | 完整状态复制 | 工作线程总 CPU（毫秒） | 墙钟累计（毫秒） |","|---|---:|---:|---:|---:|");
    for(const [arm,c] of Object.entries(r.totals)) lines.push(`| ${arm} | ${c.actions} | ${c.copies} | ${(c.cpuUs/1000).toFixed(1)} | ${c.wallMs.toFixed(1)} |`);
    lines.push("",`在 ${r.candidates} 条候选中有 ${r.forked} 条遇到可分支应对。B、C 实际动作数相同的有 ${r.equalActions} 条，C 提前终局余下 ${r.unusedC} 个动作额度。`);
  }
  lines.push("","## 研发取舍","",s.supported.length
    ? `开发数据支持 ${s.supported.join("、")} 相对 A 的增益。回传核验后再准备新洗牌独立验证。`
    : "同深度分支在开发集中没有明确的终局净收益。停止局部二分支整改，另行评估完整 MCTS 和自博弈。",
    "","终局收益取自固定后续策略的配对记录。Bexpected 的应对权重是对手自身公开评分的模型假设。完整 MCTS、自博弈和正式难度强度仍待独立研究。");
  return lines.join("\n");
}
module.exports={summarize,summary,paired};
