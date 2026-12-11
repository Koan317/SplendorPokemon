const names=new Map(Object.values(require("../../cards.json")).flat().map(c=>[c.md5,c.name]));
const verbs={buy:"捕捉",reserve:"保留",evolve:"进化",take3:"取不同色球",take2:"取同色球",
  end:"结束回合",return:"归还",skip:"跳过",reserveMaster:"领取大师球"};
function describe(a) {
  return (verbs[a.type] ?? a.type)+" "+(names.get(a.cardId) ?? a.colors?.join("/") ?? a.counts?.join("/") ?? "");
}
function summarize(_,rows) {
  const results=rows.map(r=>r.result);
  const sum=f=>results.reduce((n,r)=>n+f(r),0);
  const attributed=sum(r=>r.actions.reduce((n,a)=>n+a.lower,0));
  return {totalLoss:sum(r=>r.totalLoss),laterLoss:sum(r=>r.laterLoss),attributed,
    unassigned:sum(r=>r.totalLoss)-attributed,
    firstDetermined:sum(r=>Number(r.first.status!=="unknown")),
    firstLaterDetermined:sum(r=>Number(r.firstLater.status!=="unknown")),
    exactRoots:sum(r=>Number(r.bounds.every(b=>b.lower===b.upper))),nodes:sum(r=>r.nodes)};
}
function summary(status,reason,rows,total,stats,smoke) {
  const lines=["# R4 逐动作回合损失","",`工程进度 ${rows.length}/${total}，状态 ${status}。${reason}`];
  if (status!=="complete" || smoke) return lines.concat("","正式诊断待完整开发批次。").join("\n");
  const s=stats.development;
  lines.push("",`已知总损失 ${s.totalLoss} 回合，其中首步之后 ${s.laterLoss} 回合。已定位至少 ${s.attributed} 回合，另有 ${s.unassigned} 回合待归因。`,
    "",`全部前缀距离已证精确的残局 ${s.exactRoots}/${total}，新增搜索节点 ${s.nodes}。`);
  const location=x=>x.status==="none" ? "无" : x.status==="proved" ? "第 "+x.step+" 个动作" : "从第 "+x.fromStep+" 个动作起待定";
  for (const row of rows) {
    const r=row.result;
    lines.push("",`## 开发洗牌 ${row.seed}`,"",`首次损失：${location(r.first)}。首步后的首次损失：${location(r.firstLater)}。`);
    for (const a of r.actions.filter(a=>a.lower>0)) {
      lines.push("",`己方第 ${a.turn} 回合，第 ${a.step} 个动作，已有 ${a.trophies} 奖杯。R4 选择「${describe(a.action).trim()}」，可行替代为「${describe(a.alternative).trim()}」。这步损失 ${a.lower===a.upper ? a.lower : a.lower+" 至 "+a.upper} 回合。`);
    }
  }
  lines.push("","记录内含 R4 对两招的自身评分、目标和竞争分，以及支持上界的完整路线。本批针对真实牌序与静止对手的八个既有残局，规则的普遍收益仍待独立检验。");
  return lines.join("\n");
}
module.exports={summary,summarize};
