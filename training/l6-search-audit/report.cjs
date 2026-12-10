const {readiness}=require("./plan.cjs");

function describe(positions) {
  const seedsFor=flag=>new Set(positions.filter(p=>p.coverage[flag]).map(p=>p.seed)).size;
  const totals={};
  for (const field of ["legalWins","legalLosses","legalUnknown","insideWins","insideLosses","insideUnknown",
    "discardedWins","allWinsExcluded","exclusionUnresolved","mixed","canRescue","canSpoil"]) {
    totals[field]=positions.reduce((s,p)=>s+Number(p.coverage[field]),0);
  }
  const profiles=positions.filter(p=>p.profile);
  const sum=key=>profiles.reduce((s,p)=>s+p.profile[key],0);
  const visits=sum("visits"),live=visits-sum("terminal");
  return {positions:positions.length,seeds:new Set(positions.map(p=>p.seed)).size,...totals,
    mixedSeeds:seedsFor("mixed"),rescueSeeds:seedsFor("canRescue"),spoilSeeds:seedsFor("canSpoil"),
    profile:{roots:profiles.length,visits,liveVisits:live,repeatedStates:visits-sum("uniqueStates"),
      repeatedContexts:visits-sum("uniqueContexts"),repeatedLiveContexts:sum("repeatedLiveContext"),
      repeatedLiveFraction:live?sum("repeatedLiveContext")/live:null}};
}
function summarize(_,rows) {
  const positions=rows.flatMap(r=>r.positions.map(p=>({...p,seed:r.seed})));
  const byPhase=Object.fromEntries(["final","trigger","preceding","earlier"].map(phase=>[phase,describe(positions.filter(p=>p.phase===phase))]));
  const all=describe(positions);
  return {games:rows.length,earlierRequested:rows.filter(r=>r.earlierRequested).length,earlierFound:byPhase.earlier.positions,
    all,byPhase,readiness,developmentCoverageSufficient:all.mixedSeeds>=readiness.mixedSeeds &&
      all.rescueSeeds>=readiness.rescueSeeds && all.spoilSeeds>=readiness.spoilSeeds};
}
function summary(status,reason,rows,total,stats,smoke) {
  const text=["# 双人搜索诊断","",`工程进度 ${rows.length}/${total} 条轨迹，状态 ${status}。${reason}`];
  if (status!=="complete" || smoke) return text.concat("","正式诊断结论待完整批次。").join("\n");
  const s=stats.inventory;
  text.push("","| 阶段 | 位置 | 四候选有胜负差异 | 原选已证败且可挽回 | 原选已证胜且可能改错 | 确认四候选全漏胜招 |",
    "|---|---:|---:|---:|---:|---:|");
  for(const [phase,r] of Object.entries(s.byPhase)) text.push(`| ${phase} | ${r.positions} | ${r.mixed} | ${r.canRescue} | ${r.canSpoil} | ${r.allWinsExcluded} |`);
  const a=s.all;
  text.push("",`四候选胜败混合、可挽回和可能改错分别覆盖 ${a.mixedSeeds}、${a.rescueSeeds}、${a.spoilSeeds} 个不同洗牌。按预登记的开发样本覆盖线，${s.developmentCoverageSufficient?"已达到三项最低数量":"至少有一类样本仍不足"}。`,
    "",`更早一轮实际找到 ${s.earlierFound}/${s.earlierRequested} 个预定位置。探针在 ${a.profile.roots} 个位置观察到 ${a.profile.liveVisits} 次非终局访问，其中 ${a.profile.repeatedLiveContexts} 次在同根、相同剩余窗口下重复。`,
    "","未知标签单列。重复访问比例只描述此精确求解器的遍历；实际缓存加速、两种预算花法的强弱以及整局质量仍待专项验证。");
  return text.join("\n");
}
function artifacts(rows,stats) {
  if (!stats.inventory) return {};
  return {"ROOTS.json":{usage:"Previously exposed development positions only. Reconstruct from trajectory in POSITIONS and verify rootHash.",
    roots:rows.flatMap(r=>r.positions.map(p=>({job:r.index,seed:r.seed,l6Seat:r.l6Seat,step:p.step,phase:p.phase,
      seat:p.seat,rootHash:p.rootHash,slate:p.slate,pick:p.pick,coverage:p.coverage})))}};
}
module.exports={describe,summarize,summary,artifacts};
