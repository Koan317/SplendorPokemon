const {estimate}=require("../l6-diagnostic/statistics.cjs");

function rootStats(row) {
  const frequencies=new Map();
  let different=0,flips=0,rescued=0,lost=0,changed=0,ties=0;
  for(const [i,t] of row.trials.entries()) {
    frequencies.set(t.id,(frequencies.get(t.id)??0)+1);
    const max=Math.max(...t.children.map(c=>c.visits));
    ties+=Number(t.children.filter(c=>c.visits===max).length>1);
    changed+=Number(t.id!==row.original.id);
    rescued+=Number(t.y>row.original.y);lost+=Number(t.y<row.original.y);
    for(let j=0;j<i;j++) {
      different+=Number(t.id!==row.trials[j].id);
      flips+=Number(t.y!==row.trials[j].y);
    }
  }
  const n=row.trials.length,pairs=n*(n-1)/2;
  return {seed:row.seed,index:row.index,seat:row.seat,round:row.round,n,pairs,frequencies:Object.fromEntries(frequencies),
    distinct:frequencies.size,modalShare:Math.max(...frequencies.values())/n,different,flips,changed,rescued,lost,ties};
}
function summarize(_,rows) {
  const roots=rows.map(rootStats),total=k=>roots.reduce((n,r)=>n+r[k],0);
  const different=total("different"),flips=total("flips");
  return {roots,changedRoots:roots.filter(r=>r.distinct>1).length,flippedRoots:roots.filter(r=>r.flips>0).length,
    trials:total("n"),pairs:total("pairs"),different,flips,changedSameOutcome:different-flips,
    disagreement:estimate(roots,r=>r.different/r.pairs),outcomeFlip:estimate(roots,r=>r.flips/r.pairs),
    modalShare:estimate(roots,r=>r.modalShare),tiedTrials:total("ties"),
    vsOriginal:{changed:total("changed"),rescued:total("rescued"),lost:total("lost"),
      net:total("rescued")-total("lost"),netRate:estimate(roots,r=>(r.rescued-r.lost)/r.n)}};
}
function summary(status,reason,rows,total,stats,smoke) {
  const lines=["# 固定局面与预算的 MCTS 选招稳定性","",`工程进度 ${rows.length}/${total}，状态 ${status}。${reason}`];
  if(smoke || status!=="complete") return lines.concat("","正式诊断待完整开发批次。").join("\n");
  const s=stats.development,o=s.vsOriginal;
  const fmt=e=>(100*e.mean).toFixed(2)+"%（95% 区间 "+e.ci95.map(v=>(v*100).toFixed(2)+"%").join(" 至 ")+"）";
  lines.push("","原随机种子的首选及根访问统计与归档一致，局面和真实牌序通过前后指纹校验。",
    "",`在 ${s.changedRoots}/${rows.length} 个局面观察到不同首选。两组新随机数给出不同首选的比例为 ${fmt(s.disagreement)}。各根最常选动作的平均占比为 ${(s.modalShare.mean*100).toFixed(2)}%。`,
    "",`在 ${s.flippedRoots}/${rows.length} 个局面观察到固定 L3 续局胜负翻转。所有新种子配对中，胜负翻转率为 ${fmt(s.outcomeFlip)}。改选的 ${s.different} 对中有 ${s.flips} 对翻转、${s.changedSameOutcome} 对胜负相同。`,
    "",`以旧随机种子为参照，${s.trials} 次新搜索中有 ${o.changed} 次改选、${o.rescued} 次转胜、${o.lost} 次转败。净差 ${o.net}，平均收益差为 ${fmt(o.netRate)}。`,
    "","区间按来源洗牌成组重采样。选招频数、最高访问并列数及逐根证据见结果文件。收益标签仅针对同一真实未来中双方固定 L3 续局；本次开发诊断不衡量整局对战强度。");
  return lines.join("\n");
}
module.exports={rootStats,summarize,summary};
