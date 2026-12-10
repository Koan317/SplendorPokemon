const {estimate} = require("../l6-diagnostic/statistics.cjs");
const {metrics,select} = require("./models.cjs");
const {names} = require("./encoder.cjs");
const assert = require("node:assert/strict");
function table(rows) {
  const out={};
  for (const name of Object.keys(rows[0].scores)) {
    const records=rows.map(r=>{
      const m=metrics(r.scores[name],r.labels);
      function gain(base) { return m.win-metrics(r.scores[base],r.labels).win; }
      return {...m,seed:r.seed,matched:gain("matched10"),original:gain("original10"),refit:gain("base")};
    });
    const sum=k=>records.reduce((s,r)=>s+r[k],0), pairs=sum("pairs");
    const comparisons={};
    for (const key of ["matched","original","refit"]) {
      comparisons[key]={rescued:records.filter(r=>r[key]>0).length,lost:records.filter(r=>r[key]<0).length,
        net:sum(key),gain:estimate(records,r=>r[key])};
    }
    out[name]={positions:records.length,pairs,correct:sum("correct"),ties:sum("ties"),
      rankAccuracy:pairs?(sum("correct")+sum("ties")/2)/pairs:null,
      topChoiceLoss:estimate(records,r=>r.loss),brier:sum("brier")/records.length,comparisons};
  }
  return out;
}
function summarize(split,rows) {
  if (split==="data") return {positions:rows.length,worlds:rows.reduce((s,r)=>s+r.worlds.length,0)};
  if (split==="alias") return rows.map(({seed,ids,changed,branches})=>({seed,ids,
    changed:Object.fromEntries(Object.entries(changed).map(([k,indices])=>[k,indices.map(i=>names[k][i])])),
    labels:branches.map(b=>b.y)}));
  if (split==="fit") return {selected:select(rows),validation:rows.map(({arm,model,loss,brier,grid})=>
    ({arm,ridge:model.ridge,loss,brier,grid}))};
  if (split==="fresh") {
    assert.ok(rows.every(r=>r.selected===rows[0].selected));
    const byTable=Object.fromEntries([2,3,4].filter(n=>rows.some(r=>r.n===n))
      .map(n=>[n,table(rows.filter(r=>r.n===n))]));
    return {selected:rows[0].selected,all:table(rows),byTable};
  }
  const samples=rows[0].samples, result={};
  for (const n of new Set(samples.map(s=>s.n))) {
    result[n]={};
    for (const name of new Set(samples.map(s=>s.name))) {
      const vals=samples.filter(s=>s.n===n && s.name===name).map(s=>s.ms).sort((a,b)=>a-b);
      const q=p=>vals[Math.ceil(vals.length*p)-1];
      result[n][name]={count:vals.length,p50Ms:q(0.5),p95Ms:q(0.95)};
    }
  }
  return result;
}
function summary(status,reason,rows,total,stats,smoke) {
  const text=["# L6 十步状态特征消融","",`工程进度 ${rows.length}/${total}，状态 ${status}。${reason}`];
  if (stats.alias) for (const c of stats.alias) text.push("",`案例 ${c.seed} 的十步向量有差异的组为 ${Object.keys(c.changed).filter(k=>c.changed[k].length).join("、")}。两条续局的终局标签为 ${c.labels.join("、")}。`);
  if (!stats.fresh || status!=="complete" || smoke) return text.concat("","正式质量结论待完整正式运行。").join("\n");
  const arm=stats.fit.selected;
  text.push("",`开发集锁定的组为 ${arm}。下表在新来源洗牌按同一组动作配对，以相同续局的原十步估值器为基线。`,"",
    "| 人数 | 位置 | 排序正确率（平手计半） | 可避免的败局率 | 挽回 / 新增丢失 | 净增益及 95% 区间（百分点） | 决策 P95（ms） |",
    "|---|---:|---:|---:|---:|---|---:|");
  const pct=v=>(100*v).toFixed(2);
  for (const [n,t] of Object.entries(stats.fresh.byTable)) {
    const a=t[arm], c=a.comparisons.matched;
    text.push(`| ${n} | ${a.positions} | ${a.rankAccuracy===null?"无可分对":pct(a.rankAccuracy)+"%"} | ${pct(a.topChoiceLoss.mean)}% | ${c.rescued} / ${c.lost} | ${pct(c.gain.mean)} [${c.gain.ci95?.map(pct).join(", ")}] | ${stats.latency[n][arm].p95Ms.toFixed(2)} |`);
  }
  text.push("","RESULTS.json 含全部八组与四个冻结对照、按洗牌聚类的区间，以及对重训基础组和原全 L3 推演的差值。区间按单项报告。总体按位置加权，各人数单列。分支以固定策略走到正式终局，每局面只改变一次选择。",
    "","尚待分析的是颜色区分是否改善了新局面的动作选择，以及收益是否足以支持下一轮研发。此实验没有衡量把估值器用于每回合决策时的整局强度。");
  return text.join("\n");
}
module.exports = {summarize,summary};
