const {estimate} = require("../l6-diagnostic/statistics.cjs");

function pairs(rows) {
  // Equal weight per predeclared selector, even when both pick the same card.
  // Cluster all seats and selectors under their common shuffle.
  return rows.flatMap(row=>["cheap","useful"].map(selector=>{
    const target = row[selector], {plan,choices,games} = row.targets[target];
    const game = k=>games[choices[k]];
    return {seed:row.seed,seat:row.seat,target,selector,plan,
      high:game("high"),low:game("low"),base:game("base")};
  }));
}

function describe(data,arm) {
  const count = test=>data.filter(test).length;
  return {wins:count(r=>r[arm].winner===r.seat),
    stolen:count(r=>r[arm].stolen),missingFirst:count(r=>!r[arm].first),
    boughtTarget:count(r=>r[arm].first?.id===r.target),
    missingSix:count(r=>!r[arm].six),missing18:count(r=>!r[arm].reached)};
}

function compare(data,against) {
  const delta = r=>Number(r.high.winner===r.seat)-Number(r[against].winner===r.seat);
  const same = r=>r.plan && !r.high.stolen && !r[against].stolen;
  const count = test=>data.filter(test).length;
  const speed = key=>estimate(data,r=>r.high[key] && r[against][key] ?
    r[against][key]-r.high[key] : null);
  const capped = g=>Math.min(37,g.reached ?? 37);
  return {pairs:data.length,opportunities:count(r=>r.plan),
    changed:count(r=>r.high!==r[against]),matched:count(same),
    rescued:count(r=>delta(r)>0),lost:count(r=>delta(r)<0),net:estimate(data,delta),
    netMatched:estimate(data,r=>same(r)?delta(r):null),
    netChanged:estimate(data,r=>r.high!==r[against]?delta(r):null),
    savedSixBoth:speed("six"),saved18Both:speed("reached"),
    reachedDelta:estimate(data,r=>Number(!!r.high.reached)-Number(!!r[against].reached)),
    savedCapped:estimate(data,r=>capped(r[against])-capped(r.high))};
}

function summarize(split,rows) {
  const data = pairs(rows);
  const games = rows.reduce((s,r)=>s+Object.values(r.targets)
    .reduce((n,t)=>n+Object.keys(t.games).length,0),0);
  const {n,opponent,follow} = rows[0];
  return {n,opponent,follow,games,
    arms:Object.fromEntries(["base","high","low"].map(k=>[k,describe(data,k)])),
    primary:compare(data,"base"),contrast:compare(data,"low"),
    bySelector:Object.fromEntries(["cheap","useful"].map(k=>[k,compare(data.filter(r=>r.selector===k),"base")])),
    bySeat:Array.from({length:n},(_,i)=>compare(data.filter(r=>r.seat===i),"base"))};
}

function fmt(x,scale=1) {
  if (!x) return "无配对";
  const f = v=>(scale*v).toFixed(2);
  return f(x.mean)+(x.ci95?" ["+x.ci95.map(f).join(", ")+"]":" [样本不足]");
}

function summary(status,reason,rows,total,stats,smoke) {
  const games = rows.reduce((s,r)=>s+Object.values(r.targets).reduce((n,t)=>n+Object.keys(t.games).length,0),0);
  const lines = ["# 第 21 批 · 公开选色实战","",
    "工程核验已保存 "+rows.length+"/"+total+" 个任务，共重放 "+games+" 局。状态 "+status+"。"+reason,
    "规则引擎逐步检查合法性及最终赢家。触发选色且目标未被抢时核对首牌、购入回合和付款余球。"];
  if (smoke || status!=="complete") return lines.concat("","冒烟或尚未完成，不给出策略质量结论。").join("\n");
  lines.push("","## 选色收益","","主比较为 primary 组高匹配减原取球。胜率差单位为百分点，节省回合为正表示高匹配更快。括号内为按洗牌聚类的逐项 95% 区间。",
    "","| 组别 | 人数 / 续局 / 对手 | 对照 | 改选 / 总对数 | 挽回 / 丢胜 | 胜率差 | 到 6 分节省 | 到 18 分节省 | 36 回合截尾节省 |",
    "|---|---|---|---:|---:|---|---|---|---|");
  for (const [name,g] of Object.entries(stats)) for (const [key,label] of [["primary","原取球"],["contrast","低匹配"]]) {
    const d = g[key];
    lines.push("| "+[name,[g.n,g.follow,g.opponent].join(" / "),label,d.changed+"/"+d.pairs,
      d.rescued+"/"+d.lost,fmt(d.net,100),fmt(d.savedSixBoth),fmt(d.saved18Both),fmt(d.savedCapped)].join(" | ")+" |");
  }
  lines.push("","| 组别 | 策略 | 胜场 | 目标被抢 | 首张买到目标 | 未达 6 分 | 未达 18 分 |","|---|---|---:|---:|---:|---:|---:|");
  for (const [name,g] of Object.entries(stats)) for (const [arm,d] of Object.entries(g.arms)) {
    lines.push("| "+[name,arm,d.wins,d.stolen,d.boughtTarget,d.missingSix,d.missing18].join(" | ")+" |");
  }
  const main = stats.primary.primary;
  const signal = main.net.mean>=0.05 && main.net.ci95?.[0]>0;
  lines.push("","## 研究判断","",signal ?
    "双人主比较达到继续研究的胜率参考线，需另查跨策略和桌型表现。" :
    "双人主比较未达到继续研究的胜率参考线，保留原策略。证据不足以认定两种策略等效。",
    "两种选首牌方法等权，同一目标只模拟一次。未改选、被抢和未达标均计入胜率。速度只比较双方均达标的配对，截尾列另将第 36 回合后或未达标记为 37。",
    "选色会同时改变公共供应和对手行为。低匹配仅作机制对照。分座位、分选牌方法及同回合买到首牌的子集见 RESULTS.json。各组共享部分洗牌，不能当作独立重复验证。",
    "本批未训练或部署模型，尚不能推断最短路线或正式难度强度。");
  return lines.join("\n");
}
module.exports = {summary,summarize};
