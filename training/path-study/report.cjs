const assert = require("node:assert/strict");
const {estimate} = require("../l6-diagnostic/statistics.cjs");
const sum = a=>a.reduce((s,n)=>s+n,0);

function coverage(routes) {
  const stops = {};
  for (const r of routes) stops[r.stop]=(stops[r.stop]??0)+1;
  return {routes:routes.length,stops,nodes:sum(routes.map(r=>r.nodes)),ms:sum(routes.map(r=>r.ms))};
}

// Conditioning on two usable witnesses is explicit. Never turn a truncated
// search into a loss, nor divide by the number of derived paths.
function speed(rows,left,right) {
  const delta = r=>{
    const a = left(r), b = right(r);
    return a===null || b===null ? null : b-a;
  };
  return {saved:estimate(rows,delta),faster:rows.filter(r=>delta(r)>0).length,
    slower:rows.filter(r=>delta(r)<0).length,unpaired:rows.filter(r=>delta(r)===null).length};
}

function opening(rows) {
  const seeds = [...new Set(rows.map(r=>r.seed))];
  const groups = seeds.map(seed=>{
    const group = rows.filter(r=>r.seed===seed);
    assert.equal(group.length,5);
    const {targets,cheap,useful} = group[0].goals;
    const get = id=>group.find(r=>r.target===id).route;
    const turns = targets.map(t=>get(t.id).turns);
    return {seed,cheap:get(cheap),useful:get(useful),free:get(null),same:cheap===useful,
      spread:turns.includes(null)?null:Math.max(...turns)-Math.min(...turns)};
  });
  const forced = rows.filter(r=>r.target!==null && r.route.turns!==null);
  return {coverage:coverage(rows.map(r=>r.route)),seeds:groups.length,
    sameTarget:groups.filter(g=>g.same).length,spread:estimate(groups,g=>g.spread),
    comparableForced:forced.length,discountUsed:forced.filter(r=>r.route.discountUsed!==null).length,
    discountWait:estimate(forced,r=>r.route.discountUsed===null ? null : r.route.discountUsed-r.route.first.turn),
    firstCapture:speed(groups,g=>g.useful.first?.turn??null,g=>g.cheap.first?.turn??null),
    usefulVsCheap:speed(groups,g=>g.useful.turns,g=>g.cheap.turns),
    cheapVsFree:speed(groups,g=>g.cheap.turns,g=>g.free.turns),
    usefulVsFree:speed(groups,g=>g.useful.turns,g=>g.free.turns)};
}

function middle(rows) {
  const available = rows.filter(r=>!r.missing),planned = available.filter(r=>r.plan);
  return {seeds:rows.length,missing:rows.length-available.length,planned:planned.length,
    base:coverage(available.map(r=>r.base)),guided:coverage(planned.map(r=>r.guided)),
    realized:sum(planned.map(r=>r.realized.length)),items:sum(planned.map(r=>r.plan.items.length)),
    guidedVsBase:speed(available,r=>r.guided.turns,r=>r.base.turns),
    plannedOnly:speed(planned,r=>r.guided.turns,r=>r.base.turns)};
}

function duels(rows) {
  function compare(arm,ref) {
    const game = (r,k)=>r.games[r[k]??k];
    const win = (r,k)=>Number(game(r,k).winner===r.seat);
    const delta = r=>win(r,arm)-win(r,ref);
    return {games:rows.length,wins:sum(rows.map(r=>win(r,arm))),baseWins:sum(rows.map(r=>win(r,ref))),
      rescued:rows.filter(r=>delta(r)>0).length,lost:rows.filter(r=>delta(r)<0).length,
      targeted:rows.filter(r=>game(r,arm).first?.id===r[arm]).length,
      stolen:rows.filter(r=>game(r,arm).stolen).length,
      gain:estimate(rows,delta),seats:[0,1].map(s=>estimate(rows.filter(r=>r.seat===s),delta)),
      reached:speed(rows,r=>game(r,arm).reached,r=>game(r,ref).reached)};
  }
  return {played:sum(rows.map(r=>Object.keys(r.games).length)),cheap:compare("cheap","free"),
    useful:compare("useful","free"),usefulVsCheap:compare("useful","cheap")};
}

function summarize(split,rows) {
  return {opening,middle,duels}[split](rows);
}
function summary(status,reason,rows,total,stats,smoke) {
  const lines = ["# 开局与中盘发展路线","",`工程进度 ${rows.length}/${total}，${status}。${reason}`];
  if (smoke || status!=="complete") return lines.concat("","尚无完整开发诊断。").join("\n");
  const {opening:o,middle:m,duels:d} = stats;
  function fmt(e,scale=1) {
    if (!e) return "无可比样本";
    const f = n=>(n*scale).toFixed(2);
    return f(e.mean)+(e.ci95?" ["+e.ci95.map(f).join(", ")+"]":" [单次洗牌]")+`（${e.seeds} 次洗牌）`;
  }
  function speedLine(label,x) {
    return `${label}平均节省 ${fmt(x.saved)} 回合，快 ${x.faster}、慢 ${x.slower}、未配对 ${x.unpaired}。`;
  }
  lines.push("","## 无干扰开发诊断","",
    `开局 ${o.seeds} 次洗牌，${o.coverage.stops.reached??0}/${o.coverage.routes} 条路线达到 18 分。四个首牌目标都有达标路线时，平均回合极差为 ${fmt(o.spread)}。`,
    "",`最低标价和最多折扣用途选中同一张牌 ${o.sameTarget} 次。在 ${o.comparableForced} 条已达标的指定路线中，${o.discountUsed} 条在后续支付中使用了首张牌的折扣。`,
    "",`在折扣实际用到的上述路线中，从购入到首次抵扣平均间隔 ${fmt(o.discountWait)} 回合。`,
    "",speedLine("折扣用途最多相对最低标价，购入首牌",o.firstCapture),
    "",speedLine("折扣用途最多相对最低标价，达到 18 分",o.usefulVsCheap),
    "",speedLine("最低标价相对不限首牌",o.cheapVsFree),
    "",speedLine("折扣用途最多相对不限首牌",o.usefulVsFree),
    "",`中盘未取到局面 ${m.missing}/${m.seeds}，生成组合 ${m.planned} 组，按设想方式实际取得 ${m.realized}/${m.items} 张目标牌。`,
    "",speedLine("反向组合引导相对普通搜索",m.guidedVsBase),
    "","## 双人实战开发对照","",
    `独立于搜索结果的公开首牌规则对固定 L3，去重后实际运行 ${d.played} 局。下表均相对 R4+，按洗牌聚类给出逐项 95% 区间。`,
    "","| 初始选牌规则 | 首牌命中 | 被抢 | 胜场 | 对照胜场 | 挽回 | 丢胜 | 差值（百分点） |",
    "|---|---:|---:|---:|---:|---:|---:|---:|");
  for (const [label,p] of [["最低标价",d.cheap],["折扣用途最多",d.useful]]) {
    lines.push(`| ${label} | ${p.targeted} | ${p.stolen} | ${p.wins}/${p.games} | ${p.baseWins} | ${p.rescued} | ${p.lost} | ${fmt(p.gain,100)} |`);
  }
  lines.push("",`折扣用途最多相对最低标价的实战胜率差为 ${fmt(d.usefulVsCheap.gain,100)} 个百分点。`,
    "","## 结论边界","",
    "静止对手路线使用真实补牌。只有双方均达标才比较速度，截断保留未知。有限搜索只能提供已找到的路线，不能证明最短。中盘组合仅用于引导，不能保证支付和进化顺序可行。",
    "实战按正式终局排名，使用同一批开发洗牌。结果仅用于寻找规律和反例，未进行独立质量验收或模型替换。");
  return lines.join("\n");
}
module.exports = {summarize,summary,speed};
