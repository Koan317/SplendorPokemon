const {estimate} = require("../l6-diagnostic/statistics.cjs");
const {speed} = require("../path-study/report.cjs");
const sum = values=>values.reduce((n,x)=>n+x,0);
const labels = {amount:"多余球相对少余球",colors:"等量高匹配相对低匹配",
  hold:"保留首牌相对只取球",other:"保留另一张牌相对只取球",archive:"旧自由路线相对旧指定路线"};

function resources(rows) {
  const tests = {};
  for (const key of Object.keys(labels)) {
    const groups = rows.filter(r=>r.comparisons[key]).map(r=>{
      const [a,b] = r.comparisons[key].map(i=>r.prefixes[i]);
      return {seed:r.seed,a:r.states[a.index],b:r.states[b.index],same:a.index===b.index,
        delta:a.total-b.total,fit:a.fit-b.fit,market:a.market!==b.market};
    });
    tests[key] = {pairs:groups.length,identical:groups.filter(g=>g.same).length,
      differentMarket:groups.filter(g=>g.market).length,extra:estimate(groups,g=>g.delta),
      fit:estimate(groups,g=>g.fit),beam:speed(groups,g=>g.a.beam.turns,g=>g.b.beam.turns),
      rule:speed(groups,g=>g.a.rule.turns,g=>g.b.rule.turns)};
  }
  const states = rows.flatMap(r=>r.states);
  return {tests,states:states.length,merged:sum(rows.map(r=>r.merged)),expanded:sum(rows.map(r=>r.expanded)),
    withOrderWitness:rows.filter(r=>r.prefixes.some(p=>p.reordered)).length,roots:rows.length,
    beamNodes:sum(states.map(s=>s.beam.nodes)),beamReached:states.filter(s=>s.beam.turns!==null).length,
    ruleReached:states.filter(s=>s.rule.turns!==null).length};
}

function live(rows) {
  const out = {unique:sum(rows.map(r=>Object.keys(r.results).length))};
  for (const key of ["cheap","useful"]) {
    const game = r=>r.results[r[key]];
    const diff = r=>Number(game(r).winner===r.seat)-Number(game(r).original===r.seat);
    const stats = subset=>({n:subset.length,rescued:subset.filter(r=>diff(r)>0).length,
      lost:subset.filter(r=>diff(r)<0).length,gain:estimate(subset,diff)});
    const reasons = {};
    for (const reason of ["removed","ready","closer"]) {
      reasons[reason] = stats(rows.filter(r=>game(r).change?.reason===reason));
    }
    out[key] = {...stats(rows),reasons,switched:rows.filter(r=>game(r).change).length,
      differentPlay:rows.filter(r=>game(r).diverged).length,
      wins:rows.filter(r=>game(r).winner===r.seat).length,
      original:rows.filter(r=>game(r).original===r.seat).length,
      seats:[0,1].map(s=>stats(rows.filter(r=>r.seat===s)))};
  }
  return out;
}

function summarize(split,rows) {
  if (split==="resources") return resources(rows);
  if (split==="live") return live(rows);
  if (split==="example") return rows[0].paths.map(p=>({left:p.left,beam:p.beam.turns,rule:p.rule.turns}));
  const eligible = rows.filter(r=>!r.skip), changed = eligible.filter(r=>r.changed);
  const compare = a=>speed(a,r=>r.replace.turns,r=>r.keep.turns);
  const skipped = {};
  for (const r of rows) if (r.skip) skipped[r.skip]=(skipped[r.skip]??0)+1;
  return {eligible:eligible.length,changed:changed.length,skipped,all:compare(eligible),onChange:compare(changed)};
}

function summary(status,reason,rows,total,stats,smoke) {
  const lines = ["# 首牌支付后的资源与换目标时机","",`工程进度 ${rows.length}/${total}，${status}。${reason}`];
  if (smoke || status!=="complete") return lines.concat("","未形成完整开发结果。").join("\n");
  function fmt(e,scale=1) {
    if (!e) return "无可比数据";
    const f = v=>(scale*v).toFixed(2);
    return f(e.mean)+(e.ci95?" ["+e.ci95.map(f).join(", ")+"]":" [单次洗牌]")+`（${e.seeds} 次洗牌）`;
  }
  const {resources:r,middle:m,example:x,live:d} = stats;
  lines.push("","## 固定首牌实体和回合","",
    `${r.roots} 个目标中有 ${r.withOrderWitness} 个找到合法的调序示例，调序前后购买后的状态相同。相同状态复用续局，未发现示例不代表不存在。`,"",
    `去重后续局 ${r.states} 个。有限搜索达标 ${r.beamReached} 个，R4+ 达标 ${r.ruleReached} 个。正值表示前者节省回合，仅比较双方达标的路线。`,
    "","|前者相对后者|可构造配对|搜索节省回合|搜索未配对|R4+ 节省回合|R4+ 未配对|",
    "|---|---:|---|---:|---|---:|");
  for (const [k,v] of Object.entries(r.tests)) {
    lines.push(`| ${labels[k]} | ${v.pairs} | ${fmt(v.beam.saved)} | ${v.beam.unpaired} | ${fmt(v.rule.saved)} | ${v.rule.unpaired} |`);
  }
  lines.push("","## 迷你龙和小火龙案例","",
    "沿两条已知路线购入第二张牌后重新搜索，保留原牌位差异。以下回合从开局计，案例不重复计入统计。");
  for (const [i,p] of x.entries()) {
    lines.push("",`${i===0?"第三回合取球":"第三回合保留"}，余球 [${p.left}]，搜索达标 ${p.beam??"未知"}，R4+ 达标 ${p.rule??"未知"}。`);
  }
  lines.push("","## 中盘换组合","",
    `可对照 ${m.eligible} 个，组合改变 ${m.changed} 个。重新规划相对沿用残余组合节省 ${fmt(m.all.saved)} 回合，快 ${m.all.faster}、慢 ${m.all.slower}、未配对 ${m.all.unpaired}。`,
    "","## 双人公开换目标","",
    "相对同一原目标的第 19 批轨迹，按洗牌聚类给出逐项 95% 区间，胜率差单位为百分点。");
  for (const [key,label] of [["cheap","最低标价"],["useful","折扣用途最多"]]) {
    const p = d[key];
    lines.push("",`${label}起手，${p.n} 局换目标 ${p.switched} 次，实际改变走法 ${p.differentPlay} 局。胜场 ${p.original} → ${p.wins}，挽回 ${p.rescued}，丢胜 ${p.lost}，差值 ${fmt(p.gain,100)}。`);
    for (const [code,name] of [["removed","目标消失"],["ready","替代牌可立即捕捉"],["closer","替代牌缺口更小"]]) {
      const z = p.reasons[code];
      lines.push(`- ${name} ${z.n} 局，挽回 ${z.rescued}，丢胜 ${z.lost}。`);
    }
  }
  lines.push("","## 解读边界","",
    "纯取球两组控制了市场和保留区。保留其他牌会同时改变市场与保留位。静止环境中的余球差伴随供应变化。换目标按原因分组只作描述。",
    "所有结果来自已使用的开发洗牌。截断保留未知，不能据此认定理论最短路径、实战强度提升或替换正式模型。");
  return lines.join("\n");
}
module.exports = {summarize,summary};
