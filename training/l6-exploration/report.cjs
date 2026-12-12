const assert = require("node:assert/strict");
const {compare} = require("../l6-selfplay/report.cjs");

function controls({parent,initial,initialSearch,frozen}) {
  return {parent,initial,initialSearch,frozen};
}
function checkTrace(row) {
  assert.ok(row.traces.length);
  for (const t of row.traces) {
    const hit = t.first===row.moves[t.step];
    assert.ok(t.legal.some(i=>row.dictionary[i]===t.first));
    assert.ok(t.original>0 && t.original<=1);
    assert.equal(t.p,(1-row.mix)*t.original+(hit?row.mix:0));
  }
}

function sample(rows,reference) {
  const out = {};
  for (const r of rows) {
    const group = r.opponent==="mirror"?"mirror":r.opponent==="history"?"history":"fixed";
    const g = out[group] ??= {games:0,wins:0,oldWins:0,rescued:0,lost:0,actions:0,top:0};
    g.games++;
    const win = Number(r.winner===r.seat);
    g.wins+=win;
    if (reference) {
      const old = Number(reference[r.index].winner===r.seat);
      g.oldWins+=old;
      g.rescued+=Number(win>old);
      g.lost+=Number(win<old);
    }
    for (const t of r.traces) {
      g.actions++;
      g.top+=Number(r.moves[t.step]===t.first);
    }
  }
  return out;
}

function paired(rows) {
  const withOld = rows.map(r=>({...r,results:{...r.results,
    old:{winner:r.reference.next},oldSearch:{winner:r.reference.searched}}}));
  const panel = group=>({direct:compare(group,"next","old"),search:compare(group,"searched","oldSearch")});
  return {pooled:panel(withOld),byOpponent:Object.fromEntries([...new Set(rows.map(r=>r.opponent))]
    .map(name=>[name,panel(withOld.filter(r=>r.opponent===name))]))};
}

function details(result) {
  const nonMirror = result.batches.flatMap(b=>[b.sampling.history,b.sampling.fixed]);
  const total = k=>nonMirror.reduce((s,t)=>s+t[k],0);
  const lines = ["","## 探索对照","",
    "两轮各从初始快照开始。首选额外占 "+Math.round(result.exploration.mix*100)+"%，其余按原分布抽样。仅训练时生效。",
    "下表汇总已完成更新的非镜像训练局。首选占比按多选决策计，不能当作最优率。",
    "第 26 批全程非镜像训练首选占比 6,398/35,290（18.13%）。不同策略到达的局面可能不同。",
    ...(nonMirror.length?["本批首选占比 "+(100*total("top")/total("actions")).toFixed(2)+"%，非镜像胜 "+
      total("wins")+"/"+total("games")+"，相同洗牌下原抽样胜 "+total("oldWins")+"。"]:[]),"",
    "| 轮次 | 对手 | 首选次数 / 多选次数 | 首选占比 | 胜 / 原抽样胜 / 总局 | 挽回 / 丢胜 |",
    "|---|---|---|---|---|---|"];
  for (const round of new Set(result.batches.map(b=>b.round))) {
    for (const group of ["history","fixed"]) {
      const items = result.batches.filter(b=>b.round===round).map(b=>b.sampling[group]);
      const sum = k=>items.reduce((s,t)=>s+t[k],0);
      lines.push("| "+[round,group==="history"?"历史初始":"固定对手",sum("top")+" / "+sum("actions"),
        (sum("top")/sum("actions")*100).toFixed(2)+"%",[sum("wins"),sum("oldWins"),sum("games")].join(" / "),
        sum("rescued")+" / "+sum("lost")].join(" | ")+" |");
    }
  }
  lines.push("","开发集复用第 26 批的初始与冻结对照（含原耗时），比较新旧抽样训练所得候选。胜率差为百分点，区间按洗牌聚类。","",
    "| 轮次 | 比较 | 挽回 / 丢胜 | 胜率差 [95% 区间] |","|---|---|---|---|");
  const pct = n=>(100*n).toFixed(2);
  for (const c of result.curve) {
    for (const [mode,d] of Object.entries(c.stats.paired.pooled)) {
      lines.push("| "+[c.round,mode==="direct"?"直接决策":"同十步搜索",d.rescued+" / "+d.lost,
        pct(d.gain.mean)+" ["+d.gain.ci95.map(pct).join(", ")+"]"].join(" | ")+" |");
    }
  }
  lines.push("",result.selected?"当前入选第 "+result.selected+" 轮。":"尚无候选入选。",
    "开发对照只用于诊断。独立评测仅比较锁定候选和预设基准，不能单独证明哪种探索机制普遍更好。");
  return lines;
}
module.exports = {controls,checkTrace,sample,paired,details};
