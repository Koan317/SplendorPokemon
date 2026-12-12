const assert = require("node:assert/strict");
const {panel} = require("../l6-timing/report.cjs");
const {arms,opponents,checkDiagnostic} = require("./worker.cjs");

const names = {L4:"L4 候选",L6:"冻结 L6",linear20:"二十步搜索",mcts:"MCTS 128"};
const signal = e=>e?.mean>=.05 && e.ci95?.[0]>0;

function summarize(split,rows) {
  assert.ok(rows.length && rows.every(r=>r.opponent===split && r.selected==="late"));
  const p = panel(rows,"late",arms);
  const {early,extra,...stats} = p;
  const votes = Array.from({length:4},()=>({games:0,won:0}));
  const losses = [], actions = {};
  let fired = 0, changed = 0, sharedLoss = 0, recovered = 0;
  for (const r of rows) {
    checkDiagnostic(r);
    const d = r.diagnostic;
    if (d.firstVotes!==null) {
      fired++;
      votes[d.firstVotes].games++;
      votes[d.firstVotes].won+=Number(d.won);
    }
    if (!d.won && !d.baselineWon) sharedLoss++;
    if (!d.change) continue;
    changed++;
    const type = d.change.id.split(":")[0];
    const g = actions[type] ??= {changed:0,rescued:0,lost:0};
    g.changed++;
    if (d.won && !d.baselineWon) g.rescued++;
    if (!d.won && d.baselineWon) {
      g.lost++;
      const onceWon = r.once.winner===r.seat;
      recovered+=Number(onceWon);
      losses.push({index:r.index,seed:r.seed,seat:r.seat,...d.change,firstVotes:d.firstVotes,onceWon});
    }
  }
  assert.equal(fired,stats.costs.late.triggered);
  assert.equal(losses.length,stats.vsFrozen.late.lost);
  return {...stats,diagnostic:{fired,changed,sharedLoss,votes,actions,losses,recovered,
    stillLost:losses.length-recovered}};
}

function verdict(stats) {
  const cases = opponents.map(k=>stats[k]);
  assert.ok(cases.every(Boolean));
  return {replicated:cases.slice(0,2).every(p=>signal(p.vsFrozen.late.gain)),
    transfer:cases.slice(2).every(p=>signal(p.vsFrozen.late.gain)),
    matched:cases.every(p=>p.comparable),
    vsFixed:cases.every(p=>p.comparable && signal(p.vsFixed.gain))};
}

const fmt = g=>g?(100*g.mean).toFixed(2)+" ["+(g.ci95?.map(x=>(100*x).toFixed(2)).join(", ")??"样本不足")+"]":"无数据";
const f = x=>x==null?"无数据":x.toFixed(3);
function summary(status,reason,rows,planned,stats,smoke) {
  const lines = ["# 第 24 批 · 12 分切换独立验证","",
    "已保存 "+rows.length+"/"+planned+" 项，状态 "+status+"。"+reason,
    "已保存轨迹经过合法性、共同前缀、切换时点、历史权重、搜索预算和终局回放检查。"];
  if (smoke || status!=="complete") return lines.concat("","冒烟或尚未完成，不出具质量结论。").join("\n");
  const v = verdict(stats);
  lines.push("","## 预先锁定的 12 分方案","",
    "| 实际对手 | 对照 | 胜 / 对照胜 / 总数 | 挽回 / 丢胜 | 差值及 95% 区间 | 先手差 | 后手差 |",
    "|---|---|---:|---:|---|---|---|");
  for (const k of opponents) for (const c of [stats[k].vsFrozen.late,stats[k].vsFixed]) {
    lines.push("| "+[names[k],c.ref==="fixed"?"固定搜索":"冻结十步",[c.wins,c.referenceWins,c.pairs].join(" / "),
      c.rescued+" / "+c.lost,fmt(c.gain),...c.bySeat.map(fmt)].join(" | ")+" |");
  }
  lines.push("","差值单位为百分点。以洗牌为单位重采样，双座一起抽取。未触发仍计入。逐组门槛为净增至少 5 个百分点且区间下界大于零。",
    "","## 成本与失利复盘","",
    "| 对手 | 每局 CPU 秒（冻结 / 切换 / 固定） | 授权比 / 总成本比 | 满足容差 | 触发 / 实际分歧 | 首选三种预测全胜时实胜 | 共同失利 | 新增丢胜中只改一次仍输 / 恢复胜利 |",
    "|---|---:|---:|---|---:|---:|---:|---:|");
  for (const k of opponents) {
    const p = stats[k], d = p.diagnostic, a = d.votes[3];
    lines.push("| "+[names[k],arms.map(arm=>f(p.costs[arm].cpu/1e6/p.vsFixed.pairs)).join(" / "),
      f(p.costs.fixed.ratio)+" / "+f(p.totalRatio),p.comparable?"是":"否",d.fired+" / "+d.changed,
      a.won+" / "+a.games,d.sharedLoss,d.stillLost+" / "+d.recovered].join(" | ")+" |");
  }
  lines.push("","只改一次指保留与冻结方案首次不同的动作，随后恢复冻结策略。只对新增丢胜复盘。不能据此推断该动作在所有续局下必败。",
    "逐局索引、分歧动作、奖杯数、预测票数及回放结局见 RESULTS.json 的 diagnostic.losses，实际动作见 POSITIONS.jsonl.gz。",
    "","## 研究判断","",
    v.replicated?"对 L4 候选和冻结 L6 均复现了相对冻结基线的收益。":"对原两组对手未同时复现预设收益。",
    v.transfer?"对两个新增对手均达到相对冻结基线的研究门槛。":"新增对手未同时达到相对冻结基线的研究门槛。",
    v.vsFixed?"四组对固定搜索均通过成本与收益检查。":v.matched?
      "四组成本符合容差，未在所有组证实同预算优势。":"部分组超出成本容差，不能认定跨组同算力优势。",
    v.replicated && v.transfer && v.vsFixed?"可提交评议是否作为下一代离线基准候选。":"保留冻结十步基准。前述比较分别判读。",
    "仅验证双人全知策略。未训练模型或调整正式难度。");
  return lines.join("\n");
}
module.exports = {summarize,verdict,summary};
