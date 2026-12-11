const {estimate} = require("../l6-diagnostic/statistics.cjs");
const won = r => Number(r.winner === r.seat);
const mean = values => values.reduce((a,b) => a+b,0)/values.length;

function summarize(_,rows) {
  const tables = {}, scores = new Map();
  for (const n of new Set(rows.map(r => r.n))) {
    const table = rows.filter(r => r.n === n);
    const byGame = new Map(table.map(r => [[r.seed,r.seat,r.category].join("/"),r]));
    tables[n] = {};
    for (const rule of new Set(table.map(r => r.category))) {
      const cohort = table.filter(r => r.category === rule);
      function paired(other) {
        return estimate(cohort,r => {
          const previous = byGame.get([r.seed,r.seat,other].join("/"));
          return previous ? won(r)-won(previous) : null;
        });
      }
      const times = cohort.flatMap(r => r.choices.map(c => c.us)).sort((a,b) => a-b);
      const rate = estimate(cohort,won);
      tables[n][rule] = {games:cohort.length,wins:cohort.filter(won).length,rate,
        bySeat:Array.from({length:n},(_,i) => {
          const games = cohort.filter(r => r.seat === i);
          return {wins:games.filter(won).length,games:games.length};
        }),vsR1:paired("R1"),vsR3:paired("R3"),meanUs:mean(times),p95Us:times[Math.ceil(.95*times.length)-1]};
      if (rule !== "R1") {
        if (!scores.has(rule)) scores.set(rule,[]);
        scores.get(rule).push(rate.mean);
      }
    }
  }
  const ranking = Array.from(scores,([rule,rates]) => ({rule,meanAcrossTables:mean(rates)}))
    .sort((a,b) => b.meanAcrossTables-a.meanAcrossTables || a.rule.localeCompare(b.rule));
  return {tables,ranking};
}

function summary(status,reason,rows,total,stats,smoke) {
  const lines = ["# 浅层规则开发对照","",`工程进度 ${rows.length}/${total} 局，状态 ${status}。${reason}`];
  if (smoke || status !== "complete") return lines.concat("","正式开发结论待完整对局。").join("\n");
  lines.push("","每局一名规则玩家，其余座位均为 L3。按来源洗牌成组计算区间，所有完成对局均有正式赢家。",
    "","|人数|规则|胜场/局数|胜率及 95% 区间|决策 P95 毫秒|","|---:|---|---:|---|---:|");
  const pct = v => (100*v).toFixed(1)+"%";
  for (const [n,table] of Object.entries(stats.development.tables)) {
    for (const [rule,s] of Object.entries(table)) lines.push(
      `| ${n} | ${rule} | ${s.wins}/${s.games} | ${pct(s.rate.mean)} [${s.rate.ci95.map(pct).join(", ")}] | ${(s.p95Us/1000).toFixed(2)} |`);
  }
  lines.push("",`开发首选为 ${stats.development.ranking[0].rule}。分座结果及同局面起点、同座位的配对胜率差见 RESULTS.json。`,
    "","本批以三种人数等权选出下一项研究使用的规则，分数并列取更简单者。独立强度、等效性和最短发展距离仍待检验。");
  return lines.join("\n");
}
module.exports = {summarize,summary};
