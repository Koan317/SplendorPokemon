const assert=require("node:assert/strict");
const {estimate}=require("../l6-diagnostic/statistics.cjs");
const {pairs}=require("./games.cjs");

function timingStats(values) {
  const sorted=[...values].sort((a,b)=>a-b);
  const q=p=>sorted[Math.ceil(p*sorted.length)-1]??null;
  return {count:sorted.length,p50Ms:q(0.5),p95Ms:q(0.95)};
}
function summarize(split,rows) {
  if(split==="timing") {
    const {samples,seeds,rounds}=rows[0];
    const stats={scheduled:seeds.length*rounds.length,reached:samples.length,
      differentPicks:samples.filter(s=>s.arms.fork.id!==s.arms.linear.id).length};
    for(const arm of ["fork","linear"]) {
      const observed=samples.map(s=>s.arms[arm]);
      stats[arm]={...timingStats(observed.flatMap(s=>s.ms)),nodes:observed.reduce((n,s)=>n+s.nodes,0),
        cap:observed.reduce((n,s)=>n+s.cap,0)};
    }
    return stats;
  }
  const ledger=rows.map(({seed,games})=>{
    const counts={};
    assert.equal(games.length,6);
    for(const [a,b] of pairs) counts[a+"-"+b]=[0,1].map(seat=>{
      const matches=games.filter(g=>g.seats[seat]===a&&g.seats[1-seat]===b);
      assert.equal(matches.length,1);
      return Number(matches[0].winner===seat);
    });
    return {seed,...counts};
  });
  const sum=a=>a.reduce((s,v)=>s+v,0);
  const results={};
  for(const [a,b] of pairs) {
    const key=a+"-"+b;
    results[key]={winRate:estimate(ledger,r=>sum(r[key])/2),wins:sum(ledger.map(r=>sum(r[key]))),games:2*ledger.length,
      winsBySeat:[0,1].map(i=>sum(ledger.map(r=>r[key][i])))};
  }
  const deltas=ledger.flatMap(r=>r["fork-frozen"].map((v,i)=>v-r["linear-frozen"][i]));
  results.commonOpponent={pairedGames:deltas.length,rescued:deltas.filter(v=>v>0).length,
    lost:deltas.filter(v=>v<0).length,net:sum(deltas),
    gain:estimate(ledger,r=>(sum(r["fork-frozen"])-sum(r["linear-frozen"]))/2)};
  const resources={};
  for(const game of rows.flatMap(r=>r.games)) for(const m of game.moves) {
    const arm=game.seats[m.seat];
    const s=resources[arm]??={decisions:0,searched:0,nodes:0,cap:0,forks:0,ms:0};
    s.decisions++;s.searched+=Number(m.cap>0);s.nodes+=m.nodes;s.cap+=m.cap;s.forks+=m.forks;s.ms+=m.ms;
  }
  return {results,resources};
}
function summary(status,reason,rows,total,stats,smoke) {
  const lines=["# 双人同预算搜索对照","",`工程进度 ${rows.length}/${total}，状态 ${status}。${reason}`];
  if(smoke || status!=="complete") return lines.concat("","正式对局结论待完整正式运行。").join("\n");
  const {results}=stats.matches,h=results["fork-linear"],c=results.commonOpponent;
  const pct=v=>(v*100).toFixed(2),ci=e=>e.ci95.map(pct).join(", ");
  const latency=v=>v==null?"无样本":v.toFixed(2)+" ms";
  lines.push("",`对手分支直接对固定续算赢 ${h.wins}/${h.games}，胜率 ${pct(h.winRate.mean)}%，按洗牌聚类的 95% 区间 [${ci(h.winRate)}]%。先后手分别赢 ${h.winsBySeat.join("、")} 局。`,
    "",h.winRate.ci95[0]>0.5?"在本批设定下，直接对局支持优先分支。":h.winRate.ci95[1]<0.5?"在本批设定下，直接对局支持优先固定续算。":"直接对局区间覆盖 50%，两种预算分配的强弱仍不确定。",
    "",`同座位对冻结十步 L6，分支相对续算多赢 ${c.rescued} 局、新丢 ${c.lost} 局，净差 ${c.net} 局或 ${pct(c.gain.mean)} 个百分点 [${ci(c.gain)}]。`,
    "",`单线程在 ${stats.timing.reached}/${stats.timing.scheduled} 个预定位置测到分支和续算的 P95 分别为 ${latency(stats.timing.fork.p95Ms)}、${latency(stats.timing.linear.p95Ms)}。这些位置上的实际引擎动作总数分别为 ${stats.timing.fork.nodes}、${stats.timing.linear.nodes}。`,
    "","该结论针对固定前四、首次对手二选一、每候选二十步预算及本次对手。落子效果由正式终局判定，最优动作证明仍需精确求解。");
  return lines.join("\n");
}
module.exports={summarize,summary};
