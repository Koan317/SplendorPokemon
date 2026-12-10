const test=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const os=require("node:os");
const path=require("node:path");
const {gunzipSync}=require("node:zlib");
const {execFileSync}=require("node:child_process");
const sim=require("../game.simulation.cjs");
const {mcts,fixed,payoff,backup,select}=require("../training/l6-mcts/search.cjs");
const {plan,prepare,pairs,selectBudget}=require("../training/l6-mcts/plan.cjs");
const {summarize,summary}=require("../training/l6-mcts/report.cjs");
const {hash}=require("../training/l4-oracle/protocol.cjs");

test("UCT and backup use the acting seat's absolute reward, including consecutive same-seat actions",()=>{
  const left={visits:2,sums:[2,0]},right={visits:2,sums:[0,2]};
  const root={visits:4,sums:[2,2],children:[left,right]};
  const b=sim.createSimulation(2,7213);
  assert.equal(select(root,b.currentPlayerIndex),left);
  sim.applyGameAction(b,sim.enumerateActions(b).find(a=>a.type==="take3").id);
  assert.equal(b.currentPlayerIndex,0);assert.equal(select(root,b.currentPlayerIndex),left);
  sim.applyGameAction(b,"end");assert.equal(b.currentPlayerIndex,1);
  assert.equal(select(root,b.currentPlayerIndex),right);
  backup([root,right],[0,1]);
  assert.deepEqual(root.sums,[2,3]);assert.deepEqual(right.sums,[0,3]);
});
test("search expands beyond root, conserves visits, preserves real decks and repeats from its RNG seed",()=>{
  const b=sim.createSimulation(2,123),original=JSON.stringify(b);
  const count=sim.enumerateActions(b).length+4;
  const result=mcts(b,count,39);
  assert.equal(JSON.stringify(b),original);
  assert.deepEqual(mcts(b,count,39),result);
  assert.ok(result.stats.maxDepth>=2);
  assert.equal(result.children.length,result.legal);
  assert.equal(result.stats.copies,count);assert.equal(result.stats.visits,count);
  assert.equal(result.children.reduce((s,c)=>s+c.visits,0),count);
  for(const c of result.children) assert.ok(Math.abs(c.mean[0]+c.mean[1]-1)<1e-12);
  assert.equal(result.stats.expanded,count);
  const flat=fixed(b,1000,81);
  assert.ok(flat.stats.visits>0);
  assert.deepEqual(flat,fixed(b,0,81,flat.stats.visits));
  assert.equal(JSON.stringify(b),original);
});
test("official terminal ranking, forced moves and final round do not become heuristic values",()=>{
  const b=sim.createSimulation(2,131);
  b.currentPlayerIndex=1;b.endTriggered=true;b.endTriggerTurn=b.turn;
  const d=mcts(b,4,36);
  assert.equal(d.stats.terminal,4);
  for(const c of d.children) assert.ok(c.mean.includes(1) && c.mean.includes(0));
  b.perTurn.primaryAction="take2";
  assert.equal(mcts(b,4,36).stats.visits,0);
  sim.applyGameAction(b,"end");assert.ok(b.victoryResolved);
  assert.equal(payoff(b)[sim.rankPlayers(b)[0].index],1);
});
test("formal plan schedules every seat, separates shuffles and locks the budget from development only",()=>{
  const {tasks,identity}=plan(false),{development,fresh}=identity.config;
  assert.equal(tasks.length,528);assert.equal(new Set([...development,...fresh]).size,72);
  assert.equal(new Set(tasks.filter(t=>t.job.split==="fresh").map(t=>t.job.seed)).size,64);
  const key=t=>[t.job.split,t.job.seed,t.budget,t.job.pair.join("/"),t.job.seat].join("-");
  assert.equal(new Set(tasks.map(key)).size,528);
  const rows=tasks.filter(t=>t.job.split==="development").map(t=>({...t.job,
    winner:t.budget===128?t.job.seat:1-t.job.seat}));
  assert.equal(selectBudget(rows),128);
  assert.equal(prepare(tasks.at(-1),rows.concat({...rows[0],split:"fresh"})).budget,128);
  assert.equal(selectBudget(rows.map(r=>({...r,winner:r.seat}))),32);
});
test("paired wins, clustered intervals and cost parity govern the independent verdict",()=>{
  const rows=[];
  for(const seed of [1,2]) for(const pair of pairs) for(const seat of [0,1]) {
    const seats=seat?[...pair].reverse():pair;
    rows.push({seed,budget:32,pair,seat,seats,winner:pair[0]==="fixed"?1-seat:seat,
      moves:seats.map((arm,i)=>({legal:2,seat:i,ms:1,cpu:100,targetUs:arm==="fixed"?100:undefined}))});
  }
  const fresh=summarize("fresh",rows),s=fresh.scores[32];
  assert.equal(fresh.supported,true);assert.equal(s.common.rescued,4);
  assert.equal(s.common.lost,0);assert.equal(s.wins["mcts/fixed"].rate.seeds,2);
  for(const r of rows) for(const m of r.moves) if(r.seats[m.seat]==="fixed") m.cpu=120;
  assert.equal(summarize("fresh",rows).supported,false);
  assert.ok(summary("complete","",rows,12,{development:fresh,fresh},false).includes("P95"));
});
test("short archived tails pause and resume into a complete, replayable two-stage handoff",t=>{
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),"l6-mcts-"));
  t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));
  const run=(...extra)=>execFileSync(process.execPath,[require.resolve("../training/l6-mcts/run.cjs"),
    "--smoke","--workers","2","--out",dir,...extra]);
  const read=f=>fs.readFileSync(path.join(dir,"handoff",f));
  run("--max-jobs","12");
  assert.equal(JSON.parse(read("RESULTS.json")).status,"paused");
  const lock=read("SELECTION.json");
  const saved=fs.readFileSync(path.join(dir,"checkpoints","0.json"));
  run();
  const r=JSON.parse(read("RESULTS.json")),raw=read("POSITIONS.jsonl.gz");
  assert.equal(r.status,"complete");assert.equal(r.completed,18);assert.equal(hash(raw),r.positionsSha256);
  assert.deepEqual(read("SELECTION.json"),lock);
  assert.deepEqual(saved,fs.readFileSync(path.join(dir,"checkpoints","0.json")));
  const rows=gunzipSync(raw).toString().trimEnd().split("\n").map(JSON.parse);
  for(const row of rows) {
    const b=sim.createSimulation(2,row.seed);
    for(const id of row.prefix) sim.applyGameAction(b,id);
    for(const m of row.moves) {
      assert.equal(b.currentPlayerIndex,m.seat);
      if(row.seats[m.seat]==="fixed") assert.equal(fixed(b,0,m.rng,m.visits).id,m.id);
      sim.applyGameAction(b,m.id);
    }
    assert.ok(b.victoryResolved);assert.equal(row.winner,sim.rankPlayers(b)[0].index);
    if(row.split==="fresh") assert.equal(row.budget,r.stats.development.selected);
  }
  assert.ok(rows.some(r=>r.audit?.children.length));
  for(const split of ["development","fresh"])
    assert.deepEqual(summarize(split,rows.filter(r=>r.split===split)),r.stats[split]);
  assert.ok(fs.existsSync(path.join(dir,"RETURN.tar.gz")));
});
