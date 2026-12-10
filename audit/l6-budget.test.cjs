const test=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const os=require("node:os");
const path=require("node:path");
const {execFileSync}=require("node:child_process");
const {gunzipSync}=require("node:zlib");
const sim=require("../game.simulation.cjs");
const search=require("../training/l6-search.cjs");
const model=require("../training/l6-local/model.json");
const {decision}=require("../training/l6-budget/search.cjs");
const {pairs}=require("../training/l6-budget/games.cjs");
const {plan}=require("../training/l6-budget/plan.cjs");
const {summarize}=require("../training/l6-budget/report.cjs");
const {hash}=require("../training/l4-oracle/protocol.cjs");

test("the two searches have identical root slates and charge each real transition once",()=>{
  const game=sim.createSimulation(2,113),original=JSON.stringify(game),seat=game.currentPlayerIndex;
  const fork=decision(game,"fork"),linear=decision(game,"linear");
  assert.equal(decision(game,"frozen").id,search.createTeacher(model,4)(game));
  assert.equal(fork.forks,4);
  assert.equal(fork.cap,80);
  assert.equal(linear.cap,fork.cap);
  assert.deepEqual(fork.lines.map(l=>l.id),linear.lines.map(l=>l.id));
  for(const l of linear.lines) {
    const straight=search.advanceBranch(search.startBranch(game,l.id),20,seat,model.weights);
    assert.deepEqual([l.nodes,l.value],[straight.depth,straight.value]);
  }
  for(const l of fork.lines) {
    const f=l.fork;
    const board=sim.simulateGameAction(game,l.id);
    for(let d=1;d<f.prefix;d++) {
      const choices=search.rankedActions(board);
      assert.ok(board.currentPlayerIndex===seat || choices.length===1);
      sim.applyGameAction(board,choices[0]);
    }
    assert.notEqual(board.currentPlayerIndex,seat);
    assert.deepEqual(f.choices,Array.from(search.rankedActions(board)).slice(0,2));
    for(let i=0;i<2;i++) {
      const leaf=search.advanceBranch(search.startBranch(board,f.choices[i]),f.depths[i]-f.prefix,seat,model.weights);
      assert.equal(leaf.value,f.values[i]);
    }
    assert.equal(l.nodes,f.depths[0]+f.depths[1]-f.prefix);
    assert.equal(l.nodes,20);
    assert.equal(l.value,Math.min(...f.values));
  }
  assert.equal(JSON.stringify(game),original);
});

test("paired inference retains seats within shuffles and counts rescued and lost games",()=>{
  const make=(seed,wins)=>({seed,games:pairs.flatMap(([a,b],k)=>[0,1].map(s=>({
    seats:s===0?[a,b]:[b,a],winner:wins[k][s]?s:1-s,moves:[]
  })))});
  const a=make(3,[[1,1],[1,0],[0,1]]),b=make(4,[[0,0],[1,1],[0,1]]);
  const single=summarize("matches",[a]).results;
  assert.equal(single["fork-linear"].winRate.ci95,null);
  const stats=summarize("matches",[a,b]).results;
  assert.deepEqual(stats["fork-linear"].winsBySeat,[1,1]);
  assert.deepEqual(stats["fork-linear"].winRate,{seeds:2,positions:2,mean:0.5,ci95:[0,1]});
  const c=stats.commonOpponent;
  assert.deepEqual([c.pairedGames,c.rescued,c.lost,c.net,c.gain.mean],[4,2,1,1,0.25]);
});

test("formal plan freezes 64 different deals and single-worker timing follows matches",()=>{
  const {tasks,identity}=plan(false);
  assert.equal(tasks.length,65);
  assert.equal(new Set(identity.config.seeds).size,64);
  assert.ok(identity.config.seeds.every(s=>s>=0xbd000000&&s<0xc0000000));
  assert.equal(tasks.filter(t=>t.job.split==="matches").length*6,384);
  assert.deepEqual(tasks.at(-1).job.seeds,identity.config.seeds.slice(0,8));
  assert.equal(identity.models.l6.sha256.length,64);
});

test("tiny archived final round resumes, replays all winners and exports timing evidence",t=>{
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),"l6-budget-"));
  t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));
  const run=(...extra)=>execFileSync(process.execPath,[require.resolve("../training/l6-budget/run.cjs"),
    "--smoke","--workers","1","--out",dir,...extra]);
  const read=f=>fs.readFileSync(path.join(dir,"handoff",f));
  run("--max-jobs","1");
  assert.equal(JSON.parse(read("RESULTS.json")).status,"paused");
  const first=fs.readFileSync(path.join(dir,"checkpoints","0.json"));
  run();
  const result=JSON.parse(read("RESULTS.json")),raw=read("POSITIONS.jsonl.gz");
  const [matches,timing]=gunzipSync(raw).toString().trim().split("\n").map(JSON.parse);
  assert.equal(result.status,"complete");
  assert.equal(hash(raw),result.positionsSha256);
  assert.deepEqual(fs.readFileSync(path.join(dir,"checkpoints","0.json")),first);
  assert.deepEqual(result.stats.matches,summarize("matches",[matches]));
  assert.equal(timing.samples.length,1);
  assert.equal(matches.games.length,6);
  for(const game of matches.games) {
    const board=sim.createSimulation(2,matches.seed);
    for(const id of matches.prefix) sim.applyGameAction(board,id);
    for(const move of game.moves) {
      assert.equal(move.seat,board.currentPlayerIndex);
      assert.ok(move.nodes<=move.cap);
      sim.applyGameAction(board,move.id);
    }
    assert.ok(board.victoryResolved);
    assert.equal(game.winner,sim.rankPlayers(board)[0].index);
  }
  const {fork,linear}=timing.samples[0].arms;
  assert.deepEqual(fork.lines,linear.lines);
  assert.ok(fork.nodes<fork.cap && fork.lines.every(l=>[0,1].includes(l.value)));
  assert.ok(fs.existsSync(path.join(dir,"RETURN.tar.gz")));
});
