const test = require("node:test"), assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const sim = require("../game.simulation.cjs");
const {baseline} = require("../training/l6-pilot.cjs");
const {auditRoot,select} = require("../training/l6-routes/replan.cjs");
const {initial,digest,distribution,gradient,greedy,update} = require("../training/l6-routes/learning.cjs");
const {panel,planning,summary} = require("../training/l6-routes/report.cjs");
const {schedule,protocol} = require("../training/l6-routes/run.cjs");

function replay(seed,moves,winner) {
  const b = sim.createSimulation(2,seed);
  for (const id of moves) sim.applyGameAction(b,id);
  assert.ok(b.victoryResolved);
  assert.equal(sim.rankPlayers(b)[0].index,winner);
}

test("a forecast retains a tied original and respects the official final round",async()=>{
  const lines = [1,1,0].map((winner,i)=>({winner,moves:[i]}));
  assert.equal(select(lines,1,1),lines[1]);
  assert.equal(select(lines,2,1),lines[0]);
  const b = sim.createSimulation(2,317);
  Object.values(b.decks).forEach(d=>d.length=0);
  Object.values(b.market.slotsByLevel).forEach(d=>d.fill(null));
  const card = (id,point)=>({id,name:id,point,level:1,cost:[],reward:{ball_color:0,number:0}});
  b.tokenPool.fill(0);
  b.currentPlayerIndex = 1;
  b.endTriggered = true;
  b.endTriggerTurn = b.turn;
  b.players[0].hand = [card("lead",20)];
  b.players[1].hand = [card("runner",17)];
  b.market.slotsByLevel[1][0] = card("target",1);
  const r = await auditRoot(b,"L4");
  assert.equal(r.actual.length,sim.enumerateActions(b).length);
  assert.equal(r.possible,false);
  assert.equal(r.dynamic.winner,0);
  assert.equal(r.frozen10.winner,0);
});

test("on-policy gradient, legal distribution, real deck top, frozen initialization",()=>{
  const b = sim.createSimulation(2,317), model = initial();
  const rows = distribution(b,model);
  assert.equal(greedy(b,model),baseline(b));
  assert.ok(rows.some(r=>r.id===greedy(b,model,true)));
  assert.ok(Math.abs(rows.reduce((s,r)=>s+r.p,0)-1)<1e-10);
  const a = rows.find(r=>r.id.startsWith("reserve:market:1:"));
  assert.equal(a.x.at(-2),b.decks.lv1.at(-1).point/5);
  assert.ok(gradient(rows,a).every(Number.isFinite));
  assert.deepEqual(gradient([{x:[1],p:.25},{x:[0],p:.75}],{x:[1]}),[.75]);
  const old = digest(model);
  const d = {parent:old,gradient:{policy:gradient(rows,a),value:model.value}};
  assert.notEqual(digest(update(model,[d])),old);
  assert.equal(digest(model),old);
  assert.throws(()=>update(model,[{...d,parent:"wrong"}]));
});

test("distinct train and panel shuffles, balanced sides, no double-counting reserved case",()=>{
  const jobs = schedule(false);
  assert.equal(jobs.length,320);
  const sets = ["planning","train1","panel1","train2","panel2"].map(split=>
    new Set(jobs.filter(j=>j.split===split).map(j=>j.seed)));
  assert.deepEqual(sets.map(s=>s.size),[32,32,8,32,8]);
  assert.equal(new Set(sets.flatMap(s=>[...s])).size,112);
  for (const seed of sets[2]) assert.equal(jobs.filter(j=>j.seed===seed).length,8);
  const missing = {opponent:"L3",seed:2,seat:0,base:0,missing:true};
  const g = planning([missing,{...missing,seat:1}]).L3;
  assert.equal(g.dynamic.gain.seeds,1);
  assert.equal(g.dynamic.gain.mean,0);
  assert.equal(g.dynamic.games,2);
});

test("promotion uses direct results only and next generation receives the selected snapshot",()=>{
  const rows = ["L3","L4","R4+","L6"].map((opponent,i)=>({
    seed:1,opponent,seat:0,base:{winner:1,ms:[]},next:{winner:0,ms:[]},search:null
  }));
  const p = protocol(), parent = digest(initial());
  const time = {workerMs:1,started:1,finished:2};
  const delta = initial(), train = [{parent,history:parent,gradient:delta,...time,traces:[]}];
  const {candidate} = p.summarize("train1",train);
  const group = rows.map(r=>({...r,parent,candidate,...time}));
  assert.equal(p.summarize("panel1",group).promote,true);
  const next = p.prepare({job:{split:"train2"}});
  assert.equal(digest(next.model),candidate);
  assert.equal(digest(next.history),parent);
  rows[0].base.winner = 0;
  rows[0].next.winner = 1;
  assert.equal(panel(rows).promote,false);
});

test("full report handles a panel with no triggered positions and separate retrospective evidence",()=>{
  const rows = [1,2].flatMap(seed=>["L3","L4"].map(opponent=>({
    seed,opponent,base:0,seat:0,missing:true,previousLoss:{possible:false,dynamic:{winner:1}}
  })));
  const stats = {planning:planning(rows)};
  for (const i of [1,2]) {
    stats["train"+i] = {spanSeconds:2,workerSeconds:3,games:2,samples:10};
    const outcome = {winner:0,ms:[1]};
    stats["panel"+i] = {...panel(rows.map(r=>({...r,base:outcome,next:outcome,search:outcome}))),
      spanSeconds:3,workerSeconds:4};
  }
  const report = summary("complete","",rows,rows.length,stats,false);
  assert.match(report,/单步可挽回/);
  assert.doesNotMatch(report,/NaN|undefined/);
});

test("tiny offline run resumes between generation and panel, with replayable model and games",t=>{
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"routes-"));
  t.after(()=>fs.rmSync(out,{recursive:true,force:true}));
  const run = (...args)=>execFileSync(process.execPath,[require.resolve("../training/l6-routes/run.cjs"),
    "--smoke","--workers","1","--out",out,...args]);
  const read = n=>fs.readFileSync(path.join(out,"handoff",n));
  run("--max-jobs","2");
  assert.equal(JSON.parse(read("RESULTS.json")).status,"paused");
  const snapshot = JSON.parse(read("MODELS.json")).snapshots[1];
  run();
  assert.equal(JSON.parse(read("RESULTS.json")).status,"complete");
  const {snapshots} = JSON.parse(read("MODELS.json"));
  assert.equal(snapshots.length,3);
  assert.deepEqual(snapshot,snapshots[1]);
  const rows = gunzipSync(read("POSITIONS.jsonl.gz")).toString().trimEnd().split("\n").map(JSON.parse);
  assert.equal(rows.length,5);
  const [r] = rows;
  assert.equal(r.missing,false);
  for (const l of [...r.first.lines,r.dynamic,r.frozen10]) replay(r.seed,[...r.prefix,...l.moves],l.winner);
  for (const i of [1,3]) {
    const train = rows[i], panel = rows[i+1];
    replay(train.seed,train.moves,train.winner);
    for (const d of train.traces) assert.ok(d.legal.includes(train.moves[d.step]) && d.p>0 && d.p<=1);
    assert.equal(digest(update(initial(),[train])),panel.candidate);
    for (const l of [panel.base,panel.next]) replay(panel.seed,l.moves,l.winner);
  }
  assert.ok(fs.existsSync(path.join(out,"RETURN.tar.gz")));
});
