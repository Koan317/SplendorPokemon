const test=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs"),os=require("node:os"),path=require("node:path");
const {execFileSync}=require("node:child_process");
const {gunzipSync}=require("node:zlib");
const sim=require("../game.simulation.cjs");
const {solve,advance,replay,points,limits}=require("../training/development-path/search.cjs");
const {trace}=require("../training/path-loss/trace.cjs");
const {root,hash}=require("../training/l4-oracle/protocol.cjs");
const {summarize}=require("../training/path-loss/report.cjs");

function fixture() {
  const b=sim.createSimulation(2,317);
  const card=(id,point,price)=>({id,name:id,point,level:1,cost:[{ball_color:0,number:price}],
    reward:{ball_color:0,number:0}});
  for (const deck of Object.values(b.decks)) deck.length=0;
  for (const slots of Object.values(b.market.slotsByLevel)) slots.fill(null);
  b.tokenPool.fill(0);
  b.players[0].hand=[card("old1",5,0),card("old2",5,0),card("old3",4,0)];
  const prep=card("prep",1,0),base=card("base",1,1);
  prep.reward.number=1;base.evolution={name:"upgrade",cost:{ball_color:0,number:0}};
  b.market.slotsByLevel[1]=[prep,card("bait",2,1),base,card("upgrade",3,8)];
  return b;
}

// Independently enumerate raw engine moves at each deadline, including forced actions.
function possible(b,seat,deadline) {
  if (b.turn>deadline) return false;
  if (points(b,seat)>=18) return true;
  for (const a of sim.enumerateActions(b)) {
    const c=sim.simulateGameAction(b,a.id);
    if (c.currentPlayerIndex!==seat) {c.currentPlayerIndex=seat;c.turn=b.turn+1;}
    if (possible(c,seat,deadline)) return true;
  }
  return false;
}
test("exact prefix distances agree with exhaustive search and isolate the later bait capture",async()=>{
  const root=fixture(),prior=await solve(root),r=trace(root,prior,limits);
  let board=root;
  for (const [k,d] of r.bounds.entries()) {
    assert.equal(d.lower,d.upper);
    assert.equal(replay(root,d.witness).turns,d.upper);
    assert.deepEqual(d.witness.slice(0,k),prior.shallow.line.slice(0,k));
    assert.equal(possible(board,0,root.turn+d.upper-1),true);
    assert.equal(possible(board,0,root.turn+d.lower-2),false);
    if (k<r.actions.length) board=advance(board,r.actions[k].action.id);
  }
  assert.equal(r.totalLoss,1);assert.equal(r.laterLoss,1);
  const a=r.actions[r.first.step-1];
  assert.equal(a.action.cardId,"bait");assert.equal(a.alternative.cardId,"base");
  assert.deepEqual([a.lower,a.upper],[1,1]);assert.deepEqual(r.first,r.firstLater);
  assert.equal(r.actions.filter(a=>a.legal===1).some(a=>a.upper!==0),false);
});

test("a node cutoff retains uncertainty and never attributes an unproved earlier action",async()=>{
  const root=fixture(),bait=root.market.slotsByLevel[1].splice(1,1)[0];
  root.market.slotsByLevel[2][0]=bait;
  root.players[0].hand[0].evolution={name:"sidegrade",cost:{ball_color:0,number:0}};
  root.decks.lv2.push({...bait,id:"sidegrade",name:"sidegrade",point:5,cost:[{ball_color:1,number:8}]});
  const prior=await solve(root),r=trace(root,prior,{...limits,nodes:0});
  assert.equal(r.stop,"nodes");assert.equal(r.nodes,0);
  assert.equal(r.first.status,"unknown");assert.equal(r.totalLoss,1);
  for (const b of r.bounds) {assert.ok(b.lower<=b.upper);assert.equal(replay(root,b.witness).turns,b.upper);}
  assert.equal(summarize("",[{result:r}]).unassigned,1);
  const completed=trace(root,prior,limits);
  assert.ok(completed.nodes>0);assert.equal(completed.stop,"complete");
  assert.equal(completed.actions[completed.first.step-1].action.cardId,"bait");
  let board=root;
  for (const [k,d] of completed.bounds.entries()) {
    assert.equal(d.lower,d.upper);
    assert.ok(possible(board,0,root.turn+d.upper-1));
    assert.ok(!possible(board,0,root.turn+d.upper-2));
    if (k<completed.actions.length) board=advance(board,completed.actions[k].action.id);
  }
});

test("an optimal full R4 line certifies all actions without another search",async()=>{
  const root=fixture();root.players[0].hand.push({...root.players[0].hand[0],id:"extra",point:3});
  const prior=await solve(root),r=trace(root,prior,{...limits,nodes:0});
  assert.equal(r.first.status,"none");assert.equal(r.nodes,0);assert.equal(r.totalLoss,0);
});

const archive=path.join(root,"offline-results","development-path-v1","RETURN.tar.gz");
test("tiny archived run resumes, exports and reproduces the summary",{skip:!fs.existsSync(archive)},t=>{
  const out=fs.mkdtempSync(path.join(os.tmpdir(),"path-loss-"));
  t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
  const run=(...args)=>execFileSync(process.execPath,[require.resolve("../training/path-loss/run.cjs"),
    "--smoke","--workers","1","--out",out,...args]);
  const read=name=>fs.readFileSync(path.join(out,"handoff",name));
  run("--max-jobs","1");assert.equal(JSON.parse(read("RESULTS.json")).status,"paused");
  const first=fs.readFileSync(path.join(out,"checkpoints","0.json"));
  run();assert.deepEqual(first,fs.readFileSync(path.join(out,"checkpoints","0.json")));
  const res=JSON.parse(read("RESULTS.json")),raw=read("POSITIONS.jsonl.gz");
  assert.equal(hash(raw),res.positionsSha256);assert.equal(res.status,"complete");assert.equal(res.completed,2);
  const rows=gunzipSync(raw).toString().trimEnd().split("\n").map(JSON.parse);
  assert.deepEqual(summarize("",rows),res.stats.development);
  assert.ok(fs.existsSync(path.join(out,"RETURN.tar.gz")));
});
