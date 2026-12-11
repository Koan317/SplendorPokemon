const test=require("node:test"),assert=require("node:assert/strict");
const fs=require("node:fs"),path=require("node:path"),os=require("node:os");
const {execFileSync}=require("node:child_process");
const {gunzipSync}=require("node:zlib");
const sim=require("../game.simulation.cjs");
const {decide}=require("../training/same-turn/policy.cjs");
const {points}=require("../training/development-path/search.cjs");
const {root,hash}=require("../training/l4-oracle/protocol.cjs");
const {summarize}=require("../training/same-turn/report.cjs");
const {seedsFor}=require("../training/same-turn/run.cjs");
const pick=b=>decide(sim.prepareDecision(b,2).input);

function card(id,point,amount=0) {
  return {id,name:id,point,level:1,cost:[{ball_color:0,number:amount}],reward:{ball_color:0,number:0}};
}
function fixture() {
  const b=sim.createSimulation(2,317);
  for (const deck of Object.values(b.decks)) deck.length=0;
  for (const slots of Object.values(b.market.slotsByLevel)) slots.fill(null);
  b.tokenPool.fill(0);
  b.players[0].hand=[card("old1",5),card("old2",5),card("old3",5),card("base",0)];
  b.players[0].hand[3].evolution={name:"up",cost:{ball_color:0,number:0}};
  return b;
}
test("evolve before the primary action can unlock a visible winning buy",async()=>{
  const b=fixture(),up=card("up",1,9);up.reward.number=1;
  b.market.slotsByLevel[1]=[up,card("bait",2),card("goal",2,1)];
  // The cheap bait itself offers a buy-then-evolve finish. Keep baseline when it qualifies.
  const original=await pick(b);assert.equal(original.id,original.original);
  b.market.slotsByLevel[1][1]=card("bait",0);
  const first=await pick(b);assert.match(first.id,/^evolve:/);assert.match(first.line[1],/^buy:/);
  sim.applyGameAction(b,first.id);const second=await pick(b);sim.applyGameAction(b,second.id);
  assert.equal(points(b,0),18);
});
test("a hidden refill cannot create a certificate, despite an actual winning refill",async()=>{
  const b=fixture();b.players[0].hand[3].evolution=null;
  const base=card("starter",1);base.evolution={name:"new",cost:{ball_color:0,number:0}};
  b.market.slotsByLevel[1]=[base];b.decks.lv1=[card("new",3)];
  const choice=await pick(b);assert.equal(choice.line,null);assert.equal(choice.id,choice.original);
  const copy=structuredClone(b);copy.decks.lv1=[card("other",0)];assert.deepEqual(choice,await pick(copy));
  sim.applyGameAction(b,choice.id);const revealed=await pick(b);assert.match(revealed.id,/^evolve:/);
});
test("paired report retains terminal nonreach and winners at all seats",()=>{
  const row={n:2,seed:1,seat:0,original:{winner:1,first18:null},candidate:{winner:0,first18:25,changes:[{}]}};
  const s=summarize("fresh",[row,{...row,seed:2}]);
  assert.equal(s.tables[2].rescued,2);assert.equal(s.winGain.mean,1);assert.equal(s.turnsSaved.mean,6);
  assert.equal(s.tables[2].bothReachedTurnsSaved,null);assert.equal(new Set(seedsFor(false)).size,64);
});
test("known public case and one paired smoke game resume and replay",
  {skip:!fs.existsSync(path.join(root,"offline-results","path-loss-v1","RETURN.tar.gz"))},t=>{
    const out=fs.mkdtempSync(path.join(os.tmpdir(),"same-turn-"));t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
    const run=(...extra)=>execFileSync(process.execPath,[require.resolve("../training/same-turn/run.cjs"),
      "--smoke","--workers","1","--out",out,...extra]);
    const read=n=>fs.readFileSync(path.join(out,"handoff",n));
    run("--max-jobs","1");assert.equal(JSON.parse(read("RESULTS.json")).status,"paused");
    const saved=fs.readFileSync(path.join(out,"checkpoints","0.json"));
    run();assert.deepEqual(saved,fs.readFileSync(path.join(out,"checkpoints","0.json")));
    const r=JSON.parse(read("RESULTS.json")), raw=read("POSITIONS.jsonl.gz");
    assert.equal(r.status,"complete");assert.equal(hash(raw),r.positionsSha256);
    const [old,pair]=gunzipSync(raw).toString().trimEnd().split("\n").map(JSON.parse);
    assert.ok(old.choices.find(c=>c.step===6).line.length>0);
    for (const g of [pair.original,pair.candidate]) {
      const b=sim.createSimulation(pair.n,pair.seed);let first=null;
      for (const id of g.moves) {
        const turn=b.turn;sim.applyGameAction(b,id);if(first===null && points(b,pair.seat)>=18) first=turn;
      }
      assert.equal(first,g.first18);assert.ok(b.victoryResolved);assert.equal(sim.rankPlayers(b)[0].index,g.winner);
    }
    assert.ok(fs.existsSync(path.join(out,"RETURN.tar.gz")));
  });
