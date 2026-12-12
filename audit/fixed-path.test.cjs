const test=require("node:test"),assert=require("node:assert/strict");
const fs=require("node:fs"),path=require("node:path"),os=require("node:os");
const {execFileSync}=require("node:child_process");
const {gunzipSync}=require("node:zlib");
const sim=require("../game.simulation.cjs");
const {search,limits}=require("../training/fixed-path/search.cjs");
const {root}=require("../training/l4-oracle/protocol.cjs");
const {baseline}=require("../training/l6-pilot.cjs");

function finalRound(point) {
  const b=sim.createSimulation(2,317);
  for (const d of Object.values(b.decks)) d.length=0;
  for (const slots of Object.values(b.market.slotsByLevel)) slots.fill(null);
  const card=(id,point)=>({id,name:id,point,level:1,cost:[],reward:{ball_color:0,number:0}});
  b.tokenPool.fill(0);b.currentPlayerIndex=1;b.endTriggered=true;b.endTriggerTurn=b.turn;
  b.players[0].hand=[card("lead",20)];b.players[1].hand=[card("runner",17)];
  b.market.slotsByLevel[1][0]=card("target",point);
  return b;
}
test("reaching 18 and winning are separate in the official final round",async()=>{
  const s=await search(finalRound(1));
  assert.equal(s.exact,true);assert.equal(s.upper,1);assert.equal(s.best.winner,0);
});
test("exhausted terminal branches prove nonreach; a budget cutoff stays unknown",async()=>{
  const b=finalRound(0),s=await search(b);
  assert.ok(s.impossible);assert.equal(s.upper,null);assert.equal(s.stop,"all-terminal");
  const partial=await search(b,{...limits,nodes:0});assert.equal(partial.impossible,false);assert.equal(partial.stop,"nodes");
});
const archive=path.join(root,"offline-results","development-path-v1","RETURN.tar.gz");
test("two tiny archived roots resume; public opponents and official winners replay", {skip:!fs.existsSync(archive)},t=>{
  const out=fs.mkdtempSync(path.join(os.tmpdir(),"fixed-path-"));t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
  const run=(...args)=>execFileSync(process.execPath,[require.resolve("../training/fixed-path/run.cjs"),
    "--smoke","--workers","1","--out",out,...args]);
  const read=n=>fs.readFileSync(path.join(out,"handoff",n));
  run("--max-jobs","1");assert.equal(JSON.parse(read("RESULTS.json")).status,"paused");
  const checkpoint=fs.readFileSync(path.join(out,"checkpoints","0.json"));
  run();assert.deepEqual(checkpoint,fs.readFileSync(path.join(out,"checkpoints","0.json")));
  assert.equal(JSON.parse(read("RESULTS.json")).status,"complete");
  for(const row of gunzipSync(read("POSITIONS.jsonl.gz")).toString().trimEnd().split("\n").map(JSON.parse)){
    const b=sim.createSimulation(2,row.seed);for(const id of row.prefix) sim.applyGameAction(b,id);
    for(const id of row.result.original.line){
      if(b.currentPlayerIndex!==row.seat) assert.equal(id,baseline(b));
      sim.applyGameAction(b,id);
    }
    assert.ok(b.victoryResolved);assert.equal(sim.rankPlayers(b)[0].index,row.result.original.winner);
  }
  assert.ok(fs.existsSync(path.join(out,"RETURN.tar.gz")));
});
