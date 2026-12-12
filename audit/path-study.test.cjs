const test = require("node:test"), assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const sim = require("../game.simulation.cjs");
const {advance} = require("../training/development-path/search.cjs");
const {decide} = require("../training/same-turn/policy.cjs");
const {opening,reverse} = require("../training/path-study/targets.cjs");
const {search,trace} = require("../training/path-study/search.cjs");
const {choose} = require("../training/path-study/worker.cjs");
const {summary,speed} = require("../training/path-study/report.cjs");
const {plan} = require("../training/path-study/run.cjs");
const budget = {turns:4,width:3,nodes:200,seconds:10};
const ball = (ball_color,number)=>({ball_color,number});
const card = (id,point,cost=[])=>({id,name:id,point,cost,level:1,reward:ball(0,1)});

function fixture() {
  const b = sim.createSimulation(2,317);
  for (const deck of Object.values(b.decks)) deck.length=0;
  for (const slots of Object.values(b.market.slotsByLevel)) slots.fill(null);
  b.tokenPool.fill(0);
  return b;
}

test("first purchase constraint allows a reservation but never substitutes another identity",()=>{
  const b = fixture();
  b.tokenPool[5] = 1;
  const slots = b.market.slotsByLevel[1];
  slots[0] = card("free",18);
  slots[1] = {...card("target",18,[ball(2,1)]),name:"free"};
  const free = search(b,budget);
  assert.equal(free.first.id,"free");
  assert.equal(free.turns,1);
  const forced = search(b,budget,{target:"target"});
  assert.equal(forced.first.id,"target");
  assert.equal(forced.turns,2);
  assert.match(forced.moves[0],/^reserve:/);
  assert.throws(()=>trace(b,free.moves,"target"));
  assert.equal(b.players[0].hand.length,0);
});

test("a same-turn evolution pays with the first discount and scores only the net change",()=>{
  const b = fixture(), slots = b.market.slotsByLevel[1];
  slots[0] = {...card("base",16),evolution:{name:"next",cost:ball(0,1)}};
  slots[1] = card("next",18,[ball(3,10)]);
  const r = search(b,budget,{target:"base"});
  assert.equal(r.turns,1);
  assert.equal(r.discountUsed,1);
  assert.deepEqual(r.acquisitions.map(c=>c.gain),[16,2]);
  assert.equal(r.acquisitions[1].base,"base");
});

test("reverse cover counts a shared token once, reuses discounts, and excludes duplicate bases",()=>{
  const b = fixture(), p = b.players[0], slots = b.market.slotsByLevel[1];
  p.hand = [card("start",10)];
  p.tokens[2] = 1;
  slots[0] = card("a",4,[ball(0,1),ball(2,1)]);
  slots[1] = card("b",4,[ball(0,1),ball(2,1)]);
  const plan = reverse(b,0);
  assert.equal(plan.gain,8);
  assert.equal(plan.shortage,1);
  assert.equal(plan.items.length,2);
  p.hand = [card("start",14),{...card("base",0),evolution:{name:"evolved",cost:ball(0,1)}}];
  slots[0] = {...card("e1",2,[ball(3,8)]),name:"evolved"};
  slots[1] = {...card("e2",2,[ball(3,8)]),name:"evolved"};
  const combo = reverse(b,0);
  assert.equal(combo.items.filter(t=>t.base==="base").length,1);
  assert.equal(combo.shortage,8);
  slots[1] = null;
  assert.equal(reverse(b,0),null);
});

test("search cutoffs remain unknown and are never scored as late wins",()=>{
  const b = sim.createSimulation(2,317);
  for (const key of ["nodes","turns","seconds"]) {
    const r = search(b,{...budget,[key]:0});
    assert.equal(r.turns,null);
    assert.equal(r.stop,({nodes:"nodes",turns:"horizon",seconds:"time"})[key]);
  }
  const stats = speed([{seed:1,x:4,y:6},{seed:2,x:null,y:8}],r=>r.x,r=>r.y);
  assert.equal(stats.saved.mean,2);
  assert.equal(stats.saved.seeds,1);
  assert.equal(stats.unpaired,1);
});

test("a visible choice is invariant to hidden cards, and a stolen target falls back to R4+",async()=>{
  const b = sim.createSimulation(2,317);
  const input = ()=>sim.prepareDecision(b,2).input;
  const goals = opening(input().observation.market);
  const id = await choose(input(),goals.useful);
  for (const deck of Object.values(b.decks)) deck.reverse();
  assert.deepEqual(opening(input().observation.market),goals);
  assert.equal(await choose(input(),goals.useful),id);
  const remove = sim.enumerateActions(b).find(a=>a.type==="reserve" && a.cardId===goals.useful);
  sim.applyGameAction(b,remove.id);
  sim.applyGameAction(b,"end");
  assert.equal(b.currentPlayerIndex,1);
  assert.equal(await choose(input(),goals.useful),(await decide(input())).id);
});

test("one smoke shuffle resumes, includes a paired midgame, and replays both formal seats",t=>{
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"path-study-"));
  t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
  const run = (...args)=>execFileSync(process.execPath,[require.resolve("../training/path-study/run.cjs"),
    "--smoke","--workers","2","--out",out,...args]);
  const read = n=>fs.readFileSync(path.join(out,"handoff",n));
  run("--max-jobs","3");
  assert.equal(JSON.parse(read("RESULTS.json")).status,"paused");
  const checkpoint = fs.readFileSync(path.join(out,"checkpoints","0.json"));
  run();
  assert.deepEqual(fs.readFileSync(path.join(out,"checkpoints","0.json")),checkpoint);
  const result = JSON.parse(read("RESULTS.json"));
  assert.deepEqual([result.status,result.profile,result.completed],["complete","smoke",8]);
  assert.ok(fs.existsSync(path.join(out,"RETURN.tar.gz")));
  const rows = gunzipSync(read("POSITIONS.jsonl.gz")).toString().trimEnd().split("\n").map(JSON.parse);
  assert.doesNotMatch(summary("complete","",rows,8,result.stats,false),/NaN|undefined/);
  assert.equal(plan(false).tasks.length,128);
  for (const r of rows) {
    let b = sim.createSimulation(2,r.seed);
    if (r.split==="opening") {
      assert.equal(trace(b,r.route.moves,r.target).trophies,r.route.trophies);
    } else if (r.split==="middle") {
      assert.equal(r.missing,false);
      for (const id of r.prefix) b = advance(b,id);
      assert.deepEqual(reverse(b,0),r.plan);
      for (const line of [r.base,r.guided]) assert.equal(trace(b,line.moves).trophies,line.trophies);
    } else {
      for (const game of Object.values(r.games)) {
        const board = sim.createSimulation(2,r.seed);
        for (const id of game.moves) sim.applyGameAction(board,id);
        assert.ok(board.victoryResolved);
        assert.equal(sim.rankPlayers(board)[0].index,game.winner);
      }
    }
  }
});
