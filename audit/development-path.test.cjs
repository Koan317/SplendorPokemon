const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const {gunzipSync} = require("node:zlib");
const {execFileSync} = require("node:child_process");
const sim = require("../game.simulation.cjs");
const {advance,points,replay,solve,stateKey,limits} = require("../training/development-path/search.cjs");
const {root,hash} = require("../training/l4-oracle/protocol.cjs");

const card = (id,point,cost=[]) => ({id,name:id,point,cost,level:1,reward:{ball_color:0,number:0}});
function miniature(seat=0) {
  const b = sim.createSimulation(2,317);
  b.currentPlayerIndex = seat;
  for (const deck of Object.values(b.decks)) deck.length=0;
  for (const slots of Object.values(b.market.slotsByLevel)) slots.fill(null);
  b.tokenPool.fill(0);
  b.players[seat].hand = [card("old1",5),card("old2",5),card("old3",5)];
  return b;
}

// Independent breadth by own turn. Apply the engine one action at a time, retaining
// every legal branch. No score bound, transposition key or production search helper.
function exhaustive(root,maxTurns,first) {
  const seat = root.currentPlayerIndex;
  let frontier = [root];
  for (let turn=1;turn<=maxTurns;turn++) {
    const active = frontier, next = [];
    while (active.length) {
      const b = active.pop();
      for (const a of sim.enumerateActions(b)) {
        if (b===root && first && first!==a.id) continue;
        const c = sim.simulateGameAction(b,a.id);
        if (sim.rankPlayers(c).find(p => p.index===seat).trophies>=18) return turn;
        if (c.currentPlayerIndex===seat) active.push(c);
        else {
          c.currentPlayerIndex=seat;c.turn=b.turn+1;next.push(c);
        }
      }
    }
    frontier=next;
  }
  return null;
}

test("turn distance includes a buy followed by evolution, before the end trigger",async () => {
  const b = miniature(1);
  const base = card("base",1);
  base.evolution = {name:"upgrade",cost:{ball_color:0,number:0}};
  b.market.slotsByLevel[1][0]=base;b.decks.lv1.push(card("upgrade",3));
  const r = await solve(b,limits);
  assert.equal(r.free.upper,exhaustive(b,2));assert.equal(r.free.lower,1);
  assert.deepEqual(r.free.witness.line.map(id => id.split(":")[0]),["buy","evolve"]);
  assert.equal(r.free.witness.endTriggered,false);
  assert.equal(r.constrained.upper,exhaustive(b,2,r.shallow.first));
  assert.deepEqual(replay(b,r.free.witness.line),r.free.witness);
  assert.equal(points(b,1),15);
});

test("reserve refills immediately, both seats resume on the next own round, first-move losses match enumeration",async () => {
  for (const seat of [0,1]) {
    const b = miniature(seat);
    b.market.slotsByLevel[1][0]=card("blocked",0,[{ball_color:3,number:8}]);
    b.decks.lv1.push(card("goal",3));
    b.tokenPool[1]=1;
    const reserve = sim.enumerateActions(b).find(a => a.type==="reserve").id;
    const reserved = advance(b,reserve);
    assert.equal(reserved.market.slotsByLevel[1][0].id,"goal");
    const handoff = advance(reserved,"end");
    assert.equal(handoff.turn,b.turn+1);assert.equal(handoff.currentPlayerIndex,seat);
    assert.deepEqual(handoff.players[1-seat],b.players[1-seat]);
    const r = await solve(b,{...limits,horizon:4,shallowTurns:4});
    assert.equal(r.free.upper,exhaustive(b,3));assert.equal(r.free.lower,2);
    assert.equal(r.constrained.upper,exhaustive(b,4,r.shallow.first));
    const best = r.branches.filter(a => exhaustive(b,2,a.id)===2);
    assert.deepEqual(r.tied,{lower:best.length,upper:best.length});
    assert.ok(r.branches.find(a => a.id.startsWith("take3")).lower>=3);
  }
});

test("taking immediate trophies can cost R4 a full turn even with optimal continuation",async () => {
  const b = miniature();
  const base = card("base",1);
  base.evolution = {name:"upgrade",cost:{ball_color:0,number:0}};
  b.market.slotsByLevel[1] = [card("bait",2),base,card("upgrade",3,[{ball_color:2,number:8}])];
  const r = await solve(b);
  assert.match(r.shallow.first,/bait$/);
  assert.equal(exhaustive(b,2),1);assert.equal(exhaustive(b,2,r.shallow.first),2);
  assert.deepEqual(r.firstMoveLoss,{lower:1,upper:1});
  assert.equal(r.shallow.witness.turns,2);
});

test("pending returns do not advance the turn; hand order and phases distinguish cache entries",() => {
  const b = miniature();b.players[0].tokens=[3,3,3,2,0,0];b.perTurn.primaryAction="take3";
  const pending = advance(b,"end");assert.ok(pending.perTurn.returning);
  const returned = advance(pending,sim.enumerateActions(pending)[0].id);
  assert.equal(returned.turn,b.turn);assert.equal(advance(returned,"end").turn,b.turn+1);
  const reversed=structuredClone(b);reversed.players[0].hand.reverse();
  assert.notEqual(stateKey(b),stateKey(reversed));assert.notEqual(stateKey(b),stateKey(pending));
});

test("node cutoff leaves unresolved distance open; an already reached target costs zero",async () => {
  const b=miniature();b.market.slotsByLevel[1][0]=card("free",0);b.decks.lv1.push(card("goal",3));
  const r=await solve(b,{...limits,nodes:0,shallowTurns:1});
  assert.equal(r.stop,"nodes");assert.equal(r.free.lower,1);assert.equal(r.free.upper,null);
  b.players[0].hand.push(card("extra",3));
  assert.equal((await solve(b)).free.upper,0);
});

const archive=path.join(root,"offline-results","shallow-rules-v1","RETURN.tar.gz");
test("tiny archived smoke exports replayable routes and resumes a completed root",
  {skip:!fs.existsSync(archive)},t => {
    const out=fs.mkdtempSync(path.join(os.tmpdir(),"development-path-"));
    t.after(() => fs.rmSync(out,{force:true,recursive:true}));
    const run=(...args) => execFileSync(process.execPath,[require.resolve("../training/development-path/run.cjs"),
      "--smoke","--workers","1","--out",out,...args]);
    const read=n => fs.readFileSync(path.join(out,"handoff",n));
    run("--max-jobs","1");assert.equal(JSON.parse(read("RESULTS.json")).status,"paused");
    const saved=fs.readFileSync(path.join(out,"checkpoints","0.json"));
    run();assert.deepEqual(saved,fs.readFileSync(path.join(out,"checkpoints","0.json")));
    const results=JSON.parse(read("RESULTS.json")), raw=read("POSITIONS.jsonl.gz");
    assert.equal(results.completed,2);assert.equal(results.status,"complete");assert.equal(hash(raw),results.positionsSha256);
    for (const r of gunzipSync(raw).toString().trimEnd().split("\n").map(JSON.parse)) {
      if (r.missing) continue;
      const game=sim.createSimulation(2,r.seed);
      for (const id of r.prefix) sim.applyGameAction(game,id);
      assert.equal(hash(JSON.stringify(game)),r.fingerprint);
      for (const b of r.result.branches) if (b.witness) assert.deepEqual(replay(game,b.witness.line),b.witness);
    }
    assert.ok(fs.existsSync(path.join(out,"RETURN.tar.gz")));
  });
