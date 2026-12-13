// Read the first value-only return. Replay archived moves only, with no new decisions.
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const {root,hash} = require("../training/l4-oracle/protocol.cjs");
const {digest} = require("../training/l6-routes/learning.cjs");
const sim = require("../game.simulation.cjs");

function delta(rows,after,before) {
  const score = (r,k)=>Number(r.results[k].winner===r.seat);
  return rows.reduce((n,r)=>n+score(r,after)-score(r,before),0);
}

// For pairs with the same model input and opposite labels, compare card sets
// ignoring order and market slot. A difference does not establish causality.
function describe(row,z) {
  const b = sim.createSimulation(2,row.seed);
  for (const id of row.moves.slice(0,row.sample.step).concat(z.moves)) sim.applyGameAction(b,id);
  const cards = list=>list.filter(Boolean).map(c=>c.id).sort();
  return {
    tokens:b.players.map(p=>p.tokens),
    hand:b.players.map(p=>cards(p.hand)),
    reserved:b.players.map(p=>cards(p.reserved)),
    market:Object.values(b.market.slotsByLevel).map(cards),
    phase:b.perTurn
  };
}

function diagnose(train) {
  let leaves=0, mixed=0, pairs=0, ties=0, misses=0, affected=0, selectedLoss=0, selectedTotal=0;
  const differences = {};
  for (const row of train) {
    const s = row.sample, group = s.branches.filter(z=>z.x!==null);
    leaves+=group.length;
    if (new Set(group.map(z=>z.target)).size<2) continue;
    mixed++;
    const chosen = group.find(z=>z.moves[0]===s.id);
    if (chosen) {
      selectedTotal++;
      selectedLoss+=1-chosen.target;
    }
    let collision = false;
    for (const a of group.filter(z=>z.target===1)) for (const b of group.filter(z=>z.target===0)) {
      pairs++;
      if (a.prediction<b.prediction) misses++;
      if (a.prediction!==b.prediction) continue;
      assert.deepEqual(a.x,b.x);
      ties++;
      collision = true;
      const left = describe(row,a), right = describe(row,b);
      for (const k of Object.keys(left)) {
        differences[k] = (differences[k]??0)+Number(JSON.stringify(left[k])!==JSON.stringify(right[k]));
      }
    }
    affected+=Number(collision);
  }
  return {leaves,mixed,pairs,ties,misses,affected,selectedLoss,selectedTotal,differences};
}

function audit() {
  const tar = path.join(root,"offline-results","l6-value-formal-v1","RETURN.tar.gz");
  assert.equal(hash(fs.readFileSync(tar)),"f4b4b24004ef1eea3cea30fadd306a5bd323950f7b3177c63635aa2461a69b96");
  const read = name=>execFileSync("tar",["-xOzf",tar,"./"+name],{maxBuffer:128*2**20});
  const rows = gunzipSync(read("POSITIONS.jsonl.gz")).toString().trimEnd().split("\n").map(JSON.parse);
  const result = JSON.parse(read("RESULTS.json")), saved = JSON.parse(read("MODELS.json"));
  const anchor = saved.snapshots[0].candidate;
  const train = rows.filter(r=>r.kind==="train"), dev = rows.filter(r=>r.kind==="dev");
  const test = rows.filter(r=>r.kind==="holdout");
  assert.deepEqual([train.length,dev.length,test.length],[1024,1024,512]);
  assert.equal(new Set(rows.map(r=>r.seed)).size,1216);
  assert.equal(saved.snapshots.length,33);
  for (const [i,s] of saved.snapshots.entries()) {
    for (const k of ["candidate","shadow"]) assert.deepEqual(s[k].policy,anchor.policy);
    if (!i) continue;
    const prior = saved.snapshots[i-1], batch = result.batches[i-1];
    assert.deepEqual([batch.source,batch.control,batch.candidate,batch.shadow],
      [prior.candidate,prior.shadow,s.candidate,s.shadow].map(digest));
  }
  const pool = [digest(anchor)];
  for (const c of result.curve) {
    const panel = dev.filter(r=>r.split==="dev-"+c.round);
    assert.equal(panel.length,256);
    assert.equal(c.parent,pool.at(-1));
    for (const r of panel) {
      assert.deepEqual(r.results.next.moves,r.results.initial.moves);
      assert.deepEqual([r.model,r.parent,r.control],[c.candidate,c.parent,c.shadow]);
    }
    const gain = group=>delta(group,"searched","parentSearch");
    const byOpponent = ["L3","L4","R4+","L6"].map(o=>gain(panel.filter(r=>r.opponent===o)));
    const promote = gain(panel)>=8 && Math.min(...byOpponent)>=-3;
    if (promote) pool.push(c.candidate);
    assert.equal(promote,c.stats.tracks.search.promote);
    assert.equal(c.incumbent,pool.at(-1));
    const vsRoot = delta(panel,"searched","shadow");
    assert.equal(vsRoot,c.control.pooled.gain.mean*256);
    console.log({round:c.round,byOpponent,vsParent:gain(panel),vsRoot,promote});
  }
  assert.deepEqual(pool,saved.pool);
  assert.equal(result.locked.hash,pool.at(-1));
  assert.equal(result.locked.round,2);
  for (const r of test) {
    assert.equal(r.model,result.locked.hash);
    assert.deepEqual(r.results.initialSearch.moves,r.results.frozen.moves);
    assert.equal(r.results.initialSearch.winner,r.results.frozen.winner);
  }
  const net = group=>delta(group,"searched","frozen");
  for (const opp of ["L3","L4","R4+","L6"]) {
    const group = test.filter(r=>r.opponent===opp);
    assert.equal(group.length,128);
    console.log(opp,net(group),[0,1].map(s=>net(group.filter(r=>r.seat===s))));
  }
  assert.equal(net(test),6);
  assert.equal(result.quality,"FAIL");
  const summary = diagnose(train);
  assert.equal(summary.leaves,result.leaves);
  console.log(summary);
}
if (require.main===module) audit();
