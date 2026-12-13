// Step 6 return only. Compare the archived pre-update snapshots on the same
// logged leaves. No new moves, model fitting, selection or holdout play.
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const {root,hash} = require("../training/l4-oracle/protocol.cjs");
const {digest} = require("../training/l6-routes/learning.cjs");
const {valueProbability} = require("../game.simulation.cjs");

function diagnose(train,snapshots) {
  const counts = ()=>({correct:0,tied:0,reversed:0});
  const full = counts(), control = counts(), separated = counts();
  const top = {bothWon:0,only54:0,only17:0,bothLost:0};
  let leaves=0, mixed=0, pairs=0, same17=0, same54=0;
  const equal = (a,b,n)=>a.slice(0,n).every((v,i)=>v===b[i]);
  function record(out,a,b) {
    out[a>b?"correct":a<b?"reversed":"tied"]++;
  }
  for (const [i,r] of train.entries()) {
    const {candidate,shadow} = snapshots[Math.floor(i/32)];
    assert.deepEqual([r.source,r.control],[digest(candidate),digest(shadow)]);
    const lines = r.sample.branches.filter(z=>z.x!==null).map(z=>{
      assert.equal(z.x.length,54);
      assert.equal(valueProbability(candidate.value,z.x),z.prediction);
      return {...z,old:valueProbability(shadow.value,z.x.slice(0,17))};
    });
    leaves+=lines.length;
    const wins = lines.filter(z=>z.target===1), losses = lines.filter(z=>z.target===0);
    if (!wins.length || !losses.length) continue;
    mixed++;
    // Both estimators rank the same nonterminal branches, ties retain first.
    const best = key=>lines.reduce((a,b)=>a[key]>=b[key]?a:b).target;
    const aWins = best("prediction"), bWins = best("old");
    top[aWins ? (bWins?"bothWon":"only54") : (bWins?"only17":"bothLost")]++;
    for (const a of wins) for (const b of losses) {
      pairs++;
      record(full,a.prediction,b.prediction);
      record(control,a.old,b.old);
      if (!equal(a.x,b.x,17)) continue;
      same17++;
      assert.equal(a.old,b.old);
      if (equal(a.x,b.x,54)) same54++;
      else record(separated,a.prediction,b.prediction);
    }
  }
  return {leaves,mixed,pairs,full,control,same17,same54,separated,top};
}

function contrast(rows,baseline) {
  const wins = key=>rows.filter(r=>r.results[key].winner===r.seat).length;
  const gain = group=>group.reduce((n,r)=>n+Number(r.results.searched.winner===r.seat)
    -Number(r.results[baseline].winner===r.seat),0);
  const byOpponent = ["L3","L4","R4+","L6"].map(o=>{
    const group = rows.filter(r=>r.opponent===o);
    assert.equal(group.length,rows.length/4);
    return gain(group);
  });
  const bySeat = [0,1].map(s=>gain(rows.filter(r=>r.seat===s)));
  return {wins:wins("searched"),base:wins(baseline),net:gain(rows),byOpponent,bySeat};
}

function audit() {
  const tar = path.join(root,"offline-results","l6-inputs-formal-v1","RETURN.tar.gz");
  assert.equal(hash(fs.readFileSync(tar)),"abec8df2cdcfc842b584045f35fc30458b88cfea06a7892161d21388b6f75ce6");
  const read = name=>execFileSync("tar",["-xOzf",tar,"./"+name],{maxBuffer:128*2**20});
  const rows = gunzipSync(read("POSITIONS.jsonl.gz")).toString().trimEnd().split("\n").map(JSON.parse);
  const result = JSON.parse(read("RESULTS.json")), saved = JSON.parse(read("MODELS.json"));
  const reserved = new Set(JSON.parse(read("MANIFEST.json")).spec.config.stages.at(-1).seeds);
  const train = rows.filter(r=>r.kind==="train"), dev = rows.filter(r=>r.kind==="dev");
  assert.deepEqual([rows.length,train.length,dev.length,reserved.size],[1536,768,768,64]);
  assert.ok(rows.every(r=>!reserved.has(r.seed)));
  assert.equal(new Set(rows.map(r=>r.seed)).size,864);
  const anchor = saved.snapshots[0].candidate;
  assert.deepEqual([saved.snapshots.length,result.batches.length,result.curve.length],[25,24,3]);
  for (const [i,s] of saved.snapshots.entries()) {
    assert.deepEqual([s.candidate.value.length,s.shadow.value.length],[54,17]);
    for (const k of ["candidate","shadow"]) assert.deepEqual(s[k].policy,anchor.policy);
    if (!i) continue;
    const prev = saved.snapshots[i-1], b = result.batches[i-1];
    assert.equal(b.leaves,b.controlLabels);
    assert.deepEqual([b.source,b.control,b.candidate,b.shadow],
      [prev.candidate,prev.shadow,s.candidate,s.shadow].map(digest));
  }
  for (const c of result.curve) {
    const panel = dev.filter(r=>r.split==="dev-"+c.round);
    assert.equal(panel.length,256);
    const s = saved.snapshots[c.round*8];
    for (const r of panel) {
      assert.deepEqual(r.results.next.moves,r.results.initial.moves);
      assert.deepEqual([r.model,r.parent,r.control],[s.candidate,anchor,s.shadow].map(digest));
    }
    const parent = contrast(panel,"parentSearch"), control = contrast(panel,"shadow");
    const promote = parent.net>=8 && Math.min(...parent.byOpponent)>=-3;
    assert.equal(promote,c.stats.tracks.search.promote);
    assert.equal(promote,false);
    assert.equal(control.net,c.control.pooled.gain.mean*256);
    console.log({round:c.round,parent,control,promote});
  }
  assert.deepEqual(saved.pool,[digest(anchor)]);
  assert.deepEqual([saved.misses,saved.locked,result.holdout,result.status,result.quality],
    [3,null,null,"complete","NOT RUN"]);
  const cpu = key=>dev.reduce((n,r)=>n+r.results[key].cpu,0)/1e6;
  const pairs = diagnose(train,saved.snapshots);
  assert.equal(pairs.leaves,result.leaves);
  console.log({pooledControl:contrast(dev,"shadow"),cpuSeconds:[cpu("searched"),cpu("shadow")],pairs});
}
if (require.main===module) audit();
