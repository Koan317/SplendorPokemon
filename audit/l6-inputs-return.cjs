// Read-only diagnosis of the pinned step 5 training examples. No new game,
// parameter update, candidate selection or holdout measurement.
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const {root,hash} = require("../training/l4-oracle/protocol.cjs");
const sim = require("../game.simulation.cjs");
const {features,names,expandedInitial} = require("../training/l6-inputs/features.cjs");
const {initial} = require("../training/l6-routes/learning.cjs");

function audit() {
  const file = path.join(root,"offline-results","l6-value-formal-v1","RETURN.tar.gz");
  assert.equal(hash(fs.readFileSync(file)),"f4b4b24004ef1eea3cea30fadd306a5bd323950f7b3177c63635aa2461a69b96");
  const bytes = execFileSync("tar",["-xOzf",file,"./POSITIONS.jsonl.gz"],{maxBuffer:128*2**20});
  const base = initial(), expanded = expandedInitial();
  let training=0,pairs=0,resolved=0,held=0,roots=0,remainingRoots=0;
  const examples = [];
  for (const raw of gunzipSync(bytes).toString().trimEnd().split("\n")) {
    const row = JSON.parse(raw);
    if (row.kind!=="train") continue;
    training++;
    const s = row.sample, group = s.branches.filter(z=>z.x!==null);
    const cache = new Map();
    function input(z) {
      if (!cache.has(z)) {
        const board = sim.createSimulation(2,row.seed);
        for (const id of row.moves.slice(0,s.step).concat(z.moves)) sim.applyGameAction(board,id);
        const x = features(board,s.seat);
        assert.deepEqual(x.slice(0,base.value.length),z.x);
        assert.equal(sim.valueProbability(expanded.value,x),sim.valueProbability(base.value,z.x));
        cache.set(z,x);
      }
      return cache.get(z);
    }
    let affected=false, unresolved=false;
    for (const a of group.filter(z=>z.target)) for (const b of group.filter(z=>!z.target)) {
      if (JSON.stringify(a.x)!==JSON.stringify(b.x)) continue;
      pairs++;
      affected=true;
      const left=input(a), right=input(b);
      if (left.some((v,i)=>v!==right[i] && /held|wild/.test(names[i]))) held++;
      if (left.some((v,i)=>v!==right[i])) resolved++;
      else {
        unresolved=true;
        if (examples.length<3) examples.push(row.index);
      }
    }
    roots+=Number(affected);
    remainingRoots+=Number(unresolved);
  }
  assert.deepEqual([training,roots,pairs],[1024,124,184]);
  return {training,roots,pairs,dimensions:names.length,held,resolved,remaining:pairs-resolved,remainingRoots,examples};
}
if (require.main===module) console.log(audit());
module.exports = {audit};
