// Reuse the frozen ranking and L3 lines. Only nonterminal leaf values change.
const assert = require("node:assert/strict");
const sim = require("../../game.simulation.cjs");
const {initial} = require("../l6-routes/learning.cjs");
const previous = require("../l6-value/branches.cjs");
const {names,features} = require("./features.cjs");

const anchor = initial();
function searchRoot(board,model) {
  assert.deepEqual(model.policy,anchor.policy,"Unexpected change in root ordering");
  assert.ok(model.value.length===names.length && model.value.every(Number.isFinite));
  const root = previous.searchRoot(board,anchor);
  for (const line of root.lines) {
    if (line.branch.victoryResolved) continue;
    line.x = features(line.branch,root.seat);
    line.value = sim.valueProbability(model.value,line.x);
  }
  root.id = root.lines.reduce((a,b)=>a.value>=b.value?a:b).id;
  return root;
}

async function labelRoot(root,decide) {
  const sample = await previous.labelRoot(root,decide);
  for (const [i,z] of sample.branches.entries()) {
    if (z.x===null) continue;
    const full = root.lines[i].x;
    assert.deepEqual(full.slice(0,anchor.value.length),z.x);
    z.x = full;
  }
  return sample;
}
module.exports = {searchRoot,labelRoot};
