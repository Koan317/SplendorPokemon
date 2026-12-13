const test = require("node:test");
const assert = require("node:assert/strict");
const sim = require("../game.simulation.cjs");
const {initial,greedy} = require("../training/l6-routes/learning.cjs");
const {rankedActions,stateFeatures} = require("../training/l6-search.cjs");
const {winner} = require("../training/l6-routes/replan.cjs");
const {searchRoot,labelRoot} = require("../training/l6-value/branches.cjs");

function fixture(step) {
  const b = sim.createSimulation(2,12345);
  while (b.history.length<step) sim.applyGameAction(b,rankedActions(b)[0]);
  return b;
}

test("fixed ordering matches existing search, including first ties and changed value weights",()=>{
  const board = fixture(0), model = initial();
  const root = searchRoot(board,model);
  assert.equal(root.lines.length,4);
  assert.equal(new Set(root.lines.map(l=>l.value)).size,1);
  assert.equal(root.id,root.lines[0].id);
  const mid = fixture(86);
  const before = searchRoot(mid,model);
  model.value = model.value.map(v=>-v);
  const after = searchRoot(mid,model);
  assert.deepEqual(after.lines.map(l=>l.id),before.lines.map(l=>l.id));
  assert.equal(after.id,greedy(mid,model,true));
  model.policy[0] = .01;
  assert.throws(()=>searchRoot(mid,model),/ordering/);
});

test("each leaf receives its own official outcome from the root player's perspective",async()=>{
  const b = fixture(86), root = searchRoot(b,initial());
  const snapshot = JSON.stringify({b,root});
  const result = await labelRoot(root,async board=>rankedActions(board)[0]);
  assert.equal(JSON.stringify({b,root}),snapshot);
  assert.equal(result.seat,1);
  assert.deepEqual(result.branches.map(z=>z.target),[0,1,1,1]);
  assert.ok(result.branches.some(z=>z.actor!==result.seat));
  for (const z of result.branches) {
    const replay = structuredClone(b);
    assert.equal(z.moves.length,10);
    for (const id of z.moves) sim.applyGameAction(replay,id);
    assert.equal(z.actor,replay.currentPlayerIndex);
    assert.deepEqual(z.x,Array.from(stateFeatures(replay,result.seat)));
    assert.equal(z.prediction,sim.valueProbability(initial().value,z.x));
    for (const id of z.continuation) sim.applyGameAction(replay,id);
    assert.equal(winner(replay),z.winner);
    assert.equal(z.target,Number(z.winner===result.seat));
  }
  await assert.rejects(labelRoot(root,async()=>"_illegal_"),/legal/);
});

test("early terminal branches keep exact results and contribute no learned feature vector",async()=>{
  const root = searchRoot(fixture(112),initial());
  const {branches} = await labelRoot(root,()=>assert.fail("Unexpected continuation"));
  assert.equal(branches.length,2);
  for (const z of branches) {
    assert.ok(z.moves.length<10);
    assert.equal(z.x,null);
    assert.deepEqual(z.continuation,[]);
    assert.equal(z.target,z.prediction);
  }
});
