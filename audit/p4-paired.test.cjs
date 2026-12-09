const test = require("node:test");
const assert = require("node:assert/strict");
const sim = require("../game.simulation.cjs");
const base = require("../training/p4-race/l3.json");
const {collectPairs,fitAdvantage} = require("../training/p4-paired-fit.cjs");

function findDisagreement() {
  const game = sim.createSimulation(2,31000);
  while (!game.victoryResolved) {
    const {input} = sim.prepareDecision(game,2);
    const pair = sim.compareRaceActions(input,base);
    if (pair.x) return {game,input,pair};
    sim.applyGameAction(game,input.actions[pair.full].id);
  }
  throw Error("No disagreement in fixture");
}

test("Both learned routes score every legal action and preserve the selected view's order", async () => {
  const {game,input,pair} = findDisagreement();
  for (const [bias,index] of [[1,pair.full],[-1,pair.blind]]) {
    const weights = sim.pairFeatures.map((_,i) => i ? 0 : bias);
    const score = sim.createValueScorer({version:3,difficulty:2,features:sim.pairFeatures,weights,base},2);
    const scores = score(input);
    assert.deepEqual(Array.from(scores,r => r.id),Array.from(input.actions,a => a.id));
    assert.ok(scores.every(r => Number.isFinite(r.value) && r.value >= 0 && r.value <= 1));
    assert.equal((await sim.scoreDecision(input,score)).action.id,input.actions[index].id);
    assert.equal((await sim.scoreDecision(sim.selfOnlyView(input),score)).action.id,input.actions[pair.blind].id);
    game.decks.lv1.reverse();
    assert.deepEqual(score(sim.prepareDecision(game,2).input),scores);
    assert.throws(() => score(sim.prepareDecision(game,1).input),/L3/);
  }
});

test("Repeat both continuations from identical snapshots and verify signed win labels", async () => {
  const group = await collectPairs(23000,2);
  assert.ok(group.records.length > 0 && group.records.length <= 5);
  assert.deepEqual(await collectPairs(23000,2),group);
  assert.equal(new Set(group.records.map(r => r.step)).size,group.records.length);
  for (const record of group.records) {
    assert.notEqual(record.fullId,record.blindId);
    assert.ok([0,1].includes(record.fullWin) && [0,1].includes(record.blindWin));
    assert.ok(record.x.every(Number.isFinite));
  }
  const positive = group.records.map(r => ({...r,fullWin:1,blindWin:0}));
  const negative = positive.map(r => ({...r,fullWin:0,blindWin:1}));
  assert.ok(fitAdvantage(positive)[0] > 0);
  assert.ok(fitAdvantage(negative)[0] < 0);
});

test("Frozen paired model completes and reproduces all-L3 games across table sizes", async () => {
  const score = sim.createValueScorer(require("../training/p4-paired/l3.json"),2);
  for (const n of [2,3,4]) {
    const traces = [];
    for (let replay=0; replay<2; replay++) {
      const game = sim.createSimulation(n,32000);
      const outcome = await sim.runSimulation(game,{levels:Array(n).fill(2),scorer:score,maxActions:600,
        onDecision(input,decision) {
          assert.equal(decision.reason,"scored");
          assert.ok(input.actions.some(a => a.id === decision.action.id));
        }});
      assert.equal(outcome.reason,"terminal");
      traces.push(JSON.stringify(game.history));
    }
    assert.equal(traces[0],traces[1]);
  }
});
