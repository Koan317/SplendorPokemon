const test = require("node:test");
const assert = require("node:assert/strict");
const sim = require("../game.simulation.cjs");
const threat = require("../training/p5-threat/l4.json");
const base = sim.createValueScorer(require("../training/p4-paired/l3.json"),2);
const {interventionPairs} = require("../training/p5-intervention-fit.cjs");

function firstProposal() {
  let event;
  const policy = sim.createInterferenceScorer(threat,base,e => {event=e;});
  for (const n of [2,3,4]) {
    const game = sim.createSimulation(n,52000);
    while (!game.victoryResolved) {
      event = null;
      const {input} = sim.prepareDecision(game,3);
      policy(input);
      if (event && event.baseId !== event.selectedId) return {input,event,game};
      const choices = base({...input,difficulty:2});
      const choice = choices.reduce((best,s) => s.value > best.value ? s : best);
      sim.applyGameAction(game,choice.id);
    }
  }
  throw Error("No intervention in fixture");
}

test("Evidence must support both own non-loss and target reduction before changing a tied action", async () => {
  const {input,event,game} = firstProposal();
  const zeros = sim.interventionFeatureNames.map(() => 0);
  for (const [own,target,expected] of [[0,-1,event.selectedId],[1,-1,event.selectedId],[-1,-1,event.baseId],[1,0,event.baseId]]) {
    const ow = zeros.slice(),tw = zeros.slice();
    ow[0] = own; tw[0] = target;
    const policy = sim.createEvidenceScorer({version:2,difficulty:3,features:sim.interventionFeatureNames,
      ownWeights:ow,targetWeights:tw,threat},base);
    const result = await sim.scoreDecision(input,policy);
    assert.equal(result.reason,"scored");
    assert.equal(result.action.id,expected);
    game.decks.lv1.reverse();
    assert.deepEqual(policy(input),policy(sim.prepareDecision(game,3).input));
  }
});

test("Paired interference labels preserve both the focal seat and its preselected target", async () => {
  const records = [];
  for (const n of [2,3,4]) records.push(...await interventionPairs(53000,n));
  assert.ok(records.length);
  for (const r of records) {
    assert.notEqual(r.seat,r.target);
    assert.notEqual(r.baseId,r.alternativeId);
    assert.equal(r.x.length,sim.interventionFeatureNames.length);
    assert.ok(r.x.every(Number.isFinite));
    for (const w of [r.controlWinner,r.alternativeWinner]) assert.ok(Number.isInteger(w) && w >= 0 && w < r.n);
  }
});
