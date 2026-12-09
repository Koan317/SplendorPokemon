const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const sim = require("../game.simulation.cjs");
const {supported} = require("../training/p5-cohort-fit.cjs");
const model = require("../training/p5-outlook/l4.json");
const base = sim.createValueScorer(require("../training/p4-paired/l3.json"),2);

function fixture(seed=55041,n=3,step=10) {
  const file = path.join(__dirname,"p5-replay-development.jsonl");
  const r = fs.readFileSync(file,"utf8").trim().split(/\r?\n/).map(JSON.parse)
    .find(r => r.seed === seed && r.n === n && r.step === step);
  const game = sim.createSimulation(r.n,r.seed);
  while (game.history.length < r.step) {
    const scores = base(sim.prepareDecision(game,2).input);
    const best = scores.reduce((a,b) => b.value > a.value ? b : a);
    sim.applyGameAction(game,best.id);
  }
  return {r,game,input:sim.prepareDecision(game,3).input};
}

test("Absent cohort uses the original exact-tie action even when regression scores favor intervention", async () => {
  const {r,input} = fixture();
  const ownWeights = model.ownWeights.map((_,i) => i ? 0 : 1);
  const targetWeights = ownWeights.map(v => -v);
  const group = sim.interventionCohort(r.n,r.alternativeId,input.observation.turn);
  for (const [cohortMargins,id] of [[{},r.baseId],[{[group]:0},r.alternativeId],[{[group]:1.1},r.baseId]]) {
    const policy = sim.createEvidenceScorer({...model,ownWeights,targetWeights,cohortMargins},base);
    const result = await sim.scoreDecision(input,policy);
    assert.equal(result.reason,"scored");
    assert.equal(result.action.id,id);
  }
  assert.throws(() => sim.createEvidenceScorer({...model,cohortMargins:{"2/take3/late":NaN}},base),/cohorts/);
});

test("Frozen candidate can select a supported evolution within the exact L3 optimum", async () => {
  const {input,r} = fixture(55089,3,41);
  const own = base({...input,difficulty:2});
  const best = Math.max(...own.map(s => s.value));
  assert.equal(own.find(s => s.id === r.baseId).value,best);
  assert.equal(own.find(s => s.id === r.alternativeId).value,best);
  const result = await sim.scoreDecision(input,sim.createEvidenceScorer(model,base));
  assert.equal(result.reason,"scored");
  assert.equal(result.action.id,r.alternativeId);
});

test("Visible options reproduce archived features and ignore changes in hidden card order", () => {
  const {r,game,input} = fixture();
  let proposal;
  const propose = sim.createInterferenceScorer(model.threat,base,e => {proposal=e;});
  propose(input);
  const snapshot = JSON.stringify(game);
  const x = sim.interventionOutlook(input,proposal,base);
  assert.deepEqual(Array.from(x.slice(0,r.x.length)),r.x);
  assert.equal(x.length,model.features.length);
  assert.ok(x.every(Number.isFinite));
  assert.equal(JSON.stringify(game),snapshot);
  game.decks.lv1.reverse();
  assert.deepEqual(sim.interventionOutlook(sim.prepareDecision(game,3).input,proposal,base),x);
});

test("A seat finishing its final turn cannot receive another main action in outlook features", () => {
  const {input} = fixture();
  const board = sim.publicCounterfactualBoard(input);
  const seat = board.currentPlayerIndex;
  assert.ok(seat > 0);
  board.endTriggered = true;
  board.perTurn = {...board.perTurn,primaryAction:"take3",evolved:true};
  let actions;
  const inspect = input => {
    actions = Array.from(input.actions,a => a.type);
    return base(input);
  };
  sim.visibleOptions(board,seat,inspect);
  assert.deepEqual(actions,["end"]);
  const finished = sim.visibleOptions(board,seat-1,() => assert.fail("Finished seat cannot act"));
  assert.ok(finished.every(value => value === 0));
});

test("Cohort support checks distinct seeds, both outcomes and uncertainty in separate samples", () => {
  const g = {seeds:15,approved:20,own:4,target:-3,ownSE:0.04,targetSE:0.07};
  assert.ok(supported(g,g));
  for (const change of [{seeds:4},{own:-1},{target:0},{ownSE:1}]) {
    assert.equal(supported(g,{...g,...change}),false);
  }
  assert.equal(supported(g,undefined),false);
  assert.equal(sim.interventionCohort(3,"take3:0,1,2",3),"3/take3/opening");
  assert.equal(sim.interventionCohort(3,"evolve:market:2:1:a",12),"3/evolve/middle");
  assert.equal(sim.interventionCohort(3,"evolve:market:2:1:a",13),"3/evolve/late");
});
