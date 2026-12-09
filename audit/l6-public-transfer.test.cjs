const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const {gunzipSync} = require("node:zlib");
const sim = require("../game.simulation.cjs");
const {reference,sampleWorld,shortlist,labelPosition,trainingPhase,student} = require("../training/l6-public-student.cjs");
const {hash} = require("../training/p5-capacity-data.cjs");
const model = require("../training/l6-public-transfer/model.json");
const fit = require("../training/l6-public-transfer/fit.json");
const score = student(model,changed => assert.equal(typeof changed,"boolean"));
const plain = value => JSON.parse(JSON.stringify(value));

test("sampled boards preserve public observations and remaining card membership at every step",async () => {
  let stacked = false;
  for (const n of [2,3,4]) {
    const game = sim.createSimulation(n,115);
    const end = await sim.runSimulation(game,{levels:Array(n).fill(3),maxActions:600,scorer(input) {
      const world = sampleWorld(input,201);
      assert.deepEqual(plain(sim.prepareDecision(world,3).input),plain(input));
      for (const [tier,deck] of Object.entries(game.decks)) {
        const ids = list => Array.from(list,c => c.id).sort();
        assert.deepEqual(ids(world.decks[tier]),ids(deck));
      }
      stacked ||= input.observation.players.some(p => p.hand.some(c => c.stackedCards?.length));
      const choices = score(input);
      if (!trainingPhase(input)) assert.deepEqual(plain(choices),plain(reference(input)));
      assert.deepEqual(Array.from(choices,c => c.id),Array.from(input.actions,c => c.id));
      assert.ok(choices.every(c => Number.isFinite(c.value)));
      return choices;
    },onDecision:(_,r) => assert.equal(r.reason,"scored")});
    assert.equal(end.reason,"terminal");
  }
  assert.ok(stacked);
});

test("reversing actual hidden orders leaves public inference and resampled L6 labels invariant",() => {
  for (const n of [2,3,4]) {
    const game = sim.createSimulation(n,109);
    const before = sim.prepareDecision(game,3).input;
    for (const tier of Object.values(game.decks)) tier.reverse();
    const after = sim.prepareDecision(game,3).input;
    const {choices} = shortlist(before);
    assert.ok(choices.length >= 2);
    const worlds = [384,582];
    assert.notEqual(hash(sampleWorld(before,384).decks),hash(sampleWorld(before,582).decks));
    assert.deepEqual(plain(score(after)),plain(score(before)));
    assert.deepEqual(labelPosition(after,shortlist(after).choices,worlds),labelPosition(before,choices,worlds));
  }
});

test("frozen weights, grouped splits and a saved teacher label reproduce",() => {
  assert.equal(hash(model),fit.modelHash);
  const seeds = Object.values(fit.splits).flat();
  assert.equal(new Set(seeds).size,seeds.length);
  const data = JSON.parse(gunzipSync(fs.readFileSync(require.resolve("../training/l6-public-transfer/positions.json.gz"))));
  assert.equal(hash(data),fit.dataHash);
  assert.ok(data.every(r => fit.splits.train.includes(r.seed) || fit.splits.validation.includes(r.seed)));
  const record = data.find(r => r.n === 2);
  const game = sim.createSimulation(record.n,record.seed);
  const l3 = sim.createValueScorer(require("../training/p4-paired/l3.json"),2);
  for (let step=0;step<record.step;step++) {
    const actor = game.currentPlayerIndex === record.seat;
    const {input} = sim.prepareDecision(game,actor ? 3 : 2);
    const scores = actor ? reference(input) : l3(input);
    sim.applyGameAction(game,scores.reduce((a,b) => b.value>a.value ? b : a).id);
  }
  const {input} = sim.prepareDecision(game,3);
  const {choices} = shortlist(input);
  assert.deepEqual(plain(choices),record.choices);
  assert.deepEqual(labelPosition(input,choices,record.worlds),record.values);
});

for (const split of ["unrestricted","matches"]) test(split+" covers every held-out deck and seat",() => {
  const report = require("../training/l6-public-transfer/"+split+".json");
  assert.equal(report.modelHash,fit.modelHash);
  assert.deepEqual(report.groups.map(g => g.seed),fit.splits[split]);
  for (const n of [2,3,4]) {
    let before = 0, after = 0;
    for (const group of report.groups) {
      const games = group.games.filter(g => g.n === n);
      assert.deepEqual(games.map(g => g.seat),Array.from({length:n},(_,i) => i));
      for (const g of games) {
        assert.ok(g.steps.length === 2 && g.steps.every(v => v>0 && v<=600));
        assert.ok([g.before,g.after].every(v => Number.isInteger(v) && v>=0 && v<n));
        before += Number(g.before === g.seat);
        after += Number(g.after === g.seat);
      }
    }
    assert.deepEqual([before,after],[report.summary[n].before,report.summary[n].after]);
  }
});
