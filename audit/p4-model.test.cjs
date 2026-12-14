const test = require("node:test");
const assert = require("node:assert/strict");
const {createHash} = require("node:crypto");
const sim = require("../game.simulation.cjs");
const {generateGame, samples, splits, fingerprint} = require("../training/p4-data.cjs");
const fit = require("../training/p4-baseline/fit.json");
const models = [require("../training/p4-baseline/l2.json"), require("../training/p4-baseline/l3.json")];

test("Replay both filtered observations, legal IDs and terminal seat labels", async () => {
  const first = await generateGame(2, 20000);
  assert.deepEqual(await generateGame(2, 20000), first);
  let count = 0;
  for (const {input, chosenId, seat, label} of samples(first)) {
    assert.ok(input.actions.some(a => a.id === chosenId));
    assert.equal(label, Number(seat === first.winner));
    assert.equal(input.observation.players.length, input.difficulty === 1 ? 1 : 2);
    assert.equal(input.observation.history !== undefined, input.difficulty === 2);
    count++;
  }
  assert.equal(count, first.actions.length*2);
  assert.throws(() => [...samples({...first, winner: 1-first.winner})], /terminal label/);
  assert.throws(() => [...samples({...first, actions: []})], /terminal label/);
  // The fit predates L5 removal. The portable loader changed game.data.js
  // after f72a7a8. Preserve the original a764595 observation/action/label digest.
  assert.equal(fit.rulesAndFeatures, "ee293ae8fd5ae01f8e3ea0a0efe7c36b059bc348d9a7be376846eba2f4cf96a6");
  assert.equal(fingerprint(), "b480f0b2c1da91cc4023d217b07b3df1de7772560f41ab69d68352a815898823");
  assert.equal(createHash("sha256").update(JSON.stringify([...samples(first)])).digest("hex"),
    "d720bfee30b5496a334e3dd1f25c48ed347ad887784d29591acd66e9e5fa1697");
  const [start,n] = splits.train;
  assert.ok(start+n <= splits.development[0]);
});

test("Model output respects hidden decks, L2 isolation and L3 public observations", () => {
  const game = sim.createSimulation(2, 30000);
  for (const model of models) {
    const level = model.difficulty;
    const score = sim.createValueScorer(model, level);
    const predict = g => score(sim.prepareDecision(g,level).input);
    const expected = predict(game);
    assert.deepEqual(Array.from(expected, s => s.id), Array.from(sim.enumerateActions(game), a => a.id));
    assert.ok(expected.every(s => Number.isFinite(s.value) && s.value >= 0 && s.value <= 1));
    const copy = JSON.parse(JSON.stringify(game));
    copy.decks.lv1.reverse();
    assert.deepEqual(predict(copy), expected);
    copy.players[1].reserved.push(copy.decks.lv1.pop());
    copy.players[1].tokens.fill(3);
    copy.history.push({seat: 1, turn: 1, id: "buy:fixture", type: "buy"});
    if (level === 1) assert.deepEqual(predict(copy), expected);
    else {
      assert.notDeepEqual(predict(copy), expected);
      assert.ok(predict(copy).slice(1).some((s,i) =>
        Math.abs((s.value-predict(copy)[0].value) - (expected[i+1].value-expected[0].value)) > 1e-8));
    }
  }
});

test("Reject incompatible model and visibility, validate coordinator fallback and ties", async () => {
  const model = models[0];
  for (const invalid of [null, {...model, version: 2}, {...model, features: []},
    {...model, weights: model.weights.map(() => NaN)}]) {
    assert.throws(() => sim.createValueScorer(invalid,1), /Incompatible value model/);
  }
  const game = sim.createSimulation(2, 30000);
  const input = sim.prepareDecision(game,1).input;
  const equal = sim.createValueScorer({...model, weights: model.weights.map(() => 0)},1);
  assert.equal((await sim.scoreDecision(input, equal)).action.id, input.actions[0].id);
  assert.equal((await sim.scoreDecision(input, null)).reason, "missing-policy");
  const wrong = await sim.scoreDecision(input, sim.createValueScorer(models[1],2));
  assert.equal(wrong.reason, "policy-error");
  assert.equal(wrong.action.id, input.actions[0].id);
});

test("Each candidate plays complete deterministic 2/3/4-player self-play games", async () => {
  for (const model of models) {
    const level = model.difficulty;
    for (const n of [2,3,4]) {
      const traces = [];
      for (let replay = 0; replay < 2; replay++) {
        const game = sim.createSimulation(n,30000);
        const result = await sim.runSimulation(game, {levels: Array(n).fill(level), maxActions: 600,
          scorer: sim.createValueScorer(model,level), onDecision(input, decision) {
            assert.equal(decision.reason, "scored");
            assert.ok(input.actions.some(a => a.id === decision.action.id));
          }});
        assert.equal(result.reason, "terminal");
        traces.push(JSON.stringify(game.history));
      }
      assert.equal(traces[0], traces[1]);
    }
  }
});

test("Published policy retries a failed asset load and shares a successful load", async () => {
  const game = sim.createSimulation(2, 30000);
  const input = sim.prepareDecision(game,1).input;
  let loads = 0;
  const score = sim.createGameScorer(sim.publishedModelPaths, () => {
    if (++loads === 1) throw Error("unavailable");
    return models[0];
  });
  const fallback = await sim.scoreDecision(input,score);
  assert.equal(fallback.reason, "policy-error");
  assert.equal(fallback.action.id, input.actions[0].id);
  const [a,b] = await Promise.all([score(input),score(input)]);
  assert.equal(loads,2);
  assert.deepEqual(a,b);
  assert.deepEqual(a, sim.createValueScorer(models[0],1)(input));
});
