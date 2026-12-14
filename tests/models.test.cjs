const test = require("node:test");
const assert = require("node:assert/strict");
const sim = require("./simulation.cjs");
const {createL3Scorer} = require("../src/ai/l3.js");
const models = [require("../models/l2.json"), require("../models/l3.json")];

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

test("Published L2 and L3 play complete deterministic 2/3/4-player self-play games", async () => {
  for (const model of models) {
    const level = model.difficulty;
    for (const n of [2,3,4]) {
      const traces = [];
      for (let replay = 0; replay < 2; replay++) {
        const game = sim.createSimulation(n,30000);
        const result = await sim.runSimulation(game, {levels: Array(n).fill(level), maxActions: 600,
          onDecision(input, decision) {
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

test("mix only L3, respect each model's visibility and the first highest score",async()=>{
  const board = sim.createSimulation(3,317);
  sim.applyGameAction(board,"take2:0");
  sim.applyGameAction(board,"end");
  const input = sim.prepareDecision(board,2).input;
  const before = JSON.stringify(input);
  const a = input.actions.map(({id},i)=>({id,value:Number(i===0)}));
  const b = input.actions.map(({id},i)=>({id,value:Number(i===1)}));
  const score = createL3Scorer(view=>{
    assert.equal(view,input);
    assert.ok(view.observation.history.length && view.observation.players.length===3);
    return a;
  },view=>{
    assert.deepEqual(JSON.parse(JSON.stringify(view)),JSON.parse(JSON.stringify(sim.prepareDecision(board,1).input)));
    return b;
  },50);
  assert.deepEqual(Array.from(score(input).slice(0,2),s=>s.value),[.5,.5]);
  assert.equal((await sim.decideGameAction(input,score)).action.id,a[0].id);
  assert.equal(JSON.stringify(input),before);
  assert.throws(()=>createL3Scorer(()=>a,()=>b,100),/share/);
  assert.throws(()=>createL3Scorer(()=>a,()=>b.slice().reverse(),20)(input),/scores/);
  assert.throws(()=>score(sim.prepareDecision(board,1).input),/L3/);
});

test("published L3 switches frozen v2 weights by table size, including after a failed L2 load",async()=>{
  const paths = sim.publishedModelPaths;
  let l2Loads = 0;
  const score = sim.createGameScorer(paths,file=>{
    if (file===paths[1] && ++l2Loads===1) throw Error("unavailable");
    return require("../"+file);
  });
  const first = sim.prepareDecision(sim.createSimulation(2,317),2).input;
  const fallback = await sim.decideGameAction(first,score);
  assert.equal(fallback.reason,"policy-error");
  assert.equal(fallback.action.id,first.actions[0].id);
  for (const n of [2,3,4,2]) {
    const b = sim.createSimulation(n,317);
    sim.applyGameAction(b,"take2:0");
    sim.applyGameAction(b,"end");
    const input = sim.prepareDecision(b,2).input;
    const percent = ({2:80,3:75,4:60})[n];
    const raw = sim.createValueScorer(models[1],2)(input);
    const own = sim.createValueScorer(models[0],1)(sim.prepareDecision(b,1).input);
    const expected = raw.map(({id,value},i)=>({id,value:((100-percent)*value+percent*own[i].value)/100}));
    const [scores,simple] = await Promise.all([score(input),score(sim.prepareDecision(b,1).input)]);
    assert.equal(JSON.stringify(scores),JSON.stringify(expected));
    assert.deepEqual(simple,sim.createValueScorer(models[0],1)(sim.prepareDecision(b,1).input));
    for (const deck of Object.values(b.decks)) deck.reverse();
    assert.deepEqual(await score(sim.prepareDecision(b,2).input),scores);
  }
  assert.equal(l2Loads,2);
});
