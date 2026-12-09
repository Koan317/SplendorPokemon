const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");
const sim = require("../game.simulation.cjs");
const { createRandomLegalScorer } = require("./p3-benchmark.cjs");

// Load the browser decision entry without the heuristic AI or any model runtime.
const policy = vm.createContext({});
for (const name of ["game.l1.js", "game.decision.js"]) {
  vm.runInContext(fs.readFileSync(path.join(__dirname, "..", name), "utf8"), policy, {filename: name});
}
vm.runInContext('Math.random = () => { throw Error("L1 called RNG"); }', policy);
async function choose(input, signal) {
  let called = false;
  const result = await policy.decideGameAction(input, () => { called = true; throw Error("unexpected scorer"); }, signal);
  assert.equal(called, false);
  return result;
}

test("L1 rule IDs, priority and first candidate within each branch", async () => {
  const order = ["return","buy","evolve","reserve","reserveMaster","take3","take2","end","skip"];
  for (let i=0; i<order.length; i++) {
    // Contract fixtures deliberately place lower-priority alternatives first.
    const type = order[i];
    const actions = order.slice(i+1).reverse().map(t => ({type:t, id:t}));
    actions.push({type, id:"first"}, {type, id:"second"});
    const result = await choose({difficulty:0, actions});
    assert.equal(result.ruleId, "L1."+type);
    assert.equal(result.action.id,"first");
  }
  const unknown = {type:"future-action", id:"future"};
  const fallback = await choose({difficulty:0, actions:[unknown]});
  assert.equal(fallback.ruleId,"L1.default");
  assert.equal(fallback.action,unknown);
  const empty = await choose({difficulty:0, actions:[]});
  assert.equal(empty.ruleId,"L1.empty");
  assert.equal(empty.action,null);
  const cancelled = await choose({difficulty:0, actions:[unknown]}, AbortSignal.abort());
  assert.equal(cancelled.reason,"cancelled");
  assert.equal(cancelled.action,null);
});

test("L1 cannot distinguish an unavailable market target, opponent cards or actual deck order", async () => {
  const g = sim.createSimulation(2,317);
  const before = sim.prepareDecision(g,0).input;
  assert.equal(before.observation.marketVisible[5][0],false);
  g.market.slotsByLevel[5][0].name = "hidden change";
  g.players[1].reserved.push(g.decks.lv1.pop());
  g.decks.legend.reverse();
  const after = sim.prepareDecision(g,0).input;
  assert.deepEqual(after,before);
  assert.deepEqual(await choose(before),await choose(after));
});

test("L1 resolves actual forced-return and skip phases through the game engine", async () => {
  const game = sim.createSimulation(2,317);
  const act = async () => {
    const result = await choose(sim.prepareDecision(game,0).input);
    sim.applyGameAction(game,result.action.id);
    return result;
  };
  game.players[0].tokens = [3,3,3,2,0,0];
  game.perTurn.primaryAction = "take3";
  game.perTurn.evolved = true;
  assert.equal((await act()).ruleId,"L1.end");
  assert.equal((await act()).action.id,"return:1,0,0,0,0,0");
  assert.equal((await act()).ruleId,"L1.end");
  game.market.slotsByLevel = {};
  game.tokenPool.fill(0);
  assert.equal((await act()).ruleId,"L1.skip");
  assert.equal(game.turn,2);
  assert.equal(game.currentPlayerIndex,0);
});

test("all-L1 games can finish with the scorer disabled; deterministic independent replay", async () => {
  for (const players of [2,3,4]) {
    const game = sim.createSimulation(players,317), replay = sim.createSimulation(players,317);
    const seats = new Set();
    const outcome = await sim.runSimulation(game, {levels:Array(players).fill(0), scorer:null, maxActions:1200,
      onDecision(input,result) {
        assert.equal(result.ruleId,"L1."+result.action.type);
        assert.equal(result.action.id,input.actions[0].id);
        seats.add(input.observation.seat);
        sim.applyGameAction(replay,result.action.id);
      }});
    assert.equal(outcome.reason,"terminal");
    assert.equal(seats.size,players);
    assert.deepEqual(replay,game);
    assert.equal(sim.rankPlayers(replay)[0].index,outcome.winner);
  }
});

test("uniform random comparator uses only candidate IDs and reproduces its stream", () => {
  const input = {actions:["a","b","c"].map(id => ({id}))};
  const first = createRandomLegalScorer(317), second = createRandomLegalScorer(317);
  const picked = new Set();
  for (let i=0; i<50; i++) {
    const scores = first(input);
    assert.deepEqual(scores,second(input));
    assert.deepEqual(scores.map(s => s.id),input.actions.map(a => a.id));
    assert.equal(scores.filter(s => s.value === 1).length,1);
    picked.add(scores.find(s => s.value === 1).id);
  }
  assert.equal(picked.size,3);
});
