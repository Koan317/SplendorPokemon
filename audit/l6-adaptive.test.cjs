const test = require("node:test");
const assert = require("node:assert/strict");
const sim = require("../game.simulation.cjs");
const {createAdaptiveTeacher, limits} = require("../training/l6-adaptive.cjs");
const {rankedActions} = require("../training/l6-search.cjs");
const {baseline} = require("../training/l6-pilot.cjs");
const model = require("../training/l6-local/model.json");

test("the same game switches from a fifth-ranked move to depth 20 with many legal alternatives", () => {
  const game = sim.createSimulation(3,113);
  const snapshot = JSON.stringify(game);
  let trace;
  const choose = createAdaptiveTeacher(model,t => { trace = t; });
  const id = choose(game);
  assert.equal(id,rankedActions(game)[4]);
  assert.deepEqual(trace,{width:6, depth:12, nodes:40, chosenRank:5});
  assert.equal(choose(game),id);
  assert.equal(JSON.stringify(game),snapshot);
  for (let i=0; i<10; i++) sim.applyGameAction(game,baseline(game));
  assert.ok(rankedActions(game).length > 4);
  choose(game);
  assert.equal(trace.width,2);
  assert.equal(trace.depth,20);
  assert.equal(trace.nodes,limits.nodes);
});

test("terminal continuations cost only actual steps and losing probes can widen beyond six", () => {
  let trace;
  const choose = createAdaptiveTeacher(model,t => { trace = t; });
  const game = sim.createSimulation(2,703);
  game.players[0].hand.push({...game.market.slotsByLevel[1][0],point:18});
  game.currentPlayerIndex = 1;
  game.endTriggered = true;
  game.endTriggerTurn = game.turn;
  const ids = rankedActions(game);
  assert.equal(choose(game),ids[0]);
  assert.ok(trace.width > 6 && trace.width <= ids.length);
  assert.equal(trace.depth,2);
  assert.equal(trace.nodes,2*trace.width);
  assert.ok(trace.nodes <= limits.nodes);
  game.perTurn.primaryAction = "take2";
  assert.equal(choose(game),"end");
  sim.applyGameAction(game,"end");
  assert.equal(choose(game),null);
});
