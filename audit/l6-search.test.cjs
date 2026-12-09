const test = require("node:test");
const assert = require("node:assert/strict");
const sim = require("../game.simulation.cjs");
const {budget, evaluateBranch, createTeacher} = require("../training/l6-search.cjs");
const model = require("../training/l6-pilot/model.json");

test("offline branches use the real refill, model every seat and preserve the root", () => {
  const game = sim.createSimulation(4, 701);
  const original = JSON.stringify(game);
  const action = sim.enumerateActions(game).find(a => a.type === "reserve" && a.level === 1);
  const changed = JSON.parse(original);
  changed.decks.lv1.reverse();
  for (let level = 0; level < 5; level++) {
    assert.deepEqual(sim.prepareDecision(game, level).input, sim.prepareDecision(changed, level).input);
  }
  assert.throws(() => sim.prepareDecision(game, 5), /difficulty/);
  const first = evaluateBranch(game, action.id, model.weights);
  const second = evaluateBranch(changed, action.id, model.weights);
  assert.equal(first.branch.history[0].revealedCardId, game.decks.lv1.at(-1).id);
  assert.equal(second.branch.history[0].revealedCardId, changed.decks.lv1.at(-1).id);
  assert.notEqual(first.branch.history[0].revealedCardId, second.branch.history[0].revealedCardId);
  assert.equal(first.branch.history.length, budget.depth);
  assert.equal(new Set(first.branch.history.map(e => e.seat)).size, 4);
  const teacher = createTeacher(model);
  const choice = teacher(game);
  assert.ok(sim.enumerateActions(game).some(a => a.id === choice));
  assert.equal(teacher(game), choice);
  assert.equal(JSON.stringify(game), original);
});

test("a terminal branch stops after the winning round and uses the official ranking", () => {
  const game = sim.createSimulation(2, 703);
  game.players[0].hand.push({...game.market.slotsByLevel[1][0], point: 18});
  game.endTriggered = true;
  game.endTriggerTurn = game.turn;
  game.currentPlayerIndex = 1;
  game.perTurn.primaryAction = "take2";
  const {branch, value} = evaluateBranch(game, "end", model.weights);
  assert.ok(branch.victoryResolved);
  assert.equal(branch.history.length, 1);
  assert.equal(value, 0);
  assert.equal(createTeacher(model)(branch), null);
});
