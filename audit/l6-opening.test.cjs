const test = require("node:test");
const assert = require("node:assert/strict");
const sim = require("../game.simulation.cjs");
const {opening,openingPlan,createOpeningTeacher} = require("../training/l6-opening.cjs");
const {createTeacher} = require("../training/l6-search.cjs");
const model = require("../training/l6-local/model.json");

test("legal opening retains reservations; the planner takes tokens and reads at most two level-one cards",()=>{
  const game = sim.createSimulation(2,100);
  const snapshot = JSON.stringify(game);
  const actions = sim.enumerateActions(game);
  assert.equal(actions.filter(a=>a.type==="reserve").length,12);
  assert.equal(actions.filter(a=>a.type.startsWith("take")).length,15);
  const plan = openingPlan(game);
  assert.ok(actions.some(a=>a.id===plan.id && a.type.startsWith("take")));
  assert.deepEqual([...plan.preview],[game.decks.lv1.at(-1).id,game.decks.lv1.at(-2).id]);
  assert.ok(game.market.slotsByLevel[1].some(c=>c.id===plan.target));
  assert.notEqual(openingPlan(game,0).id,plan.id);
  assert.equal(JSON.stringify(game),snapshot);
  const altered = structuredClone(game);
  altered.decks.lv1 = altered.decks.lv1.slice(0,-2).reverse().concat(altered.decks.lv1.slice(-2));
  altered.decks.lv2.reverse();
  assert.equal(JSON.stringify(openingPlan(altered)),JSON.stringify(plan));
  assert.throws(()=>openingPlan(game,3),RangeError);
});

test("a rival buying the first target reveals the predicted backup and changes the next token take",()=>{
  const game = sim.createSimulation(2,104);
  [1,1,1,1,1,2].forEach((n,i)=>{game.players[1].tokens[i]=n; game.tokenPool[i]-=n;});
  const before = openingPlan(game);
  assert.equal(before.backup,game.decks.lv1.at(-1).id);
  sim.applyGameAction(game,before.id);
  sim.applyGameAction(game,"end");
  const steal = sim.enumerateActions(game).find(a=>a.type==="buy" && a.cardId===before.target);
  const event = sim.applyGameAction(game,steal.id);
  assert.equal(event.revealedCardId,before.backup);
  sim.applyGameAction(game,"end");
  const after = openingPlan(game);
  assert.equal(after.target,before.backup);
  assert.notEqual(after.id,before.id);
  assert.ok(sim.enumerateActions(game).some(a=>a.id===after.id));
});

test("buys a legal first target, delegates forced steps and exits after first capture or round limit",()=>{
  const game = sim.createSimulation(2,104);
  const fixed = createTeacher(model,4), choose = createOpeningTeacher(model);
  [1,1,1,1,1,2].forEach((n,i)=>{game.players[0].tokens[i]=n; game.tokenPool[i]-=n;});
  const plan = openingPlan(game);
  assert.ok(sim.enumerateActions(game).some(a=>a.id===plan.id && a.cardId===plan.target && a.type==="buy"));
  sim.applyGameAction(game,choose(game));
  assert.equal(openingPlan(game),null);
  assert.equal(choose(game),fixed(game));
  const late = sim.createSimulation(3,104);
  late.turn = opening.lastRound + 1;
  assert.equal(choose(late),fixed(late));
});
