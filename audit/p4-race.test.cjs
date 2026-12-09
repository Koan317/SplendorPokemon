const test = require("node:test");
const assert = require("node:assert/strict");
const sim = require("../game.simulation.cjs");

function fixture() {
  const game = sim.createSimulation(2,31000);
  for (const slots of Object.values(game.market.slotsByLevel)) slots.fill(null);
  const card = (id,point) => ({id, name:id, level:1, point, cost:[{ball_color:0,number:1}]});
  game.market.slotsByLevel[1].splice(0,2,card("a",5),card("b",2));
  game.players[1].tokens[0] = 1;
  return game;
}

function reserveLeads(game) {
  const {input} = sim.prepareDecision(game,2);
  const actions = input.actions.filter(a => a.type === "reserve");
  return Array.from(sim.raceActionRows({...input, actions}), r => r.x[sim.raceFeatures.indexOf("leadOverReach")]);
}

test("A token pickup and a reservation expose different unsecured next-turn captures", () => {
  const {input} = sim.prepareDecision(fixture(),2);
  const get = view => new Map(sim.raceActionRows(view).map(row =>
    [row.id,row.x[sim.raceFeatures.indexOf("securedNextCapture")]]));
  const visible = get(input);
  const masked = get({...input,observation:{...input.observation,players:input.observation.players.filter(p => p.isSelf),history:[]}});
  assert.equal(visible.get("take2:0"),2/6);
  assert.equal(masked.get("take2:0"),5/6);
  assert.equal(visible.get(input.actions.find(a => a.type === "reserve" && a.cardId === "a").id),5/6);
});

test("Removing a public market target leaves the best remaining rival option, including reserves", () => {
  const game = fixture();
  assert.deepEqual(reserveLeads(game), [-2/18, -5/18]);
  game.players[1].reserved.push({...game.market.slotsByLevel[1][0], id:"owned",name:"owned",point:4});
  assert.deepEqual(reserveLeads(game), [-4/18, -5/18]);
  game.players[1].tokens.fill(0);
  assert.deepEqual(reserveLeads(game), [0,0]);
  game.players[1].hand = [{...game.market.slotsByLevel[1][1],id:"base",point:0,
    evolution:{name:"a",cost:{ball_color:0,number:0}}}];
  assert.deepEqual(reserveLeads(game), [0,-5/18]);
});

test("Final round accounts for earlier seats already finished and hides the true draw order", () => {
  const game = fixture();
  game.players.reverse();
  game.currentPlayerIndex = 1;
  game.endTriggered = true;
  assert.deepEqual(reserveLeads(game), [0,0]);
  const predict = g => sim.raceActionRows(sim.prepareDecision(g,2).input);
  const rows = predict(game);
  game.decks.lv1.reverse();
  assert.deepEqual(predict(game),rows);
  assert.throws(() => sim.raceActionRows(sim.prepareDecision(game,1).input),/L3/);
});

test("Fitted L3 uses the public race to rank actions and can finish seeded self-play", async () => {
  const model = require("../training/p4-race/l3.json");
  const score = sim.createValueScorer(model,2);
  const game = fixture();
  const {input} = sim.prepareDecision(game,2);
  const restricted = {...input, observation:{...input.observation,players:input.observation.players.filter(p => p.isSelf),history:[]}};
  function reserveLogOddsGap(view) {
    const scores = score(view).filter((_,i) => view.actions[i].type === "reserve");
    const logits = scores.map(s => Math.log(s.value/(1-s.value)));
    return logits[0]-logits[1];
  }
  assert.ok(reserveLogOddsGap(input) > reserveLogOddsGap(restricted));
  for (const n of [2,3,4]) {
    const g = sim.createSimulation(n,31001);
    const outcome = await sim.runSimulation(g,{levels:Array(n).fill(2),scorer:score,maxActions:600,
      onDecision(input,decision) {assert.equal(decision.reason,"scored");}});
    assert.equal(outcome.reason,"terminal");
  }
});
