const test = require("node:test");
const assert = require("node:assert/strict");
const sim = require("../game.simulation.cjs");
const base = sim.createValueScorer(require("../training/p4-paired/l3.json"),2);
const model = require("../training/p5-threat/l4.json");

test("Target uses estimated ultimate win first and all official ranking criteria on exact ties", () => {
  const game = sim.createSimulation(3,52000);
  game.currentPlayerIndex = 1;
  const target = estimate => sim.selectThreat(sim.publicCounterfactualBoard(sim.prepareDecision(game,3).input),1,estimate)?.seat;
  const tied = () => 0.4;
  const card = point => ({point});
  assert.equal(target(tied),0); // Seat 2 acts next; seat 0 wins the official tie.
  game.players[2].hand = [card(2)];
  assert.equal(target(tied),2);
  game.players[0].hand = [{point:2,stackedCards:[card(0)]}];
  assert.equal(target(tied),0);
  game.players[2].hand = [{point:1,stackedCards:[card(0)]},card(1)];
  assert.equal(target(tied),2);
  assert.equal(target((g,seat) => seat === 0 ? 0.41 : 0.4),0);
  assert.equal(target(() => NaN),undefined);
});

test("Exact own optimum gates every intervention; equal opponent outcomes retain action order", async () => {
  const game = sim.createSimulation(3,52000);
  const {input} = sim.prepareDecision(game,3);
  const own = input.actions.map((a,i) => ({id:a.id,value:i === 0 ? 0.5 : 0.5-Number.EPSILON}));
  const snapshot = JSON.stringify(game);
  assert.equal(sim.scoreInterference(input,own,() => {throw Error("Unique optimum");}),own);
  own[2].value = 0.5;
  const ranked = sim.scoreInterference(input,own,(board,seat) => {
    if (board.history?.length) return board.history[0].id === own[2].id ? 0.2 : 0.6;
    return seat === 1 ? 0.7 : 0.3;
  });
  assert.equal((await sim.scoreDecision(input,() => ranked)).action.id,own[2].id);
  assert.equal(ranked[1].value,own[1].value);
  assert.equal(sim.scoreInterference(input,own,() => 0.3),own);
  assert.equal(sim.scoreInterference(input,own,board => board.history?.[0]?.id === own[2].id ? 0.499 : 0.5,
    undefined,0.005),own);
  assert.equal(sim.scoreInterference(input,own,board => board.history?.length ? NaN : 0.3),own);
  assert.equal(JSON.stringify(game),snapshot);
});

test("A terminal counterfactual uses the actual winner instead of another threat prediction", () => {
  const game = sim.createSimulation(2,52000);
  game.currentPlayerIndex = 1;
  game.endTriggered = true;
  game.endTriggerTurn = game.turn;
  game.perTurn = {primaryAction:"buy",evolved:false};
  game.players[0].hand = [{id:"leader",point:18}];
  game.players[1].hand = [{id:"base",name:"base",point:0,evolution:{name:"next",cost:{ball_color:0,number:0}}}];
  game.market.slotsByLevel[1][0] = {id:"next",name:"next",cost:[],point:19};
  const {input} = sim.prepareDecision(game,3);
  const own = input.actions.map(a => ({id:a.id,value:0.5}));
  let event;
  sim.scoreInterference(input,own,board => {
    assert.equal(board.victoryResolved,false);
    return 0.4;
  },e => event=e);
  assert.equal(event.target,0);
  assert.equal(event.selectedId,input.actions.find(a => a.type === "evolve").id);
  assert.equal(event.after,0.4);
});

test("L4 sees identical decisions after hidden deck swaps, and simulated refills stay unknown", () => {
  const game = sim.createSimulation(3,52000);
  const policy = sim.createInterferenceScorer(model,base);
  const {input} = sim.prepareDecision(game,3);
  const expected = policy(input);
  assert.ok(expected.every(s => Number.isFinite(s.value)));
  assert.deepEqual(Array.from(expected,s => s.id),Array.from(input.actions,a => a.id));
  const action = input.actions.find(a => a.type === "reserve");
  const board = sim.publicCounterfactualBoard(input);
  const next = sim.simulateGameAction(board,action.id);
  assert.equal(next.market.slotsByLevel[action.level][action.slot],null);
  assert.notEqual(board.market.slotsByLevel[action.level][action.slot],null);
  game.decks.lv1.reverse();
  assert.deepEqual(policy(sim.prepareDecision(game,3).input),expected);
  assert.throws(() => policy(sim.prepareDecision(game,2).input),/L4/);
  assert.throws(() => sim.createInterferenceScorer({...model,weights:[NaN]},base),/Incompatible/);
});
