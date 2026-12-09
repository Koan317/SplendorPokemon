const test = require("node:test");
const assert = require("node:assert/strict");
const sim = require("../game.simulation.cjs");
const model = require("../training/p5-own/l4.json");
const score = sim.createOwnValueScorer(model);

test("L4 own scorer uses only the acting seat's public view and scores each legal action", () => {
  for (const n of [2,3,4]) {
    const game = sim.createSimulation(n,1386143);
    const before = JSON.stringify(game);
    const {input} = sim.prepareDecision(game,3);
    const scores = score(input);
    assert.deepEqual(Array.from(scores,r => r.id),Array.from(input.actions,a => a.id));
    assert.ok(scores.every(r => Number.isFinite(r.value) && r.value>=0 && r.value<=1));
    assert.equal(JSON.stringify(game),before);
    for (const deck of Object.values(game.decks)) deck.reverse();
    assert.deepEqual(score(sim.prepareDecision(game,3).input),scores);
    assert.throws(() => score(sim.prepareDecision(game,2).input),/L4/);
  }
});

test("Terminal projection uses the actual winner, including a tie decided by seat order", () => {
  const game = sim.createSimulation(2,1187613);
  game.currentPlayerIndex = 1;
  game.endTriggered = true;
  game.endTriggerTurn = game.turn;
  game.perTurn = {primaryAction:"take3",evolved:true};
  for (const point of [0,1]) {
    game.players[1].hand = [{id:"fixture",point,cost:[]}];
    game.players[0].hand = [{id:"tie",point:0,cost:[]}];
    const {input} = sim.prepareDecision(game,3);
    const winner = sim.rankPlayers(sim.simulateGameAction(game,"end"))[0].index;
    assert.equal(score(input).find(s => s.id==="end").value,Number(winner===1));
    assert.equal(winner,point);
  }
});

test("Single-weight tie follows legal order and a malformed player-specific model is rejected", async () => {
  const zero = Object.fromEntries([2,3,4].map(n => [n,Array(model.features.length).fill(0)]));
  const input = sim.prepareDecision(sim.createSimulation(4,3847165),3).input;
  const result = await sim.scoreDecision(input,sim.createOwnValueScorer({...model,weights:zero}));
  assert.equal(result.reason,"scored");
  assert.equal(result.action.id,input.actions[0].id);
  assert.throws(() => sim.createOwnValueScorer({...model,weights:{...zero,3:[NaN]}}),/Invalid/);
});
