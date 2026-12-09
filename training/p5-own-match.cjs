const assert = require("node:assert/strict");
const sim = require("../game.simulation.cjs");
const opponent = sim.createValueScorer(require("./p4-paired/l3.json"),2);

async function playOwnMatch(seed,n,seat,score) {
  const game = sim.createSimulation(n,seed);
  const levels = Array(n).fill(2);
  levels[seat] = 3;
  const predictions = [];
  let scores;
  const result = await sim.runSimulation(game,{levels,maxActions:600,scorer(input) {
    if (input.difficulty === 2) return opponent(input);
    scores = score(input);
    return scores;
  },onDecision(input,r) {
    assert.equal(r.reason,"scored");
    if (input.difficulty === 3 && input.actions.length > 1) {
      predictions.push(scores.find(s => s.id===r.action.id).value);
    }
  }});
  assert.equal(result.reason,"terminal");
  return {seat,winner:result.winner,steps:game.history.length,predictions};
}
module.exports = {playOwnMatch};
