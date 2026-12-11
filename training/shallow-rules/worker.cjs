const assert = require("node:assert/strict");
const {isMainThread,parentPort} = require("node:worker_threads");
const sim = require("../../game.simulation.cjs");
const {vision,pickRule} = require("./policy.cjs");
const {baseline} = require("../l6-pilot.cjs");
const {reference} = require("../l6-public-student.cjs");
const {frozen} = require("../l6-mcts/game.cjs");
const {mcts} = require("../l6-mcts/search.cjs");
const l2 = sim.createValueScorer(require("../p4-baseline/l2.json"),1);

async function opponentId(name,board,seed) {
  if (name === "L3") return baseline(board);
  if (name === "L2" || name === "L4") {
    const level = name === "L2" ? 1 : 3;
    const {input} = sim.prepareDecision(board,level);
    const choice = await sim.decideGameAction(input,level === 1 ? l2 : reference);
    assert.equal(choice.reason,"scored");
    return choice.action.id;
  }
  if (name === "L6") return frozen(board).id;
  assert.equal(name,"MCTS32");
  return mcts(board,32,(seed ^ Math.imul(board.history.length+1,0x9e3779b1))>>>0).id;
}

async function evaluate({job}) {
  const {category:rule,n,seed,seat,opponent} = job;
  const board = sim.createSimulation(n,seed), moves = [], choices = [];
  while (!board.victoryResolved && moves.length<600) {
    let id;
    if (board.currentPlayerIndex === seat) {
      const start = performance.now();
      const {input} = sim.prepareDecision(board,vision[rule]);
      const choice = await pickRule(rule,input);
      const us = Math.round((performance.now()-start)*1000);
      id = choice.id;
      choices.push({step:moves.length,reason:choice.reason,target:choice.target,
        own:choice.own,competition:choice.competition,us});
    } else id = await opponentId(opponent,board,seed);
    sim.applyGameAction(board,id);
    moves.push(id);
  }
  assert.ok(board.victoryResolved,"600 actions without an official terminal at seed "+seed);
  const ranking = Array.from(sim.rankPlayers(board),({index,trophies,penalty,trophyCards}) =>
    ({index,trophies,penalty,trophyCards}));
  return {...job,winner:ranking[0].index,ranking,moves,choices};
}

if (!isMainThread && require.main === module) parentPort.on("message",async task => {
  try { parentPort.postMessage({row:await evaluate(task)}); }
  catch (error) { parentPort.postMessage({error:error.stack}); }
});
module.exports = {evaluate,opponentId};
