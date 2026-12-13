// Offline L6 only. Capture the same four lines as deterministic search before
// asking a caller-supplied continuation policy to label each nonterminal leaf.
const assert = require("node:assert/strict");
const sim = require("../../game.simulation.cjs");
const {initial,distribution} = require("../l6-routes/learning.cjs");
const {advanceBranch,startBranch,stateFeatures} = require("../l6-search.cjs");
const {winner} = require("../l6-routes/replan.cjs");

const anchor = initial();

function searchRoot(board,model) {
  assert.equal(board.players.length,2);
  assert.deepEqual(model.policy,anchor.policy,"Root ordering must stay frozen");
  assert.ok(model.value.length===anchor.value.length && model.value.every(Number.isFinite));
  const seat = board.currentPlayerIndex;
  const rows = distribution(board,anchor).sort((a,b)=>b.logit-a.logit);
  assert.ok(rows.length>1,"Only sample multi-choice roots");
  const lines = rows.slice(0,4).map(({id})=>advanceBranch(startBranch(board,id),10,seat,model.value));
  const best = lines.reduce((a,b)=>a.value>=b.value?a:b);
  return {seat,step:board.history.length,id:best.id,lines};
}

async function labelRoot(root,decide) {
  const {seat,step,id,lines} = root;
  const branches = [];
  for (const line of lines) {
    // Preserve the search leaf, including its current actor, for audit/reuse.
    const board = structuredClone(line.branch);
    const moves = board.history.slice(step).map(a=>a.id);
    assert.equal(moves.length,line.depth);
    assert.equal(moves[0],line.id);
    const terminal = board.victoryResolved;
    const actor = board.currentPlayerIndex;
    const x = terminal ? null : Array.from(stateFeatures(board,seat));
    const continuation = [];
    while (!board.victoryResolved && board.history.length<600) {
      const legal = sim.enumerateActions(board);
      const action = legal.length===1 ? legal[0].id : await decide(board);
      sim.applyGameAction(board,action);
      continuation.push(action);
    }
    const won = winner(board);
    const target = Number(won===seat);
    if (terminal) assert.equal(line.value,target);
    branches.push({moves,actor,x,prediction:line.value,continuation,winner:won,target});
  }
  return {seat,step,id,branches};
}
module.exports = {searchRoot,labelRoot};
