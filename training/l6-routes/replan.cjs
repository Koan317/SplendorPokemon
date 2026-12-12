// All forecasts use public R4+ against public L3 on the actual deck.
// The evaluator alone sees the identity of the real opponent.
const assert = require("node:assert/strict");
const sim = require("../../game.simulation.cjs");
const {decide} = require("../same-turn/policy.cjs");
const {opponentId} = require("../shallow-rules/worker.cjs");
const {frozen} = require("../l6-mcts/game.cjs");
const {hash} = require("../l4-oracle/protocol.cjs");

async function rule(board) {
  return (await decide(sim.prepareDecision(board,2).input)).id;
}

function winner(board) {
  assert.ok(board.victoryResolved && board.history.length<=600,"No official winner within 600 actions");
  return sim.rankPlayers(board)[0].index;
}

async function finish(board,seat,opponent,first) {
  const b = sim.simulateGameAction(board,first), moves = [first];
  while (!b.victoryResolved && b.history.length<600) {
    const id = b.currentPlayerIndex===seat ? await rule(b) : await opponentId(opponent,b);
    sim.applyGameAction(b,id);
    moves.push(id);
  }
  return {moves,winner:winner(b)};
}

function select(lines,original,seat) {
  const base = lines.find(r=>r.moves[0]===original);
  assert.ok(base);
  return base.winner===seat ? base : lines.find(r=>r.winner===seat) ?? base;
}

async function forecast(board) {
  const start = performance.now(), seat = board.currentPlayerIndex;
  const original = await rule(board), lines = [];
  for (const {id} of sim.enumerateActions(board)) lines.push(await finish(board,seat,"L3",id));
  const selected = select(lines,original,seat);
  return {original,lines,id:selected.moves[0],ms:performance.now()-start};
}

async function rollout(root,seat,opponent,first) {
  const b = structuredClone(root), moves = [], choices = [];
  while (!b.victoryResolved && b.history.length<600) {
    let id;
    if (b.currentPlayerIndex!==seat) id = await opponentId(opponent,b);
    else if (sim.enumerateActions(b).length===1) id = sim.enumerateActions(b)[0].id;
    else if (first) {
      const d = moves.length===0 ? first : await forecast(b);
      id = d.id;
      choices.push({step:moves.length,ms:d.ms,id,original:d.original,
        outcomes:d.lines.map(l=>[l.moves[0],l.winner,l.moves.length])});
    } else {
      const start = performance.now();
      id = frozen(b).id;
      choices.push({step:moves.length,ms:performance.now()-start,id});
    }
    sim.applyGameAction(b,id);
    moves.push(id);
  }
  return {moves,choices,winner:winner(b)};
}

async function auditRoot(board,opponent) {
  const seat = board.currentPlayerIndex;
  const first = await forecast(board);
  // Counterfactual labels under the real opponent are never fed into the planner.
  const actual = opponent==="L3" ? first.lines : [];
  if (opponent!=="L3") {
    for (const l of first.lines) actual.push(await finish(board,seat,opponent,l.moves[0]));
  }
  const result = id=>actual.find(l=>l.moves[0]===id).winner;
  const dynamic = await rollout(board,seat,opponent,first);
  const frozen10 = await rollout(board,seat,opponent,null);
  const possible = actual.some(l=>l.winner===seat);
  if (opponent==="L3" && possible) {
    assert.equal(result(first.id),seat);
    assert.equal(dynamic.winner,seat,"Replanning lost a guaranteed fixed-policy line");
  }
  return {first,actual:opponent==="L3" ? null : actual,possible,base:result(first.original),
    once:result(first.id),dynamic,frozen10};
}

async function evaluate({job,source}) {
  const {seat,opponent,seed} = job;
  const board = sim.createSimulation(2,seed), prefix = [];
  let reused = 0;
  while (!board.victoryResolved && prefix.length<600) {
    const p = board.perTurn;
    if (board.currentPlayerIndex===seat && !p.primaryAction && !p.evolved && !p.returning &&
        sim.rankPlayers(board)[0].trophies>=12 && sim.enumerateActions(board).length>1) break;
    const archived = source && reused===prefix.length ? source.moves[reused] : null;
    const id = board.currentPlayerIndex===seat ? await rule(board) : archived ?? await opponentId(opponent,board);
    if (id===archived) reused++;
    sim.applyGameAction(board,id);
    prefix.push(id);
  }
  if (board.victoryResolved) {
    const base = winner(board);
    if (source && reused===prefix.length) assert.equal(source.winner,base);
    return {...job,prefix,reused,missing:true,base};
  }
  assert.ok(prefix.length<600);
  return {...job,prefix,reused,missing:false,round:board.turn,fingerprint:hash(JSON.stringify(board)),
    ...await auditRoot(board,opponent)};
}

module.exports = {rule,select,auditRoot,evaluate,winner};
