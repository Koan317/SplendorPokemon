const sim = require("../game.simulation.cjs");

// Binary, perfect-information, two-player outcomes. Only an official terminal position supplies a label.
const limits = Object.freeze({nodes:12000, depth:16});

function solveEndgame(game, {nodes = limits.nodes, depth = limits.depth, entryPlies = 1, extraRound = false, rootPolicy, onVisit} = {}) {
  if (game.players.length !== 2) throw new RangeError("Expected a two-player position");
  if (![nodes,depth,entryPlies].every(n=>Number.isSafeInteger(n) && n>=0)) {
    throw new RangeError("Expected nonnegative integer search limits");
  }
  const rootSeat = game.currentPlayerIndex;
  // For a best-response audit the root seat is bound to the same policy on every subsequent move.
  function choices(board) {
    if (!rootPolicy || board.victoryResolved || board.currentPlayerIndex!==rootSeat) return sim.enumerateActions(board);
    return [{id:rootPolicy(board)}];
  }
  const cutoffs = {nodes:0,depth:0,outside:0};
  let visited = 0;
  function unknown(reason) {
    cutoffs[reason]++;
    return {winner:null,line:[]};
  }
  function follow(board,id,remaining,turns,plies) {
    if (visited >= nodes) return unknown("nodes");
    if (remaining === 0) return unknown("depth");
    if (!board.endTriggered && turns===0 && plies===0) return unknown("outside");
    visited++;
    const child = sim.simulateGameAction(board,id);
    const handedOver = child.currentPlayerIndex!==board.currentPlayerIndex;
    const nextTurns = turns>0 && handedOver ? turns-1 : turns;
    const nextPlies = turns>0 ? plies : Math.max(0,plies-1);
    onVisit?.(child,remaining-1,nextTurns,nextPlies);
    const next = evaluate(child,remaining-1,nextTurns,nextPlies);
    return {winner:next.winner,line:[id,...next.line]};
  }
  function evaluate(board,remaining,turns,plies) {
    if (board.victoryResolved) return {winner:sim.rankPlayers(board)[0].index,line:[]};
    // Unknown branches cannot refute a win or establish a loss.
    if (!board.endTriggered && turns===0 && plies===0) return unknown("outside");
    const acting = board.currentPlayerIndex;
    let unresolved, losing;
    for (const action of choices(board)) {
      const result = follow(board,action.id,remaining,turns,plies);
      if (result.winner === acting) return result;
      if (result.winner === null) unresolved ??= result;
      else losing ??= result;
    }
    return unresolved ?? losing;
  }
  const actions = Array.from(choices(game),({id})=>({id,...follow(game,id,depth,extraRound ? 2 : 0,entryPlies)}));
  const wins = actions.filter(a=>a.winner===rootSeat);
  let winner = null;
  if (game.victoryResolved) winner = sim.rankPlayers(game)[0].index;
  else if (wins.length) winner = rootSeat;
  else if (actions.every(a=>a.winner!==null)) winner = 1-rootSeat;
  return {seat:rootSeat,winner,actions,visited,cutoffs};
}

module.exports = {limits,solveEndgame};
