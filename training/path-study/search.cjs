const assert = require("node:assert/strict");
const sim = require("../../game.simulation.cjs");
const {advance,points,stateKey} = require("../development-path/search.cjs");
const {gap} = require("../shallow-rules/policy.cjs");
const {bonus,cost,guidance} = require("./targets.cjs");

// Keep separate frontiers for unfinished turns and completed turns, so an
// evolution or a forced return never consumes an extra personal turn.
function priority(board,target,plan,progress) {
  const seat = board.currentPlayerIndex, p = board.players[seat], b = bonus(p.hand);
  const market = Object.values(board.market.slotsByLevel).flat().filter(Boolean);
  const visible = [...market,...p.reserved];
  if (target && !p.hand.length) {
    const goal = visible.find(c=>c.id===target);
    assert.ok(goal);
    return -10*(1+gap(cost(goal),p.tokens,b))+p.tokens[5];
  }
  let opportunity = 0;
  for (const card of visible) {
    const missing = gap(cost(card),p.tokens,b);
    opportunity = Math.max(opportunity,(1+card.point)/(1+missing));
  }
  const value = 5*points(board,seat)+2*p.hand.length+opportunity+
    .2*p.tokens.reduce((n,x)=>n+x,0)+.3*p.tokens[5];
  return value+(plan ? guidance(plan,p,b,progress) : 0);
}

function prune(nodes,width) {
  nodes.sort((a,b)=>b.value-a.value);
  const keys = new Set(), kept = [];
  for (const n of nodes) {
    const key = stateKey(n.board);
    if (keys.has(key)) continue;
    kept.push(n);
    keys.add(key);
    if (kept.length===width) break;
  }
  return kept;
}

// Never trust the search's state copies for the certificate. Replay the full
// path including all end/return actions against the unmodified root.
function trace(root,moves,target=null) {
  let board = root, first = null, reached = null, six = null, discountUsed = null;
  const seat = root.currentPlayerIndex, acquisitions = [];
  for (const [step,id] of moves.entries()) {
    assert.ok(!reached && !board.victoryResolved && board.currentPlayerIndex===seat);
    const turn = board.turn-root.turn+1, p = board.players[seat];
    const a = sim.enumerateActions(board).find(x=>x.id===id);
    assert.ok(a,"Illegal route action: "+id);
    const before = points(board,seat);
    const next = advance(board,id);
    const after = points(next,seat);
    if (a.type==="buy" || a.type==="evolve") {
      const card = next.players[seat].hand.find(c=>c.id===a.cardId);
      assert.ok(card);
      const entry = {step,turn,id:card.id,name:card.name,level:card.level,base:a.baseId??null,gain:after-before};
      acquisitions.push(entry);
      if (first && !discountUsed && p.hand.some(c=>c.id===first.id)) {
        const price = a.baseId ? [p.hand.find(c=>c.id===a.baseId).evolution.cost] : card.cost;
        const color = p.hand.find(c=>c.id===first.id).reward?.ball_color;
        const without = bonus(p.hand.filter(c=>c.id!==first.id));
        if (price.some(x=>x.ball_color===color && x.number>without[color])) discountUsed = turn;
      }
      if (!first) {
        first = entry;
        if (target) assert.equal(first.id,target);
      }
    }
    if (!six && before<6 && after>=6) six = turn;
    if (after>=18) reached = turn;
    board = next;
  }
  return {moves,acquisitions,first,six,discountUsed,turns:reached,trophies:points(board,seat)};
}

function search(root,budget,{target=null,plan=null}={}) {
  const start = performance.now(), seat = root.currentPlayerIndex;
  assert.ok(root.players.length===2 && !root.endTriggered && !root.victoryResolved);
  assert.ok(!target || !root.players[seat].hand.length);
  let frontier = [{board:root,moves:[],progress:0}], nodes = 0;
  let best = frontier[0], bestScore = points(root,seat);
  function result(stop,path=best) {
    const evidence = trace(root,path.moves,target);
    assert.equal(evidence.turns!==null,stop==="reached");
    return {stop,nodes,ms:performance.now()-start,...evidence};
  }
  for (let turn=1;turn<=budget.turns;turn++) {
    const completed = [];
    while (frontier.length) {
      const more = [];
      for (const n of frontier) {
        const board = n.board;
        for (const a of sim.enumerateActions(board)) {
          if (target && !board.players[seat].hand.length && a.type==="buy" && a.cardId!==target) continue;
          if (nodes>=budget.nodes) return result("nodes");
          if (nodes%64===0 && performance.now()-start>=budget.seconds*1000) return result("time");
          nodes++;
          const child = advance(board,a.id);
          child.history = []; // Search never reads history. The witness retains the action IDs.
          const moves = [...n.moves,a.id], score = points(child,seat);
          if (score>=18) return result("reached",{moves});
          const item = plan && (a.type==="buy" || a.type==="evolve") ?
            plan.items.find(x=>x.id===a.cardId && x.base===(a.baseId??null)) : null;
          const progress = n.progress+(item?.gain??0);
          const value = priority(child,target,plan,progress);
          const entry = {board:child,moves,value,progress};
          if (score>bestScore || (score===bestScore && moves.length>best.moves.length)) {
            bestScore = score;
            best = entry;
          }
          if (child.turn>board.turn) completed.push(entry);
          else more.push(entry);
        }
      }
      frontier = prune(more,budget.width);
    }
    frontier = prune(completed,budget.width);
    if (!frontier.length) return result("empty");
  }
  return result("horizon");
}

module.exports = {search,trace};
