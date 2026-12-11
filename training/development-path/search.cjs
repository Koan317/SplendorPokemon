const assert = require("node:assert/strict");
const sim = require("../../game.simulation.cjs");
const {pickRule} = require("../shallow-rules/policy.cjs");

const cards = Object.values(require("../../cards.json")).flat();
const maxBuy = Math.max(...cards.map(c => c.point));
const maxEvolution = Math.max(0,...cards.flatMap(c => cards
  .filter(e => e.name === c.evolution?.name).map(e => e.point-c.point)));
const points = (board,seat) => board.players[seat].hand.reduce((n,c) => n+Math.max(0,c.point),0);

// Only the research scheduler advances over the inactive seat. All personal actions,
// including end, return and skip, go through the engine.
function advance(board,id) {
  const seat = board.currentPlayerIndex, round = board.turn;
  const child = sim.simulateGameAction(board,id);
  if (child.currentPlayerIndex !== seat) {
    child.currentPlayerIndex = seat;
    child.turn = round+1;
  }
  return child;
}

function replay(root,line) {
  const seat = root.currentPlayerIndex;
  let board = root;
  for (const id of line) {
    assert.ok(points(board,seat)<18 && !board.victoryResolved);
    board = advance(board,id);
  }
  assert.ok(points(board,seat)>=18);
  return {turns:line.length ? board.turn-root.turn+1 : 0,line,
    trophies:points(board,seat),endTriggered:board.endTriggered,triggerRound:board.endTriggerTurn,
    victoryResolved:board.victoryResolved};
}

async function shallowLine(root,turnLimit) {
  let board = root;
  const line = [];
  while (points(board,root.currentPlayerIndex)<18 && board.turn-root.turn<turnLimit) {
    const {input} = sim.prepareDecision(board,2);
    const choice = await pickRule("R4",input);
    line.push(choice.id);
    board = advance(board,choice.id);
  }
  return {first:line[0],witness:points(board,root.currentPlayerIndex)>=18 ? replay(root,line) : null,
    steps:line.length,line};
}

// Per-root cache: the opponent, original deck orders and card templates are fixed.
// In each deck only pop() can change its remaining prefix. Hand order matters for evolution.
function stateKey(b) {
  const p = b.players[b.currentPlayerIndex];
  const stack = c => [c.id,(c.underCards || c.stackedCards || c.consumedCards || []).map(stack)];
  return JSON.stringify([b.turn,b.currentPlayerIndex,b.perTurn,b.endTriggered,b.endTriggerTurn,b.victoryResolved,
    b.tokenPool,p.tokens,p.hand.map(stack),p.reserved.map(c => c.id),
    Object.values(b.market.slotsByLevel).map(slots => slots.map(c => c?.id ?? null)),
    Object.values(b.decks).map(d => d.length)]);
}

function distance(rows) {
  const best = rows.filter(r => r.witness).sort((a,b) => a.witness.turns-b.witness.turns)[0];
  const lower = Math.min(...rows.map(r => r.lower)), upper = best?.witness.turns ?? null;
  assert.ok(upper === null || lower <= upper);
  return {lower,upper,exact:lower===upper,witness:best?.witness ?? null};
}

const limits = {nodes:180000, seconds:170, horizon:8, shallowTurns:24, cacheEntries:8000};
async function solve(root,budget=limits) {
  const start = performance.now(), seat = root.currentPlayerIndex;
  assert.equal(root.players.length,2);
  if (points(root,seat)>=18) return {atGoal:true,free:{lower:0,upper:0,exact:true,witness:replay(root,[])}};
  assert.ok(!root.endTriggered && !root.victoryResolved && !root.perTurn.primaryAction &&
    !root.perTurn.evolved && !root.perTurn.returning);
  const shallow = await shallowLine(root,budget.shallowTurns);
  const minimum = Math.ceil((18-points(root,seat))/(maxBuy+maxEvolution));
  const branches = Array.from(sim.enumerateActions(root),a => ({id:a.id,lower:minimum,
    witness:a.id===shallow.first ? shallow.witness : null}));
  const forced = branches.find(b => b.id===shallow.first);
  const ordered = [forced,...branches.filter(b => b!==forced)];
  let nodes=0, lookups=0, hits=0, stop="horizon", peakRss=process.memoryUsage.rss();
  const exhausted = Symbol("budget");
  function visit(board,action,horizon,failed) {
    if (nodes>=budget.nodes) {stop="nodes";throw exhausted;}
    if (nodes%128===0) {
      peakRss = Math.max(peakRss,process.memoryUsage.rss());
      if (peakRss>=3.75*2**30) {stop="memory";throw exhausted;}
      if (performance.now()-start>=budget.seconds*1000) {stop="time";throw exhausted;}
    }
    nodes++;
    const child = advance(board,action), turn = child.turn-root.turn+1;
    // History is irrelevant to legal transitions in this stationary environment.
    child.history = [];
    if (turn>horizon) return null;
    const score = points(child,seat);
    if (score>=18) return [action];
    const available = (child.perTurn.primaryAction ? 0 : maxBuy)+(child.perTurn.evolved ? 0 : maxEvolution);
    if (score+available+(horizon-turn)*(maxBuy+maxEvolution)<18) return null;
    const key = stateKey(child);
    lookups++;
    if (failed.has(key)) {hits++;return null;}
    for (const next of sim.enumerateActions(child)) {
      const suffix = visit(child,next.id,horizon,failed);
      if (suffix) return [action,...suffix];
    }
    // Only completed negative searches at this exact horizon enter the cache.
    if (failed.size<budget.cacheEntries) failed.add(key);
    return null;
  }
  try {
    for (let h=minimum; h<=budget.horizon; h++) {
      const failed = new Set();
      for (const b of ordered) {
        const best = distance(branches);
        if (b.witness && b.lower===b.witness.turns) continue;
        if (b!==forced && best.upper!==null && h>best.upper) continue;
        const line = visit(root,b.id,h,failed);
        if (line) {
          b.witness = replay(root,line);
          assert.equal(b.lower,b.witness.turns);
        } else b.lower = h+1;
      }
      const best = distance(branches);
      if (best.exact && distance([forced]).exact &&
          branches.every(b => b.lower>best.upper || b.witness?.turns===best.upper)) {
        stop="proved";break;
      }
    }
  } catch (error) {if (error!==exhausted) throw error;}
  const free = distance(branches), constrained = distance([forced]);
  // Every finite optimum has at least one first move, even if its identity remains open.
  const tied = {lower:free.exact ? branches.filter(b => b.witness?.turns===free.upper).length : Number(free.upper!==null),
    upper:branches.filter(b => free.upper===null || b.lower<=free.upper).length};
  return {free,constrained,shallow,branches,tied,firstMoveLoss:{
    lower:free.upper===null ? 0 : Math.max(0,constrained.lower-free.upper),
    upper:constrained.upper===null ? null : constrained.upper-free.lower},
    stop,nodes,lookups,hits,cacheHitRate:lookups ? hits/lookups : null,
    peakProcessRssBytes:Math.max(peakRss,process.memoryUsage.rss()),
    seconds:(performance.now()-start)/1000};
}
module.exports = {solve,advance,replay,points,stateKey,limits};
