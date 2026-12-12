const assert = require("node:assert/strict");
const sim = require("../../game.simulation.cjs");
const {advance,stateKey,points} = require("../development-path/search.cjs");
const {search,trace} = require("../path-study/search.cjs");
const {cost,bonus} = require("../path-study/targets.cjs");
const {gap} = require("../shallow-rules/policy.cjs");
const {decide} = require("../same-turn/policy.cjs");
const {hash} = require("../l4-oracle/protocol.cjs");

const sum = a=>a.reduce((s,n)=>s+n,0);
const replay = (b,ids)=>ids.reduce(advance,b);

// Keep a legal witness for an order-only change. Shuffling turns can make a
// two-of-one-color take illegal, so every permutation must pass the engine.
function reorder(root,prefix) {
  const {moves} = prefix, before = moves.slice(0,-1);
  if (before.length%2 || before.some((id,i)=>i%2 && id!=="end")) return null;
  const expected = stateKey(replay(root,moves));
  for (let i=0;i<before.length;i+=2) for (let j=i+2;j<before.length;j+=2) {
    if (before[i]===before[j]) continue;
    const alt = moves.slice();
    [alt[i],alt[j]] = [alt[j],alt[i]];
    let b = root;
    for (const id of alt) {
      if (!sim.enumerateActions(b).some(a=>a.id===id)) { b = null; break; }
      b = advance(b,id);
    }
    if (b && stateKey(b)===expected) return alt;
  }
  return null;
}

// Scores use the original display only. In particular no newly exposed card or
// continuation result participates in selecting a matched pair.
function describe(root,before,action,moves,kind) {
  const b = advance(before,action.id), seat = root.currentPlayerIndex;
  const p = b.players[seat], left = Array.from(p.tokens), discounts = bonus(p.hand);
  const old = before.players[seat].tokens;
  assert.equal(p.hand.length,1);
  assert.equal(p.hand[0].id,action.cardId);
  const remaining = Object.values(root.market.slotsByLevel).flat().filter(c=>c && c.id!==action.cardId);
  const fit = sum(remaining.map(c=>gap(cost(c),left.map(()=>0),discounts)-gap(cost(c),left,discounts)));
  return {kind,moves:[...moves,action.id],spent:left.map((v,i)=>old[i]-v),left,total:sum(left),fit,
    market:hash(JSON.stringify(b.market)),state:hash(stateKey(b))};
}

// The archived first capture is on turn 3 or 4. Until then there are no
// evolutions and at most nine tokens. Each take/reservation ends with one end.
function enumerate(root,target,turn,other) {
  assert.ok([3,4].includes(turn) && root.turn===1 && root.players[0].hand.length===0);
  const seen = new Set(), options = [];
  let merged = 0, expanded = 0;
  function visit(b,moves,kind) {
    const key = stateKey(b);
    if (seen.has(key)) { merged++; return; }
    seen.add(key);
    const actions = sim.enumerateActions(b);
    if (b.turn===turn) {
      const buy = actions.find(a=>a.type==="buy" && a.cardId===target);
      if (buy) options.push(describe(root,b,buy,moves,kind));
      return;
    }
    for (const a of actions) {
      let next = kind;
      if (a.type==="reserve" && kind==="take" && (a.cardId===target || a.cardId===other)) {
        next = a.cardId===target ? "hold" : "other";
      } else if (a.type!=="take2" && a.type!=="take3") continue;
      const child = advance(advance(b,a.id),"end");
      assert.equal(child.turn,b.turn+1);
      expanded++;
      visit(child,[...moves,a.id,"end"],next);
    }
  }
  visit(root,[],"take");
  return {options,merged,expanded};
}

// Select extrema before searching any continuation. Both resource controls
// exclude all reservations and differ only in tokens and the matching supply.
function pairs(options) {
  const direct = options.filter(a=>a.kind==="take");
  let amount = null, colors = null;
  for (const a of direct) for (const b of direct) {
    if (a.total>b.total && a.left.every((n,i)=>n>=b.left[i]) &&
        (!amount || a.total-b.total>amount[0].total-amount[1].total)) amount = [a,b];
    if (a.total===b.total && a.fit>b.fit &&
        (!colors || a.fit-b.fit>colors[0].fit-colors[1].fit)) colors = [a,b];
  }
  const top = kind=>options.filter(x=>x.kind===kind).sort((a,b)=>b.fit-a.fit || b.total-a.total)[0];
  const out = {amount,colors}, take = top("take");
  for (const kind of ["hold","other"]) {
    const reserved = top(kind);
    out[kind] = take && reserved ? [reserved,take] : null;
  }
  return out;
}

async function continuation(root,moves,budget) {
  const b = replay(root,moves), seat = b.currentPlayerIndex;
  assert.equal(b.perTurn.primaryAction,"buy");
  const turns = budget.endTurn-b.turn+1;
  assert.ok(turns>0);
  const found = search(b,{...budget,turns});
  const full = trace(root,[...moves,...found.moves]);
  assert.equal(full.turns,found.turns===null ? null : b.turn+found.turns-1);
  // A second, fixed public policy checks sensitivity to the beam heuristic.
  let g = b;
  const line = [];
  while (points(g,seat)<18 && g.turn<=budget.endTurn) {
    const {id} = await decide(sim.prepareDecision(g,2).input);
    line.push(id);
    g = advance(g,id);
  }
  const check = trace(root,[...moves,...line]);
  return {beam:{moves:found.moves,turns:full.turns,stop:found.stop,nodes:found.nodes,ms:found.ms},
    rule:{moves:line,turns:check.turns,stop:check.turns===null?"horizon":"reached"}};
}

async function evaluate({job,budget,original,free,other}) {
  const root = sim.createSimulation(2,job.seed);
  const {options,merged,expanded} = enumerate(root,job.target,job.turn,other);
  const chosen = pairs(options), comparisons = {}, states = [], prefixes = [];
  const byKey = new Map(), byMoves = new Map();
  function add(p) {
    const id = JSON.stringify(p.moves);
    if (byMoves.has(id)) return byMoves.get(id);
    const b = replay(root,p.moves);
    assert.equal(b.turn,job.turn);
    assert.equal(b.players[0].hand[0].id,job.target);
    const key = stateKey(b);
    assert.equal(hash(key),p.state);
    if (!byKey.has(key)) {
      byKey.set(key,states.length);
      states.push({prefix:prefixes.length});
    }
    const index = prefixes.length;
    byMoves.set(id,index);
    prefixes.push({...p,index:byKey.get(key),reordered:reorder(root,p)});
    return index;
  }
  function archived(moves) {
    const before = replay(root,moves.slice(0,-1));
    const a = sim.enumerateActions(before).find(a=>a.id===moves.at(-1));
    assert.ok(a?.type==="buy" && a.cardId===job.target);
    return add(describe(root,before,a,moves.slice(0,-1),"archive"));
  }
  for (const [k,pair] of Object.entries(chosen)) comparisons[k] = pair?.map(add) ?? null;
  const anchor = archived(original);
  comparisons.archive = free ? [archived(free),anchor] : null;
  for (const state of states) {
    Object.assign(state,await continuation(root,prefixes[state.prefix].moves,budget));
  }
  const counts = Object.fromEntries(["take","hold","other"].map(k=>[k,options.filter(x=>x.kind===k).length]));
  return {...job,other,counts,expanded,merged,anchor,comparisons,prefixes,states};
}

module.exports = {enumerate,pairs,continuation,evaluate,replay,reorder};
