const assert = require("node:assert/strict");
const {isMainThread,parentPort} = require("node:worker_threads");
const sim = require("../../game.simulation.cjs");
const {advance,points} = require("../development-path/search.cjs");
const {pickRule,gap} = require("../shallow-rules/policy.cjs");
const {decide} = require("../same-turn/policy.cjs");
const {baseline} = require("../l6-pilot.cjs");
const {opening,reverse,cost,bonus} = require("./targets.cjs");
const {search,trace} = require("./search.cjs");

async function reference(root,turns) {
  let board = root, mid = null;
  const seat = root.currentPlayerIndex, moves = [];
  while (points(board,seat)<18 && board.turn-root.turn<turns) {
    const p = board.perTurn;
    if (!mid && !p.primaryAction && !p.evolved && !p.returning &&
        points(board,seat)>=6 && points(board,seat)<12) {
      mid = {board,prefix:moves.slice()};
    }
    const {id} = await decide(sim.prepareDecision(board,2).input);
    moves.push(id);
    board = advance(board,id);
  }
  return {mid,reference:trace(root,moves)};
}

async function middle(root,budget) {
  const {mid,reference:line} = await reference(root,budget.referenceTurns);
  if (!mid) return {reference:line,missing:true};
  const board = mid.board, seat = board.currentPlayerIndex;
  const plan = reverse(board,seat);
  const base = search(board,budget);
  const guided = plan ? search(board,budget,{plan}) : base;
  const realized = plan?.items.filter(t=>guided.acquisitions.some(a=>a.id===t.id && a.base===t.base)) ?? [];
  return {reference:line,missing:false,prefix:mid.prefix,turn:board.turn,trophies:points(board,seat),
    plan,realized:realized.map(t=>t.id),base,guided};
}

// Public-only opening test. Choose at setup, before seat zero acts. If the
// target disappears, return to R4+ without reading the deck or the solo search.
async function choose(input,target) {
  const o = input.observation, p = o.players.find(p=>p.isSelf);
  const card = [...p.reserved,...o.market[1]].find(c=>c?.id===target);
  if (!target || !card || p.hand.length || o.turn>6 || o.perTurn.primaryAction || o.perTurn.returning) {
    return (await decide(input)).id;
  }
  const buy = input.actions.find(a=>a.type==="buy" && a.cardId===target);
  if (buy) return buy.id;
  const candidates = input.actions.filter(a=>a.colors || (a.type==="reserve" && a.cardId===target));
  if (!candidates.length) return (await decide(input)).id;
  const discounts = bonus(p.hand), price = cost(card);
  const remaining = candidates.map(a=>{
    const tokens = p.tokens.slice();
    for (const c of a.colors??[]) tokens[c]+=a.type==="take2"?2:1;
    if (a.type==="reserve" && o.tokenPool[5]>0) tokens[5]++;
    return gap(price,tokens,discounts);
  });
  const best = Math.min(...remaining);
  const actions = candidates.filter((a,i)=>remaining[i]===best);
  return (await pickRule("R4",{...input,actions})).id;
}

async function duel(seed,seat,target) {
  const b = sim.createSimulation(2,seed), moves = [];
  let first = null, stolen = null, reached = null;
  while (!b.victoryResolved && moves.length<600) {
    const mine = b.currentPlayerIndex===seat;
    const id = mine ? await choose(sim.prepareDecision(b,2).input,target) : baseline(b);
    const e = sim.applyGameAction(b,id);
    moves.push(id);
    if (!mine && target && !first && e.turn<=6 && e.cardId===target && !stolen) {
      stolen = {turn:e.turn,type:e.type};
    }
    if (mine && !first && e.type==="buy") first = {id:e.cardId,turn:e.turn};
    if (!reached && points(b,seat)>=18) reached = e.turn;
  }
  assert.ok(b.victoryResolved,"No official winner in 600 actions");
  const replay = sim.createSimulation(2,seed);
  for (const id of moves) sim.applyGameAction(replay,id);
  const winner = sim.rankPlayers(b)[0].index;
  assert.ok(replay.victoryResolved);
  assert.equal(sim.rankPlayers(replay)[0].index,winner);
  return {target,first,stolen,reached,moves,winner};
}

async function evaluate({job,budget}) {
  const b = sim.createSimulation(2,job.seed);
  const goals = opening(b.market.slotsByLevel);
  if (job.split==="opening") {
    const target = job.slot===null ? null : goals.targets[job.slot].id;
    return {...job,goals,target,route:search(b,budget,{target})};
  }
  if (job.split==="middle") return {...job,...await middle(b,budget)};
  assert.equal(job.split,"duels");
  const games = {};
  for (const target of new Set([null,goals.cheap,goals.useful])) {
    games[target??"free"] = await duel(job.seed,job.seat,target);
  }
  return {...job,cheap:goals.cheap,useful:goals.useful,games};
}
if (!isMainThread && require.main===module) parentPort.on("message",async task=>{
  try { parentPort.postMessage({row:await evaluate(task)}); }
  catch (error) { parentPort.postMessage({error:error.stack}); }
});
module.exports = {evaluate,choose,duel};
