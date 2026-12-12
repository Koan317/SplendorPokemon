const sim = require("../../game.simulation.cjs");
const {bonus,cost} = require("../path-study/targets.cjs");
const {gap} = require("../shallow-rules/policy.cjs");

const sum = a=>a.reduce((s,n)=>s+n,0);

// The current supply and target must be real. Only project payment if the
// target survives until the next turn. No opponent action or refill is read.
function variants(input,prices,target,id) {
  const o = input.observation, p = o.players[o.seat];
  const base = input.actions.find(a=>a.id===id);
  if (!base?.colors || p.hand.length || o.turn>=6 ||
      ![...p.reserved,...o.market[1]].some(c=>c?.id===target)) return null;
  const board = sim.publicCounterfactualBoard({...input,difficulty:3});
  const options = [];
  for (const a of input.actions) {
    if (a.type!==base.type || a.colors.length!==base.colors.length) continue;
    const view = sim.simulateGameAction(board,a.id);
    const player = view.players[o.seat];
    if (sum(player.tokens)>10) continue;
    view.perTurn = {primaryAction:null,evolved:false};
    const buy = sim.enumerateActions(view).find(b=>b.type==="buy" && b.cardId===target);
    if (!buy) continue;
    sim.applyGameAction(view,buy.id);
    const left = Array.from(player.tokens), discounts = bonus(player.hand);
    const fit = sum(prices.map(price=>gap(price,[0,0,0,0,0,0],discounts)-gap(price,left,discounts)));
    options.push({id:a.id,left,fit});
  }
  const original = options.find(a=>a.id===id);
  if (!original) return null;
  const matched = options.filter(a=>sum(a.left)===sum(original.left));
  // Original wins ties. If it is not optimal, keep the first legal optimum.
  const high = matched.reduce((x,a)=>a.fit>x.fit?a:x,original);
  const low = matched.reduce((x,a)=>a.fit<x.fit?a:x,original);
  return {turn:o.turn,matched,base:id,high:high.id,low:low.id};
}

function initialPrices(market,target) {
  return Object.values(market).flat().filter(c=>c && c.id!==target).map(cost);
}
module.exports = {variants,initialPrices};
