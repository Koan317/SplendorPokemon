const sim = require("../game.simulation.cjs");
const {createTeacher} = require("./l6-search.cjs");

const opening = Object.freeze({lastRound:4, preview:2});

// Price the first capture; the engine remains the authority on legal payment and token takes.
function targetValue(card, player, outlook, rivals, exposed) {
  const missing = sim.costDeficit(card,player);
  const colored = missing.slice(0,5);
  const shortfall = Math.max(0,colored.reduce((a,b)=>a+b,0) + missing[5] - player.tokens[5]);
  const bottleneck = Math.max(0,...colored.map(n=>n-player.tokens[5]));
  const turns = Math.max(Math.ceil(shortfall/3),Math.ceil(bottleneck/2));
  const demand = outlook.filter(other=>other.id!==card.id &&
    other.cost.some(c=>c.ball_color===card.reward?.ball_color && c.number>0)).length;
  const contested = exposed && rivals.some(rival=>sim.canAfford(rival,card));
  return card.point + (card.reward?.number || 0) + 0.1*demand - 2*turns - 0.3*shortfall - Number(contested);
}

function openingPlan(game, preview = opening.preview) {
  if (!Number.isInteger(preview) || preview < 0 || preview > opening.preview) throw new RangeError("Invalid opening preview");
  const seat = game.currentPlayerIndex, player = game.players[seat];
  if (game.victoryResolved || game.turn>opening.lastRound || player.hand.length ||
      game.perTurn.primaryAction || game.perTurn.returning) return null;
  const market = game.market.slotsByLevel[1].filter(Boolean);
  const reserved = player.reserved.filter(c=>c.level===1);
  const visible = [...reserved,...market];
  if (!visible.length) return null;
  const upcoming = preview > 0 ? game.decks.lv1.slice(-preview).reverse() : [];
  const outlook = [...visible,...upcoming], rivals = game.players.filter((_,i)=>i!==seat);
  const actions = sim.enumerateActions(game);
  const buys = actions.filter(a=>a.type==="buy" && visible.some(c=>c.id===a.cardId));
  const takes = actions.filter(a=>a.type==="take2" || a.type==="take3");
  let best;
  for (const action of buys.length ? buys : takes) {
    const tokens = player.tokens.slice();
    for (const c of action.colors || []) tokens[c] += action.type==="take2" ? 2 : 1;
    const after = {...player,tokens};
    const values = new Map(outlook.map(card=>[card.id,
      targetValue(card,after,outlook,rivals,market.includes(card))]));
    for (const target of visible) {
      if (action.type==="buy" && target.id!==action.cardId) continue;
      // If a rival removes this market card, exactly one known top card enters its slot.
      const alternatives = visible.filter(card=>card.id!==target.id);
      if (market.includes(target) && upcoming.length) alternatives.push(upcoming[0]);
      alternatives.sort((a,b)=>values.get(b.id)-values.get(a.id));
      const backup = alternatives[0];
      const value = values.get(target.id) + 0.35*(backup ? values.get(backup.id) : 0);
      if (!best || value>best.value) best = {id:action.id,value,target:target.id,
        backup:backup?.id ?? null, preview:upcoming.map(card=>card.id)};
    }
  }
  return best ?? null;
}

function createOpeningTeacher(model,trace,preview = opening.preview) {
  const fixed = createTeacher(model,4);
  return game => {
    const plan = openingPlan(game,preview);
    if (!plan) return fixed(game);
    trace?.(plan);
    return plan.id;
  };
}
module.exports = {opening,openingPlan,createOpeningTeacher};
