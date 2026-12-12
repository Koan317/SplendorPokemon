const {costVector,gap} = require("../shallow-rules/policy.cjs");
const {points} = require("../development-path/search.cjs");

const zero = ()=>[0,0,0,0,0,0];
const sum = a=>a.reduce((s,n)=>s+n,0);
const cost = card=>costVector(card.cost);
function bonus(hand) {
  const b = zero();
  for (const {reward:r} of hand) if (r) b[r.ball_color]+=r.number;
  return b;
}

// Two predeclared selectors using only the market before either player moves.
function opening(market) {
  const targets = market[1].filter(Boolean).map(card=>{
    const discount = bonus([card]);
    let demand = 0;
    for (const other of Object.values(market).flat()) {
      if (!other || other.id===card.id) continue;
      const need = cost(other);
      demand+=sum(need)-gap(need,zero(),discount);
    }
    return {id:card.id,name:card.name,price:sum(cost(card)),reward:card.reward,demand,points:card.point};
  });
  const cheap = targets.slice().sort((a,b)=>a.price-b.price)[0];
  const useful = targets.slice().sort((a,b)=>b.demand-a.demand || a.price-b.price)[0];
  return {targets,cheap:cheap.id,useful:useful.id};
}

// Relaxed point-cover problem. Reduce each price by reusable discounts, pool
// one-use tokens ONCE, and retain a bounded set of color profiles per score.
// The forward engine alone decides whether an evolution/payment is legal.
function reverse(board,seat,keep=5) {
  const player = board.players[seat], discounts = bonus(player.hand);
  const need = 18-points(board,seat);
  const visible = [...player.reserved,...Object.values(board.market.slotsByLevel).flat().filter(Boolean)];
  const empty = {gain:0,items:[],bill:zero(),shortage:0,effort:0};
  if (need<=0) return empty;
  let groups = new Map([[0,[empty]]]);
  for (const card of visible) {
    const offers = [{gain:card.point,price:cost(card),base:null}];
    for (const base of player.hand) {
      if (base.evolution?.name===card.name) {
        offers.push({gain:card.point-base.point,price:costVector([base.evolution.cost]),base:base.id});
      }
    }
    const next = new Map([...groups].map(([n,g])=>[n,g.slice()]));
    for (const [score,plans] of groups) {
      if (score===need) continue;
      for (const {gain,price,base} of offers) {
        if (gain<=0) continue;
        const bucket = Math.min(need,score+gain);
        if (!next.has(bucket)) next.set(bucket,[]);
        for (const plan of plans) {
          if (base && plan.items.some(x=>x.base===base)) continue;
          const bill = plan.bill.map((v,i)=>v+Math.max(0,price[i]-discounts[i]));
          const items = [...plan.items,{id:card.id,name:card.name,gain,price,base}];
          const shortage = gap(bill,player.tokens,zero());
          const effort = shortage+3*items.filter(x=>!x.base).length+items.filter(x=>x.base).length;
          next.get(bucket).push({gain:plan.gain+gain,items,bill,shortage,effort});
        }
      }
    }
    for (const plans of next.values()) {
      plans.sort((a,b)=>a.effort-b.effort || a.shortage-b.shortage || b.gain-a.gain);
      plans.length = Math.min(keep,plans.length);
    }
    groups = next;
  }
  return groups.get(need)?.[0] ?? null;
}

// Only award progress for the intended card and acquisition method. A mistaken
// relaxed plan never makes other legal actions unavailable.
function guidance(plan,p,b,progress) {
  let best = 0;
  for (const item of plan.items) {
    if (item.base && !p.hand.some(c=>c.id===item.base)) continue;
    if (p.hand.some(c=>c.id===item.id)) continue;
    best = Math.max(best,item.gain/(1+gap(item.price,p.tokens,b)));
  }
  return progress+best;
}

module.exports = {bonus,cost,opening,reverse,guidance};
