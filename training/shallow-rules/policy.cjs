const sim = require("../../game.simulation.cjs");
const vm = require("node:vm");
const fs = require("node:fs");

// Use the original pure payment helpers without changing the fingerprinted replay entry point.
const payments = vm.createContext({});
for (const name of ["constants","rules"]) {
  const file = require.resolve("../../game."+name+".js");
  vm.runInContext(fs.readFileSync(file,"utf8"),payments,{filename:file});
}

const vision = {R1:0, R2:1, R3:1, R4:2};
const total = values => values.reduce((a,b) => a+b,0);

function compare(a,b) {
  for (let i=0;i<a.length;i++) if (a[i] !== b[i]) return a[i]-b[i];
  return 0;
}

function costVector(items) {
  const cost = [0,0,0,0,0,0];
  for (const {ball_color,number} of items) cost[ball_color] += number;
  return cost;
}

// Purple pays its own cost and then any missing colors. A missing unit is one ball.
function gap(cost,tokens,bonus) {
  let required = cost[5];
  for (let c=0;c<5;c++) required += Math.max(0,cost[c]-tokens[c]-bonus[c]);
  return Math.max(0,required-tokens[5]-bonus[5]);
}

function rivalGain(card, player) {
  let points = sim.canAfford(player,card) ? card.point : -1;
  const base = player.hand.find(b => b.evolution?.name === card.name &&
    sim.canAfford(player,{cost:[b.evolution.cost]}));
  if (base) points = Math.max(points,card.point-base.point);
  return points;
}

function scoreActions(rule,input) {
  const {observation:o,actions} = input;
  const self = o.players.find(p => p.isSelf), bonus = payments.rewardBonusesOfPlayer(self);
  const market = Object.values(o.market).flat().filter(Boolean);
  const cards = [...self.reserved,...market];
  const targets = [];
  for (const card of cards) {
    targets.push({card,cost:costVector(card.cost),points:card.point});
    for (const base of self.hand.filter(b => b.evolution?.name === card.name)) {
      targets.push({card,cost:costVector([base.evolution.cost]),points:card.point-base.point});
    }
  }
  const enhanced = rule !== "R2";
  function score(a) {
    const card = a.source === "reserved" ? self.reserved[a.slot] : o.market[a.level]?.[a.slot];
    let target = card?.id ?? null, own;
    if (a.type === "buy" || a.type === "evolve") {
      const base = self.hand.find(b => b.id === a.baseId);
      const payment = base ? payments.calculateEvolutionPayment(self,base) : payments.calculateCardPayment(self,card);
      const spent = total(payment.spentTokens), points = card.point-(base?.point ?? 0);
      const discount = [...bonus];
      if (base?.reward) discount[base.reward.ball_color] -= base.reward.number;
      if (card.reward) discount[card.reward.ball_color] += card.reward.number;
      const growth = targets.filter(t => t.card.id !== card.id).reduce((n,t) =>
        n + gap(t.cost,self.tokens,bonus) - gap(t.cost,self.tokens,discount),0);
      own = [3,enhanced ? points : 0,enhanced ? growth : 0,-spent,Number(a.type === "evolve")];
    } else if (a.type === "end" || a.type === "skip") {
      own = [0,0,0,0,0];
    } else {
      const tokens = [...self.tokens];
      for (const c of a.colors || []) tokens[c] += a.type === "take2" ? 2 : 1;
      if (a.counts) a.counts.forEach((v,c) => tokens[c] -= v);
      if (a.type.startsWith("reserve") && o.tokenPool[5]>0) tokens[5]++;
      let best;
      for (const t of targets) {
        if (a.type === "reserve" && card.id !== t.card.id) continue;
        const before = gap(t.cost,self.tokens,bonus), after = gap(t.cost,tokens,bonus);
        const progress = before-after;
        // Prefer useful gains, then near targets. A reserve must justify the occupied slot.
        const utility = (enhanced ? t.points : 0) - after;
        const key = [1,progress,utility,enhanced ? -Math.max(0,total(tokens)-10) : 0,
          enhanced && a.type === "reserve" ? -1 : 0];
        if (!best || compare(key,best)>0) {best=key;target=t.card.id;}
      }
      own = best ?? [1,0,0,0,0];
    }
    let competition = 0;
    if (rule === "R4" && a.source === "market") {
      for (const p of o.players.filter(p => !p.isSelf)) {
        const gain = rivalGain(card,p);
        if (gain < 0) continue;
        const alternative = Math.max(-1,...p.reserved.map(c => rivalGain(c,p)));
        competition = Math.max(competition,1+Math.max(0,gain-alternative));
      }
    }
    return {id:a.id,rule,reason:a.type,target,own,competition};
  }
  return Array.from(actions,score);
}

async function pickRule(rule,input) {
  if (input.difficulty !== vision[rule]) throw Error("Unexpected rule observation");
  if (rule === "R1") {
    const {action,ruleId} = await sim.decideGameAction(input);
    return {id:action.id,rule,reason:ruleId,target:action.cardId ?? null,own:[],competition:0};
  }
  return scoreActions(rule,input).reduce((a,b) => {
    const order = compare(b.own,a.own);
    return order>0 || (order===0 && b.competition>a.competition) ? b : a;
  });
}
module.exports = {vision,pickRule,scoreActions,gap,costVector};
