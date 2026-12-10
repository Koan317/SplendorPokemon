const sim = require("../../game.simulation.cjs");
const {stateFeatures} = require("../l6-search.cjs");

const colors = Array.from({length:6}, (_, i) => i);
const targetNames = ["present", "gain", "distance", ...colors.map(c => "need" + c)];
const names = {
  base: Array.from(sim.threatFeatureNames),
  color: ["tokens", "discount", "supply"].flatMap(k => colors.map(c => k + c)),
  gap: ["capture", "evolution"].flatMap(k => targetNames.map(v => k + "." + v)),
  action: ["buy", "evolve"].flatMap(k => ["count", "maxGain", "twoPlus"].map(v => k + "." + v))
};
const arms = {};
for (let mask = 0; mask < 8; mask++) {
  const groups = ["base", ...["color", "gap", "action"].filter((_, bit) => mask & (1 << bit))];
  arms[groups.join("+")] = groups;
}

// Keep ordinary-colour shortages before allocating a shared wild pool. The sixth
// entry reserves explicit purple costs; distance counts wildcard capacity only once.
function target(cost, gain, player, bonus) {
  const needs = colors.map(() => 0);
  for (const {ball_color, number} of cost) needs[ball_color] += number;
  const gaps = needs.slice(0,5).map((v,c) => Math.max(0,v-player.tokens[c]-bonus[c]));
  const wild = player.tokens[5]+bonus[5];
  const distance = Math.max(0, gaps.reduce((a,b) => a+b,needs[5])-wild);
  return [1,gain,distance,...gaps,Math.max(0,needs[5]-wild)];
}
function preferred(a,b) {
  if (!a || b[2]<a[2] || (a[2]===b[2] && b[1]>a[1])) return b;
  return a;
}
function encode(board,seat,groups=Object.keys(names)) {
  // Whitelist the public state: no deck, random seed, winner label or future event.
  const {players,market,tokenPool,turn,currentPlayerIndex,perTurn,endTriggered,victoryResolved} = board;
  const view = {players,market,tokenPool,turn,currentPlayerIndex,perTurn,endTriggered,victoryResolved};
  const player = players[seat], result = {base:Array.from(stateFeatures(view,seat))};
  if (groups.includes("color") || groups.includes("gap")) {
    const bonus = colors.map(() => 0);
    for (const card of player.hand) {
      if (card?.reward && colors.includes(card.reward.ball_color)) bonus[card.reward.ball_color] += card.reward.number;
    }
    if (groups.includes("color")) result.color = [...player.tokens,...bonus,...tokenPool];
    if (groups.includes("gap")) {
      let capture, evolution;
      for (const card of [...player.reserved,...Object.values(market.slotsByLevel).flat()].filter(Boolean)) {
        capture = preferred(capture,target(card.cost,card.point,player,bonus));
        let route;
        for (const base of player.hand) {
          if (base.evolution?.name !== card.name || !base.evolution.cost) continue;
          const option = target([base.evolution.cost],card.point-base.point,player,bonus);
          route = preferred(route,option);
          if (option[2]===0) { route=option; break; } // engine chooses the first payable base
        }
        if (route) evolution = preferred(evolution,route);
      }
      result.gap = [...(capture || targetNames.map(() => 0)),...(evolution || targetNames.map(() => 0))];
    }
  }
  if (groups.includes("action")) {
    const legal = currentPlayerIndex===seat ? sim.enumerateActions(view) : [];
    result.action = ["buy","evolve"].flatMap(type => {
      const gains = legal.filter(a => a.type===type).map(a => {
        const card = a.source==="market" ? market.slotsByLevel[a.level][a.slot] : player.reserved[a.slot];
        const base = type==="evolve" ? player.hand.find(c => c.id===a.baseId) : null;
        return card.point-(base?.point || 0);
      });
      return [gains.length,gains.length ? Math.max(...gains) : 0,gains.filter(v => v>=2).length];
    });
  }
  return result;
}
module.exports = {encode,target,names,arms};
