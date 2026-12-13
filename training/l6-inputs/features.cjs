// Double-player offline experiment. The original 17 inputs remain a strict prefix.
const assert = require("node:assert/strict");
const sim = require("../../game.simulation.cjs");
const {stateFeatures} = require("../l6-search.cjs");
const {initial} = require("../l6-routes/learning.cjs");

const colors = ["poke","heal","great","quick","ultra"];
const zones = ["market","reserved"];
const names = Object.freeze([...sim.threatFeatureNames,"other.wild",
  ...["self","other"].flatMap(side=>[
    ...colors.map(c=>side+".held."+c),
    ...colors.map(c=>side+".demand."+c),
    ...zones.flatMap(z=>["ready","readyBest","oneAway","oneAwayBest"].map(k=>side+"."+z+"."+k))
  ])]);

function resources(player) {
  const available = [...player.tokens];
  for (const card of player.hand) {
    const reward = card?.reward;
    if (reward && reward.ball_color>=0 && reward.ball_color<6) {
      available[reward.ball_color]+=Number(reward.number)||0;
    }
  }
  return available;
}

// Reserve mandatory master costs first. Any ordinary color still short can
// reduce the gap by at most min(its shortfall, the remaining ordinary gap).
function shortage(card,available) {
  const need = [0,0,0,0,0,0];
  for (const c of card.cost) need[c.ball_color]+=c.number;
  const wild = available[5]-need[5];
  let gap = -Math.max(0,wild);
  for (let i=0;i<5;i++) {
    need[i] = Math.max(0,need[i]-available[i]);
    gap+=need[i];
  }
  gap = Math.max(0,gap);
  return {distance:gap+Math.max(0,-wild),demand:need.slice(0,5).map(n=>Math.min(n,gap))};
}

function sideFeatures(player,market) {
  const available = resources(player), demand = [0,0,0,0,0], zonesStats = [];
  for (const [cards,capacity] of [[market,14],[player.reserved,3]]) {
    let ready = 0, readyBest = 0, oneAway = 0, oneAwayBest = 0;
    for (const card of cards) {
      if (!card) continue;
      const pay = shortage(card,available);
      if (pay.distance===0) {
        ready++;
        readyBest = Math.max(readyBest,card.point);
      } else {
        for (let i=0;i<5;i++) demand[i]+=pay.demand[i];
        if (pay.distance===1) {
          oneAway++;
          oneAwayBest = Math.max(oneAwayBest,card.point);
        }
      }
    }
    zonesStats.push(ready/capacity,readyBest/5,oneAway/capacity,oneAwayBest/5);
  }
  return [...player.tokens.slice(0,5).map(n=>n/5),...demand.map(n=>n/50),...zonesStats];
}

function features(board,seat) {
  assert.ok(board.players.length===2 && (seat===0 || seat===1));
  const self = board.players[seat], other = board.players[1-seat];
  const market = Object.values(board.market.slotsByLevel).flat();
  const x = [...stateFeatures(board,seat),other.tokens[5]/5,
    ...sideFeatures(self,market),...sideFeatures(other,market)];
  assert.ok(x.length===names.length && x.every(Number.isFinite));
  return x;
}

function expandedInitial() {
  const model = initial();
  model.value.push(...Array(names.length-model.value.length).fill(0));
  return model;
}
module.exports = {names,features,expandedInitial,resources,shortage};
