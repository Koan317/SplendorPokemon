// Features of a legal action's visible consequences. No hidden refill is predicted here.
const VALUE_FEATURES = [
  "bias", "players", "round", "seat", "trophies", "discounts", "tokens", "wild",
  "bestReachableValue", "reserveSpace", "endTriggered",
  "reservedTargetValue", "tokenOverflow", "opponentTrophies", "opponentDiscounts",
  "opponentReserveValue", "recentOpponentCaptures", "pointsUnderPressure", "contestedTarget",
];

function valueActionRows(input) {
  if (input.version !== 1 || ![1, 2].includes(input.difficulty)) throw new RangeError("Unsupported value model input");
  const o = input.observation;
  const self = o.players.find(p => p.isSelf);
  const market = Object.values(o.market).flat().filter(Boolean);
  const targets = [...market, ...self.reserved];
  const discounts = rewardBonusesOfPlayer(self);
  const opponents = o.players.filter(p => !p.isSelf);
  const contested = new Set(market.filter(card => opponents.some(p => canAfford(p, card))));
  const captures = (o.history || []).slice(-2 * o.playerCount).filter(event =>
    event.seat !== o.seat && ["buy", "evolve"].includes(event.type)).length;
  const opposition = [
    Math.max(0, ...opponents.map(p => p.trophies)) / 18,
    Math.max(0, ...opponents.map(p => rewardBonusesOfPlayer(p).reduce((a,b) => a+b, 0))) / 10,
    Math.max(0, ...opponents.flatMap(p => p.reserved.map(card => card.point))) / 5,
    captures / o.playerCount,
  ];
  return input.actions.map(action => {
    const target = action.source === "reserved" ? self.reserved[action.slot] : o.market[action.level]?.[action.slot];
    const base = action.type === "evolve" ? self.hand.find(c => c.id === action.baseId) : null;
    const capture = action.type === "buy" || action.type === "evolve";
    const tokens = self.tokens.slice();
    const bonus = discounts.slice();
    let points = self.trophies;
    let reserveSpace = 3 - self.reserved.length;
    if (capture) {
      const payment = base ? calculateEvolutionPayment(self, base) : calculateCardPayment(self, target);
      payment.spentTokens.forEach((v, color) => tokens[color] -= v);
      points += target.point - (base?.point || 0);
      if (base?.reward) bonus[base.reward.ball_color] -= base.reward.number;
      if (target.reward) bonus[target.reward.ball_color] += target.reward.number;
      if (action.source === "reserved") reserveSpace++;
    } else if (action.type === "reserve" || action.type === "reserveMaster") {
      if (o.tokenPool[5] > 0) tokens[5]++;
      if (target) reserveSpace--;
    } else if (action.colors) {
      action.colors.forEach(color => tokens[color] += action.type === "take2" ? 2 : 1);
    } else if (action.counts) {
      action.counts.forEach((v, color) => tokens[color] -= v);
    }
    // Discount the value of visible targets by the number of missing balls.
    let best = 0, reservedValue = 0;
    for (const card of targets) {
      if (capture && card === target) continue;
      let shortage = 0;
      for (const cost of card.cost) {
        const c = cost.ball_color;
        shortage += c === 5 ? cost.number : Math.max(0, cost.number - tokens[c] - bonus[c]);
      }
      shortage = Math.max(0, shortage - tokens[5] - bonus[5]);
      const reachable = (1 + card.point) / (1 + shortage);
      best = Math.max(best, reachable);
      if (self.reserved.includes(card) || (action.type === "reserve" && card === target)) {
        reservedValue = Math.max(reservedValue, reachable);
      }
    }
    return { id: action.id, x: [1, (o.playerCount-2)/2, o.turn/30, o.seat/(o.playerCount-1),
      points/18, bonus.reduce((a,b) => a+b, 0)/10, tokens.reduce((a,b) => a+b, 0)/10,
      tokens[5]/5, best/5, reserveSpace/3, Number(o.endTriggered || points >= 18), reservedValue/5,
      Math.max(0, tokens.reduce((a,b) => a+b, 0)-10)/3, ...opposition,
      points/18 * opposition[0], contested.has(target) ? target.point/5 : 0] };
  });
}

function valueProbability(weights, x) {
  return 1 / (1 + Math.exp(-weights.reduce((sum, w, i) => sum + w*x[i], 0)));
}

function createValueScorer(model, difficulty) {
  if (![1,2].includes(difficulty) || model?.version !== 1 || model.difficulty !== difficulty ||
      JSON.stringify(model.features) !== JSON.stringify(VALUE_FEATURES) ||
      !Array.isArray(model.weights) || model.weights.length !== VALUE_FEATURES.length ||
      !model.weights.every(Number.isFinite)) throw new RangeError("Incompatible value model");
  const weights = model.weights.slice();
  return input => {
    if (input.difficulty !== difficulty) throw new RangeError("Incompatible policy visibility");
    return valueActionRows(input).map(row => ({ id: row.id, value: valueProbability(weights, row.x) }));
  };
}
