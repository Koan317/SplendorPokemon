// Estimate the score race from visible purchases and evolutions only.
const RACE_FEATURES = [...VALUE_FEATURES, "leadOverReach", "leadAtFinish", "discountLead",
  "discountsWithTime", "scoreUnderDeadline", "readyReserveUnderDeadline", "securedNextCapture"];

function publicSurvival(rivals, removed) {
  const survival = new Map();
  for (const rival of rivals) {
    const remaining = rival.options.filter(option => option.card !== removed);
    if (!remaining.length) continue;
    const best = remaining.filter(option => option.gain === remaining[0].gain);
    for (const {card} of best) survival.set(card,(survival.get(card) ?? 1)*(1-1/best.length));
  }
  return survival;
}

function nextCaptureValue(self, observation, market, survival, action, target) {
  const player = {...self,tokens:self.tokens.slice(),hand:self.hand.slice()};
  const capture = action.type === "buy" || action.type === "evolve";
  if (capture) {
    const base = action.type === "evolve" ? self.hand.find(c => c.id === action.baseId) : null;
    const payment = base ? calculateEvolutionPayment(self,base) : calculateCardPayment(self,target);
    payment.spentTokens.forEach((v,c) => player.tokens[c] -= v);
    if (base) player.hand.splice(player.hand.indexOf(base),1);
    player.hand.push(target);
  } else if (action.colors) {
    for (const c of action.colors) player.tokens[c] += action.type === "take2" ? 2 : 1;
  } else if (action.counts) {
    action.counts.forEach((v,c) => player.tokens[c] -= v);
  } else if (["reserve","reserveMaster"].includes(action.type) && observation.tokenPool[5] > 0) {
    player.tokens[5]++;
  }
  // A reserved card is secured. A public target may be taken before our next turn.
  let best = 0;
  for (const card of [...market, ...self.reserved]) {
    if (capture && card === target || !canAfford(player,card)) continue;
    const secured = self.reserved.includes(card) || action.type === "reserve" && card === target;
    const availability = secured ? 1 : (survival.get(card) ?? 1);
    best = Math.max(best, availability*(card.point + (card.reward?.number || 0)));
  }
  return best/6;
}

function publicRivalOptions(player, market) {
  const options = [];
  for (const card of [...market, ...player.reserved]) {
    let gain = canAfford(player, card) ? card.point : 0;
    const base = player.hand.find(c => c.evolution?.name === card.name && canAffordEvolution(player,c));
    if (base) gain = Math.max(gain, card.point-base.point);
    if (gain > 0) options.push({card, gain});
  }
  options.sort((a,b) => b.gain-a.gain);
  return {player, options};
}

function raceActionRows(input) {
  if (input.difficulty !== 2) throw new RangeError("Expected L3 observation");
  const o = input.observation;
  const self = o.players.find(p => p.isSelf);
  const market = Object.values(o.market).flat().filter(Boolean);
  const rivals = o.players.filter(p => !p.isSelf).map(p => publicRivalOptions(p,market));
  const rows = valueActionRows(input);
  const survivalByRemoved = new Map();
  return rows.map((row,i) => {
    const action = input.actions[i];
    const removed = action.source === "market" ? o.market[action.level][action.slot] : null;
    const points = row.x[4]*18;
    const closing = Boolean(row.x[10]);
    let strongest = 0;
    for (const {player, options} of rivals) {
      // Earlier seats have already taken their last turn once the final round starts.
      const option = options[0]?.card === removed ? options[1] : options[0];
      const nextGain = closing && player.index < o.seat ? 0 : (option?.gain || 0);
      strongest = Math.max(strongest, player.trophies + nextGain);
    }
    const lead = (points-strongest)/18;
    const urgency = Math.min(1, Math.max(self.trophies,strongest)/18);
    const target = action.source === "reserved" ? self.reserved[action.slot] : removed;
    if (!survivalByRemoved.has(removed)) survivalByRemoved.set(removed,publicSurvival(rivals,removed));
    return {id: row.id, x: [...row.x, lead, closing ? Math.sign(lead) : 0, row.x[5]-row.x[14],
      row.x[5]*(1-urgency), row.x[4]*urgency, row.x[11]*urgency,
      nextCaptureValue(self,o,market,survivalByRemoved.get(removed),action,target)]};
  });
}

function createTrainedScorer(model, difficulty) {
  if (model?.version !== 2) return createValueScorer(model, difficulty);
  if (difficulty !== 2 || model.difficulty !== 2 || JSON.stringify(model.features) !== JSON.stringify(RACE_FEATURES) ||
      !Array.isArray(model.weights) || model.weights.length !== RACE_FEATURES.length || !model.weights.every(Number.isFinite)) {
    throw new RangeError("Incompatible value model for L3");
  }
  const weights = model.weights.slice();
  return input => raceActionRows(input).map(row => ({id: row.id, value: valueProbability(weights,row.x)}));
}
