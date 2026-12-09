// One-step public counterfactuals for L4. Unknown refills contribute no named card.
const THREAT_FEATURES = ["bias","players","seat","round","active","points","pointsLead","discounts",
  "discountLead","tokens","wild","readyPoints","reachableValue","reserveSpace","closing","ranking","underCards"];

function publicCounterfactualBoard(input) {
  const o = input.observation;
  if (input.difficulty !== 3 || o.players.length !== o.playerCount ||
      o.players.some((p,i) => p.index !== i)) throw new RangeError("Incomplete L4 observation");
  return {players:o.players,tokenPool:o.tokenPool,market:{slotsByLevel:o.market},decks:{},
    turn:o.turn,currentPlayerIndex:o.seat,perTurn:o.perTurn,endTriggered:o.endTriggered,
    endTriggerTurn:o.endTriggerTurn,victoryResolved:o.terminal};
}

function threatFeatures(board, seat, ranked) {
  const player = board.players[seat];
  const own = ranked.find(r => r.index === seat);
  const others = ranked.filter(r => r.index !== seat);
  const bonus = rewardBonusesOfPlayer(player);
  const totalBonus = bonus.reduce((a,b) => a+b,0);
  const otherBonus = Math.max(...others.map(r => rewardBonusesOfPlayer(r.player).reduce((a,b) => a+b,0)));
  const market = Object.values(board.market.slotsByLevel).flat().filter(Boolean);
  const ready = publicRivalOptions(player,market).options[0]?.gain || 0;
  let opportunity = 0;
  for (const card of [...market,...player.reserved]) {
    let shortage = 0, unavailable = 0;
    for (const cost of card.cost) {
      const c = cost.ball_color;
      if (c === 5) { shortage += cost.number; continue; }
      const missing = Math.max(0,cost.number-bonus[c]-player.tokens[c]);
      shortage += missing;
      unavailable += Math.max(0,missing-board.tokenPool[c]);
    }
    const wild = player.tokens[5]+bonus[5];
    const distance = Math.max(0,shortage-wild)+Math.max(0,unavailable-wild);
    opportunity = Math.max(opportunity,(1+card.point)/(1+distance));
  }
  const n = board.players.length;
  return [1,(n-2)/2,seat/(n-1),board.turn/30,Number(seat === board.currentPlayerIndex),own.trophies/18,
    (own.trophies-others[0].trophies)/18,totalBonus/10,(totalBonus-otherBonus)/10,
    totalTokensOfPlayer(player)/10,player.tokens[5]/5,ready/5,opportunity/5,(3-player.reserved.length)/3,
    Number(board.endTriggered),ranked.indexOf(own)/(n-1),own.penalty/5];
}

function selectThreat(board, actingSeat, estimate) {
  const ranked = rankPlayers(board);
  let target = null;
  for (const row of ranked) {
    if (row.index === actingSeat) continue;
    const probability = estimate(board,row.index,ranked);
    if (!Number.isFinite(probability) || probability < 0 || probability > 1) return null;
    // The strict comparison retains formal game ranking on an exact probability tie.
    if (!target || probability > target.probability) target = {seat:row.index,probability};
  }
  return target;
}

function scoreInterference(input, ownScores, estimate, trace, minimumGain = 0) {
  if (!input.actions.length || !Array.isArray(ownScores) || ownScores.length !== input.actions.length ||
    ownScores.some((s,i) => s?.id !== input.actions[i].id || !Number.isFinite(s.value))) return ownScores;
  const best = Math.max(...ownScores.map(s => s.value));
  const eligible = ownScores.filter(s => s.value === best);
  if (eligible.length < 2) return ownScores;
  const board = publicCounterfactualBoard(input);
  const target = selectThreat(board,input.observation.seat,estimate);
  if (!target) return ownScores;
  const outcomes = eligible.map(s => {
    const next = simulateGameAction(board,s.id);
    const ranked = rankPlayers(next);
    return next.victoryResolved ? Number(ranked[0].index === target.seat) : estimate(next,target.seat,ranked);
  });
  if (outcomes.some(p => !Number.isFinite(p) || p < 0 || p > 1)) return ownScores;
  const lowest = Math.min(...outcomes);
  if (outcomes[0]-lowest < minimumGain) return ownScores;
  const preferred = new Set(eligible.filter((_,i) => outcomes[i] === lowest).map(s => s.id));
  trace?.({target:target.seat,ownBest:best,baseId:eligible[0].id,selectedId:preferred.values().next().value,
    before:target.probability,after:lowest,baseAfter:outcomes[0]});
  if (preferred.size === eligible.length) return ownScores;
  return ownScores.map(s => preferred.has(s.id) ? {id:s.id,value:2} : s);
}

function createInterferenceScorer(model,baseScore,trace) {
  if (model?.version !== 1 || model.difficulty !== 3 || JSON.stringify(model.features) !== JSON.stringify(THREAT_FEATURES) ||
      !Array.isArray(model.weights) || model.weights.length !== THREAT_FEATURES.length || !model.weights.every(Number.isFinite)) {
    throw new RangeError("Incompatible L4 threat model");
  }
  const weights = model.weights.slice();
  const minimumGain = model.minimumGain ?? 0;
  if (!Number.isFinite(minimumGain) || minimumGain < 0 || minimumGain > 1) throw new RangeError("Invalid interference threshold");
  const estimate = (board,seat,ranked) => valueProbability(weights,threatFeatures(board,seat,ranked));
  return input => {
    if (input.difficulty !== 3) throw new RangeError("Expected L4 observation");
    const ownScores = baseScore({...input,difficulty:2});
    return scoreInterference(input,ownScores,estimate,trace,minimumGain);
  };
}
