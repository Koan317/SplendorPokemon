// Paired outcome evidence for an intervention proposed at an exact own-value tie.
const INTERVENTION_FEATURES = ["bias","players","round","lead","threat","reduction","cardAction",
  "ownReach","ownReady","ownDiscounts","ownVariety","ownEvolutions","ownMarketBreadth","ownReserveReach",
  "rivalReach","rivalReady","rivalDiscounts","rivalVariety","rivalEvolutions","rivalMarketBreadth","rivalReserveReach"];

function interventionCohort(players,id,round) {
  const phase = round <= 3 ? "opening" : round <= 12 ? "middle" : "late";
  return [players,id.split(":")[0],phase].join("/");
}

function publicResources(board, seat) {
  const player = board.players[seat];
  const bonus = rewardBonusesOfPlayer(player);
  const market = Object.values(board.market.slotsByLevel).flat().filter(Boolean);
  let reach = 0, ready = 0, evolutions = 0, breadth = 0, reserve = 0;
  for (const card of [...market,...player.reserved]) {
    let remaining = 0;
    for (const {ball_color:c,number} of card.cost) {
      remaining += c === 5 ? number : Math.max(0,number-player.tokens[c]-bonus[c]);
    }
    remaining = Math.max(0,remaining-player.tokens[5]-bonus[5]);
    const value = (1+card.point+(card.reward?.number || 0))/(1+remaining)**2;
    reach = Math.max(reach,value);
    breadth += value;
    if (!remaining) ready++;
    if (player.reserved.includes(card)) reserve += value;
    if (player.hand.some(c => c.evolution?.name === card.name && canAffordEvolution(player,c))) evolutions++;
  }
  return [reach,ready,bonus.reduce((a,b) => a+b,0),player.tokens.slice(0,5).filter(v => v>0).length,
    evolutions,breadth/10,reserve];
}

function interventionFeatures(input, proposal) {
  const board = publicCounterfactualBoard(input);
  const control = simulateGameAction(board,proposal.baseId);
  const alternative = simulateGameAction(board,proposal.selectedId);
  const actor = input.observation.seat;
  const delta = seat => {
    const before = publicResources(control,seat);
    return publicResources(alternative,seat).map((v,i) => v-before[i]);
  };
  return [1,(board.players.length-2)/2,board.turn/30,
    (totalTrophiesOfPlayer(board.players[actor])-totalTrophiesOfPlayer(board.players[proposal.target]))/18,
    proposal.before,proposal.baseAfter-proposal.after,
    Number(["buy","evolve","reserve"].some(t => proposal.selectedId.startsWith(t+":"))),
    ...delta(actor),...delta(proposal.target)];
}

function createEvidenceScorer(model,baseScore,trace) {
  const outlook = model?.version === 3;
  const features = outlook ? OUTLOOK_FEATURES : INTERVENTION_FEATURES;
  if (![2,3].includes(model?.version) || model.difficulty !== 3 ||
    JSON.stringify(model.features) !== JSON.stringify(features) ||
    [model.ownWeights,model.targetWeights].some(w => !Array.isArray(w) ||
      w.length !== features.length || !w.every(Number.isFinite))) throw new RangeError("Invalid intervention evidence");
  if (outlook && (!model.cohortMargins || typeof model.cohortMargins !== "object" || Array.isArray(model.cohortMargins) ||
      !Object.entries(model.cohortMargins).every(([key,v]) => /^[234]\/[a-zA-Z0-9]+\/(opening|middle|late)$/.test(key) &&
        Number.isFinite(v) && v >= 0))) {
    throw new RangeError("Invalid intervention cohorts");
  }
  const margins = new Map(Object.entries(model.cohortMargins ?? {}));
  let proposal;
  const proposed = createInterferenceScorer(model.threat,baseScore,event => {proposal = event;});
  const ownWeights = model.ownWeights.slice();
  const targetWeights = model.targetWeights.slice();
  return input => {
    proposal = null;
    const scores = proposed(input);
    if (!proposal || proposal.baseId === proposal.selectedId) {
      if (proposal) trace?.(proposal);
      return scores;
    }
    const o = input.observation;
    const margin = outlook ? margins.get(interventionCohort(o.playerCount,proposal.selectedId,o.turn)) : 0;
    if (margin !== undefined) {
      const x = outlook ? interventionOutlook(input,proposal,baseScore) : interventionFeatures(input,proposal);
      const estimate = w => w.reduce((sum,v,i) => sum+v*x[i],0);
      if (estimate(ownWeights) >= margin && estimate(targetWeights) < -margin) {
        trace?.(proposal);
        return scores;
      }
    }
    trace?.({...proposal,selectedId:proposal.baseId,after:proposal.baseAfter});
    // The intervention policy promotes only its preferred tied actions to 2.
    return scores.map(s => s.value === 2 ? {id:s.id,value:proposal.ownBest} : s);
  };
}
