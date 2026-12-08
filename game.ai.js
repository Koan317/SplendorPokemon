// ========== 11) AI 自动操作 ==========
const AI_PROFILES = [
  {
    label: "入门",
    planningDepth: 1,
    strategyConstraints: {
      canBlockOpponent: false,
      canPreemptiveReserve: false,
      canSpendMasterBallAggressively: false,
      mustKeepReserveSlot: true,
      allowedSacrificeLevel: 0,
    },
  },
  {
    label: "简单",
    planningDepth: 1,
    strategyConstraints: {
      canBlockOpponent: true,
      canPreemptiveReserve: false,
      canSpendMasterBallAggressively: false,
      mustKeepReserveSlot: true,
      allowedSacrificeLevel: 1,
    },
  },
  {
    label: "标准",
    planningDepth: 2,
    strategyConstraints: {
      canBlockOpponent: true,
      canPreemptiveReserve: true,
      canSpendMasterBallAggressively: true,
      mustKeepReserveSlot: false,
      allowedSacrificeLevel: 1,
      preferCaptureOverReserve: false,
    },
  },
  {
    label: "进阶",
    planningDepth: 3,
    strategyConstraints: {
      canBlockOpponent: true,
      canPreemptiveReserve: true,
      canSpendMasterBallAggressively: true,
      mustKeepReserveSlot: false,
      allowedSacrificeLevel: 2,
      preferCaptureOverReserve: true,
    },
  },
  {
    label: "大师",
    planningDepth: 4,
    strategyConstraints: {
      canBlockOpponent: true,
      canPreemptiveReserve: true,
      canSpendMasterBallAggressively: true,
      mustKeepReserveSlot: false,
      allowedSacrificeLevel: 3,
      preferCaptureOverReserve: true,
    },
  },
];

function getAiProfile(level){
  if (level < 0) return null;
  return AI_PROFILES[level] || AI_PROFILES[AI_PROFILES.length - 1];
}

function visibleMarketCards(visibleState, levels = [1,2,3,4,5]){
  if (!visibleState?.market) return [];
  const requested = new Set(levels);
  return Object.keys(visibleState.market)
    .map(k => Number(k))
    .filter(level => requested.has(level))
    .flatMap(level => (visibleState.market[level] || []).map(card => ({ level, card })));
}

function aiCardScore(card, player, ctx = {}){
  const point = Number(card?.point) || 0;
  const reward = Number(card?.reward?.number) || 0;
  const costSize = Array.isArray(card?.cost) ? card.cost.length : 0;
  const bonus = rewardBonusesOfPlayer(player);
  let needPenalty = 0;
  (card?.cost || []).forEach(c => {
    const own = (player?.tokens?.[c.ball_color] || 0) + (bonus[c.ball_color] || 0);
    const lack = Math.max(0, (Number(c.number) || 0) - own);
    needPenalty += lack * 8;
  });
  let score = point * 120 + reward * 12 - costSize * 2 - needPenalty;
  if (ctx.threatBonus){
    score += ctx.threatBonus(card) || 0;
  }
  return score;
}

function aiEstimateTurnsToWin(player, visibleState, ctx = {}){
  if (!player || !visibleState) return Infinity;
  const trophies = player.trophies;
  const remain = Math.max(0, 18 - trophies);
  if (remain === 0) return 0;

  const rewardBonuses = rewardBonusesOfPlayer(player) || [];
  const bonusGain = Math.max(0, rewardBonuses.reduce((s, n) => s + (n || 0), 0) / 4);
  const recentRate = visibleState.turn > 1 ? (trophies / Math.max(1, visibleState.turn - 1)) : 0;
  const baselineGain = Math.max(1, Math.min(5, 1 + bonusGain + recentRate));

  const estimateCtx = {
    level: ctx.level,
    visibleState,
    opponentTurnDistance: () => Infinity,
    threatBonus: () => 0,
  };

  const goal = aiSelectGoalCard(player, estimateCtx, visibleState) || aiSelectReserveTarget(player, estimateCtx, visibleState);
  const bestPoint = Math.max(1, Number(goal?.card?.point) || 1);
  const turnsToCard = goal?.card ? (aiTurnsToAfford(player, goal.card, estimateCtx, true) + 1) : 2;
  const optimisticGain = Math.max(bestPoint, baselineGain);
  const cycles = Math.ceil(remain / optimisticGain);
  return Math.max(turnsToCard, cycles);
}

function aiBuildContext(player, profile, visibleState){
  const level = AI_PROFILES.indexOf(profile);
  const planningDepth = profile?.planningDepth || 1;
  const opponentSnapshot = visibleState.players.filter(view => view.index !== player.index);
  const baselineCtx = { level, visibleState };
  const selfEstimatedTurns = aiEstimateTurnsToWin(player, visibleState, baselineCtx);
  const urgentOpponents = opponentSnapshot.map(item => ({
    view: item,
    turns: aiEstimateTurnsToWin(item, visibleState, baselineCtx),
    trophies: item.trophies,
    isHuman: item.isHuman,
  }));

  const fastestOpponent = urgentOpponents.reduce((best, cur) => {
    if (!best || cur.turns < best.turns) return cur;
    return best;
  }, null);

  const dangerousOpponent = fastestOpponent;
  const dangerousOpponentEstimatedTurnsToWin = dangerousOpponent ? dangerousOpponent.turns : Infinity;
  const threatWindow = Math.min(planningDepth + 1, 4);

  const mustBlock = dangerousOpponent && planningDepth > 0 && (
    dangerousOpponentEstimatedTurnsToWin <= selfEstimatedTurns ||
    (18 - dangerousOpponent.trophies) <= threatWindow ||
    dangerousOpponentEstimatedTurnsToWin <= threatWindow
  );

  return {
    level,
    planningDepth,
    visibleState,
    urgentOpponents,
    selfEstimatedTurns,
    dangerousOpponent,
    dangerousOpponentEstimatedTurnsToWin,
    myEstimatedTurnsToWin: selfEstimatedTurns,
    blockOrLose: !!mustBlock,
    mustBlock,
    threatBonus(card){
      if (level < 1 || !card) return 0;
      let bonus = 0;
      urgentOpponents.forEach(({ view, turns }) => {
        const opponent = view;
        if (!opponent) return;
        if (canAfford(opponent, card)) bonus += 40 + (Number(card.point) || 0) * 15;
        else if (turns <= planningDepth + 1 && (Number(card.point) || 0) >= 2){
          bonus += 20;
        }
      });
      return bonus;
    },
    opponentTurnDistance(card){
      if (!card) return Infinity;
      let best = Infinity;
      urgentOpponents.forEach(({ view }) => {
        const opponent = view;
        const dist = aiTurnsToAfford(opponent, card, { level }, true);
        best = Math.min(best, dist);
      });
      return best;
    },
  };
}

function aiReserveScore(card, player, ctx){
  if (!card) return -Infinity;
  const earlyFill = player.reserved.length >= 2 && totalTrophiesOfPlayer(player) < 12;
  const preciousMaster = ctx.level >= 2 && card.level <= 1 && ctx.visibleState.tokenPool[Ball.master_ball] <= 1;
  let score = aiCardScore(card, player, ctx);
  if (earlyFill) score -= 30; // B/E: 保留区留空间
  if (preciousMaster) score -= 15; // C: 不乱花大师球
  if (ctx.level === 0) score -= 10; // 入门少保留
  const opponentDistance = ctx.opponentTurnDistance(card);
  if (opponentDistance <= 1) score += 45; // 阻断必胜路径
  else if (opponentDistance <= 2) score += 25;
  return score;
}

function aiSelectReserveTarget(player, ctx, visibleState){
  const reservable = visibleMarketCards(visibleState, [1,2,3]).filter(({ card }) => card);
  if (!reservable.length) return null;
  reservable.sort((a, b) => aiReserveScore(b.card, player, ctx) - aiReserveScore(a.card, player, ctx));
  return reservable[0];
}

function aiSelectGoalCard(player, ctx, visibleState){
  const candidates = [];
  player.reserved.forEach(card => { if (card) candidates.push({ source: "reserved", card }); });
  visibleMarketCards(visibleState).forEach(({ card, level }) => { if (card) candidates.push({ source: level, card }); });
  if (!candidates.length) return null;

  function planScore(card){
    const base = aiCardScore(card, player, ctx);
    const turnCost = aiTurnsToAfford(player, card, ctx, ctx.level >= 2);
    const threatDistance = ctx.opponentTurnDistance(card);
    const turnCostWeight = ctx.level >= 3 ? 10 : 15; // 高难度放松长线惩罚，鼓励节奏
    let score = base - turnCost * turnCostWeight;
    if (threatDistance <= 1) score += 40;
    else if (threatDistance <= 2) score += 20;
    else if (threatDistance <= 3) score += 8;
    return score;
  }

  candidates.sort((a, b) => planScore(b.card) - planScore(a.card));
  return candidates[0];
}

function aiColorNeedScore(player, color){
  const bonus = rewardBonusesOfPlayer(player);
  return (player.tokens[color] + (bonus[color] || 0));
}

function aiCostDeficit(card, player){
  if (!card) return [0,0,0,0,0,0];
  const bonus = rewardBonusesOfPlayer(player);
  const deficit = [0,0,0,0,0,0];
  (card.cost || []).forEach(c => {
    const owned = (player.tokens[c.ball_color] || 0) + (bonus[c.ball_color] || 0);
    deficit[c.ball_color] = Math.max(deficit[c.ball_color], Math.max(0, (Number(c.number) || 0) - owned));
  });
  return deficit;
}

function aiTurnsToAfford(player, card, ctx, allowMasterBall = true){
  if (!card || !player) return Infinity;
  const bonus = rewardBonusesOfPlayer(player);
  const deficit = aiCostDeficit(card, player);
  let flexible = allowMasterBall ? ((player.tokens[Ball.master_ball] || 0) + (bonus[Ball.master_ball] || 0)) : 0;
  let required = 0;
  deficit.forEach(need => {
    const use = Math.min(flexible, need);
    flexible -= use;
    required += need - use;
  });
  if (required <= 0) return 0;

  const tokenSpace = Math.max(0, 10 - totalTokensOfPlayer(player));
  const gainPerTurn = Math.max(1, Math.min(3, tokenSpace));
  return Math.ceil(required / gainPerTurn);
}

function aiWouldSpendMasterBall(player, card){
  if (!card || !player) return false;
  let shortfall = 0;
  const bonus = rewardBonusesOfPlayer(player);
  (card.cost || []).forEach(c => {
    const need = Number(c.number) || 0;
    const owned = (player.tokens[c.ball_color] || 0) + (bonus[c.ball_color] || 0);
    shortfall += Math.max(0, need - owned);
  });
  const master = (player.tokens[Ball.master_ball] || 0) + (bonus[Ball.master_ball] || 0);
  return shortfall > 0 && master > 0;
}

function aiPlanOpponentImpact(decision, ctx){
  const card = decision?.target?.card;
  const nextCard = decision?.planMeta?.revealNext;
  const dangerous = ctx.dangerousOpponent?.view;
  const cards = [card, nextCard].filter(Boolean);
  if (!cards.length) return 0;

  function distanceTo(cardCandidate){
    if (!cardCandidate) return Infinity;
    if (dangerous) return aiTurnsToAfford(dangerous, cardCandidate, { level: ctx.level }, true);
    return ctx.opponentTurnDistance(cardCandidate);
  }

  let best = Infinity;
  cards.forEach(c => {
    best = Math.min(best, distanceTo(c));
  });

  if (best <= 1) return 2;
  if (best <= 2) return 1;
  return 0;
}

function aiDetectPlanType(decision, ctx, profile){
  if (!decision) return "develop";
  const planningWindow = profile?.planningDepth || 1;
  const threatDistance = decision.target?.card ? ctx.opponentTurnDistance(decision.target.card) : Infinity;
  const withinWindow = Number.isFinite(threatDistance) && threatDistance <= planningWindow + 1;
  if (decision.planMeta?.opponentThreat) return "block";
  if (withinWindow && ctx.blockOrLose) return "block";
  if (decision.planMeta?.revealNext) return "reveal";
  if (decision.type === "take3" || decision.type === "take2") return "economy";
  return "develop";
}

function aiEvaluatePlan(decision, player, ctx, planType, profile, visibleState){
  if (!decision) return null;
  const constraints = profile?.strategyConstraints || {};
  const usesMasterBall = decision.target?.card && aiWouldSpendMasterBall(player, decision.target.card);
  if (planType === "block" && !constraints.canBlockOpponent) return null;
  if (decision.type === "reserve" && constraints.mustKeepReserveSlot && player.reserved.length >= 2) return null;
  if (decision.type === "reserve" && !constraints.canPreemptiveReserve){
    const threatDistance = decision.target?.card ? ctx.opponentTurnDistance(decision.target.card) : Infinity;
    if (threatDistance > (ctx.planningDepth || 1)) return null;
  }
  if (usesMasterBall && !constraints.canSpendMasterBallAggressively){
    const mustUseMaster = decision.type === "buy" && !!decision.target?.card && !canAfford(player, decision.target.card, true);
    if (!mustUseMaster) return null;
  }

  const selfGain = Number(decision.target?.card?.point) || 0;
  const turnsToAfford = decision.target?.card
    ? aiTurnsToAfford(player, decision.target.card, ctx, constraints.canSpendMasterBallAggressively)
    : 0;
  const selfTurns = Number.isFinite(ctx.selfEstimatedTurns) ? ctx.selfEstimatedTurns : 8;
  const projectedSelf = Math.max(0, selfTurns - (selfGain > 0 ? 1 : 0));
  const opponentImpact = aiPlanOpponentImpact(decision, ctx);
  const projectedOpponent = ctx.dangerousOpponent ? ctx.dangerousOpponent.turns + opponentImpact : Infinity;
  const baseOpponentTurns = Number.isFinite(ctx.dangerousOpponentEstimatedTurnsToWin)
    ? ctx.dangerousOpponentEstimatedTurnsToWin
    : Infinity;
  const delayOpponentBy = (Number.isFinite(baseOpponentTurns) && Number.isFinite(projectedOpponent))
    ? Math.max(0, baseOpponentTurns - projectedOpponent)
    : 0;

  const tempoWeight = 12 - Math.min(6, ctx.planningDepth * 2);
  const selfProgressScore = (selfGain * 80) - (turnsToAfford * tempoWeight) + (decision.score || 0);
  const opponentDelayScore = (planType === "block" ? 30 : 0) + delayOpponentBy * 40 + opponentImpact * 30;
  const overflowPenalty = decision.planMeta?.overflow ? 30 : 0;
  const masterPenalty = usesMasterBall ? (constraints.canSpendMasterBallAggressively ? 6 : 20) : 0;
  const reservePenalty = (decision.type === "reserve" && constraints.mustKeepReserveSlot && player.reserved.length >= 1) ? 10 : 0;
  const reservePriorityPenalty = (decision.type === "reserve" && constraints.preferCaptureOverReserve)
    ? (20 + Math.max(0, player.reserved.length - 1) * 10)
    : 0;
  const riskCost = overflowPenalty + masterPenalty + reservePenalty + reservePriorityPenalty;

  let resourceEfficiency = 0;
  if (decision.type === "take3" || decision.type === "take2"){
    resourceEfficiency = 10 + (decision.colors?.length || 0) * 5;
  } else if (decision.type === "buy" || decision.type === "evolve"){
    resourceEfficiency = 20 + (decision.target?.card?.reward?.number || 0) * 4;
  } else if (decision.type === "reserve"){
    resourceEfficiency = 8;
  }

  const compositeScore = selfProgressScore + opponentDelayScore + resourceEfficiency - riskCost;

  return {
    decision,
    planType,
    projectedSelf,
    opponentImpact,
    delayOpponentBy,
    usesMasterBall,
    selfGain,
    evaluation: {
      selfProgressScore,
      opponentDelayScore,
      riskCost,
      resourceEfficiency,
    },
    compositeScore,
  };
}

// Compatibility scorer until trained models are available. Reads only the policy input.
function scoreLegacyActions({ difficulty, observation, actions }) {
  const player = observation.players.find(p => p.isSelf);
  const profile = getAiProfile(difficulty);
  const ctx = aiBuildContext(player, profile, observation);
  const goal = aiSelectGoalCard(player, ctx, observation);
  const deficit = aiCostDeficit(goal?.card, player);

  return actions.map(action => {
    let value = 0;
    if (action.source) {
      const card = action.source === "reserved" ? player.reserved[action.slot] :
        observation.market[action.level][action.slot];
      const decision = { type: action.type, target: { card, source: action.source } };
      decision.score = action.type === "reserve" ? aiReserveScore(card, player, ctx) - 5 :
        aiCardScore(card, player, ctx) + (action.type === "buy" ? 20 : 0);
      const kind = aiDetectPlanType(decision, ctx, profile);
      const plan = aiEvaluatePlan(decision, player, ctx, kind, profile, observation);
      value = plan?.compositeScore ?? -10000;
    } else if (action.colors) {
      const copies = action.type === "take2" ? 2 : 1;
      value = 10 + action.colors.length;
      for (const color of action.colors) {
        value += 8 * Math.min(deficit[color], copies) - aiColorNeedScore(player, color);
      }
    } else if (action.type === "return") {
      value = action.counts.reduce((sum, n, color) => sum + n * (player.tokens[color] - deficit[color]), 0);
    }
    return { id: action.id, value };
  });
}
