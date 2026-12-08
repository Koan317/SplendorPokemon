// ========== 11) AI 自动操作 ==========
let aiRunning = false;

const VISION_LEVELS = Object.freeze({
  SELF_ONLY: "self_only",          // 只能看到市场 + 自己信息
  STANDARD: "standard",            // 与真人相同：市场 + 所有玩家公开信息
  LEVEL1_SEQUENCE: "level1_seq",   // 额外知道 1 级牌的抽牌顺序
  FULL_SEQUENCE: "full_seq",       // 额外知道所有牌堆顺序
});

const AI_PROFILES = [
  {
    label: "入门",
    visionLevel: VISION_LEVELS.SELF_ONLY,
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
    visionLevel: VISION_LEVELS.STANDARD,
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
    visionLevel: VISION_LEVELS.STANDARD,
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
    visionLevel: VISION_LEVELS.LEVEL1_SEQUENCE,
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
    visionLevel: VISION_LEVELS.FULL_SEQUENCE,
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

function cloneCard(card){
  if (!card) return null;
  return { ...card, cost: Array.isArray(card.cost) ? card.cost.map(c => ({ ...c })) : [] };
}

function getVisibleGameState(player, aiProfile){
  if (!player || !aiProfile) return null;
  const vision = aiProfile.visionLevel;
  const canSeePlayers = vision !== VISION_LEVELS.SELF_ONLY;
  const canSeeDeckLevel1 = vision === VISION_LEVELS.LEVEL1_SEQUENCE || vision === VISION_LEVELS.FULL_SEQUENCE;
  const canSeeAllDecks = vision === VISION_LEVELS.FULL_SEQUENCE;

  const players = state.players.map((p, idx) => {
    const isSelf = p === player;
    if (!isSelf && !canSeePlayers) return null;
    const snapshot = {
      index: idx,
      name: p.name,
      isSelf,
      trophies: totalTrophiesOfPlayer(p),
      tokens: { ...(p.tokens || {}) },
      reserved: (p.reserved || []).map(cloneCard),
      hand: (p.hand || []).map(cloneCard),
      isHuman: getPlayerAiLevel(p, idx) < 0,
      aiLevel: getPlayerAiLevel(p, idx),
    };
    return snapshot;
  }).filter(Boolean);

  const decks = {};
  if (canSeeDeckLevel1) decks[levelKey(1)] = (state.decks[levelKey(1)] || []).map(cloneCard);
  if (canSeeAllDecks){
    [1,2,3,4,5].forEach(lv => { decks[levelKey(lv)] = (state.decks[levelKey(lv)] || []).map(cloneCard); });
  }

  const market = Object.keys(state.market.slotsByLevel || {}).reduce((map, key) => {
    const level = Number(key);
    map[level] = (state.market.slotsByLevel[level] || []).map(cloneCard);
    return map;
  }, {});

  return {
    turn: state.turn,
    tokenPool: { ...(state.tokenPool || {}) },
    market,
    decks,
    players,
  };
}

function visibleMarketCards(visibleState, levels = [1,2,3,4,5]){
  if (!visibleState?.market) return [];
  const requested = new Set(levels);
  return Object.keys(visibleState.market)
    .map(k => Number(k))
    .filter(level => requested.has(level))
    .flatMap(level => (visibleState.market[level] || []).map(card => ({ level, card })));
}

function visiblePlayerSnapshot(visibleState, player){
  if (!visibleState?.players) return null;
  const idx = state.players.indexOf(player);
  return visibleState.players.find(p => p.index === idx) || null;
}

function visibleOpponents(visibleState, player){
  const selfIdx = state.players.indexOf(player);
  return (visibleState?.players || []).filter(p => p.index !== selfIdx);
}

function aiCardScore(card, player, ctx = {}){
  const point = Number(card?.point) || 0;
  const reward = Number(card?.reward?.number) || 0;
  const costSize = Array.isArray(card?.cost) ? card.cost.length : 0;
  const bonus = rewardBonusesOfPlayer(player || currentPlayer());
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
  if (ctx.futurePromise){
    score += ctx.futurePromise(card) || 0;
  }
  return score;
}

function aiFuturePromise(card, knownDecks){
  if (!card) return 0;
  const deck = knownDecks?.[card.level];
  if (!deck || deck.length === 0) return 0;
  const next = deck[0];
  const nextScore = next ? (Number(next.point) || 0) : 0;
  return (nextScore && nextScore > (Number(card.point) || 0)) ? -5 : 5;
}

function aiEstimateTurnsToWin(player, visibleState, ctx = {}){
  if (!player || !visibleState) return Infinity;
  const playerView = visiblePlayerSnapshot(visibleState, player);
  const trophies = playerView ? playerView.trophies : totalTrophiesOfPlayer(player);
  const remain = Math.max(0, 18 - trophies);
  if (remain === 0) return 0;

  const rewardBonuses = rewardBonusesOfPlayer(player) || [];
  const bonusGain = Math.max(0, rewardBonuses.reduce((s, n) => s + (n || 0), 0) / 4);
  const recentRate = visibleState.turn > 1 ? (trophies / Math.max(1, visibleState.turn - 1)) : 0;
  const baselineGain = Math.max(1, Math.min(5, 1 + bonusGain + recentRate));

  const estimateCtx = {
    level: ctx.level,
    knownDecks: ctx.knownDecks || {},
    visibleState,
    opponentTurnDistance: () => Infinity,
    threatBonus: () => 0,
    futurePromise(card){ return aiFuturePromise(card, ctx.knownDecks); },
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
  const knownDecks = {};
  if (profile.visionLevel === VISION_LEVELS.LEVEL1_SEQUENCE || profile.visionLevel === VISION_LEVELS.FULL_SEQUENCE){
    knownDecks[1] = visibleState?.decks?.[levelKey(1)] || [];
  }
  if (profile.visionLevel === VISION_LEVELS.FULL_SEQUENCE){
    [1,2,3,4,5].forEach(lv => { knownDecks[lv] = visibleState?.decks?.[levelKey(lv)] || []; });
  }

  const opponentSnapshot = visibleOpponents(visibleState, player);
  const baselineCtx = { level, knownDecks, visibleState };
  const selfEstimatedTurns = aiEstimateTurnsToWin(player, visibleState, baselineCtx);
  const urgentOpponents = opponentSnapshot.map(item => ({
    view: item,
    turns: aiEstimateTurnsToWin(state.players[item.index], visibleState, baselineCtx),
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
    knownDecks,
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
        const opponent = state.players[view.index];
        if (!opponent) return;
        if (canAfford(opponent, card)) bonus += 40 + (Number(card.point) || 0) * 15;
        else if (turns <= planningDepth + 1 && (Number(card.point) || 0) >= 2){
          bonus += 20;
        }
      });
      return bonus;
    },
    futurePromise(card){
      return aiFuturePromise(card, knownDecks);
    },
    opponentTurnDistance(card){
      if (!card) return Infinity;
      let best = Infinity;
      urgentOpponents.forEach(({ view }) => {
        const opponent = state.players[view.index];
        const dist = aiTurnsToAfford(opponent, card, { level }, true);
        best = Math.min(best, dist);
      });
      return best;
    },
  };
}

function aiSelectBuyTarget(player, ctx, visibleState){
  const candidates = [];
  player.reserved.forEach(card => {
    if (card && canAfford(player, card)) candidates.push({ source: "reserved", card });
  });
  visibleMarketCards(visibleState).forEach(({ card }) => {
    if (card && canAfford(player, card)) candidates.push({ source: "market", card });
  });
  if (!candidates.length) return null;
  candidates.sort((a, b) => aiCardScore(b.card, player, ctx) - aiCardScore(a.card, player, ctx));
  return candidates[0];
}

function aiSelectEvolveTarget(player, ctx, visibleState){
  const options = [];
  const candidates = [
    ...visibleMarketCards(visibleState).map(({ card }) => ({ card, source: "market" })),
    ...player.reserved.map(card => ({ card, source: "reserved" })),
  ];

  for (const { card, source } of candidates){
    if (!card) continue;
    const base = player.hand.find(c => c?.evolution?.name === card.name && canAffordEvolution(player, c));
    if (!base) continue;
    const cost = (card.cost || []).reduce((s, c) => s + (Number(c.number) || 0), 0);
    if (ctx.level >= 2 && cost > 0 && totalTokensOfPlayer(player) < 6) continue; // 避免用主行动硬进化
    options.push({ card, source });
  }
  if (!options.length) return null;
  options.sort((a, b) => aiCardScore(b.card, player, ctx) - aiCardScore(a.card, player, ctx));
  return options[0];
}

function aiReserveScore(card, player, ctx){
  if (!card) return -Infinity;
  const earlyFill = player.reserved.length >= 2 && totalTrophiesOfPlayer(player) < 12;
  const preciousMaster = ctx.level >= 2 && card.level <= 1 && state.tokenPool[Ball.master_ball] <= 1;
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
  const dangerousView = ctx.dangerousOpponent?.view;
  const dangerous = dangerousView ? state.players[dangerousView.index] : null;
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

function aiPickTake3Colors(player, targetCard, ctx, visibleState){
  const available = BALL_KEYS
    .map((_, idx) => idx)
    .filter(idx => idx !== Ball.master_ball && (visibleState?.tokenPool?.[idx] || 0) > 0);
  if (!available.length) return [];
  const targetNeed = aiCostDeficit(targetCard, player);
  available.sort((a, b) => {
    const needDiff = (targetNeed[b] || 0) - (targetNeed[a] || 0);
    if (needDiff !== 0) return needDiff;
    const needScore = aiColorNeedScore(player, a) - aiColorNeedScore(player, b);
    if (needScore !== 0) return needScore;
    return (visibleState?.tokenPool?.[b] || 0) - (visibleState?.tokenPool?.[a] || 0);
  });
  const picked = available.slice(0, Math.min(3, available.length));
  if (ctx.level === 0) return picked.slice().reverse();
  return picked;
}

function aiPickTake2Color(player, targetCard, visibleState){
  const options = BALL_KEYS
    .map((_, idx) => idx)
    .filter(idx => idx !== Ball.master_ball && canTakeTwoSame(idx));
  if (!options.length) return null;
  const targetNeed = aiCostDeficit(targetCard, player);
  options.sort((a, b) => {
    const needDiff = (targetNeed[b] || 0) - (targetNeed[a] || 0);
    if (needDiff !== 0) return needDiff;
    const needScore = aiColorNeedScore(player, a) - aiColorNeedScore(player, b);
    if (needScore !== 0) return needScore;
    return (visibleState?.tokenPool?.[b] || 0) - (visibleState?.tokenPool?.[a] || 0);
  });
  return options[0];
}

function aiShouldReserve(player, ctx, target, profile, visibleState, availability){
  if (!target) return false;
  if (player.reserved.length >= 3) return false;
  const opponentDistance = ctx.opponentTurnDistance(target.card);
  if (opponentDistance > 1 && player.reserved.length >= 2 && totalTrophiesOfPlayer(player) < 15) return false; // E
  if (player.reserved.length >= 1 && ctx.level === 0) return false; // B 入门少保留
  if (profile?.strategyConstraints?.mustKeepReserveSlot && player.reserved.length >= 2) return false;
  if (ctx.level >= 2 && (visibleState?.tokenPool?.[Ball.master_ball] || 0) <= 0 && player.reserved.length >= 2) return false; // C
  if (profile?.strategyConstraints?.preferCaptureOverReserve && player.reserved.length >= 1 && availability?.buy){
    const canBuyAny = visibleMarketCards(visibleState).some(({ card }) => card && canAfford(player, card));
    if (canBuyAny) return false;
  }
  return true;
}

function aiSelectRevealDecision(player, ctx, availability, visibleState){
  if (ctx.level < 3) return null;
  let best = null;
  for (const { card, level } of visibleMarketCards(visibleState, [1,2,3])){
    if (!card) continue;
    const deck = ctx.knownDecks[level];
    if (!deck || !deck.length) continue;
    const next = deck[0];
    if (!next) continue;
    const pressure = aiCardScore(next, player, ctx) - aiCardScore(card, player, ctx);
    const opp = ctx.dangerousOpponent?.p;
    const nextThreatDistance = opp ? aiTurnsToAfford(opp, next, { level: ctx.level }, true) : Infinity;
    const opponentThreat = Number(next.point) >= 3 || nextThreatDistance <= 2;
    if (pressure < 8 && ctx.level < 4 && !opponentThreat) continue;
    if (pressure < 14 && ctx.mustBlock && !opponentThreat) continue;
    const canBuyNow = availability.buy && canAfford(player, card);
    const canReserveNow = availability.reserve && (player.reserved.length < 3 || state.tokenPool[Ball.master_ball] > 0);
    if (!canBuyNow && !canReserveNow) continue;
    const decision = {
      type: canBuyNow ? "buy" : "reserve",
      target: { source: "market", card },
      score: pressure + (canBuyNow ? 10 : 0) + (opponentThreat ? 20 : 0),
      planMeta: { revealNext: next, opponentThreat },
    };
    if (!best || decision.score > best.score){
      best = decision;
    }
  }
  return best;
}

function chooseAiAction(player, level){
  const profile = getAiProfile(level);
  const visibleState = getVisibleGameState(player, profile);
  const availability = getActionAvailability();
  const ctx = aiBuildContext(player, profile, visibleState);
  const decisions = [];
  const goal = aiSelectGoalCard(player, ctx, visibleState);
  const blockOrLose = ctx.blockOrLose;

  if (availability.buy){
    const target = aiSelectBuyTarget(player, ctx, visibleState);
    if (target) decisions.push({ type: "buy", target, score: aiCardScore(target.card, player, ctx) + 20 });
  }

  if (availability.evolve){
    const target = aiSelectEvolveTarget(player, ctx, visibleState);
    if (target) decisions.push({ type: "evolve", target, score: aiCardScore(target.card, player, ctx) });
  }

  if (availability.reserve){
    const target = aiSelectReserveTarget(player, ctx, visibleState);
    if (aiShouldReserve(player, ctx, target, profile, visibleState, availability)){
      decisions.push({ type: "reserve", target, score: aiReserveScore(target?.card, player, ctx) - 5 });
    }
  }

  const revealDecision = aiSelectRevealDecision(player, ctx, availability, visibleState);
  if (revealDecision) decisions.push(revealDecision);

  const desireCard = decisions.length ? decisions[0].target?.card : aiSelectReserveTarget(player, ctx, visibleState)?.card;
  const plannedCard = goal?.card || desireCard;

  if (availability.take3){
    const colors = aiPickTake3Colors(player, plannedCard, ctx, visibleState);
    const projectedTokens = totalTokensOfPlayer(player) + colors.length;
    if (colors.length){
      const overflow = projectedTokens > 10;
      decisions.push({ type: "take3", colors, score: 10 + colors.length, planMeta: { overflow } });
    }
  }

  if (availability.take2){
    const color = aiPickTake2Color(player, plannedCard, visibleState);
    const projectedTokens = totalTokensOfPlayer(player) + 2;
    if (color !== null && color !== undefined){
      const overflow = projectedTokens > 10;
      decisions.push({ type: "take2", colors: [color], score: 9, planMeta: { overflow } });
    }
  }

  if (!decisions.length) return null;

  const plans = [];
  decisions.forEach(decision => {
    const planType = aiDetectPlanType(decision, ctx, profile);
    const plan = aiEvaluatePlan(decision, player, ctx, planType, profile, visibleState);
    if (plan) plans.push(plan);
  });

  if (!plans.length && (availability.take3 || availability.take2)){
    decisions.forEach(decision => {
      if (!decision.planMeta) decision.planMeta = {};
      decision.planMeta.overflow = true;
      const planType = aiDetectPlanType(decision, ctx, profile);
      const plan = aiEvaluatePlan(decision, player, ctx, planType, profile, visibleState);
      if (plan) plans.push(plan);
    });
  }

  if (!plans.length){
    const fallback = decisions.slice().sort((a, b) => (b.score || 0) - (a.score || 0))[0];
    return fallback || null;
  }

  const bestSelf = plans.reduce((best, cur) => {
    if (!best || cur.evaluation.selfProgressScore > best.evaluation.selfProgressScore) return cur;
    return best;
  }, null);

  const allowedSacrifice = profile.strategyConstraints.allowedSacrificeLevel || 0;
  const filteredPlans = plans.filter(plan => {
    if (!bestSelf) return true;
    const sacrifice = bestSelf.evaluation.selfProgressScore - plan.evaluation.selfProgressScore;
    if (plan.planType === "block" && sacrifice / 40 > allowedSacrifice) return false;
    return true;
  });

  const candidates = filteredPlans.length ? filteredPlans : plans;

  if (blockOrLose){
    candidates.sort((a, b) => {
      const blockWeightA = a.planType === "block" ? 1 : 0;
      const blockWeightB = b.planType === "block" ? 1 : 0;
      if (blockWeightA !== blockWeightB) return blockWeightB - blockWeightA;
      return (b.compositeScore || 0) - (a.compositeScore || 0);
    });
  } else {
    candidates.sort((a, b) => (b.compositeScore || 0) - (a.compositeScore || 0));
  }

  const topScore = candidates[0]?.compositeScore;
  const topPlans = candidates.filter(p => Math.abs((p.compositeScore || 0) - topScore) < 1e-6);
  if (topPlans.length > 1){
    return topPlans[Math.floor(Math.random() * topPlans.length)]?.decision || candidates[0].decision;
  }

  return candidates[0]?.decision || decisions[0];
}

function autoReturnTokensForAI(player){
  if (!ui.tokenReturn || ui.tokenReturn.playerIndex !== state.currentPlayerIndex) return false;
  let remaining = ui.tokenReturn.required;

  while (remaining > 0){
    const ranked = player.tokens
      .map((count, color) => ({ count, color }))
      .filter(item => item.count > 0)
      .sort((a, b) => b.count - a.count || aiColorNeedScore(player, b.color) - aiColorNeedScore(player, a.color));
    if (!ranked.length) break;
    const pick = ranked[0].color;
    player.tokens[pick] -= 1;
    state.tokenPool[pick] += 1;
    remaining -= 1;
  }

  ui.tokenReturn = null;
  closeModals({ force: true });
  renderAll();
  return true;
}

function executeAiDecision(decision){
  if (!decision) return Promise.resolve(false);
  switch (decision.type){
    case "buy":{
      ui.selectedMarketCardId = null;
      ui.selectedReservedCard = null;
      if (decision.target.source === "reserved"){
        ui.selectedReservedCard = { playerIndex: state.currentPlayerIndex, cardId: decision.target.card.id };
      } else {
        ui.selectedMarketCardId = decision.target.card.id;
      }
      return ensurePromise(actionBuy());
    }
    case "evolve":{
      ui.selectedReservedCard = null;
      ui.selectedMarketCardId = null;
      if (decision.target.source === "reserved"){
        ui.selectedReservedCard = { playerIndex: state.currentPlayerIndex, cardId: decision.target.card.id };
      } else {
        ui.selectedMarketCardId = decision.target.card.id;
      }
      return ensurePromise(actionEvolve());
    }
    case "reserve":{
      ui.selectedReservedCard = null;
      ui.selectedMarketCardId = decision.target.card.id;
      return ensurePromise(actionReserve());
    }
    case "take3":{
      ui.selectedTokenColors = new Set(decision.colors || []);
      return ensurePromise(actionTake3Different());
    }
    case "take2":{
      ui.selectedTokenColors = new Set(decision.colors || []);
      return ensurePromise(actionTake2Same());
    }
    default:
      return Promise.resolve(false);
  }
}

async function runAiTurn(){
  let safety = 0;
  while (safety < 15){
    safety += 1;
    const player = currentPlayer();
    const level = getPlayerAiLevel(player, state.currentPlayerIndex);
    if (!player || level < 0 || state.victoryResolved) break;

    if (ui.tokenReturn && ui.tokenReturn.playerIndex === state.currentPlayerIndex){
      autoReturnTokensForAI(player);
      await wait(AI_DELAY_MS);
      continue;
    }

    if (!state.perTurn.primaryAction){
      const decision = chooseAiAction(player, level);
      if (!decision){
        const availability = getActionAvailability();
        const canAct = availability.buy || availability.reserve || availability.take3 || availability.take2 || availability.evolve;
        if (!canAct){
          // 无可用主要行动时，视为跳过以推进回合，避免 AI 卡住
          markPrimaryAction("skip");
          endTurn();
          await wait(AI_DELAY_MS);
          continue;
        }
        break;
      }
      await executeAiDecision(decision);
      await wait(AI_DELAY_MS);
    } else {
      endTurn();
      await wait(AI_DELAY_MS);
    }

    const nextPlayer = currentPlayer();
    if (!nextPlayer || getPlayerAiLevel(nextPlayer, state.currentPlayerIndex) < 0) break;
  }
}

function maybeAutoPlay(){
  if (aiRunning) return;
  const player = currentPlayer();
  const level = getPlayerAiLevel(player, state.currentPlayerIndex);
  if (state.victoryResolved || level < 0) return;

  aiRunning = true;
  wait(AI_DELAY_MS).then(() => runAiTurn()).finally(() => {
    aiRunning = false;
  });
}
