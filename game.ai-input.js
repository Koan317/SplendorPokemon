// AI 模型输入导出

function cloneCardForExport(card){
  if (!card) return null;
  const clone = { ...card };

  if (Array.isArray(card.cost)){
    clone.cost = card.cost.map(c => ({ ...c }));
  }
  if (card.reward){
    clone.reward = { ...card.reward };
  }
  if (card.evolution){
    clone.evolution = { ...card.evolution };
    if (card.evolution.cost){
      clone.evolution.cost = { ...card.evolution.cost };
    }
  }
  if (Array.isArray(card.stackedCards)){
    clone.stackedCards = card.stackedCards.map(cloneCardForExport);
  }
  if (Array.isArray(card.underCards)){
    clone.underCards = card.underCards.map(cloneCardForExport);
  }
  if (Array.isArray(card.consumedCards)){
    clone.consumedCards = card.consumedCards.map(cloneCardForExport);
  }

  return clone;
}

function cloneCardListForExport(list){
  return Array.isArray(list) ? list.map(cloneCardForExport) : [];
}

/**
 * 兼容旧调用方的完整状态 JSON，含隐藏牌序。
 * 新策略和训练入口统一使用 prepareDecision(game, difficulty).input；
 * 数值及类别特征通过 encodeDecisionInput(input) 获得。
 * 说明：
 * - 不依赖 game.ai.js，可在任意调用点直接使用
 * - 默认导出当前轮到的玩家作为调用方，可传入 aiPlayerIndex 覆盖
 * - 返回值为 JSON 字符串，方便直接传给模型或持久化
 */
function makeAiModelInput(aiPlayerIndex = state.currentPlayerIndex){
  const aiPlayer = state.players[aiPlayerIndex] || null;
  const aiLevel = getPlayerAiLevel(aiPlayer, aiPlayerIndex);

  const players = state.players.map((p, idx) => ({
    index: idx,
    id: p.id,
    name: p.name,
    isStarter: !!p.isStarter,
    aiLevel: getPlayerAiLevel(p, idx),
    isHuman: getPlayerAiLevel(p, idx) === DISABLED_AI_LEVEL,
    tokens: Array.isArray(p.tokens) ? [...p.tokens] : [0,0,0,0,0,0],
    reserved: cloneCardListForExport(p.reserved),
    hand: cloneCardListForExport(p.hand),
    trophies: totalTrophiesOfPlayer(p),
    tokenTotal: totalTokensOfPlayer(p),
  }));

  const slotsByLevel = {};
  [1,2,3,4,5].forEach(level => {
    const slots = state.market.slotsByLevel?.[level] || [];
    slotsByLevel[level] = slots.map(cloneCardForExport);
  });

  const payload = {
    meta: {
      turn: state.turn,
      currentPlayerIndex: state.currentPlayerIndex,
      perTurn: state.perTurn,
      endTriggered: !!state.endTriggered,
      victoryResolved: !!state.victoryResolved,
    },
    aiCaller: {
      playerIndex: aiPlayerIndex,
      aiLevel,
      isHuman: aiLevel === DISABLED_AI_LEVEL,
    },
    tokenPool: Array.isArray(state.tokenPool) ? [...state.tokenPool] : [0,0,0,0,0,0],
    market: { slotsByLevel },
    decks: {
      lv1: cloneCardListForExport(state.decks?.lv1),
      lv2: cloneCardListForExport(state.decks?.lv2),
      lv3: cloneCardListForExport(state.decks?.lv3),
      rare: cloneCardListForExport(state.decks?.rare),
      legend: cloneCardListForExport(state.decks?.legend),
    },
    players,
  };

  return JSON.stringify(payload);
}
