// ========== 9) 存档 / 读档 ==========
function saveToLocal(){
  if (!state.players.length){
    showStatusMessage("请先开始游戏", { type: "error" });
    return false;
  }
  try{
    localStorage.setItem(STORAGE_KEY, JSON.stringify(makeSavePayload()));
  }catch{
    showStatusMessage("存档失败，请检查浏览器存储权限和剩余空间", { type: "error" });
    return false;
  }
  showStatusMessage("已存档到本地 localStorage");
  return true;
}

function loadFromLocal({automatic = false} = {}){
  let raw;
  try{
    raw = localStorage.getItem(STORAGE_KEY);
  }catch{
    showStatusMessage("读档失败，请检查浏览器存储权限", { type: "error" });
    return false;
  }
  if (!raw){
    if (!automatic) showStatusMessage("没有找到本地存档", { type: "error" });
    return false;
  }
  try{
    const parsed = JSON.parse(raw);
    applySavePayload(parsed);
    if (!automatic) showStatusMessage("已从本地读档");
    return true;
  }catch{
    showStatusMessage("读档失败：存档内容损坏", { type: "error" });
    return false;
  }
}

function makeSavePayload(game = state){
  const payload = {
    version: game.version,
    history: game.history,
    historyComplete: game.historyComplete,
    createdAt: game.createdAt,
    sessionEndedAt: game.sessionEndedAt,
    turn: game.turn,
    currentPlayerIndex: game.currentPlayerIndex,
    endTriggered: game.endTriggered,
    endTriggerTurn: game.endTriggerTurn,
    victoryResolved: game.victoryResolved,
    perTurn: game.perTurn,

    tokenPool: game.tokenPool,
    market: game.market,
    decks: game.decks,

    players: game.players.map((p, i) => ({
      name: p.name,
      isStarter: p.isStarter,
      aiLevel: getPlayerAiLevel(p, i),
      hand: p.hand,
      reserved: p.reserved,
      tokens: p.tokens
    }))
  };
  return JSON.parse(JSON.stringify(payload));
}

// Validate before cancelling a turn or replacing the live board. Older saves
// may omit history, turn metadata or a collection, but supplied data must fit.
function validateSavedBoard(payload){
  const validTokens = values => values === undefined || (Array.isArray(values) &&
    values.length === 6 && values.every(v => Number.isSafeInteger(v) && v >= 0));
  const validCost = item => Number.isInteger(item?.ball_color) && item.ball_color >= 0 &&
    item.ball_color <= 5 && Number.isSafeInteger(item.number) && item.number >= 0;
  const validCards = (cards, slots = false) => cards === undefined || (Array.isArray(cards) &&
    cards.every(card => (slots && card === null) || (card?.id != null && Array.isArray(card.cost) &&
      card.cost.every(validCost) && validCards(getStackedCards(card)))));
  const n = payload?.players?.length;
  const seat = payload?.currentPlayerIndex ?? 0;
  const turn = payload?.turn ?? 1;
  const record = value => value !== null && typeof value === "object" && !Array.isArray(value);
  if (!Array.isArray(payload?.players) || ![2,3,4].includes(n) ||
      !Number.isInteger(seat) || seat < 0 || seat >= n || !Number.isSafeInteger(turn) || turn < 1 ||
      (!record(payload.market?.slotsByLevel) && !record(payload.decks)) ||
      (payload.history !== undefined && (!Array.isArray(payload.history) || !payload.history.every(record))) ||
      !validTokens(payload.tokenPool) || !payload.players.every(p => record(p) &&
        validTokens(p.tokens) && validCards(p.hand) && validCards(p.reserved)) ||
      ![1,2,3,4,5].every(level => validCards(payload.market?.slotsByLevel?.[level],true) &&
        validCards(payload.decks?.[levelKey(level)]))) {
    throw new Error("bad payload");
  }
}

function restoreGameState(payload){
  validateSavedBoard(payload);
  // Old saves persist image paths on market cards, decks, hands and stacked cards.
  payload = JSON.parse(JSON.stringify(payload), (key,value) =>
    key === "src" && typeof value === "string" ? value.replace(/^card_image\//, "assets/cards/") : value);

  const restored = makeEmptyState();
  restored.history = Array.isArray(payload.history) ? payload.history : [];
  restored.historyComplete = payload.historyComplete === true;

  restored.turn = payload.turn ?? 1;
  restored.currentPlayerIndex = payload.currentPlayerIndex ?? 0;
  restored.endTriggered = !!payload.endTriggered;
  restored.endTriggerTurn = payload.endTriggerTurn ?? null;
  restored.victoryResolved = !!payload.victoryResolved;
  restored.createdAt = payload.createdAt || restored.createdAt;
  restored.sessionEndedAt = payload.sessionEndedAt || null;
  restored.perTurn = { evolved: false, primaryAction: null, ...payload.perTurn };

  restored.tokenPool = payload.tokenPool ?? [7,7,7,7,7,5];

  restored.market = { slotsByLevel: { 1: [], 2: [], 3: [], 4: [], 5: [] } };
  const savedMarket = payload.market && payload.market.slotsByLevel;
  if (savedMarket){
    for (const level of [1,2,3,4,5]){
      restored.market.slotsByLevel[level] = Array.isArray(savedMarket[level]) ? savedMarket[level] : [];
    }
  }

  restored.decks = {
    lv1: payload.decks?.lv1 || [],
    lv2: payload.decks?.lv2 || [],
    lv3: payload.decks?.lv3 || [],
    rare: payload.decks?.rare || [],
    legend: payload.decks?.legend || [],
  };

  refillMarketFromDecks(restored);

  // 玩家（必须包含你要的字段）
  restored.players = payload.players.map((p, i) => ({
    id: `P${i}`,
    name: typeof p.name === "string" ? p.name : (i===0 ? "玩家" : `机器人${i}`),
    aiLevel: getPlayerAiLevel(p, i),
    isStarter: !!p.isStarter,
    hand: Array.isArray(p.hand) ? p.hand : [],
    reserved: Array.isArray(p.reserved) ? p.reserved : [],
    tokens: Array.isArray(p.tokens) && p.tokens.length===6 ? p.tokens : [0,0,0,0,0,0],
  }));

  // 兜底：至少一个起始玩家
  if (!restored.players.some(p => p.isStarter) && restored.players[0]){
    restored.players[0].isStarter = true;
  }

  return restored;
}

function applySavePayload(payload){
  const restored = restoreGameState(payload);
  resetBoardInteraction();
  state = restored;
  ui.errorMessage = "";
  resetSessionTimer();
  renderAll();
  if (state.victoryResolved) showVictoryModal(rankPlayers(state)[0]);
}
