// ========== 5) 新游戏初始化 ==========
async function newGame(playerCount){
  const lib = await loadCardLibrary();
  const trainers = await loadTrainers();
  lastLoadError = null;
  state = makeEmptyState();
  ui.errorMessage = "";
  state.createdAt = new Date().toISOString();
  state.sessionEndedAt = null;

  state.tokenPool = makeTokenPoolByPlayerCount(playerCount);

  state.players = [];
  for (let i=0;i<playerCount;i++){
    state.players.push({
      id: `P${i}`,
      name: trainers[i].name,
      aiLevel: i === 0 ? DISABLED_AI_LEVEL : DEFAULT_AI_LEVEL,
      isStarter: false,
      hand: [],      // bought/captured cards on table
      reserved: [],  // reserved cards
      tokens: [0,0,0,0,0,0], // counts by color
    });
  }
  state.players[0].isStarter = true;
  state.currentPlayerIndex = 0;
  state.turn = 1;
  state.perTurn = { evolved: false, primaryAction: null };

  state.decks = buildDecksFromLibrary(lib);
  refillMarketFromDecks();

  clearSelections();
  resetSessionTimer();
  renderAll();
}

// token 数量按人数
function makeTokenPoolByPlayerCount(n){
  if (n === 2) return [4,4,4,4,4,5];
  if (n === 3) return [6,6,6,6,6,5];
  return [7,7,7,7,7,5];
}
