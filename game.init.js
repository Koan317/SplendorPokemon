// ========== 5) 新游戏初始化 ==========
let boardRequest = 0;
async function newGame(playerCount){
  const request = ++boardRequest;
  const lib = await loadCardLibrary();
  const trainers = await loadTrainers();
  if (request !== boardRequest) return false;
  lastLoadError = null;
  resetBoardInteraction();
  state = createGameState(playerCount, lib, trainers);
  ui.errorMessage = "";
  resetSessionTimer();
  renderAll();
  return true;
}

function createGameState(playerCount, lib, trainers, random = Math.random) {
  const game = makeEmptyState();
  game.tokenPool = makeTokenPoolByPlayerCount(playerCount);

  game.players = [];
  for (let i=0;i<playerCount;i++){
    game.players.push({
      id: `P${i}`,
      name: trainers[i].name,
      aiLevel: i === 0 ? DISABLED_AI_LEVEL : DEFAULT_AI_LEVEL,
      isStarter: false,
      hand: [],      // bought/captured cards on table
      reserved: [],  // reserved cards
      tokens: [0,0,0,0,0,0], // counts by color
    });
  }
  game.players[0].isStarter = true;
  game.currentPlayerIndex = 0;
  game.turn = 1;
  game.perTurn = { evolved: false, primaryAction: null };

  game.decks = buildDecksFromLibrary(lib, random);
  refillMarketFromDecks(game);

  return game;
}

// token 数量按人数
function makeTokenPoolByPlayerCount(n){
  if (n === 2) return [4,4,4,4,4,5];
  if (n === 3) return [6,6,6,6,6,5];
  return [7,7,7,7,7,5];
}
