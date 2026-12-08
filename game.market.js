// 市场牌位、查询与补牌

function levelKey(level){
  if (level === 1) return "lv1";
  if (level === 2) return "lv2";
  if (level === 3) return "lv3";
  if (level === 4) return "rare";
  return "legend";
}

function drawFromDeck(level, game = state){
  const deck = game.decks[levelKey(level)];
  return deck?.length ? deck.pop() : null;
}

function ensureMarketSlotsByLevel(level, game = state){
  const sizes = { 1: 4, 2: 4, 3: 4, 4: 1, 5: 1 };
  const want = sizes[level] || 0;
  const slots = game.market.slotsByLevel[level] || [];
  while (slots.length < want){
    slots.push(null);
  }
  game.market.slotsByLevel[level] = slots;
}

function refillMarketFromDecks(game = state){
  for (const level of [1,2,3,4,5]){
    ensureMarketSlotsByLevel(level, game);
    const slots = game.market.slotsByLevel[level];
    for (let i=0;i<slots.length;i++){
      if (!slots[i]){
        slots[i] = drawFromDeck(level, game);
      }
    }
  }
}
