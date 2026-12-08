// 市场牌位、查询与补牌

function levelKey(level){
  if (level === 1) return "lv1";
  if (level === 2) return "lv2";
  if (level === 3) return "lv3";
  if (level === 4) return "rare";
  return "legend";
}

function drawFromDeck(level){
  const deck = state.decks[levelKey(level)];
  return deck?.length ? deck.pop() : null;
}

function ensureMarketSlotsByLevel(level){
  const sizes = { 1: 4, 2: 4, 3: 4, 4: 1, 5: 1 };
  const want = sizes[level] || 0;
  const slots = state.market.slotsByLevel[level] || [];
  while (slots.length < want){
    slots.push(null);
  }
  state.market.slotsByLevel[level] = slots;
}

function refillMarketFromDecks(){
  for (const level of [1,2,3,4,5]){
    ensureMarketSlotsByLevel(level);
    const slots = state.market.slotsByLevel[level];
    for (let i=0;i<slots.length;i++){
      if (!slots[i]){
        slots[i] = drawFromDeck(level);
      }
    }
  }
}

function findMarketCard(cardId){
  for (const level of [1,2,3,4,5]){
    const slots = state.market.slotsByLevel[level] || [];
    const idx = slots.findIndex(c => c && c.id === cardId);
    if (idx >= 0){
      return { level, idx, card: slots[idx] };
    }
  }
  return null;
}

function marketCardsByLevels(levels = [1,2,3,4,5]){
  const cards = [];
  const slots = state.market?.slotsByLevel || {};
  levels.forEach(level => {
    (slots[level] || []).forEach(card => {
      if (card) cards.push({ level, card });
    });
  });
  return cards;
}

function hasReservableMarketCard(){
  return marketCardsByLevels([1,2,3]).length > 0;
}
