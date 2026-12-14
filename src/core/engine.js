// Ordered actions and authoritative state transitions. No DOM, timers or policy calls.
function availableReturns(tokens, excess) {
  const result = [];
  const counts = Array(tokens.length).fill(0);
  function visit(color, remaining) {
    if (color === tokens.length) {
      if (remaining === 0) result.push({ type: "return", counts: [...counts], id: "return:" + counts.join(",") });
      return;
    }
    for (let n = Math.min(tokens[color], remaining); n >= 0; n--) {
      counts[color] = n;
      visit(color + 1, remaining - n);
    }
  }
  visit(0, excess);
  return result;
}

function enumerateActions(game) {
  const player = game.players[game.currentPlayerIndex];
  if (!player || game.victoryResolved) return [];
  const excess = totalTokensOfPlayer(player) - 10;
  if (game.perTurn.returning && excess > 0) return availableReturns(player.tokens, excess);

  const actions = [];
  const primary = !game.perTurn.primaryAction;
  const market = [];
  for (const level of [1,2,3,4,5]) {
    (game.market.slotsByLevel[level] || []).forEach((card, slot) => {
      if (card) market.push({ card, source: "market", level, slot });
    });
  }
  const reserved = player.reserved.map((card, slot) => ({ card, source: "reserved", slot })).filter(t => t.card);
  function addTarget(type, target, base) {
    const { card, ...location } = target;
    const id = [type, location.source, location.level || 0, location.slot, card.id].join(":");
    const action = { id, type, ...location, cardId: card.id };
    if (base) action.baseId = base.id;
    actions.push(action);
  }
  if (primary) {
    for (const target of [...reserved, ...market]) {
      if (canAfford(player, target.card)) addTarget("buy", target);
    }
  }
  if (!game.perTurn.evolved) {
    for (const target of [...market, ...reserved]) {
      const base = player.hand.find(c => c.evolution?.name === target.card.name && canAffordEvolution(player, c));
      if (base) addTarget("evolve", target, base);
    }
  }
  if (primary) {
    if (player.reserved.length < 3) {
      for (const target of market) if (target.level <= 3) addTarget("reserve", target);
    } else if (game.tokenPool[Ball.master_ball] > 0) {
      actions.push({ type: "reserveMaster", id: "reserveMaster" });
    }
    const colors = [0,1,2,3,4].filter(color => game.tokenPool[color] > 0);
    const addTake = picked => actions.push({ type: "take3", id: "take3:" + picked.join(","), colors: picked });
    if (colors.length > 0 && colors.length <= 3) addTake(colors);
    for (let i = 0; colors.length > 3 && i < colors.length - 2; i++) {
      for (let j = i + 1; j < colors.length - 1; j++) {
        for (const color of colors.slice(j + 1)) addTake([colors[i], colors[j], color]);
      }
    }
    for (const color of colors) {
      if (game.tokenPool[color] >= 4) actions.push({ type: "take2", id: "take2:" + color, colors: [color] });
    }
  }
  if (!primary) actions.push({ type: "end", id: "end" });
  else if (!actions.length) actions.push({ type: "skip", id: "skip" });
  return actions;
}

function cardForAction(game, action) {
  if (action.source === "reserved") return game.players[game.currentPlayerIndex].reserved[action.slot];
  if (action.source === "market") return game.market.slotsByLevel[action.level][action.slot];
}

function applyGameAction(game, id) {
  const action = enumerateActions(game).find(item => item.id === id);
  if (!action) throw new RangeError("Action is no longer legal: " + id);
  const seat = game.currentPlayerIndex;
  const player = game.players[seat];
  const event = { turn: game.turn, seat, ...action };
  function transfer(color, count) {
    player.tokens[color] += count;
    game.tokenPool[color] -= count;
  }

  if (action.type === "end" || action.type === "skip") {
    if (action.type === "skip") game.perTurn.primaryAction = "skip";
    if (totalTokensOfPlayer(player) > 10) game.perTurn.returning = true;
    else finishGameTurn(game);
  } else if (action.type === "return") {
    action.counts.forEach((count, color) => transfer(color, -count));
    delete game.perTurn.returning;
  } else if (action.type === "take3" || action.type === "take2") {
    for (const color of action.colors) transfer(color, action.type === "take2" ? 2 : 1);
    game.perTurn.primaryAction = action.type;
  } else {
    const card = cardForAction(game, action);
    if (action.source === "market") {
      const next = drawFromDeck(action.level, game);
      game.market.slotsByLevel[action.level][action.slot] = next;
      event.revealedCardId = next?.id ?? null;
    } else if (action.source === "reserved") {
      player.reserved.splice(action.slot, 1);
    }
    if (action.type === "evolve") {
      const base = player.hand.find(c => c.id === action.baseId);
      payEvolutionCost(player, base, game);
      replaceWithEvolution(player, base, card);
      game.perTurn.evolved = true;
    } else if (action.type === "buy") {
      payCost(player, card, game);
      player.hand.push(card);
      game.perTurn.primaryAction = "buy";
      recordEndTrigger(game);
    } else {
      if (card) player.reserved.push(card);
      if (game.tokenPool[Ball.master_ball] > 0) transfer(Ball.master_ball, 1);
      game.perTurn.primaryAction = "reserve";
    }
  }
  game.revision = (game.revision || 0) + 1;
  (game.history ??= []).push(event);
  return event;
}

function simulateGameAction(game, id) {
  const copy = JSON.parse(JSON.stringify(game));
  applyGameAction(copy, id);
  return copy;
}
