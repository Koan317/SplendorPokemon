function recordEndTrigger(game) {
  if (!game.endTriggered && game.players.some(p => totalTrophiesOfPlayer(p) >= 18)) {
    game.endTriggered = true;
    game.endTriggerTurn = game.turn;
  }
}

function rankPlayers(game) {
  const ranking = game.players.map((p, idx) => ({
    player: p,
    index: idx,
    trophies: totalTrophiesOfPlayer(p),
    penalty: penaltyHandCount(p),
    trophyCards: trophyCardCount(p),
  })).sort((a, b) => {
    if (b.trophies !== a.trophies) return b.trophies - a.trophies;
    if (b.penalty !== a.penalty) return b.penalty - a.penalty;
    if (b.trophyCards !== a.trophyCards) return b.trophyCards - a.trophyCards;
    return a.index - b.index;
  });

  return ranking;
}

function finishGameTurn(game) {
  recordEndTrigger(game);
  const last = game.currentPlayerIndex === game.players.length - 1;
  if (game.endTriggered && (game.turn > game.endTriggerTurn || (game.turn === game.endTriggerTurn && last))) {
    game.victoryResolved = true;
    return;
  }
  game.currentPlayerIndex = (game.currentPlayerIndex + 1) % game.players.length;
  if (last) game.turn++;
  game.perTurn = { evolved: false, primaryAction: null };
}
