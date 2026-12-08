// v1 variable-length rows for offline and runtime consumers of the filtered input.
const FEATURE_ACTION_TYPES = ["buy", "evolve", "reserve", "reserveMaster", "take3", "take2", "end", "skip", "return"];

function encodeDecisionInput(input) {
  if (input.version !== 1) throw new RangeError("Unsupported decision input version");
  const o = input.observation;
  const cards = [];
  function addCard(card, visible, zone, owner, level, slot) {
    const costs = [0,0,0,0,0,0];
    for (const cost of card?.cost || []) costs[cost.ball_color] += cost.number;
    cards.push({
      id: card?.id ?? null,
      name: card?.name ?? null,
      evolvesTo: card?.evolution?.name ?? null,
      values: [Number(visible), Number(Boolean(card)), zone, owner, level, slot, card?.point ?? 0,
        card?.reward?.ball_color ?? -1, card?.reward?.number ?? 0, ...costs,
        card?.evolution?.cost?.ball_color ?? -1, card?.evolution?.cost?.number ?? 0,
        getStackedCards(card).length],
    });
  }
  for (const [level, slots] of Object.entries(o.market)) {
    slots.forEach((card, i) => addCard(card, o.marketVisible[level][i], 0, -1, Number(level), i));
  }
  for (const p of o.players) {
    p.hand.forEach((card,i) => addCard(card, true, 1, p.index, card?.level ?? 0, i));
    p.reserved.forEach((card,i) => addCard(card, true, 2, p.index, card?.level ?? 0, i));
  }
  function encodeAction(a) {
    const tokens = a.counts ? a.counts.slice() : [0,0,0,0,0,0];
    for (const color of a.colors || []) tokens[color] = a.type === "take2" ? 2 : 1;
    return {
      id: a.id, cardId: a.cardId ?? null, baseId: a.baseId ?? null,
      values: [FEATURE_ACTION_TYPES.indexOf(a.type), a.level ?? 0, a.slot ?? -1, ...tokens],
    };
  }
  return {
    version: 1,
    table: [input.difficulty, o.turn, o.seat, o.playerCount, Number(o.terminal), Number(o.endTriggered),
      o.endTriggerTurn ?? -1, Number(o.perTurn.evolved), FEATURE_ACTION_TYPES.indexOf(o.perTurn.primaryAction),
      Number(Boolean(o.perTurn.returning)), ...o.tokenPool],
    players: o.players.map(p => [p.index, Number(p.isSelf), p.trophies, ...p.tokens]),
    cards,
    historyComplete: o.historyComplete ?? null,
    history: o.history?.map(event => ({ ...encodeAction(event), seat: event.seat, turn: event.turn,
      revealedCardId: event.revealedCardId ?? null })) ?? null,
    actions: input.actions.map(encodeAction),
  };
}
