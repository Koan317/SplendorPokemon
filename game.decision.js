// The ticket stays with the coordinator. Policies receive only the frozen input.
function freezeDecisionValue(value) {
  if (value && typeof value === "object" && !Object.isFrozen(value)) {
    Object.values(value).forEach(freezeDecisionValue);
    Object.freeze(value);
  }
  return value;
}

function prepareDecision(game, difficulty) {
  if (!Number.isInteger(difficulty) || difficulty < 0 || difficulty > 4) throw new RangeError("Invalid difficulty");
  const actions = enumerateActions(game);
  const seat = game.currentPlayerIndex;
  const players = game.players.flatMap((p, index) => {
    if (difficulty < 2 && index !== seat) return [];
    return [{ index, isSelf: index === seat, name: p.name, trophies: totalTrophiesOfPlayer(p),
      tokens: p.tokens, hand: p.hand, reserved: p.reserved }];
  });
  const targets = new Set(actions.filter(a => a.source === "market").map(a => a.level + ":" + a.slot));
  const market = {};
  const marketVisible = {};
  for (const [level, slots] of Object.entries(game.market.slotsByLevel)) {
    marketVisible[level] = slots.map((_, i) => difficulty > 0 || targets.has(level + ":" + i));
    market[level] = slots.map((card, i) => marketVisible[level][i] ? card : null);
  }
  const observation = {
    turn: game.turn, seat, playerCount: game.players.length, perTurn: game.perTurn,
    endTriggered: game.endTriggered, endTriggerTurn: game.endTriggerTurn, terminal: game.victoryResolved,
    players, market, marketVisible, tokenPool: game.tokenPool,
  };
  if (difficulty >= 2) {
    observation.history = game.history || [];
    observation.historyComplete = game.historyComplete === true;
  }
  const input = JSON.parse(JSON.stringify({ version: 1, difficulty, observation, actions }));
  return { game, revision: game.revision || 0, seat, difficulty, input: freezeDecisionValue(input) };
}

function selectScoredAction(actions, scores) {
  if (!actions.length) return { action: null, reason: "no-decision" };
  const invalid = !Array.isArray(scores) || scores.length !== actions.length ||
    actions.some((action, i) => scores[i]?.id !== action.id || !Number.isFinite(scores[i].value));
  if (invalid) return { action: actions[0], reason: "invalid-scores" };
  let best = 0;
  for (let i = 1; i < scores.length; i++) if (scores[i].value > scores[best].value) best = i;
  return { action: actions[best], reason: "scored" };
}

function decideGameAction(input, scorer, signal, timeoutMs) {
  if (input.difficulty === 0 && input.actions.length && !signal?.aborted) {
    return Promise.resolve({ action: input.actions[0], reason: "first-legal" });
  }
  return scoreDecision(input, scorer, signal, timeoutMs);
}

async function scoreDecision(input, scorer, signal, timeoutMs) {
  if (signal?.aborted) return { action: null, reason: "cancelled" };
  if (!input.actions.length) return { action: null, reason: "no-decision" };
  if (!scorer) return { action: input.actions[0], reason: "missing-policy" };
  let onAbort, timer;
  const timeout = Symbol("timeout");
  try {
    const pending = [Promise.resolve().then(() => signal?.aborted ? null : scorer(input, signal))];
    if (signal) pending.push(new Promise(resolve => {
      onAbort = () => resolve(null);
      signal.addEventListener("abort", onAbort, { once: true });
    }));
    if (Number.isFinite(timeoutMs) && timeoutMs >= 0) {
      pending.push(new Promise(resolve => { timer = setTimeout(() => resolve(timeout), timeoutMs); }));
    }
    const scores = await Promise.race(pending);
    if (signal?.aborted) return { action: null, reason: "cancelled" };
    if (scores === timeout) return { action: input.actions[0], reason: "timeout" };
    return selectScoredAction(input.actions, scores);
  } catch {
    return signal?.aborted ? { action: null, reason: "cancelled" } :
      { action: input.actions[0], reason: "policy-error" };
  } finally {
    if (onAbort) signal.removeEventListener("abort", onAbort);
    if (timer !== undefined) clearTimeout(timer);
  }
}

function decisionIsCurrent(game, ticket) {
  return ticket.game === game && ticket.revision === (game.revision || 0) &&
    ticket.seat === game.currentPlayerIndex && !game.victoryResolved;
}
