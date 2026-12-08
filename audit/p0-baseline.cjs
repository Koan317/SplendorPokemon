// Characterization of e524976. Passing a reproduction means the legacy defect was observed.
const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");

const root = path.resolve(__dirname, "..");
// These probes intentionally reproduce defects in the audited revision.
const files = new Map();
function read(file) {
  if (!files.has(file)) {
    files.set(file, execFileSync("git", ["show", "e5249766535e73996aaee59ec01e7d8063be004b:" + file],
      { cwd: root, encoding: "utf8" }));
  }
  return files.get(file);
}
const scripts = [...read("index.html").matchAll(/<script src="([^"]+)"/g)].map(match => match[1]);

function probe(name, scenario) {
  test(name, async () => {
    const overlay = { classList: { add() {}, remove() {} } };
    const context = vm.createContext({
      assert,
      console: { log() {} },
      setTimeout: resolve => setImmediate(resolve),
      document: {
        body: overlay,
        querySelector: selector => selector === "#modalOverlay" ? overlay : null,
        querySelectorAll: () => [],
      },
      URL,
      window: { location: new URL("http://localhost/") },
      fetch: async url => ({ ok: true, json: () => JSON.parse(read(new URL(url).pathname.slice(1))) }),
    });
    for (const file of scripts) {
      if (file !== "game.events.js" && file !== "game.startup.js") {
        vm.runInContext(read(file), context, { filename: file });
      }
    }
    await vm.runInContext(`
      let seed = 317;
      Math.random = () => {
        seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
        return seed / 4294967296;
      };
      newGame(2);
    `, context);
    await vm.runInContext(`(${scenario.toString()})()`, context);
  });
}

probe("P0-01 | exported state and five runtime views", () => {
  const self = currentPlayer();
  state.players[1].reserved.push(drawFromDeck(1));
  for (let level = 0; level < 5; level++) {
    self.aiLevel = level;
    const input = JSON.parse(makeAiModelInput());
    const view = getVisibleGameState(self, getAiProfile(level));
    assert.equal(input.players.length, 2);
    assert.equal(input.players[1].reserved.length, 1);
    assert.equal(input.tokenPool.length, 6);
    assert.equal(input.decks.legend[0].id, state.decks.legend[0].id);
    assert.equal(view.players.length, level === 0 ? 1 : 2);
    if (level > 0) assert.equal(view.players[1].reserved[0].id, input.players[1].reserved[0].id);
    assert.deepEqual(Object.keys(view.decks), level < 3 ? [] : level === 3 ? ["lv1"] : Object.keys(state.decks));
  }
});

probe("P0-02 | reproduced: view shares nested reward with live card", () => {
  const card = state.market.slotsByLevel[1][0];
  const view = getVisibleGameState(currentPlayer(), getAiProfile(0));
  assert.notEqual(view.market[1][0], card);
  view.market[1][0].reward.number = 999;
  assert.equal(card.reward.number, 999);
});

probe("P0-03 | reproduced: predicted reveal and actual draw differ", () => {
  const player = currentPlayer();
  const profile = getAiProfile(4);
  const marketCard = state.market.slotsByLevel[1][0];
  const deck = state.decks.lv1;
  deck[0].point = 20;
  player.tokens.fill(9);
  for (const level of [2,3]) state.market.slotsByLevel[level] = [];
  const view = getVisibleGameState(player, profile);
  const ctx = aiBuildContext(player, profile, view);
  const decision = aiSelectRevealDecision(player, ctx, getActionAvailability(), view);
  assert.equal(decision.target.card.level, marketCard.level);
  assert.equal(decision.planMeta.revealNext.id, deck[0].id);
  const expected = deck.at(-1).id;
  assert.equal(drawFromDeck(1).id, expected);
  assert.notEqual(decision.planMeta.revealNext.id, expected);
});

probe("P0-04 | reproduced: AI stops despite executable full-reserve action", async () => {
  const player = currentPlayer();
  player.aiLevel = 0;
  state.tokenPool = [0,0,0,0,0,5];
  player.tokens = [4,4,2,0,0,0];
  state.players[1].tokens = [0,0,2,4,4,0];
  // Keep the entire real library, unique cards and normal board sizes.
  for (const level of [1,2,3,4,5]) {
    const key = levelKey(level);
    const cards = [...state.market.slotsByLevel[level], ...state.decks[key]];
    const expensive = cards.filter(card => !canAfford(player, card));
    const slots = expensive.splice(0, level < 4 ? 4 : 1);
    assert.equal(slots.length, level < 4 ? 4 : 1);
    if (level === 3) player.reserved = expensive.slice(0,3);
    state.market.slotsByLevel[level] = slots;
    state.decks[key] = cards.filter(card => !slots.includes(card) && !player.reserved.includes(card));
  }
  assert.equal(player.reserved.length, 3);
  assert.equal(getActionAvailability().reserve, true);
  assert.equal(chooseAiAction(player, 0), null);
  await runAiTurn();
  assert.equal(state.currentPlayerIndex, 0);
  assert.equal(state.perTurn.primaryAction, null);
  aiRunning = true; // Keep actionReserve's render from scheduling another AI turn.
  assert.equal(await actionReserve(), true);
  assert.equal(player.tokens[5], 1);
  assert.equal(state.tokenPool[5], 4);
  assert.equal(player.reserved.length, 3);
  assert.equal(state.perTurn.primaryAction, "reserve");
});

probe("P0-05 | reproduced: availability still advertises a locked primary action", async () => {
  markPrimaryAction("reserve");
  ui.selectedTokenColors.add(0);
  assert.equal(getActionAvailability().take2, true);
  assert.equal(await actionTake2Same(), false);
  assert.equal(currentPlayer().tokens[0], 0);
});

probe("P0-06 | same score selection with controlled scorer and random draws", () => {
  // Isolate the selector from card valuation. Supply only take3 and take2.
  state.market.slotsByLevel = {};
  aiEvaluatePlan = decision => ({
    decision, planType: "economy", compositeScore: 1, evaluation: { selfProgressScore: 1 },
  });
  Math.random = () => 0;
  assert.equal(chooseAiAction(currentPlayer(), 1).type, "take3");
  Math.random = () => 0.99;
  assert.equal(chooseAiAction(currentPlayer(), 1).type, "take2");
});

probe("P0-07 | victory threshold, end of round and ranking tie breakers", () => {
  const card = point => ({ point, cost: [] });
  let winner;
  showVictoryModal = result => { winner = result.index; };
  for (const [first, second, expected] of [
    [[card(18)], [card(19)], 1],
    [[card(18)], [{ ...card(18), stackedCards: [card(0)] }], 1],
    [[card(18)], [card(9), card(9)], 1],
    [[card(18)], [card(18)], 0],
  ]) {
    state.endTriggered = false;
    state.victoryResolved = false;
    state.players[0].hand = first;
    state.players[1].hand = second;
    checkEndTrigger();
    assert.equal(state.endTriggerTurn, state.turn);
    assert.equal(shouldResolveVictory(false), false);
    assert.equal(shouldResolveVictory(true), true);
    resolveVictory();
    assert.equal(winner, expected);
  }
});

probe("P0-08 | fresh game, save and restored AI turn at each difficulty", async () => {
  const baseline = JSON.stringify(makeSavePayload());
  aiRunning = true; // Drive the real loop explicitly once per restore.
  for (let level = 0; level < 5; level++) {
    const saved = JSON.parse(baseline);
    saved.currentPlayerIndex = 1;
    saved.players[1].aiLevel = level;
    applySavePayload(saved);
    await runAiTurn();
    assert.equal(state.turn, 2);
    assert.equal(state.currentPlayerIndex, 0);
    assert.equal(state.perTurn.primaryAction, null);
  }
});

probe("P0-09 | primary action, evolution, wildcard payment and token conservation", async () => {
  const player = currentPlayer();
  player.aiLevel = 0;
  aiRunning = true;
  const base = { id: "base", name: "base", cost: [{ ball_color: 0, number: 2 }],
    reward: { ball_color: 2, number: 1 }, evolution: { name: "next", cost: { ball_color: 2, number: 1 } } };
  const next = { id: "next", name: "next", cost: [], point: 1 };
  player.reserved = [base, next];
  for (const color of [0,5]) {
    player.tokens[color]++;
    state.tokenPool[color]--;
  }
  assert.equal(await executeAiDecision({ type: "buy", target: { source: "reserved", card: base } }), true);
  assert.equal(totalTokensOfPlayer(player), 0);
  assert.deepEqual(state.tokenPool, [4,4,4,4,4,5]);
  assert.equal(state.perTurn.primaryAction, "buy");
  assert.equal(await executeAiDecision({ type: "evolve", target: { source: "reserved", card: next } }), true);
  assert.equal(state.perTurn.evolved, true);
  assert.equal(player.reserved.length, 0);
  assert.equal(player.hand.length, 1);
  assert.equal(getStackedCards(player.hand[0])[0].id, base.id);
  assert.equal(state.perTurn.primaryAction, "buy");
});

probe("P0-10 | overflow return and turn rotation", async () => {
  const player = currentPlayer();
  player.aiLevel = 0;
  state.players[1].aiLevel = -1;
  aiRunning = true;
  player.tokens = [3,3,3,0,0,0];
  state.tokenPool = [1,1,1,4,4,5];
  assert.equal(await executeAiDecision({ type: "take3", colors: [0,3,4] }), true);
  assert.equal(totalTokensOfPlayer(player), 12);
  endTurn();
  assert.equal(ui.tokenReturn.required, 2);
  assert.equal(state.currentPlayerIndex, 0);
  assert.equal(autoReturnTokensForAI(player), true);
  assert.equal(totalTokensOfPlayer(player), 10);
  assert.deepEqual(state.tokenPool.map((count, i) => count + player.tokens[i]), [4,4,4,4,4,5]);
  assert.equal(endTurn(), true);
  assert.equal(state.currentPlayerIndex, 1);
});
