const assert = require("node:assert/strict");
const test = require("node:test");
const sim = require("../game.simulation.cjs");
const fresh = () => sim.createSimulation(2, 317);
const ids = game => Array.from(sim.enumerateActions(game), a => a.id);
const plain = value => JSON.parse(JSON.stringify(value));
const card = (id, point = 0) => ({ id, name: id, level: 1, cost: [], point });

test("T01 | enumerate every color combination and enforce the primary lock", () => {
  const g = fresh();
  assert.equal(ids(g).filter(id => id.startsWith("take3:")).length, 10);
  assert.equal(ids(g).filter(id => id.startsWith("take2:")).length, 5);
  assert.equal(new Set(ids(g)).size, ids(g).length);
  g.tokenPool = [1,0,2,0,0,5];
  assert.deepEqual(ids(g).filter(id => id.startsWith("take")), ["take3:0,2"]);
  sim.applyGameAction(g, "take3:0,2");
  assert.deepEqual(ids(g), ["end"]);
  const before = JSON.stringify(g);
  assert.throws(() => sim.applyGameAction(g, "take3:0,2"));
  assert.equal(JSON.stringify(g), before);
});

test("P0-04 / D10 | full reserve, genuine pass, mandatory evolution before pass", () => {
  const g = fresh(), p = g.players[0];
  g.market.slotsByLevel = {};
  g.tokenPool = [0,0,0,0,0,1];
  p.reserved = ["a","b","c"].map(id => ({ ...card(id), cost: [{ ball_color: 1, number: 9 }] }));
  assert.deepEqual(ids(g), ["reserveMaster"]);
  sim.applyGameAction(g, "reserveMaster");
  assert.equal(p.tokens[5], 1);
  assert.equal(p.reserved.length, 3);
  sim.applyGameAction(g, "end");
  const other = g.players[1];
  other.hand = [{ ...card("base"), evolution: { name: "next", cost: { ball_color: 1, number: 0 } } }];
  g.market.slotsByLevel[4] = [{ ...card("next"), level: 4, cost: [{ball_color: 1, number: 9}] }];
  assert.deepEqual(ids(g), ["evolve:market:4:0:next"]);
  other.hand = [];
  assert.deepEqual(ids(g), ["skip"]);
  sim.applyGameAction(g, "skip");
  assert.equal(g.turn, 2);
});

test("P0-09 | capture, pay, evolve first affordable base and replenish top of deck", () => {
  const g = fresh(), p = g.players[0];
  const base = { ...card("base"), cost: [{ball_color: 0, number: 2}],
    reward: {ball_color: 1, number: 1}, evolution: {name: "next", cost: {ball_color: 1, number: 1}} };
  p.reserved = [base];
  p.tokens = [1,0,0,0,0,1];
  g.market.slotsByLevel[1][0] = card("next");
  const nextId = g.decks.lv1.at(-1).id;
  sim.applyGameAction(g, "buy:reserved:0:0:base");
  assert.deepEqual(plain(p.tokens), [0,0,0,0,0,0]);
  p.hand.push({ ...base, id: "another" });
  sim.applyGameAction(g, "evolve:market:1:0:next");
  assert.deepEqual(Array.from(p.hand, c => c.id), ["next","another"]);
  assert.equal(p.hand[0].stackedCards[0].id, "base");
  assert.equal(g.market.slotsByLevel[1][0].id, nextId);
  assert.equal(g.history.at(-1).revealedCardId, nextId);
  assert.deepEqual(ids(g), ["end"]);
});

test("P0-10 | end opens a return phase; exact legal vectors conserve each color", () => {
  const g = fresh(), p = g.players[0];
  p.tokens = [9,1,1,1,0,0];
  g.perTurn.primaryAction = "take3";
  sim.applyGameAction(g, "end");
  const totals = g.tokenPool.map((count,i) => count + p.tokens[i]);
  const returns = sim.enumerateActions(g);
  assert.equal(returns.length, 7);
  for (const a of returns) {
    assert.equal(a.type, "return");
    assert.equal(a.counts.reduce((sum,n) => sum+n, 0), 2);
    const branch = sim.simulateGameAction(g, a.id);
    assert.deepEqual(plain(branch.tokenPool.map((n,i) => n + branch.players[0].tokens[i])), plain(totals));
    assert.deepEqual(ids(branch), ["end"]);
  }
  assert.equal(g.perTurn.returning, true);
});

test("T02 | four views, unknown slots, public history and frozen policy inputs", () => {
  const g = fresh();
  sim.applyGameAction(g, "take2:0");
  sim.applyGameAction(g, "end");
  const hidden = sim.createSimulation(2, 317);
  Object.assign(hidden, plain(g));
  hidden.decks.lv1.reverse();
  hidden.decks.legend.reverse();
  for (let d=0; d<4; d++) {
    const input = sim.prepareDecision(g,d).input;
    assert.equal(JSON.stringify(input), JSON.stringify(sim.prepareDecision(hidden,d).input));
    const o = input.observation;
    assert.equal(o.players.length, d < 2 ? 1 : 2);
    assert.equal(o.history?.length, d >= 2 ? 2 : undefined);
    assert.equal(o.marketVisible[5][0], d > 0);
    assert.equal(o.market[5][0] === null, d === 0);
    assert.equal(o.decks, undefined);
    assert.ok(Object.isFrozen(o.players[0].tokens));
    assert.ok(Object.isFrozen(input.actions[0]));
  }
  hidden.players[0].hand.push(card("opponent"));
  hidden.market.slotsByLevel[5][0].name = "unavailable target";
  assert.equal(JSON.stringify(sim.prepareDecision(g,0).input), JSON.stringify(sim.prepareDecision(hidden,0).input));
});

test("T03/T04/T08 | aligned finite scores, deterministic fallback, cancellation and staleness", async () => {
  const g = fresh(), ticket = sim.prepareDecision(g,1), input = ticket.input;
  const rows = input.actions.map((a,i) => ({id:a.id, value: (i===1 || i===3) ? -2 : -10}));
  const choose = scorer => sim.scoreDecision(input, scorer);
  assert.equal((await choose(() => rows)).action.id, rows[1].id);
  for (const bad of [[], rows.slice().reverse(), rows.map(row => ({...row, value: Infinity})),
    rows.map(row => ({...row, value: NaN})), Array(rows.length)]) {
    const result = await choose(() => bad);
    assert.equal(result.reason, "invalid-scores");
    assert.equal(result.action.id, input.actions[0].id);
  }
  assert.equal((await choose(null)).reason, "missing-policy");
  assert.equal((await choose(() => { throw Error("load"); })).reason, "policy-error");
  const controller = new AbortController();
  const pending = sim.scoreDecision(input, () => new Promise(() => {}), controller.signal);
  controller.abort();
  assert.deepEqual(plain(await pending), {action:null, reason:"cancelled"});
  sim.applyGameAction(g, "take2:1");
  assert.equal(sim.decisionIsCurrent(g,ticket),false);
  assert.equal(sim.decisionIsCurrent(plain(g),ticket),false);
});

test("T05/T06 | fixed seed replay, independent state copies and round-balanced victory", () => {
  for (const n of [2,3,4]) {
    const g = sim.createSimulation(n,317), other = sim.createSimulation(n,317);
    const before = JSON.stringify(g);
    const id = ids(g).find(id => id.startsWith("reserve:market:"));
    const copy = sim.simulateGameAction(g,id);
    assert.equal(JSON.stringify(g), before);
    sim.applyGameAction(other,id);
    assert.equal(JSON.stringify(copy), JSON.stringify(other));
    assert.equal(other.players[0].reserved.length, 1);
    assert.equal(other.players[0].tokens[5], 1);
    other.players[0].hand = [card("leader",18)];
    for (let seat=0; seat<n; seat++) {
      if (seat) sim.applyGameAction(other,"take3:0,1,2");
      sim.applyGameAction(other,"end");
      assert.equal(other.victoryResolved,seat === n-1);
    }
    assert.equal(sim.rankPlayers(other)[0].index,0);
    assert.deepEqual(ids(other),[]);
  }
});

test("P2 browser policy adapter | published scores cover every action at own visibility", async () => {
  const score = sim.createGameScorer(sim.publishedModelPaths,file=>require("../"+file));
  for (const n of [2,3,4]) {
    const g = sim.createSimulation(n,317);
    for (let d=1; d<4; d++) {
      const {input} = sim.prepareDecision(g,d);
      const scores = await score(input);
      assert.equal(scores.length, input.actions.length);
      assert.equal((await sim.scoreDecision(input, () => scores)).reason, "scored");
    }
  }
});

test("versioned feature rows | observed zero, empty slot and masked card are distinguishable", () => {
  const g = fresh();
  g.market.slotsByLevel[2][0] = null;
  const encode = (game,level) => sim.encodeDecisionInput(sim.prepareDecision(game,level).input);
  const encoded = encode(g,0);
  assert.deepEqual(plain(encoded.actions.map(a => a.id)), ids(g));
  assert.deepEqual(plain(encoded.cards.find(c => c.values[4] === 5).values.slice(0,2)), [0,0]);
  assert.deepEqual(plain(encode(g,1).cards.find(c => c.values[4] === 2).values.slice(0,2)), [1,0]);
  g.decks.lv1.reverse();
  g.players[1].reserved.push(card("opponent-reserve"));
  assert.equal(JSON.stringify(encode(g,0)), JSON.stringify(encoded));
  assert.ok(encode(g,2).cards.some(c => c.id === "opponent-reserve"));
  assert.ok(!encode(g,1).cards.some(c => c.id === "opponent-reserve"));
  assert.equal(encode(g,1).history,null);
  assert.deepEqual(plain(encode(g,2).history),[]);
});

test("D09 | timeout, single candidate, empty terminal and a stale inference retry", async () => {
  const g = fresh();
  g.perTurn.primaryAction = "take2";
  const {input} = sim.prepareDecision(g,1);
  assert.equal(input.actions.length,1);
  const timeout = await sim.scoreDecision(input, () => new Promise(() => {}), undefined, 2);
  assert.equal(timeout.action.id,"end");
  assert.equal(timeout.reason,"timeout");
  let calls = 0;
  const result = await sim.runSimulation(g, {levels:[1,1],maxActions:2,scorer: data => {
    if (++calls === 1) sim.applyGameAction(g,"end");
    return data.actions.map(a => ({id:a.id,value:0}));
  }});
  assert.equal(result.reason,"budget");
  assert.equal(calls,2);
  assert.equal(g.history[1].seat,1);
  g.victoryResolved = true;
  const terminal = sim.prepareDecision(g,1).input;
  assert.equal((await sim.scoreDecision(terminal, () => { throw Error("terminal scorer"); })).reason,"no-decision");
});

test("P0-07 | current winner order: points, undercards, face-up cards, seat", () => {
  const g = fresh();
  for (const [a,b,winner] of [
    [[card("a",18)],[card("b",19)],1],
    [[card("a",18)],[{...card("b",18),underCards:[card("c")]}],1],
    [[card("a",18)],[card("b",9),card("c",9)],1],
    [[card("a",18)],[card("b",18)],0],
  ]) {
    g.players[0].hand = a;
    g.players[1].hand = b;
    assert.equal(sim.rankPlayers(g)[0].index,winner);
  }
});

test("seeded 2/3/4-player automatic games | shared scorer, legal replay, unique outcome", async () => {
  for (const n of [2,3,4]) {
    const g = sim.createSimulation(n,317), replay = sim.createSimulation(n,317);
    const outcome = await sim.runSimulation(g, {levels:Array(n).fill(2), maxActions:500, onDecision(input,result) {
      assert.equal(result.reason,"scored");
      assert.ok(input.actions.some(a => a.id === result.action.id));
      sim.applyGameAction(replay,result.action.id);
    }});
    assert.equal(outcome.reason,"terminal");
    assert.equal(outcome.winner,sim.rankPlayers(replay)[0].index);
    assert.equal(JSON.stringify(replay),JSON.stringify(g));
    assert.deepEqual(ids(replay),[]);
  }
});

test("storage | migrate only legacy L5 seats to L4 and reject new L5 decisions", () => {
  const saved = sim.makeSavePayload(fresh());
  for (const level of [-1,0,1,2,3,4]) {
    saved.players[1].aiLevel = level;
    const restored = sim.restoreGameState(saved);
    const expected = level === 4 ? 3 : level;
    assert.equal(restored.players[1].aiLevel,expected);
    assert.equal(sim.makeSavePayload(restored).players[1].aiLevel,expected);
    assert.equal(saved.players[1].aiLevel,level);
  }
  assert.throws(() => sim.prepareDecision(fresh(),4), /Invalid difficulty/);
});

test("storage | detached save/load snapshots and missing-history mask", () => {
  const g = fresh(), saved = sim.makeSavePayload(g);
  const old = plain(saved);
  delete old.history;
  delete old.historyComplete;
  delete old.perTurn;
  const restored = sim.restoreGameState(old);
  const original = JSON.stringify(old);
  sim.applyGameAction(restored,"take2:0");
  assert.equal(JSON.stringify(old),original);
  assert.equal(sim.prepareDecision(restored,2).input.observation.historyComplete,false);
  sim.applyGameAction(g,"take2:1");
  assert.equal(saved.history.length,0);
});
