const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const sim = require("./simulation.cjs");
const root = path.resolve(__dirname,"..");

test("P7 | release page, card art, token art and policy dependencies are local",()=>{
  const html = fs.readFileSync(path.join(root,"index.html"),"utf8");
  const scripts = Array.from(html.matchAll(/<script src="([^"]+)"/g),m=>m[1]);
  for (const policy of ["l3","l4"]) {
    const index = scripts.indexOf("src/ai/"+policy+".js");
    assert.ok(index>=0 && index<scripts.indexOf("src/ai/policy.js"));
  }
  const cards = Object.values(require("../assets/data/cards.json")).flat();
  const tokens = Array.from(fs.readFileSync(path.join(root,"src/core/constants.js"),"utf8")
    .matchAll(/"(assets\/tokens\/[^"]+)"/g),m=>m[1]);
  assert.equal(tokens.length,6);
  const models = Object.values(sim.publishedModelPaths).flatMap(p=>typeof p==="string"?[p]:Object.values(p));
  for (const file of [...scripts,...models,...cards.map(c=>c.src),...tokens,"styles.css","assets/data/trainers.json"]) {
    assert.ok(fs.statSync(path.join(root,file)).size>0,file);
  }
});

test("P7 | reject damaged board data before replacing an active game",()=>{
  const base = sim.makeSavePayload(sim.createSimulation(2,317));
  for (const change of [
    {players:[]},{players:[base.players[0]]},{currentPlayerIndex:2},{currentPlayerIndex:-1},
    {market:null,decks:null},{history:[null]},
    {turn:0},{tokenPool:[0,0]},{players:[base.players[0],{...base.players[1],tokens:[0,0,-1,0,0,0]}]},
    {players:[{...base.players[0],hand:[null]},base.players[1]]},{decks:{lv1:"bad"}},
    {market:{slotsByLevel:{1:[{id:"bad",cost:[null]}]}}}
  ]) assert.throws(()=>sim.restoreGameState({...base,...change}),/bad payload/);
});

function inventory(board) {
  const tokens = Array.from(board.tokenPool);
  const cards = [];
  function visit(card) {
    if (!card) return;
    cards.push(card.id);
    for (const child of card.stackedCards || card.underCards || card.consumedCards || []) visit(child);
  }
  for (const group of [...Object.values(board.decks),...Object.values(board.market.slotsByLevel)]) group.forEach(visit);
  for (const player of board.players) {
    player.hand.forEach(visit);
    player.reserved.forEach(visit);
    assert.ok(player.reserved.length<=3);
    player.tokens.forEach((v,i)=>{
      assert.ok(Number.isInteger(v) && v>=0 && board.tokenPool[i]>=0);
      tokens[i]+=v;
    });
  }
  return {tokens,cards:cards.sort()};
}

// Complete action histories from d379f33 before the release layout migration.
const {createHash} = require("node:crypto");
const historyHashes = {
  2:"58e7bd809fbc0a461d5018583386d5f8daa4d19e0817f966e2a4fb34c3ea15d6",
  3:"bcc12ab0f92e82dbc52016e7290e87526ad27d2b4e063335ca7b603a0292810f",
  4:"c4a43c9cee7d6f0793d41c1a80bb666d56d79aa684695ef261dde63f1d66a0ff"
};

// Three fixed integration fixtures only. No win-rate estimation or candidate selection.
for (const levels of [[0,2],[1,3,2],[3,0,1,2]]) {
  const n = levels.length;
  test("P7 | "+n+" seats, mixed policies, conservation, mid-game restore and terminal replay",async t=>{
    const seed = 317;
    const board = sim.createSimulation(n,seed);
    board.players.forEach((p,i)=>p.aiLevel=levels[i]);
    const initial = inventory(board);
    const seats = new Set(), times = [];
    let replay, start = performance.now();
    const result = await sim.runSimulation(board,{levels,maxActions:600,onDecision(input,decision) {
      times.push(performance.now()-start);
      const seat = input.observation.seat;
      seats.add(seat);
      assert.equal(input.difficulty,levels[seat]);
      assert.equal(decision.reason,levels[seat]===0?"first-legal":"scored");
      assert.ok(input.actions.some(a=>a.id===decision.action.id));
      assert.deepEqual(inventory(board),initial);
      if (replay) sim.applyGameAction(replay,decision.action.id);
      if (board.history.length===21) replay = sim.restoreGameState(sim.makeSavePayload(board));
      start = performance.now();
    }});
    assert.equal(result.reason,"terminal");
    assert.equal(createHash("sha256").update(JSON.stringify(board.history)).digest("hex"),historyHashes[n]);
    assert.equal(result.winner,n===4 ? 0 : 1);
    assert.equal(seats.size,n);
    assert.equal(replay.victoryResolved,true);
    assert.equal(replay.currentPlayerIndex,n-1);
    assert.equal(sim.rankPlayers(replay)[0].index,result.winner);
    assert.ok(sim.rankPlayers(replay)[0].trophies>=18);
    assert.equal(sim.enumerateActions(replay).length,0);
    assert.deepEqual(sim.makeSavePayload(replay),sim.makeSavePayload(board));
    times.sort((a,b)=>a-b);
    t.diagnostic(JSON.stringify({n,seed,levels,steps:times.length,winnerSeat:result.winner,
      ms:[.5,.95,.99].map(q=>+times[Math.ceil(q*times.length)-1].toFixed(3)),peakRssKiB:process.resourceUsage().maxRSS}));
  });
}
