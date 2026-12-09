const test = require("node:test");
const assert = require("node:assert/strict");
const sim = require("../game.simulation.cjs");
const {solveEndgame} = require("../training/l6-endgame.cjs");

function lastRound() {
  const game = sim.createSimulation(2,113);
  const card = game.market.slotsByLevel[1][0];
  for (const slots of Object.values(game.market.slotsByLevel)) slots.fill(null);
  for (const deck of Object.values(game.decks)) deck.length=0;
  game.market.slotsByLevel[1][0]={...card,id:"winning-capture",point:2,cost:[]};
  [18,17].forEach((point,i)=>game.players[i].hand.push({...card,id:"score"+i,point}));
  game.endTriggered=true;
  game.endTriggerTurn=game.turn;
  game.perTurn.primaryAction="take2";
  return game;
}

// Slow independent enumeration: no cutoffs or early exit, every child goes to official settlement.
function exhaustive(game,entryPlies=0) {
  if (game.victoryResolved) return sim.rankPlayers(game)[0].index;
  if (!game.endTriggered && entryPlies<=0) return null;
  const winners = sim.enumerateActions(game).map(a=>exhaustive(sim.simulateGameAction(game,a.id),entryPlies-1));
  if (winners.includes(game.currentPlayerIndex)) return game.currentPlayerIndex;
  return winners.includes(null) ? null : 1-game.currentPlayerIndex;
}

test("exact labels match full enumeration, including opponent replies and consecutive same-seat actions",()=>{
  const first=lastRound();
  for (const game of [first,sim.simulateGameAction(first,"end")]) {
    const snapshot=JSON.stringify(game);
    const result=solveEndgame(game);
    assert.equal(result.winner,1);
    assert.deepEqual(result.actions.map(a=>a.id),Array.from(sim.enumerateActions(game),a=>a.id));
    for (const {id,winner,line} of result.actions) {
      assert.equal(winner,exhaustive(sim.simulateGameAction(game,id)));
      const leaf=JSON.parse(snapshot);
      assert.equal(line[0],id);
      for (const move of line) sim.applyGameAction(leaf,move);
      assert.ok(leaf.victoryResolved);
      assert.equal(winner,sim.rankPlayers(leaf)[0].index);
    }
    assert.equal(JSON.stringify(game),snapshot);
  }
});

test("unresolved siblings cannot establish a loss, and a known win survives budget exhaustion",()=>{
  const game=sim.simulateGameAction(lastRound(),"end");
  assert.equal(solveEndgame(game,{nodes:0}).winner,null);
  assert.equal(solveEndgame(game,{depth:1}).winner,null);
  const partial=solveEndgame(game,{nodes:2});
  assert.equal(partial.winner,1);
  assert.ok(partial.actions.some(a=>a.winner===null));
  assert.ok(partial.cutoffs.nodes);
  const outside=solveEndgame(sim.createSimulation(2,113));
  assert.ok(outside.actions.every(a=>a.winner===null));
  assert.ok(outside.cutoffs.outside);
  const won=sim.simulateGameAction(sim.simulateGameAction(game,partial.actions[0].id),"end");
  assert.equal(solveEndgame(won,{nodes:0,depth:0}).winner,1);
  assert.throws(()=>solveEndgame(sim.createSimulation(3,113)),RangeError);
});

test("a winning first move can still lose when the acting policy controls the follow-up",()=>{
  const game=sim.simulateGameAction(lastRound(),"end");
  const card=game.market.slotsByLevel[1][0];
  game.players[1].hand.push({...card,id:"base",name:"base",point:0,
    evolution:{name:"upgrade",cost:{ball_color:0,number:0}}});
  game.market.slotsByLevel[1][1]={...card,id:"upgrade",name:"upgrade",point:0,evolution:null};
  const evolve=sim.enumerateActions(game).find(a=>a.type==="evolve" && a.cardId==="upgrade").id;
  const proof=solveEndgame(game);
  assert.equal(proof.actions.find(a=>a.id===evolve).winner,1);
  const choose=board=>{
    const actions=sim.enumerateActions(board);
    if (!board.perTurn.evolved) return evolve;
    return (actions.find(a=>a.type==="reserve") ?? actions[0]).id;
  };
  const actual=solveEndgame(game,{rootPolicy:choose});
  assert.equal(actual.actions[0].id,evolve);
  assert.equal(actual.winner,0);
  assert.equal(solveEndgame(game,{nodes:1,rootPolicy:choose}).winner,null);
});

test("replay saved outcomes against the official engine and cross-check real mixed endgames by exhaustive search",()=>{
  const data=require("./l6-endgame.json");
  assert.equal(new Set([...data.seeds,...data.mirrorSeeds]).size,128);
  let compared=0, verifiedMistakes=0;
  for (const game of data.games) {
    const board=sim.createSimulation(2,game.seed);
    const samples=new Map(game.positions.map(p=>[p.step,p]));
    for (const move of game.trajectory) {
      const p=samples.get(board.history.length);
      if (p) {
        assert.deepEqual(p.actions.map(a=>a.id),Array.from(sim.enumerateActions(board),a=>a.id));
        assert.equal(board.currentPlayerIndex,p.seat);
        assert.ok(p.visited<=data.limits.nodes);
        const mixed=p.actions.some(a=>a.winner===0) && p.actions.some(a=>a.winner===1);
        if (mixed && p.phase==="final" && compared<4) {
          for (const a of p.actions) assert.equal(a.winner,exhaustive(sim.simulateGameAction(board,a.id)));
          compared++;
        }
        const selected=p.actions.find(a=>a.id===p.reference);
        const winning=p.actions.find(a=>a.winner===p.seat);
        if (winning && selected.winner===1-p.seat) {
          for (const a of [selected,winning]) {
            assert.equal(a.winner,exhaustive(sim.simulateGameAction(board,a.id),p.entryPlies-1));
          }
          verifiedMistakes++;
        }
      }
      sim.applyGameAction(board,move);
    }
    assert.ok(board.victoryResolved);
    assert.equal(sim.rankPlayers(board)[0].index,game.winner);
  }
  assert.equal(compared,4);
  assert.ok(verifiedMistakes>0);
});
