const test=require("node:test");
const assert=require("node:assert/strict");
const sim=require("../game.simulation.cjs");
const {solveEndgame}=require("../training/l6-endgame.cjs");

test("the extra cycle counts seat changes across token returns, from either starting seat",()=>{
  for (const seat of [0,1]) {
    const game=sim.createSimulation(2,113);
    const card=game.market.slotsByLevel[1][0];
    for (const slots of Object.values(game.market.slotsByLevel)) slots.fill(null);
    for (const deck of Object.values(game.decks)) deck.length=0;
    game.tokenPool.fill(0);
    game.currentPlayerIndex=seat;
    game.perTurn.primaryAction="take2";
    game.players[seat].tokens[0]=11;
    game.players[seat].reserved=[{...card,point:18,cost:[]}];
    const snapshot=JSON.stringify(game);
    assert.equal(solveEndgame(game,{entryPlies:1}).winner,null);
    const full=solveEndgame(game,{extraRound:true,entryPlies:1});
    assert.equal(full.winner,seat);
    assert.equal(solveEndgame(game,{extraRound:true,entryPlies:0}).winner,null);
    assert.equal(solveEndgame(game,{extraRound:true,entryPlies:1,depth:3}).winner,null);
    assert.equal(solveEndgame(game,{extraRound:true,nodes:1}).winner,null);
    assert.equal(JSON.stringify(game),snapshot);
    const replay=JSON.parse(snapshot);
    let buy;
    for (const id of full.actions[0].line) {
      if (id.startsWith("buy:")) buy=[replay.turn,replay.currentPlayerIndex];
      sim.applyGameAction(replay,id);
    }
    assert.deepEqual(buy,[game.turn+1,seat]);
    assert.ok(full.actions[0].line.some(id=>id.startsWith("return:")));
    assert.ok(replay.victoryResolved);
  }
});

test("matched windows start at the recorded seat and round; completed proofs agree",()=>{
  const report=require("./l6-extra-round.json");
  assert.equal(new Set([...report.repeat,...report.fresh]).size,48);
  assert.deepEqual(report.groups.map(g=>g.seed),[...report.repeat,...report.fresh]);
  const previous=require("./l6-best-response.json");
  assert.ok(report.fresh.every(seed=>!previous.seeds.includes(seed)));
  for (const g of report.groups) {
    const [anchor,earlier]=g.positions;
    assert.equal(anchor.turn,earlier.turn+1);
    assert.equal(anchor.seat,earlier.seat);
    const board=sim.createSimulation(2,g.seed);
    for (const move of g.moves) {
      const p=g.positions.find(p=>p.step===board.history.length);
      if (p) {
        assert.equal(board.turn,p.turn);
        assert.equal(board.currentPlayerIndex,p.seat);
        for (const name of ["oracle","fixed","student"]) {
          const a=p.short[name],b=p.extended[name];
          assert.ok(Math.max(a.visited,b.visited)<=report.budget.nodes);
          if (a.winner!==null && b.winner!==null) assert.equal(a.winner,b.winner);
          for (const proof of [a,b]) if (proof.winner!==null) {
            const leaf=structuredClone(board);
            for (const id of proof.line) sim.applyGameAction(leaf,id);
            assert.ok(leaf.victoryResolved);
            assert.equal(sim.rankPlayers(leaf)[0].index,proof.winner);
          }
        }
      }
      sim.applyGameAction(board,move);
    }
  }
});
