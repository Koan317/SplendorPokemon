const assert=require("node:assert/strict");
const sim=require("../../game.simulation.cjs");
const {rankedActions,evaluateBranch}=require("../l6-search.cjs");
const {solveEndgame,limits}=require("../l6-endgame.cjs");
const {weights}=require("../l6-local/model.json");
const {createProfile,stateKey}=require("./profile.cjs");

function classify(actions,slate,pick,seat) {
  const labels=new Map(actions.map(a=>[a.id,a.winner]));
  assert.ok(slate.includes(pick) && slate.every(id=>labels.has(id)));
  const wins=actions.filter(a=>a.winner===seat).map(a=>a.id);
  const inside=slate.filter(id=>labels.get(id)===seat);
  const lost=slate.filter(id=>labels.get(id)===1-seat);
  const unknown=slate.filter(id=>labels.get(id)===null);
  const mixed=inside.length>0 && lost.length>0;
  return {legalWins:wins.length,legalLosses:actions.filter(a=>a.winner===1-seat).length,
    legalUnknown:actions.filter(a=>a.winner===null).length,insideWins:inside.length,
    insideLosses:lost.length,insideUnknown:unknown.length,discardedWins:wins.length-inside.length,
    allWinsExcluded:wins.length>0 && !inside.length && !unknown.length,
    exclusionUnresolved:wins.length>0 && !inside.length && unknown.length>0,
    mixed,canRescue:mixed && labels.get(pick)===1-seat,canSpoil:mixed && labels.get(pick)===seat};
}

function inspectRoot(board,phase,proof,preset,profiled) {
  const seat=board.currentPlayerIndex,observer=profiled?createProfile():null;
  if (!proof || profiled) {
    const exact=solveEndgame(board,{...preset,onVisit:observer?.visit});
    if (proof) {
      for (const key of ["seat","winner","actions","visited","cutoffs"]) assert.deepEqual(exact[key],proof[key]);
    } else proof=exact;
    if (observer) assert.equal(observer.result().visits,exact.visited);
  }
  assert.equal(proof.seat,seat);
  assert.deepEqual(proof.actions.map(a=>a.id),Array.from(sim.enumerateActions(board),a=>a.id));
  const slate=Array.from(rankedActions(board)).slice(0,4);
  const scores=slate.map(id=>evaluateBranch(board,id,weights).value);
  const pick=slate[scores.indexOf(Math.max(...scores))];
  if (proof.reference!==undefined) assert.equal(pick,proof.reference);
  for (const a of proof.actions) {
    if (a.winner===null) continue;
    assert.ok([0,1].includes(a.winner));
    assert.equal(a.line[0],a.id);
    const leaf=structuredClone(board);
    for (const id of a.line) sim.applyGameAction(leaf,id);
    assert.ok(leaf.victoryResolved);assert.equal(sim.rankPlayers(leaf)[0].index,a.winner);
  }
  return {step:board.history.length,turn:board.turn,seat,phase,rootHash:stateKey(board),preset,
    winner:proof.winner,actions:proof.actions,visited:proof.visited,cutoffs:proof.cutoffs,
    slate,scores,pick,coverage:classify(proof.actions,slate,pick,seat),profile:observer?.result()??null};
}

function inspect({job,game,profileSteps,extendEarlier,earlierLimits},progress) {
  const board=sim.createSimulation(2,job.seed),positions=[];
  assert.equal(game.seed,job.seed);assert.equal(game.l6Seat,job.l6Seat);
  const byStep=new Map(game.positions.map(p=>[p.step,p]));
  assert.equal(byStep.size,game.positions.length);
  const anchor=game.positions.find(p=>p.phase==="preceding");
  let earlier=null;
  for (const [step,id] of game.trajectory.entries()) {
    const p=byStep.get(step);
    if (p) {
      assert.equal(p.turn,board.turn);
      positions.push(inspectRoot(board,p.phase,p,{...limits,entryPlies:p.entryPlies},profileSteps.includes(step)));
      progress?.(1);
    }
    if (extendEarlier && anchor && !earlier && board.turn===anchor.turn-1 && board.currentPlayerIndex===anchor.seat &&
        !board.perTurn.primaryAction && sim.enumerateActions(board).length>1) earlier=structuredClone(board);
    sim.applyGameAction(board,id);
  }
  assert.ok(board.victoryResolved);assert.equal(sim.rankPlayers(board)[0].index,game.winner);
  assert.equal(positions.length,byStep.size);
  if (earlier) {
    assert.ok(!byStep.has(earlier.history.length));
    positions.push(inspectRoot(earlier,"earlier",null,earlierLimits,profileSteps.includes("earlier")));
    progress?.(1);
  }
  return {...job,winner:game.winner,trajectory:game.trajectory,positions,earlierRequested:extendEarlier,earlierFound:!!earlier};
}
module.exports={classify,inspectRoot,inspect};
