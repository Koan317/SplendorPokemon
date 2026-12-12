const assert = require("node:assert/strict");
const {isMainThread,parentPort} = require("node:worker_threads");
const sim = require("../../game.simulation.cjs");
const {winner} = require("../l6-routes/replan.cjs");
const {opponentId} = require("../shallow-rules/worker.cjs");
const {decision} = require("../l6-budget/search.cjs");
const {mcts} = require("../l6-mcts/search.cjs");
const {frozen} = require("../l6-mcts/game.cjs");
const timing = require("../l6-timing/game.cjs");

const arms = ["frozen","late","fixed"];
const opponents = ["L4","L6","linear20","mcts"];
const visits = smoke=>smoke?4:128;

// Only the match scheduler receives the actual opponent. The three forecast
// policies and the locked selector remain those of batch 22.
function reply(job,b,smoke) {
  if (job.opponent==="linear20") return decision(b,"linear").id;
  if (job.opponent==="mcts") {
    const seed = (job.replySeed^Math.imul(b.history.length+1,0x9e3779b1))>>>0;
    return mcts(b,visits(smoke),seed).id;
  }
  assert.ok(job.opponent==="L4" || job.opponent==="L6");
  return opponentId(job.opponent,b);
}

function votes(row,choice,id) {
  const d = row.records[choice.ref], i = d.ids.indexOf(id);
  assert.ok(i>=0);
  return d.tables.reduce((n,t)=>n+Number(Number(t.winners[i])===row.seat),0);
}

// Derive the first divergence from the complete paired trajectories, not
// from when the more expensive policy first had an opportunity to intervene.
function inspect(row) {
  const {late,frozen:base,fixed} = row.results, seat = row.seat;
  const first = late.choices.find(c=>c.method==="risk");
  const flat = fixed.choices.find(c=>c.method==="fixed");
  assert.equal(first?.step,flat?.step);
  for (const line of [late,fixed]) {
    const end = first?.step ?? line.moves.length;
    assert.deepEqual(line.moves.slice(0,end),base.moves.slice(0,end));
    if (!first) assert.deepEqual(line.moves,base.moves);
  }
  const step = late.moves.findIndex((id,i)=>base.moves[i]!==id);
  const info = {firstStep:first?.step??null,firstVotes:first?votes(row,first,first.id):null,
    won:late.winner===seat,baselineWon:base.winner===seat,change:null};
  if (step<0) {
    assert.deepEqual(late.moves,base.moves);
    assert.equal(late.winner,base.winner);
    return info;
  }
  const c = late.choices.find(c=>c.step===step);
  assert.equal(c?.method,"risk");
  const old = base.moves[step], b = sim.createSimulation(2,row.seed);
  for (const id of late.moves.slice(0,step)) sim.applyGameAction(b,id);
  assert.equal(b.currentPlayerIndex,seat);
  info.change = {step,turn:b.turn,score:sim.rankPlayers(b).find(p=>p.index===seat).trophies,
    leader:sim.rankPlayers(b)[0].trophies,old,id:c.id,oldVotes:votes(row,c,old),votes:votes(row,c,c.id)};
  return info;
}

// Post-game diagnostic only. At the first disagreement, keep the new move
// once, then revert to the baseline on every later focal decision.
async function once(job,moves,smoke) {
  const b = sim.createSimulation(2,job.seed);
  for (const id of moves) sim.applyGameAction(b,id);
  const suffix = [];
  while (!b.victoryResolved && b.history.length<600) {
    const legal = sim.enumerateActions(b);
    const id = legal.length===1 ? legal[0].id : b.currentPlayerIndex===job.seat ?
      frozen(b).id : await reply(job,b,smoke);
    sim.applyGameAction(b,id);
    suffix.push(id);
  }
  return {suffix,winner:winner(b)};
}

function checkDiagnostic(row) {
  const info = inspect(row);
  assert.deepEqual(row.diagnostic,info);
  if (!info.won && info.baselineWon) {
    assert.ok(info.change && row.once);
    const b = sim.createSimulation(2,row.seed);
    const prefix = row.results.late.moves.slice(0,info.change.step+1);
    for (const id of [...prefix,...row.once.suffix]) sim.applyGameAction(b,id);
    assert.equal(winner(b),row.once.winner);
  } else assert.equal(row.once,undefined);
}

async function evaluate({job,smoke},progress=()=>{}) {
  const row = await timing.evaluate({job,selected:"late",smoke},progress,arms,b=>reply(job,b,smoke));
  const d = row.diagnostic = inspect(row);
  if (!d.won && d.baselineWon) {
    row.once = await once(job,row.results.late.moves.slice(0,d.change.step+1),smoke);
  }
  checkDiagnostic(row);
  return row;
}

if (!isMainThread && require.main===module) parentPort.on("message",async task=>{
  try {
    const row = await evaluate(task,()=>parentPort.postMessage({count:0}));
    parentPort.postMessage({count:1});
    parentPort.postMessage({row});
  } catch (e) { parentPort.postMessage({error:e.stack}); }
});
module.exports = {arms,opponents,visits,reply,inspect,once,checkDiagnostic,evaluate};
