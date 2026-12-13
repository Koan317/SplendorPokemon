const assert = require("node:assert/strict");
const {parentPort} = require("node:worker_threads");
const sim = require("../../game.simulation.cjs");
const {createL4Candidate} = require("./candidate.js");
const models = {
  l3:require("../p4-paired/l3.json"),base:require("../p5-own/l4.json"),
  pair:require("../p5-own-paired/l4.json"),capacity:require("../p5-capacity/models.json"),
  threat:require("../p5-threat/l4.json")
};
const l3 = sim.createValueScorer(models.l3,2);
const l4 = createL4Candidate(sim,models,require("../../cards.json"));
const maxActions = 600;

async function play({seed,n,seat},interference) {
  const board = sim.createSimulation(n,seed);
  const levels = Array(n).fill(2);
  levels[seat] = 3;
  const moves = [], ms = [], changes = [];
  let ties = 0, refillDecisions = 0;
  const result = await sim.runSimulation(board,{levels,maxActions,scorer(input) {
    if (input.difficulty===2) return l3(input);
    const start = performance.now();
    const scores = l4(input,{interference,trace(event) {
      ties++;
      if (event.refillCases>0) refillDecisions++;
      if (event.selectedId!==event.baseId) changes.push({step:moves.length,...event});
    }});
    ms.push(performance.now()-start);
    return scores;
  },onDecision(input,decision) {
    assert.equal(decision.reason,"scored","Unexpected fallback");
    moves.push(decision.action.id);
  }});
  assert.equal(result.reason,"terminal");
  return {winner:result.winner,moves,ms,ties,refillDecisions,changes};
}
async function evaluate(job) {
  const on = await play(job,true);
  const off = job.split==="interference" ? await play(job,false) : null;
  return {job,on,off,peakRssKiB:process.resourceUsage().maxRSS};
}

// Replay against official rules. Verify each claimed change on the public
// input, including the target selected before the paired lines diverged.
function replay({seed,n,seat},line,enabled) {
  const board = sim.createSimulation(n,seed);
  assert.ok(line.moves.length>0 && line.moves.length<=maxActions);
  let decisions = 0, changed = 0;
  for (const [step,id] of line.moves.entries()) {
    if (board.currentPlayerIndex===seat) decisions++;
    if (line.changes[changed]?.step===step) {
      assert.ok(enabled && board.currentPlayerIndex===seat);
      const {input} = sim.prepareDecision(board,3);
      let proof;
      const scores = l4(input,{trace:event=>{ proof = {step,...event}; }});
      assert.deepEqual(line.changes[changed++],proof);
      assert.equal(id,proof.selectedId);
      assert.notEqual(id,proof.baseId);
      assert.equal(id,scores.reduce((a,b)=>a.value>=b.value?a:b).id);
      assert.ok(proof.after<proof.baseAfter && proof.target!==seat);
      assert.ok(proof.selectedGain<proof.baseGain);
      assert.ok(proof.selectedEndGain<proof.baseEndGain);
    }
    sim.applyGameAction(board,id);
  }
  assert.equal(changed,line.changes.length);
  assert.ok(Number.isInteger(line.ties) && line.ties>=changed && line.ties<=(enabled?decisions:0));
  assert.ok(Number.isInteger(line.refillDecisions) && line.refillDecisions<=line.ties &&
    line.refillDecisions>=line.changes.filter(e=>e.refillCases>0).length);
  assert.ok(line.ms.length===decisions && line.ms.every(t=>Number.isFinite(t) && t>=0));
  assert.ok(board.victoryResolved);
  assert.equal(sim.rankPlayers(board)[0].index,line.winner);
}
function validate(row,job) {
  assert.deepEqual(row.job,job);
  assert.ok(Number.isSafeInteger(row.peakRssKiB) && row.peakRssKiB>=0);
  replay(job,row.on,true);
  if (job.split==="adjacent") return assert.equal(row.off,null);
  const {on,off} = row;
  replay(job,off,false);
  const first = on.changes[0];
  if (!first) return assert.deepEqual(on.moves,off.moves);
  assert.equal(on.moves.findIndex((id,i)=>id!==off.moves[i]),first.step);
  assert.equal(off.moves[first.step],first.baseId);
}
if (require.main===module) parentPort.on("message",async job=>{
  try { parentPort.postMessage({row:await evaluate(job)}); }
  catch (error) { parentPort.postMessage({error:error.stack}); }
});
module.exports = {models,l4,maxActions,evaluate,validate};
