const assert = require("node:assert/strict");
const {isMainThread,parentPort} = require("node:worker_threads");
const {evaluate:play,strictChoice} = require("../l6-timing/game.cjs");
const {reply} = require("../l6-late/worker.cjs");

const arms = split=>split==="development"?["frozen","late","strict"]:["frozen","late","strict","fixed"];

// Once trajectories diverge, compare against frozen on the current board,
// never against the next action of another game.
function inspect(row) {
  const {strict,late,frozen,fixed} = row.results;
  assert.deepEqual(Object.keys(row.results),arms(row.split));
  const active = strict.choices.filter(c=>c.method==="risk");
  const start = active[0]?.step;
  for (const line of [strict,late,fixed].filter(Boolean)) {
    assert.equal(line.choices.find(c=>c.method!=="frozen")?.step,start);
    assert.deepEqual(line.moves.slice(0,start),frozen.moves.slice(0,start));
    if (start===undefined) assert.deepEqual(line.moves,frozen.moves);
  }
  let first = null, kept = 0, improved = 0;
  for (const c of active) {
    const d = row.records[c.ref];
    const pick = strictChoice(d,row.seat,c.base.id);
    assert.deepEqual(pick,{id:c.id,best:c.best,old:c.old});
    if (c.best>c.old) {
      improved++;
      assert.equal(c.id,d.id);
    } else if (c.base.id!==d.id) {
      kept++;
      first ??= {step:c.step,ref:c.ref,score:c.old,previous:d.id,kept:c.id};
    }
  }
  if (first) {
    assert.deepEqual(strict.moves.slice(0,first.step),late.moves.slice(0,first.step));
    const prior = late.choices.find(c=>c.step===first.step);
    assert.equal(prior.ref,first.ref);
    assert.equal(prior.id,first.previous);
    assert.notEqual(first.previous,first.kept);
  } else {
    assert.deepEqual(strict.moves,late.moves);
    assert.equal(strict.winner,late.winner);
  }
  return {start:start??null,decisions:active.length,kept,improved,first};
}

async function evaluate({job,smoke},progress=()=>{}) {
  const row = await play({job,selected:"strict",smoke},progress,arms(job.split),b=>reply(job,b,smoke));
  return {...row,audit:inspect(row)};
}

if (!isMainThread && require.main===module) parentPort.on("message",async task=>{
  try {
    const row = await evaluate(task,()=>parentPort.postMessage({count:0}));
    parentPort.postMessage({count:1});
    parentPort.postMessage({row});
  } catch (e) { parentPort.postMessage({error:e.stack}); }
});
module.exports = {evaluate,inspect,arms};
