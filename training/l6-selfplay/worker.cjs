const assert = require("node:assert/strict");
const {isMainThread,parentPort} = require("node:worker_threads");
const sim = require("../../game.simulation.cjs");
const {initial,digest,evaluate:generate,greedy} = require("../l6-routes/learning.cjs");
const {rule,winner} = require("../l6-routes/replan.cjs");
const {opponentId} = require("../shallow-rules/worker.cjs");
const {cpuUs} = require("../l6-mcts/search.cjs");

// Check the official terminal and actor at each sampled decision. The legal
// mask is stored as indices into a per-game dictionary to bound archive size.
function replay(job,line) {
  const b = sim.createSimulation(2,job.seed);
  let i = 0;
  for (const [step,id] of line.moves.entries()) {
    if (line.traces && (b.currentPlayerIndex===job.seat || job.opponent==="mirror")) {
      const legal = Array.from(sim.enumerateActions(b),a=>a.id);
      if (legal.length>1) {
        const t = line.traces[i++];
        assert.deepEqual([t.step,t.seat],[step,b.currentPlayerIndex]);
        assert.ok(t.p>0 && t.p<=1);
        assert.deepEqual(t.legal.map(j=>line.dictionary[j]),legal);
      }
    }
    sim.applyGameAction(b,id);
  }
  if (line.traces) assert.equal(i,line.traces.length);
  assert.equal(winner(b),line.winner);
}

async function train(task) {
  const row = task.job.mix===undefined ? await generate(task) :
    await require("../l6-exploration/policy.cjs").generate(task);
  const index = new Map();
  for (const t of row.traces) t.legal = Array.from(t.legal,id=>{
    if (!index.has(id)) index.set(id,index.size);
    return index.get(id);
  });
  row.dictionary = [...index.keys()];
  replay(task.job,row);
  return row;
}

const opponent = (name,b)=>name==="R4+" ? rule(b) : opponentId(name,b);

// The opponent only sees its usual inputs. Reuse exactly identical prefixes
// within one deal, seat and opponent. Never cache across training snapshots.
async function match(job,model,search,replies) {
  const b = sim.createSimulation(2,job.seed), moves = [], ms = [];
  let cpu = 0;
  while (!b.victoryResolved && moves.length<600) {
    const legal = sim.enumerateActions(b);
    let id = legal[0].id;
    if (legal.length>1 && b.currentPlayerIndex===job.seat) {
      const t = performance.now(), start = cpuUs();
      id = model ? greedy(b,model,search) : await opponent("L6",b);
      cpu+=cpuUs()-start;
      ms.push(performance.now()-t);
    } else if (legal.length>1) {
      const key = JSON.stringify(moves);
      if (!replies.has(key)) replies.set(key,await opponent(job.opponent,b));
      id = replies.get(key);
    }
    sim.applyGameAction(b,id);
    moves.push(id);
  }
  const line = {moves,winner:winner(b),ms,cpu};
  replay(job,line);
  return line;
}

async function assess({job,parent,model,controls}) {
  const replies = new Map(), zero = initial();
  const spec = {parent:[parent,false],next:[model,false],initial:[zero,false],
    searched:[model,true],initialSearch:[zero,true],frozen:[null,true]};
  const results = {}, cached = new Map();
  for (const name of job.arms) {
    if (controls && name!=="next" && name!=="searched" && Object.hasOwn(controls,name)) {
      assert.equal(job.kind,"dev");
      results[name] = controls[name];
      continue;
    }
    const [snapshot,search] = spec[name];
    const key = snapshot ? digest(snapshot)+"/"+search : "frozen";
    if (!cached.has(key)) cached.set(key,await match(job,snapshot,search,replies));
    results[name] = cached.get(key);
  }
  return {...job,parent:digest(parent),candidate:digest(model),results};
}

async function evaluate(task) {
  const t = performance.now();
  const row = task.job.kind==="train" ? await train(task) : await assess(task);
  return {...row,workerMs:performance.now()-t};
}

if (!isMainThread && require.main===module) parentPort.on("message",async task=>{
  try {
    const row = await evaluate(task);
    parentPort.postMessage({count:1});
    parentPort.postMessage({row});
  } catch (e) { parentPort.postMessage({error:e.stack}); }
});
module.exports = {evaluate,replay};
