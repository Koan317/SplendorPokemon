const assert = require("node:assert/strict");
const {isMainThread,parentPort} = require("node:worker_threads");
const sim = require("../../game.simulation.cjs");
const {hash} = require("../l4-oracle/protocol.cjs");
const {rule,winner} = require("../l6-routes/replan.cjs");
const {opponentId} = require("../shallow-rules/worker.cjs");
const {ready,play} = require("../l6-continuation/worker.cjs");
const {evidence,observe,predict,select:dynamic} = require("../l6-continuation/policy.cjs");
const {replies,candidates,select,cacheFor} = require("./policy.cjs");

async function opening(job,prior) {
  const b = sim.createSimulation(2,job.seed), prefix = [], counts = evidence();
  while (!b.victoryResolved && prefix.length<600 && !ready(b,job.seat)) {
    const mine = b.currentPlayerIndex===job.seat;
    const id = prior ? prior.prefix[prefix.length] :
      mine ? await rule(b) : await opponentId(job.opponent,b);
    if (!mine) await observe(counts,b,id);
    sim.applyGameAction(b,id);
    prefix.push(id);
  }
  assert.ok(b.victoryResolved || ready(b,job.seat));
  const fingerprint = hash(JSON.stringify(b));
  if (prior) {
    assert.deepEqual(prefix,prior.prefix);
    assert.deepEqual(counts,prior.counts);
    assert.equal(fingerprint,prior.fingerprint);
  }
  return {b,prefix,counts,fingerprint};
}

async function compete(root,job,arm,cache) {
  const b = structuredClone(root.b), counts = {...root.counts};
  const moves = [], choices = [];
  while (!b.victoryResolved && b.history.length<600) {
    let id;
    if (b.currentPlayerIndex!==job.seat) {
      id = await opponentId(job.opponent,b);
      await observe(counts,b,id);
    } else {
      const legal = sim.enumerateActions(b);
      if (legal.length===1) id = legal[0].id;
      else {
        const refs = [];
        for (const reply of replies) refs.push(await cache.get(b,moves,"L3",reply));
        id = select(arm,refs.map(i=>cache.forecasts[i]),job.seat,counts);
        choices.push({step:moves.length,id,refs,counts:{...counts}});
      }
    }
    sim.applyGameAction(b,id);
    moves.push(id);
  }
  return {moves,choices,winner:winner(b)};
}

// One reference must never stand for two different histories. Replay every
// observed action, verify the legal slates and reconstruct all dynamic weights.
async function check(root,results,forecasts) {
  const seat = root.b.currentPlayerIndex, prefixes = new Map();
  for (const [arm,line] of Object.entries(results)) {
    const b = structuredClone(root.b), counts = {...root.counts};
    const archivedFrozen = arm==="frozen" && line.archive==="frozen10";
    let k = 0;
    for (const [step,id] of line.moves.entries()) {
      if (b.currentPlayerIndex!==seat) {
        if (arm!=="frozen") await observe(counts,b,id);
      } else {
        const legal = Array.from(sim.enumerateActions(b),a=>a.id);
        if (legal.length>1 && !archivedFrozen) {
          const c = line.choices[k++];
          assert.deepEqual([c.step,c.id],[step,id]);
          if (arm!=="frozen") {
            assert.deepEqual(c.counts,counts);
            const refs = arm==="joint"?[c.ref]:c.refs;
            const slates = refs.map(ref=>{
              const d = forecasts[ref], prefix = JSON.stringify(line.moves.slice(0,step));
              if (prefixes.has(ref)) assert.equal(prefixes.get(ref),prefix);
              prefixes.set(ref,prefix);
              assert.equal(d.step,step);
              assert.deepEqual(d.options.map(o=>o.id),legal);
              return d;
            });
            if (arm==="joint") {
              const d = slates[0];
              assert.equal(d.reply,predict(counts,true));
              assert.equal(dynamic(d.options,d.original,seat),id);
            } else assert.equal(select(arm,slates,seat,counts),id);
          }
        }
      }
      sim.applyGameAction(b,id);
    }
    if (!archivedFrozen) assert.equal(k,line.choices.length);
    assert.equal(winner(b),line.winner);
  }
  assert.equal(prefixes.size,forecasts.length);
}

async function evaluate({job,prior,selected}) {
  assert.equal(!!prior,job.split==="development");
  if (!prior) assert.ok(candidates.includes(selected));
  const root = await opening(job,prior);
  const {prefix,counts,fingerprint} = root;
  const row = {...job,selected,prefix,counts,fingerprint,missing:!!root.b.victoryResolved};
  if (row.missing) return {...row,unchanged:winner(root.b)};
  const cache = cacheFor(prior), results = {};
  if (prior) {
    results.frozen = prior.results.frozen;
    const {moves,choices,winner} = prior.results.joint;
    results.joint = {moves,winner,choices:[]};
    for (const c of choices) {
      const d = prior.forecasts[c.ref];
      const ref = await cache.get(null,moves.slice(0,c.step),"L3",d.reply);
      assert.equal(cache.forecasts[ref].archive,c.ref);
      results.joint.choices.push({...c,ref});
    }
  } else {
    results.frozen = await play(root,job,"frozen",cache);
    results.joint = await play(root,job,"joint",cache);
  }
  for (const arm of prior?candidates:[selected]) results[arm] = await compete(root,job,arm,cache);
  await check(root,results,cache.forecasts);
  return {...row,results,forecasts:cache.forecasts};
}

if (!isMainThread && require.main===module) parentPort.on("message",async task=>{
  try {
    const row = await evaluate(task);
    parentPort.postMessage({count:1});
    parentPort.postMessage({row});
  } catch (error) { parentPort.postMessage({error:error.stack}); }
});
module.exports = {evaluate,check};
