const assert = require("node:assert/strict");
const {isMainThread,parentPort} = require("node:worker_threads");
const sim = require("../../game.simulation.cjs");
const {opponentId} = require("../shallow-rules/worker.cjs");
const {rule,winner} = require("../l6-routes/replan.cjs");
const {hash} = require("../l4-oracle/protocol.cjs");
const {arms,evidence,observe,predict,select,finish,forecast} = require("./policy.cjs");

function ready(board,seat) {
  const p = board.perTurn;
  return board.currentPlayerIndex===seat && !p.primaryAction && !p.evolved && !p.returning &&
    sim.rankPlayers(board)[0].trophies>=12 && sim.enumerateActions(board).length>1;
}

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
    assert.equal(fingerprint,prior.fingerprint);
  }
  return {b,prefix,counts,fingerprint};
}

// A cache is scoped to one root. Full move sequences preserve history and
// deck cursors. Neither the real opponent nor the winner is a lookup feature.
function makeCache(prior) {
  const values = new Map(), forecasts = [];
  const key = (moves,self,reply)=>JSON.stringify([moves,self,reply]);
  function add(moves,self,reply,entry) {
    const index = forecasts.length;
    forecasts.push({self,reply,step:moves.length,...entry});
    values.set(key(moves,self,reply),index);
    return index;
  }
  if (prior) {
    for (const c of prior.dynamic.choices) {
      add(prior.dynamic.moves.slice(0,c.step),"R4+","L3",{archive:"dynamic",original:c.original,
        options:c.outcomes.map(([id,winner,length])=>({id,winner,length}))});
    }
    // Only batch 17's L4 roots have terminal outcomes for the L4 simulator.
    // The branch can only be used if the history-based policy requests L4.
    if (prior.actual) add([],"R4+","L4",{archive:"actual",original:prior.first.original,
      options:prior.actual.map(l=>({id:l.moves[0],winner:l.winner,length:l.moves.length}))});
  }
  async function get(b,moves,self,reply) {
    const k = key(moves,self,reply);
    if (values.has(k)) return values.get(k);
    const start = performance.now();
    const {original,options} = await forecast(b,self,reply);
    return add(moves,self,reply,{original,ms:performance.now()-start,
      options:options.map(l=>({id:l.id,winner:l.winner,length:l.moves.length,
        digest:hash(JSON.stringify(l.moves))}))});
  }
  return {get,forecasts};
}

async function play(root,job,arm,cache) {
  const b = structuredClone(root.b), counts = {...root.counts};
  const moves = [], choices = [];
  while (!b.victoryResolved && b.history.length<600) {
    let id;
    if (b.currentPlayerIndex!==job.seat) {
      id = await opponentId(job.opponent,b);
      if (arms[arm]?.adapt) await observe(counts,b,id);
    } else {
      const legal = Array.from(sim.enumerateActions(b),a=>a.id);
      if (legal.length===1) id = legal[0];
      else if (arm==="frozen") {
        const start = performance.now();
        id = await opponentId("L6",b);
        choices.push({id,step:moves.length,ms:performance.now()-start});
      } else {
        const {self,adapt} = arms[arm], reply = predict(counts,adapt);
        const ref = await cache.get(b,moves,self,reply);
        const {options,original} = cache.forecasts[ref];
        assert.deepEqual(options.map(x=>x.id),legal);
        id = select(options,original,job.seat);
        choices.push({id,step:moves.length,ref,...(adapt ? {counts:{...counts}} : {})});
      }
    }
    sim.applyGameAction(b,id);
    moves.push(id);
  }
  const outcome = {moves,choices,winner:winner(b)};
  if (arms[arm]?.adapt) outcome.following = Object.fromEntries(
    Object.keys(counts).map(k=>[k,counts[k]-root.counts[k]]));
  return outcome;
}

// Check each recorded path against the authoritative engine before checkpointing.
function check(root,results,forecasts) {
  for (const [arm,line] of Object.entries(results)) {
    const b = structuredClone(root.b);
    let k = 0;
    for (const [step,id] of line.moves.entries()) {
      assert.ok(!b.victoryResolved);
      if (line.choices && b.currentPlayerIndex===root.b.currentPlayerIndex && sim.enumerateActions(b).length>1) {
        const c = line.choices[k++];
        assert.deepEqual([c.step,c.id],[step,id]);
        if (arm!=="frozen") {
          const d = forecasts[c.ref];
          assert.equal(d.self,arms[arm].self);
          assert.equal(d.reply,predict(c.counts,arms[arm].adapt));
          assert.equal(d.step,step);
          assert.equal(select(d.options,d.original,b.currentPlayerIndex),id);
        }
      }
      sim.applyGameAction(b,id);
    }
    if (line.choices) assert.equal(k,line.choices.length);
    assert.equal(winner(b),line.winner);
  }
  assert.equal(results.once.moves[0],results.legacy.moves[0]);
}

async function evaluate({job,prior,selected}) {
  const root = await opening(job,prior);
  const {prefix,counts,fingerprint} = root, cache = makeCache(prior);
  const row = {...job,selected,prefix,counts,fingerprint,missing:!!root.b.victoryResolved};
  if (row.missing) return {...row,unchanged:winner(root.b)};
  const results = {};
  if (prior) {
    results.legacy = {moves:prior.dynamic.moves,winner:prior.dynamic.winner,archive:"dynamic"};
    results.frozen = {moves:prior.frozen10.moves,winner:prior.frozen10.winner,archive:"frozen10"};
    const line = (prior.actual ?? prior.first.lines).find(l=>l.moves[0]===prior.first.id);
    assert.equal(line.winner,prior.once);
    results.once = line;
  } else {
    results.legacy = await play(root,job,"legacy",cache);
    results.frozen = await play(root,job,"frozen",cache);
    results.once = await finish(root.b,results.legacy.moves[0],"R4+",job.opponent);
  }
  for (const arm of prior ? ["history","self","joint"] : selected ? [selected] : []) {
    results[arm] = await play(root,job,arm,cache);
  }
  check(root,results,cache.forecasts);
  return {...row,results,forecasts:cache.forecasts};
}

if (!isMainThread && require.main===module) parentPort.on("message",async task=>{
  try { parentPort.postMessage({row:await evaluate(task)}); }
  catch (error) { parentPort.postMessage({error:error.stack}); }
});
module.exports = {evaluate,makeCache,ready,play};
