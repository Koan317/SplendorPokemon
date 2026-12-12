const assert = require("node:assert/strict");
const {makeCache} = require("../l6-continuation/worker.cjs");

const replies = ["L3","L4","R4+"], candidates = ["mean","worst","risk"];

// Each reply has at least 20% weight. Share the remaining 40% between
// L3/L4 in inverse proportion to (1 + past mistakes). Use integers for ties.
function weights({seen,L3,L4}) {
  assert.ok(L3>=0 && L4>=0 && L3<=seen && L4<=seen);
  const a = 1+seen-L3, b = 1+seen-L4;
  return [a+3*b,3*a+b,a+b];
}

function select(arm,slates,seat,counts) {
  assert.ok(candidates.includes(arm));
  assert.equal(slates.length,replies.length);
  const {options,original} = slates[0];
  const ids = options.map(o=>o.id);
  for (const [i,s] of slates.entries()) {
    assert.equal(s.reply,replies[i]);
    assert.equal(s.self,"L3");
    assert.equal(s.original,original);
    assert.deepEqual(s.options.map(o=>o.id),ids);
  }
  assert.ok(ids.includes(original));
  const w = weights(counts);
  const scores = ids.map((_,i)=>{
    const wins = slates.map(s=>Number(s.options[i].winner===seat));
    if (arm==="worst") return Math.min(...wins);
    return wins.reduce((v,x,j)=>v+x*(arm==="risk"?w[j]:1),0);
  });
  const best = Math.max(...scores);
  return scores[ids.indexOf(original)]===best ? original : ids[scores.indexOf(best)];
}

// Cache only identical full prefixes within this task. Archive lookup never
// uses a future move, a true opponent identifier or the actual game's result.
function cacheFor(prior) {
  const cache = makeCache(null), available = new Map(), used = new Map();
  const key = (prefix,reply)=>JSON.stringify([prefix,reply]);
  if (prior) for (const name of ["self","joint"]) {
    const {moves,choices} = prior.results[name];
    for (const {ref,step} of choices) {
      const d = prior.forecasts[ref];
      assert.equal(d.self,"L3");
      assert.equal(d.step,step);
      available.set(key(moves.slice(0,step),d.reply),{...d,archive:ref});
    }
  }
  async function get(b,moves,self,reply) {
    assert.equal(self,"L3");
    assert.ok(replies.includes(reply));
    const k = key(moves,reply);
    if (!used.has(k)) {
      const idx = available.has(k) ? cache.forecasts.push(available.get(k))-1 :
        await cache.get(b,moves,self,reply);
      used.set(k,idx);
    }
    return used.get(k);
  }
  return {get,forecasts:cache.forecasts};
}
module.exports = {replies,candidates,weights,select,cacheFor};
