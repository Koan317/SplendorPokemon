const assert = require("node:assert/strict");
const sim = require("../../game.simulation.cjs");
const {points} = require("../development-path/search.cjs");
const {baseline} = require("../l6-pilot.cjs");
const {decide} = require("../same-turn/policy.cjs");

const limits = {nodes:60000,seconds:150,horizon:5};

// Finish a path with the public R4 same-turn candidate vs deterministic public L3.
// The prefix includes both seats and must reproduce the opponent at every decision.
async function finish(root,prefix) {
  const b=structuredClone(root),seat=root.currentPlayerIndex,line=[];
  let first18=null;
  while (!b.victoryResolved && b.history.length<600) {
    const acting=b.currentPlayerIndex,turn=b.turn,forced=prefix[line.length];
    let id=forced;
    if (acting!==seat) {
      id=baseline(b);
      if (forced!==undefined) assert.equal(forced,id,"Opponent replay diverged");
    } else if (forced===undefined) id=(await decide(sim.prepareDecision(b,2).input)).id;
    sim.applyGameAction(b,id);line.push(id);
    if (first18===null && points(b,seat)>=18) first18={turns:turn-root.turn+1,steps:line.length};
  }
  assert.ok(b.victoryResolved && line.length>=prefix.length);
  return {first18,line,winner:sim.rankPlayers(b)[0].index};
}

async function search(root,budget=limits) {
  const seat=root.currentPlayerIndex;
  assert.ok(root.players.length===2 && !root.victoryResolved && points(root,seat)<18);
  const original=await finish(root,[]),start=performance.now(),cutoff=Symbol("budget");
  let best=original.first18 ? original : null,lower=1,nodes=0,stop="horizon",impossible=false;
  function visit(b,h,line,layer) {
    const turn=b.turn-root.turn+1;
    if (points(b,seat)>=18) return line.slice();
    if (b.victoryResolved) return null;
    if (turn>h) {layer.deferred=true;return null;}
    const ids=b.currentPlayerIndex===seat ? Array.from(sim.enumerateActions(b),a=>a.id) : [baseline(b)];
    for (const id of ids) {
      if (nodes>=budget.nodes) {stop="nodes";throw cutoff;}
      if (nodes%128===0 && (performance.now()-start)/1000>=budget.seconds) {stop="time";throw cutoff;}
      nodes++;
      line.push(id);
      const hit=visit(sim.simulateGameAction(b,id),h,line,layer);
      line.pop();
      if (hit) return hit;
    }
    return null;
  }
  try {
    while (lower<=budget.horizon && lower!==best?.first18.turns) {
      const layer={deferred:false},hit=visit(root,lower,[],layer);
      if (hit) {
        best=await finish(root,hit);
        assert.deepEqual(best.first18,{turns:lower,steps:hit.length});
        break;
      }
      if (!layer.deferred) {assert.equal(best,null);impossible=true;stop="all-terminal";break;}
      lower++;
    }
  } catch(error) {if (error!==cutoff) throw error;}
  const upper=best?.first18.turns ?? null, exact=upper===lower;
  if (exact) stop="proved";
  return {lower:impossible?null:lower,upper,exact,impossible,stop,nodes,original,best,seconds:(performance.now()-start)/1000};
}
module.exports={search,limits};
