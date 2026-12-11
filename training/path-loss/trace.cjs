const assert = require("node:assert/strict");
const sim = require("../../game.simulation.cjs");
const {advance,points,replay,stateKey} = require("../development-path/search.cjs");
const {scoreActions} = require("../shallow-rules/policy.cjs");

// Each distance is the earliest finishing turn counted from the ORIGINAL root,
// after fixing the first k R4 actions. These distances can only increase with k.
function trace(root,prior,budget) {
  const start = performance.now(), seat = root.currentPlayerIndex;
  const line = prior.shallow.line, total = replay(root,line).turns;
  assert.equal(total,prior.shallow.witness.turns);
  assert.ok(prior.free.exact && prior.constrained.exact);
  assert.equal(prior.shallow.first,line[0]);
  const boards = [root], chosen = [];
  for (const id of line) {
    const b = boards.at(-1), input = sim.prepareDecision(b,2).input;
    const rows = scoreActions("R4",input);
    const pick = rows.find(row => row.id===id);
    assert.ok(pick);
    chosen.push({pick,legal:rows.length});
    boards.push(advance(b,id));
  }
  const bounds = boards.map((b,k) => ({lower:Math.max(k ? prior.constrained.lower : prior.free.lower,
    b.turn-root.turn+1),upper:total,witness:line}));
  function offer(path) {
    const turns = replay(root,path).turns;
    for (let k=0;k<bounds.length;k++) {
      if (turns<bounds[k].upper) Object.assign(bounds[k],{upper:turns,witness:path});
      if (line[k]!==path[k]) break;
    }
  }
  for (const branch of prior.branches) if (branch.witness) offer(branch.witness.line);
  offer(prior.free.witness.line);offer(prior.constrained.witness.line);
  assert.equal(bounds[0].upper,prior.free.lower);assert.equal(bounds[1].upper,prior.constrained.lower);
  function propagate() {
    for (let k=bounds.length-2;k>=0;k--) {
      const b=bounds[k],next=bounds[k+1];
      if (next.upper<b.upper) Object.assign(b,{upper:next.upper,witness:next.witness});
      if (chosen[k].legal===1) b.lower=Math.max(b.lower,next.lower);
    }
    for (let k=1;k<bounds.length;k++) {
      const prev=bounds[k-1],b=bounds[k];
      b.lower=Math.max(b.lower,prev.lower);
      if (chosen[k-1].legal===1 && prev.upper<b.upper) Object.assign(b,{upper:prev.upper,witness:prev.witness});
    }
    for (const b of bounds) assert.ok(b.lower<=b.upper);
  }
  propagate();
  const failed = new Set(), cutoff = Symbol("cutoff");
  let nodes=0,hits=0,stop="complete";
  function find(b,deadline) {
    if (b.turn-root.turn+1>deadline) return null;
    if (points(b,seat)>=18) return [];
    const key=deadline+"/"+stateKey(b);
    if (failed.has(key)) {hits++;return null;}
    for (const a of sim.enumerateActions(b)) {
      if (nodes>=budget.nodes) {stop="nodes";throw cutoff;}
      if (nodes%128===0) {
        if (performance.now()-start>=budget.seconds*1000) {stop="time";throw cutoff;}
        if (process.memoryUsage.rss()>=3.75*2**30) {stop="memory";throw cutoff;}
      }
      nodes++;
      const next = advance(b,a.id);
      next.history=[]; // The stationary game's legal moves do not depend on history.
      const rest=find(next,deadline);
      if (rest) return [a.id,...rest];
    }
    if (failed.size<budget.cacheEntries) failed.add(key);
    return null;
  }
  try {
    for (let k=2;k<line.length;k++) {
      const b=bounds[k];
      while (b.lower<b.upper) {
        const rest=find(boards[k],b.lower);
        if (rest) offer([...line.slice(0,k),...rest]);
        else b.lower++;
        propagate();
      }
    }
  } catch (error) {if (error!==cutoff) throw error;}
  propagate();
  const actions=chosen.map(({pick,legal},i) => {
    const from=bounds[i],to=bounds[i+1];
    const lower=Math.max(0,to.lower-from.upper),upper=legal===1 ? 0 : to.upper-from.lower;
    assert.ok(lower<=upper);
    const b=boards[i],action=sim.enumerateActions(b).find(a=>a.id===pick.id);
    const row={step:i+1,turn:b.turn-root.turn+1,trophies:points(b,seat),action,pick,legal,lower,upper};
    if (lower>0) {
      const id=from.witness[i];
      assert.notEqual(id,pick.id);
      const input=sim.prepareDecision(b,2).input;
      row.alternative=input.actions.find(a=>a.id===id);
      assert.ok(row.alternative);
      row.alternativeScore=scoreActions("R4",input).find(a=>a.id===id);
    }
    return row;
  });
  function firstLoss(subset) {
    for (const a of subset) {
      if (a.lower>0) return {status:"proved",step:a.step};
      if (a.upper>0) return {status:"unknown",fromStep:a.step};
    }
    return {status:"none"};
  }
  const totalLoss=total-prior.free.lower;
  if (bounds.every(b=>b.lower===b.upper)) assert.equal(actions.reduce((n,a)=>n+a.lower,0),totalLoss);
  return {bounds,actions,totalLoss,first:firstLoss(actions),firstLater:firstLoss(actions.slice(1)),
    laterLoss:total-prior.constrained.lower,nodes,hits,seconds:(performance.now()-start)/1000,stop};
}
module.exports={trace};
