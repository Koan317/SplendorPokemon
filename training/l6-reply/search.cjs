const assert = require("node:assert/strict");
const sim = require("../../game.simulation.cjs");
const {rankedActions} = require("../l6-search.cjs");
const {frozen} = require("../l6-features/positions.cjs");
const scoreL3 = sim.createValueScorer(require("../p4-paired/l3.json"),2);

const depth = 10;

function firstLine(board,id,limit,meter,inspectReply) {
  const state = sim.simulateGameAction(board,id);
  meter.copies++;
  meter.actions++;
  const path = [id];
  while (path.length < limit && !state.victoryResolved) {
    const id = inspectReply?.(state,path.length) ?? rankedActions(state)[0];
    sim.applyGameAction(state,id);
    meter.actions++;
    path.push(id);
  }
  return {state,path};
}

// Conditional choice model among the two replies. T=1 softmax of the
// opponent's own public L3 logits. These weights are not observed frequencies.
function secondWeight(p,q) {
  const oddsLog = v => {
    const x = Math.min(1-1e-12,Math.max(1e-12,v));
    return Math.log(x)-Math.log1p(-x);
  };
  return 1/(1+Math.exp(oddsLog(p)-oddsLog(q)));
}

function candidate(board,id,arm,limit,meter) {
  const seat = board.currentPlayerIndex;
  let reply = null;
  function inspect(state,prefix) {
    if (reply || state.currentPlayerIndex===seat) return;
    const legal = sim.enumerateActions(state);
    if (legal.length===1) return legal[0].id;
    const scores = scoreL3(sim.prepareDecision(state,2).input).sort((a,b)=>b.value-a.value);
    const utility = [scores[0].value,scores[1].value];
    const second = firstLine(state,scores[1].id,depth-prefix,meter);
    reply = {prefix,first:scores[0].id,path:second.path,utility,
      weight:secondWeight(...utility),value:frozen(second.state,seat)};
    return scores[0].id;
  }
  const line = firstLine(board,id,limit,meter,arm==="B"?inspect:undefined);
  const value = frozen(line.state,seat);
  const result = {id,path:line.path,value,terminal:line.state.victoryResolved};
  if (arm==="B") Object.assign(result,{reply,worst:reply?Math.min(value,reply.value):value,
    expected:reply?value+reply.weight*(reply.value-value):value});
  return result;
}

function measure(board,arm,limits) {
  const meter = {actions:0,copies:0};
  const started = process.threadCpuUsage(), wall = performance.now();
  const ids = Array.from(rankedActions(board)).slice(0,4);
  assert.equal(ids.length,4);
  const lines = ids.map((id,i)=>candidate(board,id,arm,limits?.[i]??depth,meter));
  const wallMs = performance.now()-wall, cpu = process.threadCpuUsage(started);
  return {lines,cost:{...meter,userUs:cpu.user,systemUs:cpu.system,cpuUs:cpu.user+cpu.system,wallMs}};
}

function compare(board,order=0) {
  assert.equal(board.players.length,2);
  const arms = {};
  // C receives only B's measured transition allowance per candidate. Rotate A
  // around this dependency to avoid always charging the first cold call to A.
  for (const arm of [["A","B","C"],["B","C","A"],["B","A","C"]][order%3]) {
    const limits = arm==="C" ? arms.B.lines.map(l=>l.path.length+(l.reply?.path.length??0)) : undefined;
    arms[arm] = measure(board,arm,limits);
  }
  const evidence = arms.A.lines.map((a,i)=>{
    const b = arms.B.lines[i], c = arms.C.lines[i];
    assert.equal(a.id,b.id); assert.equal(a.id,c.id);
    assert.deepEqual(a.path,b.path); assert.equal(a.value,b.value);
    assert.deepEqual(c.path.slice(0,a.path.length),a.path);
    const allowance = a.path.length+(b.reply?.path.length??0);
    assert.ok(c.path.length<=allowance);
    assert.ok(c.path.length===allowance || c.terminal);
    return {id:a.id,path:a.path,reply:b.reply,extension:c.path.slice(a.path.length),allowance,
      scores:{A:a.value,Bworst:b.worst,Bexpected:b.expected,C:c.value}};
  });
  const forks=evidence.filter(l=>l.reply).length;
  assert.equal(arms.A.cost.copies,evidence.length);
  assert.equal(arms.B.cost.copies,evidence.length+forks);
  assert.equal(arms.C.cost.copies,evidence.length);
  assert.equal(arms.B.cost.actions,evidence.reduce((n,l)=>n+l.allowance,0));
  assert.equal(arms.C.cost.actions,evidence.reduce((n,l)=>n+l.path.length+l.extension.length,0));
  return {evidence,costs:Object.fromEntries(Object.entries(arms).map(([k,v])=>[k,v.cost]))};
}
module.exports = {compare,secondWeight,depth};
