const assert = require("node:assert/strict");
const sim = require("../../game.simulation.cjs");
const {advance,points} = require("../development-path/search.cjs");
const {choose} = require("../path-study/worker.cjs");
const {cost,bonus,reverse} = require("../path-study/targets.cjs");
const {search,trace} = require("../path-study/search.cjs");
const {baseline} = require("../l6-pilot.cjs");
const {gap} = require("../shallow-rules/policy.cjs");
const {replay} = require("./resources.cjs");

// One switch at most, from public evidence only. A reserved card remains ours.
function alternative(input,target) {
  const o = input.observation, p = o.players.find(p=>p.isSelf);
  if (o.turn>6 || p.hand.length || o.perTurn.primaryAction || o.perTurn.returning) return null;
  const visible = [...p.reserved,...o.market[1]].filter(c=>c?.level===1);
  const b = bonus(p.hand);
  const options = visible.map(c=>({id:c.id,missing:gap(cost(c),p.tokens,b),points:c.point}));
  const old = options.find(c=>c.id===target);
  if (old && (o.turn<2 || !old.missing)) return null;
  const next = options.filter(c=>c.id!==target)
    .sort((a,b)=>a.missing-b.missing || b.points-a.points)[0];
  if (!next || (old && next.missing>=old.missing)) return null;
  return {turn:o.turn,previous:target,oldGap:old?.missing??null,next:next.id,newGap:next.missing,
    reason:!old?"removed":next.missing===0?"ready":"closer"};
}

async function duel(job,source) {
  const b = sim.createSimulation(2,job.seed), moves = [];
  let change = null, first = null, diverged = false;
  while (!b.victoryResolved && moves.length<600) {
    let id;
    if (b.currentPlayerIndex===job.seat) {
      const {input} = sim.prepareDecision(b,2);
      if (!change) {
        const option = alternative(input,source.target);
        if (option) change = {...option,step:moves.length};
      }
      id = await choose(input,change?.next??source.target);
    } else id = diverged ? baseline(b) : source.moves[moves.length];
    if (!change) assert.equal(id,source.moves[moves.length]);
    if (id!==source.moves[moves.length]) diverged = true;
    const e = sim.applyGameAction(b,id);
    if (!first && e.seat===job.seat && e.type==="buy") first = {id:e.cardId,turn:e.turn};
    moves.push(id);
  }
  assert.ok(b.victoryResolved);
  const winner = sim.rankPlayers(b)[0].index;
  if (!diverged) assert.equal(winner,source.winner);
  const check = sim.createSimulation(2,job.seed);
  for (const id of moves) sim.applyGameAction(check,id);
  assert.ok(check.victoryResolved);
  assert.equal(sim.rankPlayers(check)[0].index,winner);
  return {original:source.winner,winner,first,change,diverged,moves};
}

async function live({job,prior}) {
  const results = {};
  for (const target of new Set([prior.cheap,prior.useful])) {
    results[target] = await duel(job,prior.games[target]);
  }
  return {...job,cheap:prior.cheap,useful:prior.useful,results};
}

// Use the first fresh turn after any capture/evolution on the old guided
// trajectory. Do not select roots by whether the old plan eventually succeeded.
function middle({job,prior,budget}) {
  if (prior.missing || !prior.plan) return {...job,skip:"no-plan"};
  const root = replay(sim.createSimulation(2,job.seed),prior.prefix);
  assert.deepEqual(reverse(root,0),prior.plan);
  const acquired = [], moves = [];
  let b = root;
  for (const id of prior.guided.moves) {
    const a = sim.enumerateActions(b).find(x=>x.id===id);
    if (a.type==="buy" || a.type==="evolve") acquired.push(a.cardId);
    moves.push(id);
    b = advance(b,id);
    if (points(b,0)>=18) return {...job,skip:"already-finished"};
    if (acquired.length && !b.perTurn.primaryAction && !b.perTurn.evolved && !b.perTurn.returning) break;
  }
  assert.ok(acquired.length && !b.perTurn.primaryAction && !b.perTurn.evolved && !b.perTurn.returning);
  const old = {items:prior.plan.items.filter(item=>!acquired.includes(item.id))};
  const updated = reverse(b,0);
  if (!updated) return {...job,skip:"no-replacement",moves};
  const same = (left,right)=>left.id===right.id && left.base===right.base;
  const changed = old.items.length!==updated.items.length ||
    old.items.some(t=>!updated.items.some(x=>same(x,t)));
  const limits = {...budget,turns:budget.endTurn};
  function run(plan) {
    const line = search(b,limits,{plan});
    const check = trace(root,[...moves,...line.moves]);
    assert.equal(check.turns,line.turns===null ? null : b.turn-root.turn+line.turns);
    const hits = plan.items.filter(t=>line.acquisitions.some(a=>same(a,t))).map(t=>t.id);
    return {...line,hits};
  }
  const keep = run(old);
  return {...job,moves,turn:b.turn,score:points(b,0),old,updated,changed,keep,replace:changed?run(updated):keep};
}

module.exports = {alternative,live,middle};
