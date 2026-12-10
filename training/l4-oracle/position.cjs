// A public position is sampled before any counterfactual is evaluated.
const assert = require("node:assert/strict");
const sim = require("../../game.simulation.cjs");
const {reference,sampleWorld} = require("../l6-public-student.cjs");
const {randomSource} = require("../random-legal.cjs");
const l3 = sim.createValueScorer(require("../p4-paired/l3.json"),2);
const scorer = input => input.difficulty === 3 ? reference(input) : l3(input);
const checked = (_,result) => assert.equal(result.reason,"scored");
const policies = {
  full:{fraction:1,conservative:false}, guarded:{fraction:1,conservative:true},
  half:{fraction:0.5,conservative:false}, halfGuarded:{fraction:0.5,conservative:true}
};

async function sample(job,levels) {
  const {n,seed,seat,stage} = job;
  const game = sim.createSimulation(n,seed);
  const random = randomSource(seed ^ Math.imul(seat+n*4,0x9e3779b9));
  const bins = [0,0,0], roots = [];
  const result = await sim.runSimulation(game,{levels,maxActions:600,onDecision:checked,scorer(input) {
    if (input.difficulty === 3 && input.actions.length > 1) {
      const phase = game.turn <= 3 ? 0 : game.turn <= 12 ? 1 : 2;
      if (random() < 1 / ++bins[phase]) roots[phase] = {input,decks:structuredClone(game.decks)};
    }
    return scorer(input);
  }});
  assert.equal(result.reason,"terminal");
  const phase = [stage,(stage+1)%3,(stage+2)%3].find(i => roots[i]);
  assert.notEqual(phase,undefined);
  const {input,decks} = roots[phase];
  return {input,decks,phase,bins,id:game.history[input.observation.history.length].id,
    sourceOutcome:[result.winner,game.history.length]};
}

async function finish(world,id,seat,levels) {
  const branch = sim.simulateGameAction(world,id);
  if (!branch.victoryResolved) {
    const result = await sim.runSimulation(branch,{levels,scorer,maxActions:600-branch.history.length,onDecision:checked});
    assert.equal(result.reason,"terminal");
  }
  const winner = sim.rankPlayers(branch)[0].index;
  assert.ok(winner >= 0 && winner < levels.length && branch.history.length <= 600);
  return [winner,branch.history.length];
}

function choose(search,seat,anchor,rule) {
  const size = Math.max(1,Math.floor(search.length*rule.fraction));
  const wins = search[0].map((_,i) => search.slice(0,size).filter(world => world[i][0] === seat).length);
  const top = wins.indexOf(Math.max(...wins));
  const margin = rule.conservative ? Math.ceil(Math.sqrt(size)) : 1;
  return wins[top]-wins[anchor] >= margin ? top : anchor;
}

function worldSeed(job,index) {
  // Source boards, search worlds and independent evaluation worlds have disjoint IDs.
  return 0xc0000000 + job.index*128 + index;
}

async function evaluate(job,progress) {
  const {seat,n} = job;
  const levels = Array.from({length:n},(_,i) => i === seat ? 3 : 2);
  const {input,decks,phase,bins,id,sourceOutcome} = await sample(job,levels);
  const ids = Array.from(input.actions,a => a.id);
  const anchor = ids.indexOf(id);
  assert.ok(anchor >= 0 && new Set(ids).size === ids.length);
  const order = Array.from(reference(input)).sort((a,b) => b.value-a.value).map(r => r.id);
  assert.equal(order[0],id);
  const search = [], validation = [];
  async function simulate(index,indices) {
    const world = sampleWorld(input,worldSeed(job,index));
    assert.deepEqual(Array.from(sim.enumerateActions(world),a => a.id),ids);
    const results = [];
    for (const i of indices) results.push(await finish(world,ids[i],seat,levels));
    progress?.(results.length);
    return results;
  }
  const all = ids.map((_,i) => i);
  for (let i=0;i<job.worlds;i++) search.push(await simulate(i,all));
  const chosen = Object.fromEntries(job.rules.map(key => [key,choose(search,seat,anchor,policies[key])]));
  const evalIndices = [...new Set([anchor,...Object.values(chosen)])];
  for (let i=0;i<job.checkWorlds;i++) validation.push(await simulate(64+i,evalIndices));
  // Only after every choice is frozen, replay both sides on the actual source decks as a separate check.
  const actual = {...sim.publicCounterfactualBoard(input),decks,history:input.observation.history,
    historyComplete:input.observation.historyComplete};
  const original = [];
  for (const i of evalIndices) original.push(await finish(actual,ids[i],seat,levels));
  assert.deepEqual(original[0],sourceOutcome);
  progress?.(original.length);
  return {job,phase,bins,turn:input.observation.turn,step:input.observation.history.length,
    ids,referenceRanks:ids.map(id => order.indexOf(id)+1),anchor,search,chosen,evalIndices,validation,original};
}
module.exports = {evaluate,choose,policies,worldSeed,sample,finish};
