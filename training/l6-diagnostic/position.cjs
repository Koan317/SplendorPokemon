const assert = require("node:assert/strict");
const {parentPort,isMainThread} = require("node:worker_threads");
const sim = require("../../game.simulation.cjs");
const {sample,finish,worldSeed} = require("../l4-oracle/position.cjs");
const {reference,sampleWorld} = require("../l6-public-student.cjs");
const {rankedActions,startBranch,advanceBranch,stateFeatures} = require("../l6-search.cjs");
const weights = require("../l6-local/model.json").weights;
const methods = ["l3d10","l3d20","l4d10","l4d20"];
const mean = a => a.reduce((s,v) => s+v,0)/a.length;
const best = (indices,score) => indices.reduce((a,b) => score(b)>score(a) ? b : a);

function estimates(world,id,seat) {
  const legacy = startBranch(world,id);
  const l3d10 = advanceBranch(legacy,10,seat,weights).value;
  const l3d20 = advanceBranch(legacy,20,seat,weights).value;
  const line = startBranch(world,id);
  function extend(depth) {
    const b = line.branch;
    while (line.depth < depth && !b.victoryResolved) {
      let action;
      if (b.currentPlayerIndex === seat) {
        const scores = reference(sim.prepareDecision(b,3).input);
        action = scores.reduce((a,c) => c.value>a.value ? c : a).id;
      } else action = rankedActions(b)[0];
      sim.applyGameAction(b,action);
      line.depth++;
    }
    return b.victoryResolved ? Number(sim.rankPlayers(b)[0].index===seat) : sim.valueProbability(weights,stateFeatures(b,seat));
  }
  const result={l3d10,l3d20,l4d10:extend(10),l4d20:extend(20)};
  assert.ok(Object.values(result).every(v=>Number.isFinite(v) && v>=0 && v<=1));
  return result;
}

function inspectDecks(actual,world,input) {
  assert.deepEqual(JSON.parse(JSON.stringify(sim.prepareDecision(world,3).input)),JSON.parse(JSON.stringify(input)));
  const top = {};
  for (const [tier,deck] of Object.entries(actual.decks)) {
    const ids = Array.from(deck,c => c.id).sort();
    const sampled = world.decks[tier];
    assert.deepEqual(Array.from(sampled,c => c.id).sort(),ids);
    if (!ids.length) continue;
    // Ranks are within the remaining tier. For odd sizes the lower half has floor(N/2) members.
    const low = card => Number(ids.indexOf(card.id)<Math.floor(ids.length/2));
    top[tier] = {size:ids.length,expected:Math.floor(ids.length/2)/ids.length,
      actual:low(deck.at(-1)),sampled:low(sampled.at(-1)),remaining:ids,
      actualId:deck.at(-1).id,sampledId:sampled.at(-1).id};
  }
  return top;
}

async function evaluate({job,prior,fixture},progress) {
  if (fixture) {
    assert.equal(job.k,1);
    prior=await require("../l4-oracle/position.cjs").evaluate({...job,rules:["full"],worlds:2,checkWorlds:1});
  }
  const {n,seat,seed,k} = job;
  const levels = Array.from({length:n},(_,i) => i===seat ? 3 : 2);
  const {input,phase,decks,id,sourceOutcome} = await sample(job,levels);
  const actual = sim.createSimulation(n,seed);
  for (const event of input.observation.history) {
    assert.deepEqual(JSON.stringify(sim.applyGameAction(actual,event.id)),JSON.stringify(event));
  }
  assert.deepEqual(JSON.stringify(actual.decks),JSON.stringify(decks));
  assert.deepEqual(JSON.stringify(sim.prepareDecision(actual,3).input),JSON.stringify(input));
  const ids = Array.from(input.actions,a => a.id), anchor = ids.indexOf(id);
  const order = Array.from(reference(input)).sort((a,b) => b.value-a.value).map(r => ids.indexOf(r.id));
  assert.equal(order[0],anchor);
  const slate = Array.from(rankedActions(actual)).slice(0,4).map(id => ids.indexOf(id));
  assert.ok(slate.every(i => i>=0));
  const scopes = {reference:[anchor],l6:slate,top3:order.slice(0,3),top5:order.slice(0,5),top10:order.slice(0,10),all:order};
  if (prior) {
    assert.deepEqual([prior.job.seed,prior.job.n,prior.job.seat,prior.phase,prior.step],[seed,n,seat,phase,input.observation.history.length]);
    assert.deepEqual(prior.ids,ids);
    assert.deepEqual(prior.referenceRanks,ids.map((_,i) => order.indexOf(i)+1));
    assert.equal(prior.search.length,2*k);
  }
  const selection = [], scores = [], deckStats = {};
  function worldAt(i) {
    const s = prior ? worldSeed(prior.job,i) : 0xa0000000+128*job.index+i;
    const world = sampleWorld(input,s);
    const top = inspectDecks(actual,world,input);
    for (const [tier,t] of Object.entries(top)) {
      const {sampledId,...detail}=t;
      const item = deckStats[tier] ||= {...detail,sampled:0,draws:0,frequencies:{}};
      item.frequencies[sampledId]=(item.frequencies[sampledId] || 0)+1;
      item.sampled+=t.sampled;
      item.draws++;
    }
    return world;
  }
  async function outcomes(world,indices) {
    const results=[];
    for (const i of indices) results.push(await finish(world,ids[i],seat,levels));
    return results;
  }
  const all = ids.map((_,i) => i);
  for (let w=0;w<k;w++) {
    const world = worldAt(w);
    selection.push(prior ? prior.search[w] : await outcomes(world,all));
    scores.push(slate.map(i => estimates(world,ids[i],seat)));
    progress?.(1);
  }
  const utility = i => mean(selection.map(world => Number(world[i][0]===seat)));
  const choices = Object.fromEntries(Object.entries(scopes).map(([name,set]) => [name,best(order.filter(i=>set.includes(i)),utility)]));
  choices.terminal = best(slate,utility);
  for (const name of methods) choices[name] = best(slate,i => mean(scores.map(w => w[slate.indexOf(i)][name])));
  const indices = [...new Set(Object.values(choices))];
  const validation = [];
  for (let w=k;w<2*k;w++) {
    const world=worldAt(w);
    validation.push(prior ? indices.map(i => prior.search[w][i]) : await outcomes(world,indices));
    progress?.(1);
  }
  // The actual omniscient policy observes this single true order. Keep it separate from averaged public recommendations.
  const trueScores=slate.map(i => estimates(actual,ids[i],seat));
  const actualChoices=Object.fromEntries(methods.map(name => [name,best(slate,i => trueScores[slate.indexOf(i)][name])]));
  const actualIndices=[...new Set([...indices,...Object.values(actualChoices),...slate])];
  const original=[];
  for (const i of actualIndices) {
    const cached = prior?.evalIndices.indexOf(i) ?? -1;
    original.push(cached>=0 ? prior.original[cached] : await finish(actual,ids[i],seat,levels));
  }
  assert.deepEqual(original[actualIndices.indexOf(anchor)],sourceOutcome);
  actualChoices.terminal = best(slate,i => Number(original[actualIndices.indexOf(i)][0]===seat));
  const priorGaps={};
  if(prior) for(const [name,i] of Object.entries(prior.chosen)) {
    const col=prior.evalIndices.indexOf(i);
    const gap=w=>Number(w[col][0]===seat)-Number(w[0][0]===seat);
    priorGaps[name]={sampled:mean(prior.validation.map(gap)),source:gap(prior.original)};
  }
  return {index:job.index,split:job.split,seed,n,seat,phase,step:actual.history.length,ids,scopes,choices,
    selection,scores,indices,validation,actualIndices,actualChoices,trueScores,original,deckStats,priorGaps};
}
if (!isMainThread && require.main===module) parentPort.on("message",async task => {
  try {parentPort.postMessage({row:await evaluate(task,count => parentPort.postMessage({count}))});}
  catch (error) {parentPort.postMessage({error:error.stack});}
});
module.exports = {evaluate,methods,inspectDecks,estimates};
