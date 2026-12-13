const assert = require("node:assert/strict");
const sim = require("../../game.simulation.cjs");
const {initial,digest,distribution,greedy} = require("../l6-routes/learning.cjs");
const {pick} = require("../l6-exploration/policy.cjs");
const {checkTrace} = require("../l6-exploration/report.cjs");
const {randomSource} = require("../random-legal.cjs");
const {stateFeatures,startBranch,advanceBranch} = require("../l6-search.cjs");
const {rule,winner} = require("../l6-routes/replan.cjs");
const {opponentId} = require("../shallow-rules/worker.cjs");
const {cpuUs} = require("../l6-mcts/search.cjs");
const {replay} = require("../l6-selfplay/worker.cjs");

function choose(board,model,search) {
  if (!search) return greedy(board,model);
  const ranked = distribution(board,model).sort((a,b)=>b.logit-a.logit);
  return ranked.slice(0,search.width).map(r=>advanceBranch(startBranch(board,r.id),
    search.depth,board.currentPlayerIndex,model.value)).reduce((a,b)=>a.value>=b.value?a:b).id;
}

// Actors can be asynchronous. Record only the focal side's multi-choice timings.
async function play(job,limit,actor,history) {
  const b = sim.createSimulation(2,job.seed), moves = [], ms = [];
  let cpu = 0;
  while (!b.victoryResolved && moves.length<limit) {
    const legal = sim.enumerateActions(b);
    let id = legal[0].id;
    if (legal.length>1) {
      if (b.currentPlayerIndex===job.seat || job.opponent==="mirror") {
        const t = performance.now(), start = cpuUs();
        id = await actor(b,moves.length);
        cpu+=cpuUs()-start;
        ms.push(performance.now()-t);
      } else if (job.opponent==="history") id = greedy(b,history);
      else id = await (job.opponent==="R4+" ? rule(b) : opponentId(job.opponent,b));
      assert.ok(legal.some(a=>a.id===id),"Illegal decision");
    }
    sim.applyGameAction(b,id);
    moves.push(id);
  }
  return {moves,winner:winner(b),ms,cpu};
}

async function train(job,{models,config}) {
  const {parent,history} = models, random = randomSource(job.rng);
  const samples = [], traces = [], dictionary = [], index = new Map();
  const line = await play(job,config.maxActions,(b,step)=>{
    const rows = distribution(b,parent), choice = pick(rows,random(),job.mix);
    const seat = b.currentPlayerIndex, x = Array.from(stateFeatures(b,seat));
    samples.push({seat,x,v:sim.valueProbability(parent.value,x),g:choice.g});
    const legal = rows.map(({id})=>{
      if (!index.has(id)) {
        index.set(id,dictionary.length);
        dictionary.push(id);
      }
      return index.get(id);
    });
    traces.push({step,seat,p:choice.p,original:choice.original,first:choice.first,legal});
    return choice.id;
  },history);
  const gradient = initial();
  gradient.value.fill(0);
  for (const {seat,x,v,g} of samples) {
    const error = (Number(line.winner===seat)-v)/samples.length;
    g.forEach((f,i)=>gradient.policy[i]+=error*f);
    x.forEach((f,i)=>gradient.value[i]+=error*f);
  }
  return {...job,...line,traces,dictionary,gradient,parent:digest(parent)};
}

async function evaluate(job,plan) {
  const {models,config} = plan;
  if (job.kind==="train") return train(job,plan);
  const {candidate,parent,initial} = models;
  const specs = {next:[candidate],parent:[parent],initial:[initial],
    searched:[candidate,config.search],parentSearch:[parent,config.search],
    initialSearch:[initial,config.search]};
  const results = {};
  const diagnostic = job.kind==="attribution";
  if (diagnostic) {
    const next = models["round"+job.round];
    specs.rank = [{policy:next.policy,value:initial.value},config.search];
    specs.leaf = [{policy:initial.policy,value:next.value},config.search];
  }
  // The coordinator attaches the two archived outcomes only after play.
  for (const key of diagnostic?["rank","leaf"]:job.arms) {
    const actor = key==="frozen" ? b=>opponentId("L6",b) : b=>choose(b,...specs[key]);
    results[key] = await play(job,config.maxActions,actor);
  }
  return {...job,results};
}

function validate(row,job,{models}) {
  for (const [k,v] of Object.entries(job)) assert.deepEqual(row[k],v);
  if (job.kind==="attribution") {
    const {base,both} = row.results;
    assert.equal(digest({base,both}),job.controlHash,"Archived controls mismatch");
  }
  if (job.kind==="train") {
    assert.equal(row.parent,digest(models.parent));
    checkTrace(row);
    for (const k of ["policy","value"]) {
      assert.equal(row.gradient[k].length,models.parent[k].length);
      assert.ok(row.gradient[k].every(Number.isFinite));
    }
  } else assert.deepEqual(Object.keys(row.results),job.arms);
  for (const line of job.kind==="train"?[row]:Object.values(row.results)) {
    assert.ok(Number.isFinite(line.cpu) && line.cpu>=0);
    assert.ok(line.ms.every(t=>Number.isFinite(t) && t>=0));
    replay(job,line);
  }
}
module.exports = {evaluate,validate,choose};

if (require.main===module) {
  const {parentPort} = require("node:worker_threads");
  parentPort.on("message",async ({job,models,config})=>{
    try { parentPort.postMessage({row:await evaluate(job,{models,config})}); }
    catch (error) { parentPort.postMessage({error:error.stack}); }
  });
}
