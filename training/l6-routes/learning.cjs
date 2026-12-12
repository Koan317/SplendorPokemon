// Two-seat throughput pilot. No production model is written or mutated.
const assert = require("node:assert/strict");
const sim = require("../../game.simulation.cjs");
const {stateFeatures,advanceBranch,startBranch} = require("../l6-search.cjs");
const {weights} = require("../l6-local/model.json");
const {randomSource} = require("../random-legal.cjs");
const {opponentId} = require("../shallow-rules/worker.cjs");
const {hash} = require("../l4-oracle/protocol.cjs");
const {rule,winner} = require("./replan.cjs");
const score = sim.createValueScorer(require("../p4-paired/l3.json"),2);
const digest = model=>hash(JSON.stringify(model));
const initial = () => ({policy:Array(sim.raceFeatures.length+2).fill(0),value:weights.slice()});
const dot = (a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const decks = [null,"lv1","lv2","lv3","rare","legend"];

function distribution(board,model) {
  const {input} = sim.prepareDecision(board,2);
  const prior = score(input);
  const rows = Array.from(sim.raceActionRows(input),({id,x},i)=>{
    const action = input.actions[i];
    assert.equal(id,prior[i].id);
    // Market replenishment uses pop(). Reserved cards trigger no draw.
    const top = action.source==="market" && board.decks[decks[action.level]].at(-1);
    const features = [...x,(top?.point ?? 0)/5,(top?.reward?.number ?? 0)/2];
    const p = Math.max(1e-12,Math.min(1-1e-12,prior[i].value));
    return {id,x:features,logit:Math.log(p/(1-p))+dot(features,model.policy)};
  });
  const max = Math.max(...rows.map(r=>r.logit));
  const z = rows.reduce((s,r)=>s+Math.exp(r.logit-max),0);
  for (const r of rows) r.p = Math.exp(r.logit-max)/z;
  assert.ok(Number.isFinite(z) && z>0);
  return rows;
}

function sample(rows,u) {
  for (const r of rows) if ((u-=r.p)<0) return r;
  return rows.at(-1);
}

function greedy(board,model,search=false) {
  const actions = sim.enumerateActions(board);
  if (actions.length===1) return actions[0].id;
  const ranked = distribution(board,model).sort((a,b)=>b.logit-a.logit);
  if (!search) return ranked[0].id;
  // Match frozen L6's four roots and ten actions, using the snapshot's
  // ranking and leaf weights. Interior moves still use public L3.
  return ranked.slice(0,4).map(r=>advanceBranch(startBranch(board,r.id),10,
    board.currentPlayerIndex,model.value)).reduce((a,b)=>a.value>=b.value?a:b).id;
}

function gradient(rows,chosen) {
  return chosen.x.map((x,j)=>x-rows.reduce((s,r)=>s+r.p*r.x[j],0));
}

async function fixed(name,board) {
  return name==="R4+" ? rule(board) : opponentId(name,board);
}

async function generate({job,model,history}) {
  const board = sim.createSimulation(2,job.seed), random = randomSource(job.rng);
  const moves = [], samples = [], traces = [];
  while (!board.victoryResolved && moves.length<600) {
    const seat = board.currentPlayerIndex;
    let id;
    if (seat===job.seat || job.opponent==="mirror") {
      const actions = sim.enumerateActions(board);
      if (actions.length===1) id = actions[0].id;
      else {
        const rows = distribution(board,model), chosen = sample(rows,random());
        id = chosen.id;
        const x = Array.from(stateFeatures(board,seat));
        samples.push({seat,x,v:sim.valueProbability(model.value,x),g:gradient(rows,chosen)});
        traces.push({step:moves.length,seat,p:chosen.p,legal:rows.map(r=>r.id)});
      }
    } else id = job.opponent==="history" ? greedy(board,history) : await fixed(job.opponent,board);
    sim.applyGameAction(board,id);
    moves.push(id);
  }
  const win = winner(board);
  assert.ok(samples.length);
  const sum = initial();
  sum.value.fill(0);
  for (const {seat,x,v,g} of samples) {
    const error = (Number(win===seat)-v)/samples.length;
    g.forEach((f,i)=>sum.policy[i]+=error*f);
    x.forEach((f,i)=>sum.value[i]+=error*f);
  }
  return {moves,winner:win,traces,gradient:sum};
}

function update(model,rows) {
  assert.ok(rows.length && rows.every(r=>r.parent===digest(model)));
  const next = structuredClone(model);
  for (const key of ["policy","value"]) {
    for (const row of rows) row.gradient[key].forEach((g,i)=>next[key][i]+=g/rows.length);
    assert.ok(next[key].every(Number.isFinite));
  }
  return next;
}

async function match(job,model,search) {
  const board = sim.createSimulation(2,job.seed), moves = [], ms = [];
  while (!board.victoryResolved && moves.length<600) {
    let id;
    if (board.currentPlayerIndex===job.seat) {
      const start = performance.now();
      id = greedy(board,model,search);
      ms.push(performance.now()-start);
    } else id = await fixed(job.opponent,board);
    sim.applyGameAction(board,id);
    moves.push(id);
  }
  return {moves,ms,winner:winner(board)};
}

async function evaluate(task) {
  const {job,model,history,candidate} = task;
  const parent = digest(model);
  if (!candidate) return {...job,parent,history:digest(history),...await generate(task)};
  const base = await match(job,model,false), next = await match(job,candidate,false);
  const search = job.search ? await match(job,candidate,true) : null;
  return {...job,parent,candidate:digest(candidate),base,next,search};
}
module.exports = {initial,digest,distribution,gradient,greedy,update,evaluate};
