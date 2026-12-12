// Batch 27 only. Keep the prior, outcome, value gradient and evaluation policy fixed.
const assert = require("node:assert/strict");
const sim = require("../../game.simulation.cjs");
const {stateFeatures} = require("../l6-search.cjs");
const {randomSource} = require("../random-legal.cjs");
const {opponentId} = require("../shallow-rules/worker.cjs");
const {rule,winner} = require("../l6-routes/replan.cjs");
const {initial,digest,distribution,gradient,greedy} = require("../l6-routes/learning.cjs");

// On each region of fixed ranking, dq/dθ = (1-mix) dp/dθ.
// At ties, take the branch chosen by stable first-max, as in greedy().
function pick(rows,u,mix) {
  assert.ok(mix>=0 && mix<1 && u>=0 && u<1);
  const first = rows.reduce((a,b)=>a.logit>=b.logit?a:b);
  const mass = a=>(1-mix)*a.p+(a===first?mix:0);
  const chosen = rows.find(a=>(u-=mass(a))<0) ?? rows.at(-1);
  const p = mass(chosen);
  assert.ok(p>0 && p<=1);
  const scale = (1-mix)*chosen.p/p;
  const g = gradient(rows,chosen).map(x=>scale*x);
  return {id:chosen.id,p,original:chosen.p,first:first.id,g};
}

async function generate({job,model,history}) {
  const b = sim.createSimulation(2,job.seed), random = randomSource(job.rng);
  const moves = [], traces = [], samples = [];
  while (!b.victoryResolved && moves.length<600) {
    const seat = b.currentPlayerIndex;
    let id;
    if (seat===job.seat || job.opponent==="mirror") {
      const legal = sim.enumerateActions(b);
      if (legal.length===1) id = legal[0].id;
      else {
        const rows = distribution(b,model);
        const choice = pick(rows,random(),job.mix);
        id = choice.id;
        const x = Array.from(stateFeatures(b,seat));
        samples.push({seat,x,v:sim.valueProbability(model.value,x),g:choice.g});
        traces.push({step:moves.length,seat,p:choice.p,original:choice.original,
          first:choice.first,legal:rows.map(r=>r.id)});
      }
    } else if (job.opponent==="history") id = greedy(b,history);
    else id = await (job.opponent==="R4+" ? rule(b) : opponentId(job.opponent,b));
    sim.applyGameAction(b,id);
    moves.push(id);
  }
  const win = winner(b), sum = initial();
  assert.ok(samples.length);
  sum.value.fill(0);
  for (const {seat,x,v,g} of samples) {
    const error = (Number(win===seat)-v)/samples.length;
    g.forEach((f,i)=>sum.policy[i]+=error*f);
    x.forEach((f,i)=>sum.value[i]+=error*f);
  }
  return {...job,parent:digest(model),history:digest(history),moves,winner:win,traces,gradient:sum};
}
module.exports = {pick,generate};
