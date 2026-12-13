const assert = require("node:assert/strict");
const {parentPort} = require("node:worker_threads");
const sim = require("../../game.simulation.cjs");
const {randomSource} = require("../random-legal.cjs");
const {stateFeatures,rankedActions} = require("../l6-search.cjs");
const {initial,distribution,digest} = require("../l6-routes/learning.cjs");
const {rule,winner} = require("../l6-routes/replan.cjs");
const {opponentId} = require("../shallow-rules/worker.cjs");
const {cpuUs} = require("../l6-mcts/search.cjs");
const game = require("../l6-experiment/game.cjs");
const original = require("./branches.cjs");

const search = Object.freeze({width:4,depth:10});
const learner = (job,b)=>job.opponent==="mirror" || b.currentPlayerIndex===job.seat;

async function play(job,{candidate,history}) {
  const training = job.kind==="train";
  const {searchRoot,labelRoot} = job.inputs ? require("../l6-inputs/search.cjs") : original;
  const b = sim.createSimulation(2,job.seed), random = training ? randomSource(job.rng) : null;
  const moves = [], eligible = [], ms = [];
  let root = null, x = null, cpu = 0;
  const choose = (board,model)=>job.inputs ? searchRoot(board,model).id : game.choose(board,model,search);
  const decide = board=>{
    if (learner(job,board)) return choose(board,candidate);
    if (job.opponent==="history") return choose(board,history);
    return job.opponent==="R4+" ? rule(board) : opponentId(job.opponent,board);
  };
  const start = cpuUs();
  while (!b.victoryResolved && moves.length<600) {
    const legal = sim.enumerateActions(b);
    let id = legal[0].id;
    if (legal.length>1 && learner(job,b)) {
      const t = training ? 0 : performance.now(), before = training ? 0 : cpuUs();
      const current = searchRoot(b,candidate);
      id = current.id;
      if (!training) {
        cpu+=cpuUs()-before;
        ms.push(performance.now()-t);
      } else if (current.lines.some(l=>!l.branch.victoryResolved)) {
        // Reservoir sampling keeps one eligible root uniformly, independent of play.
        eligible.push(current.step);
        if (random()<1/eligible.length) {
          root = current;
          x = Array.from(stateFeatures(b,current.seat));
        }
      }
    } else if (legal.length>1) id = await decide(b);
    sim.applyGameAction(b,id);
    moves.push(id);
  }
  const won = winner(b), end = cpuUs();
  if (!training) return {moves,winner:won,ms,cpu};
  const sample = root ? {...await labelRoot(root,decide),x} : null;
  return {moves,winner:won,eligible,sample,mainCpuUs:end-start,extraCpuUs:root?cpuUs()-end:0};
}

async function evaluate({job,models}) {
  if (job.kind==="train") return {...job,...await play(job,models)};
  const config = {search,maxActions:600};
  if (job.inputs) {
    const results = {searched:await play(job,models)};
    if (job.kind==="dev") results.parentSearch = await play(job,{candidate:models.parent});
    // The original evaluator handles the direct arms, fixed baselines and
    // trained 17-input control. Never feed 54 weights to its 17-input search.
    const arms = job.kind==="dev"?["next","initial"]:["initialSearch","frozen"];
    const fixed = await game.evaluate({...job,arms},{models,config});
    Object.assign(results,fixed.results);
    if (job.kind==="dev") {
      assert.equal(models.shadow.value.length,sim.threatFeatureNames.length);
      const old = await game.evaluate({...job,arms:["searched"]},{models:{candidate:models.shadow},config});
      results.shadow = old.results.searched;
    }
    return {...job,results};
  }
  if (job.kind==="holdout") return game.evaluate(job,{models,config});
  const normal = {...job,arms:job.arms.filter(k=>k!=="shadow")};
  const {results} = await game.evaluate(normal,{models,config});
  const extra = await game.evaluate({...job,arms:["searched"]},{models:{candidate:models.shadow},config});
  return {...job,results:{...results,shadow:extra.results.searched}};
}

function validateSample(b,row,model) {
  const s = row.sample, seat = b.currentPlayerIndex;
  assert.equal(s.seat,seat);
  assert.equal(s.id,row.moves[s.step]);
  assert.deepEqual(s.x,Array.from(stateFeatures(b,seat)));
  const ids = distribution(b,initial()).sort((a,b)=>b.logit-a.logit).slice(0,4).map(r=>r.id);
  assert.deepEqual(s.branches.map(z=>z.moves[0]),ids);
  assert.ok(s.branches.some(z=>z.x!==null));
  for (const z of s.branches) {
    const board = structuredClone(b);
    assert.ok(z.moves.length<=10);
    for (const [i,id] of z.moves.entries()) {
      if (i) assert.equal(id,rankedActions(board)[0]);
      sim.applyGameAction(board,id);
    }
    assert.equal(z.actor,board.currentPlayerIndex);
    if (board.victoryResolved) {
      assert.equal(z.x,null);
      assert.equal(z.prediction,z.target);
      assert.deepEqual(z.continuation,[]);
    } else {
      assert.equal(z.moves.length,10);
      const leaf = row.inputs ? require("../l6-inputs/features.cjs").features(board,seat) :
        Array.from(stateFeatures(board,seat));
      assert.deepEqual(z.x,leaf);
      assert.equal(z.prediction,sim.valueProbability(model.value,z.x));
    }
    for (const id of z.continuation) sim.applyGameAction(board,id);
    assert.equal(winner(board),z.winner);
    assert.equal(z.target,Number(seat===z.winner));
  }
  const best = s.branches.reduce((a,b)=>a.prediction>=b.prediction?a:b);
  assert.equal(best.moves[0],s.id);
}

function validate(row,{job,models}) {
  if (job.kind!=="train") {
    game.validate(row,job,{models});
    if (job.kind==="dev") {
      assert.deepEqual(row.results.next.moves,row.results.initial.moves,"Frozen direct policy changed");
      assert.equal(row.results.next.winner,row.results.initial.winner);
    }
    return;
  }
  for (const [k,v] of Object.entries(job)) assert.deepEqual(row[k],v);
  for (const t of [row.mainCpuUs,row.extraCpuUs]) assert.ok(Number.isFinite(t) && t>=0);
  assert.equal(job.source,digest(models.candidate));
  const b = sim.createSimulation(2,job.seed), random = randomSource(job.rng);
  let picked = null, count = 0;
  for (const [step,id] of row.moves.entries()) {
    if (row.eligible[count]===step) {
      assert.ok(learner(job,b) && sim.enumerateActions(b).length>1);
      count++;
      if (random()<1/count) picked = step;
    }
    if (step===row.sample?.step) validateSample(b,row,models.candidate);
    sim.applyGameAction(b,id);
  }
  assert.equal(count,row.eligible.length);
  assert.equal(row.sample?.step??null,picked);
  if (!count) assert.equal(row.sample,null);
  assert.equal(winner(b),row.winner);
}

if (require.main===module) parentPort.on("message",async task=>{
  try { parentPort.postMessage({row:await evaluate(task)}); }
  catch (error) { parentPort.postMessage({error:error.stack}); }
});
module.exports = {evaluate,validate,search};
