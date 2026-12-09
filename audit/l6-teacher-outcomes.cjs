const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {isMainThread,parentPort,workerData} = require("node:worker_threads");
const sim = require("../game.simulation.cjs");
const {reference,trainingPhase,shortlist,labelPosition,sampleWorld} = require("../training/l6-public-student.cjs");
const {base,paired,hash} = require("../training/p5-capacity-data.cjs");
const {randomSource} = require("../training/random-legal.cjs");
const {runSeedShards} = require("../training/seed-workers.cjs");
const {freshSeeds} = require("./l6-pruning-pairs.cjs");
const transfer = require("../training/l6-public-transfer/fit.json");
const opponent = require("../training/p4-paired/l3.json");
const l3 = sim.createValueScorer(opponent,2);
const mean = values => values.reduce((a,b) => a+b,0)/values.length;
const levelsFor = seat => Array.from({length:4},(_,i) => i === seat ? 3 : 2);
const scorer = input => input.difficulty === 3 ? reference(input) : l3(input);
const check = (_,result) => assert.equal(result.reason,"scored");

// Reservoir sampling examines the public decision before the reference takes its action.
async function sampleRoots(seed,seat,random) {
  const game = sim.createSimulation(4,seed);
  const stages = new Map();
  const result = await sim.runSimulation(game,{levels:levelsFor(seat),maxActions:600,onDecision:check,
    scorer(input) {
      if (input.difficulty === 3 && trainingPhase(input)) {
        const stage = game.turn <= 3 ? "opening" : game.turn <= 12 ? "middle" : "late";
        const bin = stages.get(stage) || {stage,seen:0};
        if (random() < 1 / ++bin.seen) bin.root = structuredClone(game);
        stages.set(stage,bin);
      }
      return scorer(input);
    }});
  assert.equal(result.reason,"terminal");
  return {stages,winner:result.winner,history:game.history};
}

async function finish(root,id,seat) {
  const branch = sim.simulateGameAction(root,id);
  if (!branch.victoryResolved) {
    const result = await sim.runSimulation(branch,{levels:levelsFor(seat),scorer,onDecision:check,
      maxActions:600-branch.history.length});
    assert.equal(result.reason,"terminal");
  }
  return {winner:sim.rankPlayers(branch)[0].index,steps:branch.history.length};
}

async function compare(root,ids,seat) {
  const outcomes = [];
  for (const id of ids) outcomes.push(await finish(root,id,seat));
  return outcomes;
}

function choose(scores,choices) {
  // Keep the reference on a tie with it. Other tied alternatives use legal-action order.
  return scores.reduce((best,value,i) => value > scores[best] ||
    (best !== 0 && value === scores[best] && choices[i].index < choices[best].index) ? i : best,0);
}

async function evaluateSeed({seed,index}) {
  const rows = [];
  for (let seat=0;seat<4;seat++) {
    const random = randomSource(seed ^ Math.imul(seat+1,0x9e3779b9));
    const {stages,winner,history} = await sampleRoots(seed,seat,random);
    for (const [phase,{root,seen}] of stages) {
      const {input} = sim.prepareDecision(root,3);
      const {choices} = shortlist(input);
      const step = root.history.length;
      const row = {seat,phase,turn:root.turn,step,seen,referenceId:history[step].id};
      rows.push(row);
      if (choices.length < 2) continue;
      assert.equal(choices[0].id,row.referenceId);
      const stageIndex = ["opening","middle","late"].indexOf(phase);
      // Disjoint deterministic sampler seeds for all positions, independent of source deck IDs.
      const start = 0x44100000 + ((index*4+seat)*3+stageIndex)*8;
      const worldSeeds = Array.from({length:8},(_,i) => start+i);
      const predictions = labelPosition(input,choices,worldSeeds.slice(0,4));
      const estimates = choices.map((_,i) => mean(predictions.map(v => v[i])));
      assert.ok(estimates.every(v => Number.isFinite(v) && v >= 0 && v <= 1));
      const best = choose(estimates,choices);
      Object.assign(row,{worldStart:start,ids:choices.map(c => c.id),estimates,best});
      if (best === 0) continue;
      const ids = [row.referenceId,choices[best].id];
      row.original = await compare(root,ids,seat);
      assert.deepEqual(row.original[0],{winner,steps:history.length});
      row.fresh = [];
      for (const worldSeed of worldSeeds.slice(4)) {
        row.fresh.push(await compare(sampleWorld(input,worldSeed),ids,seat));
      }
    }
  }
  return {seed,rows};
}

function tally(pairs) {
  const count = {pairs:pairs.length,referenceWins:0,teacherWins:0,gained:0,lost:0};
  for (const {seat,results:[before,after]} of pairs) {
    count.referenceWins += Number(before.winner === seat);
    count.teacherWins += Number(after.winner === seat);
    count.gained += Number(before.winner !== seat && after.winner === seat);
    count.lost += Number(before.winner === seat && after.winner !== seat);
  }
  return count;
}

function summarize(groups,field) {
  const clustered = groups.map(({rows}) => rows.filter(r => r.original).flatMap(r => {
    const outcomes = field === "original" ? [r.original] : r.fresh;
    return outcomes.map(results => ({seat:r.seat,results}));
  }));
  const total = tally(clustered.flat());
  const counts = clustered.map(tally);
  const random = randomSource(317);
  const means = [];
  for (let i=0;i<5000;i++) {
    let net = 0, pairs = 0;
    for (let j=0;j<counts.length;j++) {
      const c = counts[Math.floor(random()*counts.length)];
      net += c.gained-c.lost;
      pairs += c.pairs;
    }
    if (pairs) means.push(net/pairs);
  }
  assert.ok(total.pairs && means.length === 5000);
  means.sort((a,b) => a-b);
  return {...total,gain:(total.gained-total.lost)/total.pairs,ci95:[means[124],means[4874]],
    bySeat:[0,1,2,3].map(seat => tally(clustered.flat().filter(p => p.seat === seat)))};
}

async function main() {
  const models = {base,paired,fourPlayer:require("../training/p5-capacity/models.json"),
    teacher:require("../training/l6-local/model.json"),opponent};
  for (const [key,model] of Object.entries(models)) assert.equal(hash(model),transfer.sources[key]);
  const exclude = ["../training/p5-own/seeds.json","../training/p5-own-paired/seeds.json",
    "../training/p5-capacity/seeds.json","./p5-own-fresh-seeds.json","./p5-adjacent-seeds.json"]
    .flatMap(file => Object.values(require(file)).flat());
  const seeds = freshSeeds(0x731a4972,64,[...exclude,...Object.values(transfer.splits).flat()]);
  const groups = await runSeedShards(__filename,seeds.map((seed,index) => ({seed,index})),
    Math.min(24,os.availableParallelism()));
  const rows = groups.flatMap(g => g.rows);
  const changed = rows.filter(r => r.original);
  const summary = {sampled:rows.length,compared:rows.filter(r => r.ids).length,disagreements:changed.length,
    meanPredictedGain:mean(changed.map(r => r.estimates[r.best]-r.estimates[0])),
    original:summarize(groups,"original"),fresh:summarize(groups,"fresh")};
  fs.writeFileSync(path.join(__dirname,"l6-teacher-outcomes.json"),
    JSON.stringify({sources:transfer.sources,summary,groups})+"\n");
  console.log(JSON.stringify(summary));
}
if (require.main === module) {
  if (isMainThread) main().catch(error => {console.error(error);process.exitCode=1;});
  else (async () => {
    const groups = [];
    for (const job of workerData) groups.push(await evaluateSeed(job));
    parentPort.postMessage(groups);
  })().catch(error => {throw error;});
}
module.exports = {evaluateSeed,summarize,choose};
