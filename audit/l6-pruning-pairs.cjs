const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const assert = require("node:assert/strict");
const {isMainThread, parentPort, workerData} = require("node:worker_threads");
const sim = require("../game.simulation.cjs");
const model = require("../training/l6-local/model.json");
const {rankedActions, startBranch, advanceBranch, createTeacher} = require("../training/l6-search.cjs");
const {limits, createAdaptiveTeacher} = require("../training/l6-adaptive.cjs");
const {baseline} = require("../training/l6-pilot.cjs");
const {runSeedShards} = require("../training/seed-workers.cjs");
const {randomSource} = require("../training/random-legal.cjs");
const original = require("./l6-adaptive-matches.json");

function freshSeeds(randomSeed, count, exclude = []) {
  const used = new Set([...Object.values(require("../training/l6-local/report.json").seeds).flat(),
    ...Object.values(require("../training/l6-pilot/report.json").splits).flat(),
    ...original.groups.map(g => g.seed), ...exclude]);
  const random = randomSource(randomSeed), seeds = [];
  while (seeds.length < count) {
    const seed = Math.floor(random()*2**32);
    if (!used.has(seed)) { seeds.push(seed); used.add(seed); }
  }
  return seeds;
}

function finish(root, id, seat, policy) {
  const game = sim.simulateGameAction(root,id);
  while (!game.victoryResolved && game.history.length < 600) {
    sim.applyGameAction(game,game.currentPlayerIndex === seat ? policy(game) : baseline(game));
  }
  assert.ok(game.victoryResolved);
  return sim.rankPlayers(game)[0].index;
}

function compare(job) {
  const {seed,seat,source} = job;
  const game = sim.createSimulation(2,seed);
  const fixed = createTeacher(model,4);
  let width;
  const adaptive = createAdaptiveTeacher(model,t => {width = t.width;});
  while (!game.victoryResolved && game.history.length < 600) {
    if (source === "ordinary" && game.turn > 6) break;
    if (game.currentPlayerIndex !== seat) {
      sim.applyGameAction(game,baseline(game));
      continue;
    }
    const fixedId = fixed(game), adaptiveId = adaptive(game);
    if (fixedId === adaptiveId) {
      sim.applyGameAction(game,fixedId);
      continue;
    }
    const probes = rankedActions(game).slice(0,width).map(id =>
      advanceBranch(startBranch(game,id),limits.probe,seat,model.weights)).sort((a,b) => b.value-a.value);
    const finals = {};
    for (const [name,policy] of [["fixed",fixed],["adaptive",adaptive]]) {
      finals[name] = {fixed:finish(game,fixedId,seat,policy), adaptive:finish(game,adaptiveId,seat,policy)};
    }
    if (source === "historical") {
      assert.equal(finals.fixed.fixed,job.fixedWinner);
      assert.equal(finals.adaptive.adaptive,job.adaptiveWinner);
    }
    return {...job,turn:game.turn,step:game.history.length,fixedId,adaptiveId,
      fixedProbeRank:probes.findIndex(line => line.id === fixedId)+1,
      thirdGap:probes.length >= 3 ? probes[1].value-probes[2].value : null, finals};
  }
  assert.equal(source,"ordinary");
  return {...job,finals:null};
}

async function main() {
  const jobs = [];
  for (const {seed,games} of original.groups) for (const row of games) {
    if (row.n === 2 && row.fixed.winner !== row.adaptive.winner) {
      jobs.push({source:"historical",seed,seat:row.seat,fixedWinner:row.fixed.winner,adaptiveWinner:row.adaptive.winner});
    }
  }
  const ordinarySeeds = freshSeeds(1260903,32);
  for (const seed of ordinarySeeds) for (const seat of [0,1]) jobs.push({source:"ordinary",seed,seat});
  const rows = await runSeedShards(__filename,jobs,Math.min(24,os.availableParallelism()));
  const file = path.join(__dirname,"l6-pruning-pairs.json");
  fs.writeFileSync(file+"."+process.pid,JSON.stringify({ordinarySeeds,rows})+"\n");
  fs.renameSync(file+"."+process.pid,file);
  for (const source of ["historical","ordinary"]) {
    const found = rows.filter(r => r.source===source && r.finals);
    for (const group of [found,found.filter(r=>r.fixedProbeRank>2),found.filter(r=>r.fixedProbeRank===3 && r.thirdGap<=limits.margin)]) {
      console.log(source,group.length,["fixed","adaptive"].map(p => {
        const changes = group.map(r=>Number(r.finals[p].fixed===r.seat)-Number(r.finals[p].adaptive===r.seat));
        return [changes.filter(v=>v>0).length,changes.filter(v=>v<0).length];
      }));
    }
  }
}
if (require.main === module) {
  if (isMainThread) main().catch(error => {console.error(error);process.exitCode=1;});
  else parentPort.postMessage(workerData.map(compare));
}
module.exports = {freshSeeds, finish};
