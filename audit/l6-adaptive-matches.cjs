const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const assert = require("node:assert/strict");
const {createHash} = require("node:crypto");
const {isMainThread, parentPort, workerData} = require("node:worker_threads");
const model = require("../training/l6-local/model.json");
const {createTeacher} = require("../training/l6-search.cjs");
const {createAdaptiveTeacher, limits} = require("../training/l6-adaptive.cjs");
const {baseline, play} = require("../training/l6-pilot.cjs");
const {runSeedShards} = require("../training/seed-workers.cjs");
const {randomSource} = require("../training/random-legal.cjs");
const {interval} = require("./seed-interval.cjs");

function evaluateSeed(seed, variants = ["fixed","adaptive"]) {
  const games = [];
  for (const n of [2,3,4]) for (let seat=0; seat<n; seat++) {
    const row = {n, seat};
    for (const variant of variants) {
      const stats = {decisions:0, nodes:0, wide:0, deep:0, outsideFour:0};
      if (variant === "review") Object.assign(stats,{reviewed:0, completed:0, promoted:0});
      function record({nodes, width, depth, chosenRank, reviewed, completed, promoted}) {
        assert.ok(nodes > 0 && nodes <= limits.nodes);
        stats.decisions++;
        stats.nodes += nodes;
        stats.wide += Number(width > 4);
        stats.deep += Number(depth > 10);
        stats.outsideFour += Number(chosenRank > 4);
        if (variant === "review") {
          stats.reviewed += Number(reviewed);
          stats.completed += Number(completed);
          stats.promoted += Number(promoted);
        }
      }
      const choose = variant === "fixed" ? createTeacher(model,4,record) :
        createAdaptiveTeacher(model,record,{recheckThird:variant === "review"});
      const result = play(n,seed,game => game.currentPlayerIndex === seat ? choose(game) : baseline(game));
      row[variant] = {...result, ...stats};
    }
    games.push(row);
  }
  return {seed, games};
}

async function main() {
  const random = randomSource(1260902);
  const used = new Set([...Object.values(require("../training/l6-local/report.json").seeds).flat(),
    ...Object.values(require("../training/l6-pilot/report.json").splits).flat()]);
  const seeds = [];
  while (seeds.length < 24) {
    const seed = Math.floor(random()*2**32);
    if (!used.has(seed)) { seeds.push(seed); used.add(seed); }
  }
  const groups = await runSeedShards(__filename,seeds,Math.min(24,os.availableParallelism()));
  const summary = [2,3,4].map(n => {
    let fixedWins = 0, adaptiveWins = 0;
    const differences = groups.map(({games}) => {
      let gain = 0;
      for (const row of games.filter(row => row.n === n)) {
        const fixed = Number(row.fixed.winner === row.seat), adaptive = Number(row.adaptive.winner === row.seat);
        fixedWins += fixed; adaptiveWins += adaptive; gain += adaptive - fixed;
      }
      return gain/n;
    });
    return {n, gamesPerPolicy:n*seeds.length, fixedWins, adaptiveWins, gainCI95:interval(differences)};
  });
  const report = {limits,modelHash:createHash("sha256").update(JSON.stringify(model)).digest("hex"),summary,groups};
  const file = path.join(__dirname,"l6-adaptive-matches.json");
  fs.writeFileSync(file+"."+process.pid,JSON.stringify(report)+"\n");
  fs.renameSync(file+"."+process.pid,file);
  console.log(JSON.stringify(summary));
}
if (require.main === module) {
  if (isMainThread) main().catch(error => {console.error(error); process.exitCode = 1;});
  else parentPort.postMessage(workerData.map(seed => evaluateSeed(seed)));
}
module.exports = {evaluateSeed};
