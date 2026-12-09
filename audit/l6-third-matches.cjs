const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {createHash} = require("node:crypto");
const {isMainThread,parentPort,workerData} = require("node:worker_threads");
const {freshSeeds} = require("./l6-pruning-pairs.cjs");
const {evaluateSeed} = require("./l6-adaptive-matches.cjs");
const {runSeedShards} = require("../training/seed-workers.cjs");
const {interval} = require("./seed-interval.cjs");
const {limits} = require("../training/l6-adaptive.cjs");
const variants = ["fixed","adaptive","review"];

async function main() {
  const seeds = freshSeeds(1260904,48,require("./l6-pruning-pairs.json").ordinarySeeds);
  const groups = await runSeedShards(__filename,seeds,Math.min(24,os.availableParallelism()));
  const summary = [2,3,4].map(n => {
    const wins = Object.fromEntries(variants.map(name => [name,groups.map(({games}) =>
      games.filter(row => row.n === n && row[name].winner === row.seat).length)]));
    const comparisons = ["fixed","adaptive"].map(ref => {
      const differences = wins.review.map((v,i) => (v-wins[ref][i])/n);
      return {ref, delta:differences.reduce((a,b) => a+b,0)/seeds.length, ci95:interval(differences)};
    });
    const totals = Object.fromEntries(variants.map(name => [name,wins[name].reduce((a,b) => a+b,0)]));
    return {n,gamesPerVariant:n*seeds.length,totals,comparisons};
  });
  const modelHash = createHash("sha256").update(JSON.stringify(require("../training/l6-local/model.json"))).digest("hex");
  const file = path.join(__dirname,"l6-third-matches.json");
  fs.writeFileSync(file+"."+process.pid,JSON.stringify({limits,modelHash,summary,groups})+"\n");
  fs.renameSync(file+"."+process.pid,file);
  console.log(JSON.stringify(summary));
}
if (require.main === module) {
  if (isMainThread) main().catch(error => {console.error(error);process.exitCode=1;});
  else parentPort.postMessage(workerData.map(seed => evaluateSeed(seed,variants)));
}
