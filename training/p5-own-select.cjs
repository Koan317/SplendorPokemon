const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");
const {isMainThread,workerData,parentPort} = require("node:worker_threads");
const sim = require("../game.simulation.cjs");
const {runSeedShards} = require("./seed-workers.cjs");
const {playOwnMatch} = require("./p5-own-match.cjs");
const {explorer} = require("./p5-own-fit.cjs");
const supervised = require("./p5-own/supervised.json");
const seeds = require("./p5-own/seeds.json").selection;
const mixtures = [0,0.25,0.5,0.75];

function weights(n,mix) {
  return supervised.weights[n].map((w,i) => {
    // Keep the fitted baseline and shrink action-dependent coefficients towards the exploration prior.
    if (i<3) return w;
    return w*(1-mix)+mix*explorer[i]/3;
  });
}

async function evaluateSeed(seed) {
  const wins = {};
  for (const n of [2,3,4]) {
    wins[n] = [];
    for (const mix of mixtures) {
      const score = sim.createOwnValueScorer({...supervised,weights:{...supervised.weights,[n]:weights(n,mix)}});
      let total = 0;
      for (let seat=0;seat<n;seat++) {
        const row = await playOwnMatch(seed,n,seat,score);
        total += Number(row.seat === row.winner);
      }
      wins[n].push(total);
    }
  }
  return {seed,wins};
}

async function main() {
  const groups = await runSeedShards(__filename,seeds);
  const model = {...supervised,weights:{}};
  const results = [];
  for (const n of [2,3,4]) {
    const wins = mixtures.map((_,i) => groups.reduce((s,g) => s+g.wins[n][i],0));
    const mix = mixtures[wins.indexOf(Math.max(...wins))];
    model.weights[n] = weights(n,mix);
    results.push({players:n,gamesPerCandidate:n*groups.length,wins,mix});
  }
  const dir = path.join(__dirname,"p5-own");
  const modelHash = createHash("sha256").update(JSON.stringify(model)).digest("hex");
  fs.writeFileSync(path.join(dir,"selected.json"),JSON.stringify(model,null,2)+"\n");
  fs.writeFileSync(path.join(dir,"selection.json"),JSON.stringify({mixtures,results,groups,modelHash},null,2)+"\n");
  console.log(results);
}
if (!isMainThread) {
  (async () => {
    const groups = [];
    for (const seed of workerData) groups.push(await evaluateSeed(seed));
    parentPort.postMessage(groups);
  })().catch(error => {throw error;});
} else if (require.main === module) main().catch(error => {console.error(error);process.exitCode=1;});
