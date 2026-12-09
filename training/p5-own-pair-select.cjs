const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");
const {isMainThread,parentPort,workerData} = require("node:worker_threads");
const sim = require("../game.simulation.cjs");
const {runSeedShards} = require("./seed-workers.cjs");
const {playOwnMatch} = require("./p5-own-match.cjs");
const base = require("./p5-own/l4.json");
const fitted = require("./p5-own-paired/regression.json");
const seeds = require("./p5-own-paired/seeds.json").select;
const strengths = [0,0.5,1];
const scorers = strengths.map(mix => sim.createOwnPairScorer({...fitted,mix:{2:mix,3:mix,4:mix}},base));

async function evaluateSeed(seed) {
  const wins = {};
  for (const n of [2,3,4]) {
    wins[n] = [];
    for (const score of scorers) {
      let total = 0;
      for (let seat=0;seat<n;seat++) {
        const game = await playOwnMatch(seed,n,seat,score);
        total += Number(game.winner===seat);
      }
      wins[n].push(total);
    }
  }
  return {seed,wins};
}

async function main() {
  const groups = await runSeedShards(__filename,seeds);
  const model = {...fitted,mix:{}};
  const results = [];
  for (const n of [2,3,4]) {
    const wins = strengths.map((_,i) => groups.reduce((s,g) => s+g.wins[n][i],0));
    model.mix[n] = strengths[wins.indexOf(Math.max(...wins))];
    results.push({players:n,gamesPerCandidate:n*groups.length,wins,mix:model.mix[n]});
  }
  const dir = path.join(__dirname,"p5-own-paired");
  const hash = value => createHash("sha256").update(JSON.stringify(value)).digest("hex");
  fs.writeFileSync(path.join(dir,"l4.json"),JSON.stringify(model,null,2)+"\n");
  fs.writeFileSync(path.join(dir,"selection.json"),JSON.stringify({strengths,results,groups,
    modelHash:hash(model),baseHash:hash(base)},null,2)+"\n");
  console.log(results);
}
if (!isMainThread) {
  (async () => {
    const groups = [];
    for (const seed of workerData) groups.push(await evaluateSeed(seed));
    parentPort.postMessage(groups);
  })().catch(error => {throw error;});
} else if (require.main===module) main().catch(error => {console.error(error);process.exitCode=1;});
