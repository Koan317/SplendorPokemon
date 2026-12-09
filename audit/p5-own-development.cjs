const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const {createHash} = require("node:crypto");
const {isMainThread,workerData,parentPort} = require("node:worker_threads");
const sim = require("../game.simulation.cjs");
const {summarizeOwnMatches} = require("./own-match-summary.cjs");
const {runSeedShards} = require("../training/seed-workers.cjs");
const {playOwnMatch} = require("../training/p5-own-match.cjs");
const model = require("../training/p5-own/l4.json");
const score = sim.createOwnValueScorer(model);

async function evaluateSeed(seed) {
  const games = [];
  for (const n of [2,3,4]) {
    for (let seat=0;seat<n;seat++) games.push({n,...await playOwnMatch(seed,n,seat,score)});
  }
  return {seed,games};
}

async function main() {
  const prior = require("./p5-adjacent-development.json");
  const archive = new Map(prior.groups.map(g => [g.seed,g.games.filter(r => r.high===4)
    .map(r => ({n:r.players,seat:r.seat,winner:r.winner}))]));
  const shared = require("./p5-adjacent-seeds.json");
  const fresh = require("./p5-own-fresh-seeds.json");
  const seeds = [...shared,...fresh];
  const all = [...seeds,...Object.values(require("../training/p5-own/seeds.json")).flat()];
  assert.equal(new Set(all).size,all.length);
  const hash = value => createHash("sha256").update(JSON.stringify(value)).digest("hex");
  assert.equal(hash(require("../training/p4-paired/l3.json")),prior.modelHashes[1]);
  assert.equal(hash(model),require("../training/p5-own/calibration.json").modelHash);
  const groups = await runSeedShards(__filename,seeds);
  assert.deepEqual(groups.map(g => g.seed),seeds);
  const report = {modelHash:hash(model),opponentHash:prior.modelHashes[1],maxActions:600,
    shared:summarizeOwnMatches(groups.slice(0,shared.length),archive),fresh:summarizeOwnMatches(groups.slice(shared.length)),
    groups:groups.map(g => ({seed:g.seed,games:g.games.map(({predictions,...game}) => game)}))};
  fs.writeFileSync(path.join(__dirname,"p5-own-development.json"),JSON.stringify(report)+"\n");
  for (const split of ["shared","fresh"]) console.log(split,report[split].map(r => [r.players,r.wins,r.games,r.ci95]));
}
if (require.main===module && !isMainThread) {
  (async () => {
    const groups = [];
    for (const seed of workerData) groups.push(await evaluateSeed(seed));
    parentPort.postMessage(groups);
  })().catch(error => {throw error;});
} else if (require.main === module) main().catch(error => {console.error(error);process.exitCode=1;});
