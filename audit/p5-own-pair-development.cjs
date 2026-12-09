const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const {createHash} = require("node:crypto");
const {isMainThread,parentPort,workerData} = require("node:worker_threads");
const sim = require("../game.simulation.cjs");
const {playOwnMatch} = require("../training/p5-own-match.cjs");
const {runSeedShards} = require("../training/seed-workers.cjs");
const {summarizeOwnMatches} = require("./own-match-summary.cjs");
const base = require("../training/p5-own/l4.json");
const model = require("../training/p5-own-paired/l4.json");
const old = sim.createOwnValueScorer(base);
const paired = sim.createOwnPairScorer(model,base);
const fresh = require("../training/p5-own-paired/seeds.json").development;

async function evaluateSeed(seed) {
  const games = [], controls = [];
  for (const n of [2,3,4]) {
    for (let seat=0;seat<n;seat++) {
      games.push({n,...await playOwnMatch(seed,n,seat,paired)});
      if (fresh.includes(seed)) controls.push({n,...await playOwnMatch(seed,n,seat,old)});
    }
  }
  return {seed,games,controls};
}

async function main() {
  const shared = require("./p5-adjacent-seeds.json");
  const prior = require("./p5-own-development.json");
  const {baseHash,modelHash} = require("../training/p5-own-paired/selection.json");
  const hash = value => createHash("sha256").update(JSON.stringify(value)).digest("hex");
  assert.equal(hash(base),prior.modelHash);
  assert.equal(hash(base),baseHash);
  assert.equal(hash(model),modelHash);
  assert.equal(hash(require("../training/p4-paired/l3.json")),prior.opponentHash);
  const seeds = [...shared,...fresh];
  const groups = await runSeedShards(__filename,seeds);
  assert.deepEqual(groups.map(g => g.seed),seeds);
  const newGroups = groups.slice(shared.length);
  const controls = newGroups.map(g => ({seed:g.seed,games:g.controls}));
  const archive = new Map([...prior.groups,...controls].map(g => [g.seed,g.games]));
  const compact = rows => rows.map(({predictions,...row}) => row);
  const report = {modelHash,baseHash,opponentHash:prior.opponentHash,
    shared:summarizeOwnMatches(groups.slice(0,shared.length),archive),fresh:summarizeOwnMatches(newGroups,archive),
    freshControl:summarizeOwnMatches(controls),groups:groups.map(g => ({seed:g.seed,games:compact(g.games),controls:compact(g.controls)}))};
  fs.writeFileSync(path.join(__dirname,"p5-own-pair-development.json"),JSON.stringify(report)+"\n");
  for (const split of ["shared","fresh"]) console.log(split,report[split].map(r => [r.players,r.wins,r.games,r.pairedGain,r.gainCI95]));
}
if (!isMainThread) {
  (async () => {
    const groups = [];
    for (const seed of workerData) groups.push(await evaluateSeed(seed));
    parentPort.postMessage(groups);
  })().catch(error => {throw error;});
} else if (require.main===module) main().catch(error => {console.error(error);process.exitCode=1;});
